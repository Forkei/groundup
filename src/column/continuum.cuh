#pragma once
// Stream power on the full upwind stencil (see slopeDrop). For a plane
// the vector sum of offset * weight * drop^3 is parallel to -grad h.
// Carry discharge along that derivative. The flood supplies a strict
// partial order even over flats. No random choice of an erosion link.
D double flowDrop(Key a,Key b){
    double d=height(a)-height(b);
    // Distance to outlet breaks ties on the filled surface only.
    return d>0?d:1.e-6;
}
D double transportWeight(double d,int k){return faceWeight(k)*d*d*d;}

__global__ void orderFlow(Grid g,Work w){
    CELL;
    int up=0;
    double sum=0,moment=0;
    Key a=w.level[i];
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        Key b=w.level[j];
        if(b>a&&!edge(j))up++;
        if(a>b&&!edge(i)){
            double d=flowDrop(a,b),q=transportWeight(d,k);
            sum+=q;moment+=q*d;
        }
    }
    w.ds[i]=sum?1/sum:0;
    w.dh[i]=sqrt(sqrt(moment/6));
    w.b[i]=up;
    if(!up)w.a[atomicAdd(w.counts,1)]=i;
}
// w.a stores cells in topological order, w.d offsets and w.counts
// layer sizes. Atomic order only permutes independent cells. Every
// floating point sum is a gather in fixed order after a kernel barrier.
__global__ void carryFlow(Grid g,Work w,int layer){
    int tid=blockIdx.x*B+threadIdx.x;
    int start=w.d[layer],count=w.counts[layer];
    if(!tid)w.d[layer+1]=start+count;
    for(int t=tid;t<count;t+=gridDim.x*B){
        int i=w.a[start+t];
        Key a=w.level[i];
        double area=1.+g.feed[i],water=w.c[i]*.001+g.feed[i];
        for(int k=0;k<8;k++){
            int j=nb(i,k);
            Key b=w.level[j];
            if(b>a&&!edge(j)){
                double portion=transportWeight(flowDrop(b,a),k)*w.ds[j];
                area+=portion*w.q[j].x;
                water+=portion*w.q[j].y;
            }
            if(a>b&&!edge(i)&&atomicSub(w.b+j,1)==1)
                w.a[start+count+atomicAdd(w.counts+layer+1,1)]=j;
        }
        w.q[i]=make_double2(area,water);
    }
}
int continuumFlow(Grid g,Work w){
    sources<<<G,B>>>(g,w);
    GPU(cudaMemsetAsync(w.counts,0,8192*sizeof(int)));
    GPU(cudaMemsetAsync(w.d,0,sizeof(int)));
    orderFlow<<<G,B>>>(g,w);
    int layer=0;
    for(;;){
        int end=layer+(layer?128:64);
        for(;layer<end;layer++)carryFlow<<<layer<16?256:48,B>>>(g,w,layer);
        int reached=copyBack(w.d+layer,1)[0];
        if(reached==M)return layer;
        if(layer>=8000)throw runtime_error("flow order incomplete");
    }
}
// Frozen-gradient backward Euler. Linearize the norm in the current
// downhill direction. Euler's homogeneous-function identity makes
// this exact for the old grades. Solve from outlets back to sources.
__global__ void lowerFlow(Work w,int layer){
    int start=w.d[layer],count=w.counts[layer];
    for(int t=blockIdx.x*B+threadIdx.x;t<count;t+=gridDim.x*B){
        int i=w.a[start+t];
        Key a=w.level[i];
        double b=w.dh[i],z=w.p[i].x;
        if(w.p[i].y<=0||b<=1.e-6)continue;
        double scale=w.p[i].y/(6*b*b*b),sum=0,rhs=0;
        for(int k=0;k<8;k++){
            int j=nb(i,k);
            if(a<=w.level[j])continue;
            double v=scale*transportWeight(flowDrop(a,w.level[j]),k);
            sum+=v;rhs+=v*w.p[j].x;
        }
        w.p[i].x=(z+rhs)/(1+sum);
    }
}

// Below a channel head use the specific catchment area times a
// hillslope width. RMS width of a 5L strip is 5L/sqrt(12). Integrate
// runoff over this footprint before applying the nonlinear stream law.
// This is an unresolved-source closure, not diffusion of the bed.
D double effectiveArea(Grid g,Work w,int i,double K){
    double pitch=g.dx,head=25*.009/K;
    double sigma2=head/(12*pitch*pitch);
    double sum=0,width=0;
    int r=min(7,int(ceil(3*sqrt(sigma2))));
    for(int y=-r;y<=r;y++){
        double v=exp(-.5*y*y/sigma2);
        width+=v;
        for(int x=-r;x<=r;x++){
            int j=ix(i%N+x,i/N+y);
            double height=(g.h[i]-g.h[j])/pitch;
            double offset=height*height/(.70*.70);
            sum+=v*exp(-.5*(x*x+offset)/sigma2)*w.q[j].x;
        }
    }
    double wet=sum*pitch*pitch/width;
    // One active length of hillslope upstream. The transition
    // catchment scales as D/K, normalized to 9 ha on host rock.
    // The width, patch depth and transition curve are assumptions.
    double occupied=wet*sqrt(head)/(5*pitch*width);
    double threshold=90000*6.7e-6/K;
    double active=wet/(wet+threshold);
    return occupied+(wet-occupied)*active;
}

// Local Lax-Friedrichs Hamiltonian for the detachment term alone.
// Centered gradient, Mehrstellen Laplacian, viscosity sqrt(2)/2
// in cell units keeps every neighbour derivative nonpositive.
// Clip detachment at zero. No diffusion where the stream term is off.
__global__ void viscousGrade(Grid g,double dt,double2* in,double2* out){
    CELL;
    double rhs=g.h[i]+dt*g.u[i],f=in[i].y;
    double z=rhs;
    if(f>0){
        double x=0,y=0,avg=0;
        for(int k=0;k<8;k++){
            double a=faceWeight(k)*(in[nb(i,k)].x-rhs);
            x+=east(k)*a;y+=north(k)*a;
            avg+=a;
        }
        double nu=.7071067811865476;
        double diag=nu*20;
        avg*=nu;
        double residual=hypot(x,y)/12-avg/6;
        z-=f*fmax(0.,residual)/(1+f*diag/6);
    }
    out[i]=make_double2(z,f);
}
