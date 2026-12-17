#pragma once
// Aligned cell centres. Twenty parent cells span exactly 1000 children.
// Hold elevations at the fine perimeter. Feed the first receiving parent
// centre, not the midpoint on the rim (an uphill bank can send the
// entire river straight back out). Outlets remain free.
D double parentCubic(double a,double b,double c,double d,double t){
    return b+.5*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(3*(b-c)+d-a)));
}
D float parentDatum(double* h,double x,double y){
    int u=int(x),v=int(y);
    double row[4];
    for(int k=0;k<4;k++){
        int j=(v+k-1)*N+u;
        row[k]=parentCubic(h[j-1],h[j],h[j+1],h[j+2],x-u);
    }
    return float(parentCubic(row[0],row[1],row[2],row[3],y-v));
}
// Reconstruct from cell averages with a cubic B-spline. Correct
// half the blur of its [1,4,1]/6 response at the original samples.
// Curvature is continuous at the parent mesh pitch.
D double curvatureSpan(double a,double b,double c,double d,double e,double f,double t){
    double p=b+(2*b-a-c)/12, q=c+(2*c-b-d)/12;
    double r=d+(2*d-c-e)/12, s=e+(2*e-d-f)/12;
    double u=1-t;
    return (p*u*u*u+q*(4-6*t*t+3*t*t*t)+r*(4-6*u*u+3*u*u*u)+s*t*t*t)/6;
}
D float curvedDatum(double* h,double x,double y){
    int u=int(x),v=int(y);
    double r[6];
    for(int k=0;k<6;k++){
        double* a=h+(v+k-2)*N+u;
        r[k]=curvatureSpan(a[-2],a[-1],a[0],a[1],a[2],a[3],x-u);
    }
    return float(curvatureSpan(r[0],r[1],r[2],r[3],r[4],r[5],y-v));
}
// The fine nest needs the actual parent gradients and crest heights.
// Cardinal cubic spline slopes satisfy D[i-1]+4D[i]+D[i+1] =
// 3*(H[i+1]-H[i-1]). The inverse decays as (sqrt(3)-2)^distance.
D double cardinal(const double* a,double t,int stride){
    double p=0,q=0,w=.8038475772933681;
    for(int k=1;k<=10;k++){
        p+=w*(a[k*stride]-a[-k*stride]);
        q+=w*(a[(1+k)*stride]-a[(1-k)*stride]);
        w*=-.2679491924311227;
    }
    double dz=a[stride]-a[0];
    return a[0]+t*(p+t*(3*dz-2*p-q+t*(p+q-2*dz)));
}
D float splineDatum(double* h,double x,double y){
    int u=int(x),v=int(y);
    double r[22];
    #pragma unroll 1
    for(int k=0;k<22;k++)
        r[k]=cardinal(h+(v+k-10)*N+u,x-u,1);
    return float(cardinal(r+10,y-v,1));
}
// A rock divide is the lower envelope of two supporting faces.
// Locate their intersection along the strongest convex curvature.
// The broad (cell average) datum damps isolated single-sample spurs.
// Use only opposite grades, never a step along a continuous slope.
D float divideDatum(double* h,double x,double y){
    float z=curvedDatum(h,x,y);
    float e=curvedDatum(h,x+1,y),w=curvedDatum(h,x-1,y);
    float n=curvedDatum(h,x,y+1),s=curvedDatum(h,x,y-1);
    float a=2*z-e-w,c=2*z-n-s;
    float b=.25f*(curvedDatum(h,x+1,y-1)+curvedDatum(h,x-1,y+1)
                  -curvedDatum(h,x-1,y-1)-curvedDatum(h,x+1,y+1));
    float diff=hypotf(a-c,2*b),curvature=.5f*(a+c+diff);
    if(curvature<=10)return z;
    float theta=.5f*atan2f(2*b,a-c);
    float u=cosf(theta),v=sinf(theta);
    float back=curvedDatum(h,x-u,y-v),front=curvedDatum(h,x+u,y+v);
    float l=back-curvedDatum(h,x-2*u,y-2*v);
    float r=front-curvedDatum(h,x+2*u,y+2*v);
    float weight=ramp(5,34,fminf(l,r))*ramp(10,44,curvature);
    // Keep isolated summits continuous as the principal axis rotates.
    weight*=ramp(.05f,.52f,diff/curvature);
    float rise=fminf(back+l,front+r)-z;
    return z+weight*fminf(.45f*curvature,fmaxf(0,rise));
}
__global__ void nest(Grid child,Grid parent,int centre){
    CELL;
    float x=child.x(i),y=child.y(i);
    child.u[i]=collar(i)*uplift(x,y);
    if(child.frame&&parent.framed())child.rise[i]=parent.raisedAt(x/100,y/100);
    float z=parentDatum(parent.h,x/100.,y/100.);
    float inside=child.dx==2?splineDatum(parent.h,x/100.,y/100.):
        (child.processes&Crest)?divideDatum(parent.h,x/100.,y/100.):
        curvedDatum(parent.h,x/100.,y/100.);
    if(child.processes&Planar){
        // Diagnostic: meet adjacent planar triangles at actual samples.
        int j=int(y/100)*N+int(x/100);
        float u=x/100-int(x/100),v=y/100-int(y/100);
        auto h=parent.h+j;
        inside=(1-fmaxf(u,v))*h[0]+fminf(u,v)*h[N+1]+(u>v?(u-v)*h[1]:(v-u)*h[N]);
    }
    z=mixf(z,inside,collar(i));
    child.base[i]=child.h[i]=z;
    int j=parent.to[i];if(j<0)return;
    int scale=int(parent.dx/child.dx),span=N/scale;
    int x0=centre%N-span/2,y0=centre/N-span/2;
    int u=i%N-x0,v=i/N-y0,a=j%N-x0,b=j/N-y0;
    if((u>=0&&u<span&&v>=0&&v<span)||a<0||a>=span||b<0||b>=span)return;
    int k=scale*a+scale/2+N*(scale*b+scale/2);
    atomicAdd(child.feed+k,scale*scale*parent.area[i]);
    // At an incoming channel the exterior water surface is a hydraulic
    // boundary, not a drain. Give the boundary face the upstream stage.
    // Leave all other spill paths free, with no designated child outlet.
    if(child.inletHead&&parent.area[i]>=25){
        float stage=parent.h[i]+parent.lake[i]+.68f*powf(.01f*parent.area[i],.30f);
        for(int p=-scale;p<=scale;p++){
            if(u<0||u>=span){
                int j=ix(u<0?0:N-1,k/N+p);
                atomicMax((unsigned*)child.inletHead+j,__float_as_uint(stage));
            }
            if(v<0||v>=span){
                int j=ix(k%N+p,v<0?0:N-1);
                atomicMax((unsigned*)child.inletHead+j,__float_as_uint(stage));
            }
        }
    }
}
// Conversion reduces bedrock thickness by exactly the amount added to soil.
// Hillslope flux is supply limited, including failure of a mobile veneer.
__global__ void produce(Grid g,Mantle m,double dt){
    CELL;if(edge(i))return;
    double amount=dt*.000053*exp(-2.8*g.soil[i])*(g.rock[i]==2?.57:1.)*collar(i);
    if(g.processes&Mobile)amount=formed(g.soil[i],dt*collar(i));
    g.soil[i]+=amount;m.made[i]+=amount;
}
// Combine the two downhill components before applying the nonlinear
// mobility. Testing eight links separately picks out octagonal aprons.
D double steepestPair(double* h,int i,int k){
    return h[i]-fmin(h[nb(i,k)],h[nb(i,k+1)]);
}
__global__ void supply(Grid g,Work w,double dt){
    CELL;double q=0;
    if(g.processes&Mobile){
        w.ds[i]=mobileFraction(g,i,dt,g.soil[i],.0015,.70);
        return;
    }
    double x=fmax(0.,steepestPair(g.h,i,0)),y=fmax(0.,steepestPair(g.h,i,2));
    double s=sqrt(x*x+y*y)/g.dx;
    double move=fmin(.042,.0015*dt/4/fmax(.12,1-s*s/(.6*.6)))+
                .085*fmax(0.,1-.53/fmax(.1,s));
    for(int k=0;k<8;k++){
        double dz=g.h[i]-g.h[nb(i,k)];
        if(dz>0)q+=dz;
    }
    w.ds[i]=edge(i)||q==0?0:fmin(move,g.soil[i]/q);
}
__global__ void transfer(Grid g,Work w,Mantle m){
    CELL;double add=0,take=0;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        double dz=g.h[i]-g.h[j];
        if(dz>0)take+=w.ds[i]*dz;
        if(dz<0)add-=w.ds[j]*dz;
    }
    w.dh[i]=add-take;
    m.moved[i]+=take;
}
__global__ void deposit(Grid g,Work w,Mantle m){
    CELL;
    if(edge(i)){m.lost[i]+=w.dh[i];g.exported[i]+=w.dh[i];}
    else {
        g.h[i]+=w.dh[i];g.soil[i]=fmax(0.,g.soil[i]+w.dh[i]);
        g.rock[i]=(g.frame?layered(g,i,g.h[i]-g.soil[i]-g.fill[i],false):
                   section(g.x(i),g.y(i),g.h[i]-g.soil[i],g.contacts)).unit;
    }
}
// End-of-episode failures. Compute the greatest locally stable surface
// below the deposit, never cutting its bedrock. The mobile remainder
// entrains in the drainage tree, with no further deposition in the window.
__global__ void envelope(Grid g,double* old,double* next,int* flag){
    CELL;
    double z=old[i];
    if(!edge(i)){
        // First-order upwind eikonal update on the two orthogonal
        // stencils. Retain the single-neighbour bound at sharp corners.
        for(int k=0;k<8;k++)z=fmin(z,old[nb(i,k)]+.5773*g.dx*len(k));
        for(int k=0;k<=4;k+=4){
            double x=fmin(old[nb(i,k)],old[nb(i,k+(k?3:1))]);
            double y=fmin(old[nb(i,k+2)],old[nb(i,k+(k?1:3))]);
            double limit=.5773*g.dx*len(k);
            if(fabs(x-y)<limit)
                z=fmin(z,.5*(x+y+sqrt(2*limit*limit-(x-y)*(x-y))));
        }
    }
    next[i]=fmax(g.h[i]-g.soil[i],z);
    if(flag&&next[i]<old[i])atomicExch(flag,1);
}
__global__ void releaseLoad(Grid g,Mantle m,double* finalZ){
    CELL;double slide=g.h[i]-finalZ[i];
    m.runout[i]=slide;
    g.soil[i]=fmax(0.,g.soil[i]-slide);
    g.h[i]=finalZ[i];
}
__global__ void traceOutlets(Grid g,int* root){
    CELL;root[i]=edge(i)?i:g.to[i];
}
__global__ void loads(Mantle m,Work w){
    CELL;
    if(m.runout[i]>0)atomicAdd(w.level+w.a[i],Key(m.runout[i]*1.e12+.5));
}
__global__ void exportLoads(Grid g,Work w,Mantle m){
    CELL;
    double load=double(w.level[i])*1.e-12;
    m.lost[i]+=load;g.exported[i]+=load;
}
void scourBends(Grid,Mantle,double*);
void mantle(Grid g,Work w,Mantle m){
    for(int k=0;k<576;k++){
        double dt=k<360?50:0;
        if(dt)produce<<<G,B>>>(g,m,dt);
        supply<<<G,B>>>(g,w,dt);
        transfer<<<G,B>>>(g,w,m);
        deposit<<<G,B>>>(g,w,m);
    }
    // The hillslope diffusion above also rounds mobile channel beds.
    // Allow a final competent flood to sort them before the stability pass.
    route(g,w);
    scourBends(g,m,w.dh);
    GPU(cudaMemcpyAsync(w.ds,g.h,M*8,cudaMemcpyDeviceToDevice));
    for(int k=0;k<4096;k++){
        if(k%64==0){check();GPU(cudaMemsetAsync(w.counts,0,4));}
        bool test=k%64==63;
        envelope<<<G,B>>>(g,w.ds,w.dh,test?w.counts:nullptr);
        swap(w.ds,w.dh);
        if(test&&!copyBack(w.counts,1)[0])break;
        if(k==4095)throw runtime_error("runout unresolved");
    }
    releaseLoad<<<G,B>>>(g,m,w.ds);
    int depth=route(g,w);
    traceOutlets<<<G,B>>>(g,w.a);
    for(int k=0;k<depth;k++){compress<<<G,B>>>(w.a,w.b);swap(w.a,w.b);}
    GPU(cudaMemsetAsync(w.level,0,8*M));
    loads<<<G,B>>>(m,w);
    exportLoads<<<G,B>>>(g,w,m);
}

void initialize(Grid g,unsigned seed){
    for(int offset=0;offset<M;offset+=31250)crust<<<123,B>>>(g,seed,offset);
}
// start from the profile in balance with the members
// (geology::balanced): each member at its own face grade, every 240 m window of
// frame height keeps its parent height, so the mean flank keeps the land's grade.
// Monotone in height: no new pits, no reversed drainage. The collar keeps the
// parent rim. Chunks of 31,250 cells like crust().
__global__ void faceShare(Grid g){
    CELL;
    int x=i%N,y=i/N,l=max(0,x-3),r=min(N-1,x+3),u=max(0,y-3),d=min(N-1,y+3);
    float s=hypotf(float(g.h[y*N+r]-g.h[y*N+l])/((r-l)*g.dx),float(g.h[d*N+x]-g.h[u*N+x])/((d-u)*g.dx));
    g.strength[i]=ramp(.28f,.58f,s);
}
__global__ void balanceMembers(Grid g,int offset){
    int i=offset+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M||i>=offset+31250)return;
    double zd=g.h[i]-g.rise[i];
    // Member grades exist on faces only: below about 17 degrees creep and cover keep soft and hard rock level.
    double z=g.h[i]+collar(i)*g.strength[i]*(geology::balanced(g.x(i),g.y(i),zd)-zd);
    g.h[i]=z;g.base[i]=float(z);
}
void refine(Grid g,Grid p,int i){
    nest<<<G,B>>>(g,p,i);
    if(g.frame)faceShare<<<G,B>>>(g);
    if(g.frame)for(int offset=0;offset<M;offset+=31250)balanceMembers<<<123,B>>>(g,offset);
}
