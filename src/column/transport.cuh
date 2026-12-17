#pragma once
// Reuse the frozen drainage tree. Integer millimetres of equivalent
// runoff per cell keep the reduction order independent. Max 2e9.
__global__ void sources(Grid g,Work w){
    CELL;
    int x=i%N,y=i/N;
    float z=g.h[i],p=1;
    if(g.has(Rain)){
        float crest=z;
        for(int k=12;k<=300;k+=12)
            crest=fmaxf(crest,z+(g.h[ix(x-k,y)]-z)*expf(-k/195.f));
        float rise=z-g.h[ix(x-40,y)];
        p=fminf(2,.93f+.00112f*fmaxf(0,rise))*expf((z-crest)/1270);
    }
    w.c[i]=int(.5f+1000*p);
    w.a[i]=g.to[i];
}
__global__ void discharge(Grid g,int* sums){
    CELL;
    g.runoff[i]=sums[i]*.001f;
}
void accumulate(Grid g,Work w,int depth){
    sources<<<G,B>>>(g,w);
    for(int k=0;k<depth;k++){
        GPU(cudaMemcpyAsync(w.d,w.c,M*4,cudaMemcpyDeviceToDevice));
        collect<<<G,B>>>(w.a,w.b,w.c,w.d,nullptr);
        swap(w.a,w.b);swap(w.c,w.d);
    }
    discharge<<<G,B>>>(g,w.c);
}
// Spread the erosion envelope of each active trunk onto its banks.
// Use integer millimetres and max, so overlapping swaths never double
// cut. The central stream cannot scour its neighbours below its bed.
__global__ void widen(Grid g,Work w,double dt,int start){
    int i=start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M||i>=start+62500||edge(i))return;
    float a=g.area[i]*.01f,ice=g.ice[i];
    float river=g.has(Valleys)&&a>1.5f?165*powf(a,.30f):0;
    if(g.has(Late))river*=1.62f*ramp(7,38,a);
    int next=g.to[i];
    float slope=next>=0?fmaxf(0,(w.p[i].x-w.p[next].x)/(100*stepLength(i,next))):0;
    if(g.has(Banks)){
        float rock=g.has(Fabric)?g.resistance[i]:1.f;
        river*=mixf(.82f,.36f,ramp(.008f,.084f,slope))/rock;
    }
    if(g.has(Confined)){
        float grade=ramp(.004f,.055f,slope);
        float weak=ramp(1.2f,.86f,g.resistance[i]);
        river*=mixf(.33f,.92f,weak)*(1-.32f*grade);
    }
    if(g.has(Ice))river*=ramp(45,0,ice);
    float width=fminf(1550,river);
    if(width<155)return;
    float floorZ=w.p[i].x;
    float cut=fmaxf(0,g.h[i]+dt*g.u[i]-floorZ);
    float rate=sat(dt/(g.has(Late)?34000.:98000.));
    int n=min(8,int(.005f*width+.7f));
    for(int y=-n;y<=n;y++)for(int x=-n;x<=n;x++){
        int j=ix(i%N+x,i/N+y);
        if(edge(j)||i==j)continue;
        // A swath can erode banks but not short-circuit the bed of
        // its own upstream channel or the next major tributary.
        if(g.has(Banks)&&g.area[j]>.12f*g.area[i])continue;
        float dist=100*sqrtf(float(x*x+y*y));
        float wall=dist/(.5f*width);
        float traction=ramp(1.24f,.62f,wall);
        if(traction<=0)continue;
        float offset=.012f*dist;
        if(g.has(Banks))offset+=slope*dist;
        float relief=w.p[j].x-floorZ-offset;
        if(relief<=0)continue;
        float speed=g.has(Late)?3.1f*cut+.00028f*dt:1.52f*cut+.00014f*dt;
        float abrasion=fminf(rate*relief,speed)*traction;
        atomicMax(w.a+j,int(1000*abrasion));
    }
}
// Supply is a fraction of actual removed volume. Use the same frozen
// bed for all donors. The unresolved wash fraction and unused through
// load leave the block, as before. Only stored load reduces net cut.
__global__ void sendLoad(Grid g,Work w){
    CELL;
    int j=g.to[i];
    w.p[i]=make_double2(0,0);
    if(j<0){w.dh[i]=0;return;}
    w.dh[i]*=g.has(Outwash)?.038:.16;
    float slope=fmaxf(0,(g.h[i]-g.h[j])/(g.dx*stepLength(i,j)));
    // Transport index increases with depth and slope. Trap sediment
    // on low-gradient reaches with room below the nearest supply.
    float power=slope*powf(.01f*g.area[i],.30f);
    w.p[i].y=ramp(.077f,.006f,power)*ramp(40,400,g.area[i]);
    if(g.has(Outwash))w.p[i].y*=ramp(500,3400,g.area[i]);
}
__global__ void receiveLoad(Grid g,Work w,double dt){
    CELL;
    double supply=0;
    if(!edge(i))for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(g.to[j]==i)supply+=w.dh[j];
    }
    double cap=fmax(0.,dt*.00045-w.p[i].x);
    double deposit=fmin(cap,supply*w.p[i].y*.23);
    w.p[i].x+=deposit;
    w.ds[i]=supply-deposit;
}
__global__ void storeLoad(Grid g,Work w){
    CELL;
    double deposit=w.p[i].x;
    g.h[i]+=deposit;g.fill[i]+=deposit;g.cut[i]-=deposit;
}
void bedload(Grid g,Work w,double dt){
    sendLoad<<<G,B>>>(g,w);
    for(int k=0;k<16;k++){
        receiveLoad<<<G,B>>>(g,w,dt);
        swap(w.dh,w.ds);
    }
    storeLoad<<<G,B>>>(g,w);
}
// Finite slides triggered on steep, locally unstable slopes. Each event
// shares one volume between scar and toe. Wenchuan deposit scaling,
// in-place equivalent (no expansion stored in the conservation ledger).
__global__ void failSlope(Grid g,Work w,int step){
    CELL;
    unsigned id=hash32(i^hash32(step+401));
    if(edge(i)||rnd(id)>.006f)return;
    int j=g.to[i];if(j<0)return;
    float dz=g.h[i]-g.h[j];
    // A slide mobilizes a patch in the same rock as the slope
    // relaxation. Use its grade before following the runout path.
    if(g.processes&Radial){
        if(slopeDrop(g,i)<.81*g.dx*faceGrade(g,i))return;
    }else if(dz<.81f*g.strength[i]*100*stepLength(i,j))return;
    int r=1+int(4*powf(rnd(id+1),3));
    int toe=i;
    for(int k=0;k<r*2+2;k++){
        int next=g.to[toe];
        if(next<0||g.h[next]>=g.h[toe])break;
        toe=next;
    }
    if(g.h[i]-g.h[toe]<55*r)return;
    float area=2*pi*r*r*10000;
    float depth=1.3147f*powf(area,.2085f)/1.20f;
    for(int y=-r;y<=r;y++)for(int x=-r;x<=r;x++){
        int src=ix(i%N+x,i/N+y),dst=ix(toe%N+x,toe/N+y);
        int d2=x*x+y*y;
        if(edge(src)||edge(dst)||d2>r*r||g.h[src]-g.h[dst]<3*depth)continue;
        int mm=int(1000*depth*(2.9f-2.f*d2/(r*r)));
        atomicAdd(w.a+src,-mm);atomicAdd(w.a+dst,mm);
    }
}
__global__ void displace(Grid g,int* delta){
    CELL;
    double change=delta[i]*.001;
    g.h[i]+=change;
    if(g.processes&Mobile)g.soil[i]=fmax(0.,g.soil[i]+fmin(0.,change));
    g.fill[i]=fmax(0.,g.fill[i]+change);
}
