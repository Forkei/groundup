#pragma once
// Heimsath et al. (1997) and Roering et al. (1999). Metres, years.
// Integrate the cover feedback exactly over a production substep.
// Production converts rock to soil at unchanged surface elevation.
HD double production(double depth){
    return 77.e-6*exp(-2.3*depth);
}
HD double formed(double depth,double years){
    return log1p(2.3*years*production(depth))/2.3;
}
HD double roering(double grade,double diffusivity,double critical){
    double t=grade/critical;
    return diffusivity*grade/(1-t*t);
}
// Isotropic fourth moment. For a plane with cell rises a,b,
// 4(a^4+b^4)+(a+b)^4+(a-b)^4 = 6(a^2+b^2)^2. One positive
// member of each opposite pair. A pit has zero outgoing flux.
D double faceWeight(int k){return k<4?4.:1.;}
D double slopeDrop(Grid g,int i){
    double total=0;
    for(int k=0;k<8;k++){
        double d=fmax(0.,g.h[i]-g.h[nb(i,k)]);
        total+=faceWeight(k)*(d*d)*(d*d);
    }
    return sqrt(sqrt(total/6));
}
// Stress over a finite sliding patch. Integrate the same bilinear
// area weights over the contact instead of an isolated rock point.
D double faceGrade(Grid g,int i){
    double s=g.strength[i];
    if(g.processes&Support){
        double u=0;
        for(int k=0;k<8;k++){
            int j=nb(i,k);
            if(!edge(j))u+=(k<4?2:1)*(g.strength[j]-s);
        }
        s+=u/16;
    }
    return s;
}
// Eight equally weighted links reproduce 3 times the cardinal
// Laplacian. Limit the total offered volume once, before gathering.
// Use a bounded implicit step even on supercritical faces.
D double mobileFraction(Grid g,int i,double dt,double depth,double diffusion,double critical){
    if(edge(i)||depth<=0||dt<=0)return 0;
    double sum=0,s=0;
    for(int k=0;k<8;k++){
        double drop=fmax(0.,g.h[i]-g.h[nb(i,k)]);
        sum+=drop;
        if(!(g.processes&Radial))s=fmax(s,drop/(g.dx*len(k)));
    }
    if(sum<=0)return 0;
    if(g.processes&Radial)s=slopeDrop(g,i)/g.dx;
    double supply=depth/sum;
    // Backward step on the limiting face. Solve for the remaining
    // gradient r from s = r + 16 dt q(r)/(3 dx²). With eight donors
    // even the steep limit cannot invert a simultaneous exchange.
    double lo=0,hi=fmin(s,critical);
    double scale=16*dt/(3*g.dx*g.dx);
    for(int k=0;k<16;k++){
        double r=.5*(lo+hi);
        if(r+scale*roering(r,diffusion,critical)>s)hi=r;
        else lo=r;
    }
    return fmin(supply,(s-.5*(lo+hi))/(16*s));
}
__global__ void mantleFlux(Grid g,Work w,double dt){
    CELL;
    // Keep a mobile layer on the parent and flanks. B1 has a separate
    // post-incision soil clock and mass ledger in nest.cuh.
    if(!edge(i)){
        double exposure=g.parent()?ramp(12,0,g.ice[i]):collar(i);
        g.soil[i]+=formed(g.soil[i],dt*exposure);
    }
    w.p[i].x=mobileFraction(g,i,dt,g.soil[i],.009,.70);
}
__global__ void mantleNet(Grid g,Work w){
    CELL;
    double net=0;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        double dz=g.h[j]-g.h[i];
        net+=dz*(dz>0?w.p[j].x:w.p[i].x);
    }
    w.dh[i]=net;
}
__global__ void mantleApply(Grid g,Work w){
    CELL;
    if(edge(i))g.exported[i]+=w.dh[i];
    else{
        g.h[i]+=w.dh[i];
        g.soil[i]=fmax(0.,g.soil[i]+w.dh[i]);
    }
}