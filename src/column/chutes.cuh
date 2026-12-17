#pragma once
// Episodic incision and granular mass wasting in both nests. The fracture
// network has finite, locally rotated and terminating traces. A block can
// fail even when the rock on the far side of the same contact stays intact.
D float fractureDomain(float x,float y,float z,float r){
    float a=traceDamage(x+.39f*y+.14f*z,y,r,2815);
    float b=traceDamage(y-.72f*x-.18f*z,x,r*1.41f,7461);
    return fmaxf(a,b);
}
__global__ void loosen(Grid g,Work w,int epoch,int start){
    int i=start+blockIdx.x*B+threadIdx.x;
    if(i>=M||i>=start+62500)return;
    w.p[i]=make_double2(0,0);w.ds[i]=0;
    if(edge(i))return;
    float x=g.x(i),y=g.y(i),h=g.h[i];
    float fracture=fractureDomain(x,y,h,g.dx>2?31:9);
    bool legacy=g.processes&LegacyTraces;
    if((g.processes&NoJoints)||!legacy)fracture=0;
    float opened=sat(.72f*g.damage[i]+fracture);
    float s=0;
    if(g.processes&Radial)s=slopeDrop(g,i)/g.dx;
    else for(int k=0;k<8;k++)s=fmaxf(s,(h-g.h[nb(i,k)])/(g.dx*len(k)));
    // Rill initiation follows an area-slope threshold. At larger
    // discharges, the valley model accounts for the mobile sediment.
    float cells=g.area[i];
    if(g.processes&Continuum)cells=w.q[i].x;
    else if(g.processes&SplitFlow){
        // A 32-link sheet cannot supply an established rill. As the
        // local contributing strip connects to a channel, use the
        // long-path discharge again. Keep the two sources exclusive.
        float connected=ramp(.12f,1.f,cells*g.dx*g.dx/(g.dx==2?920:164000));
        cells=mixf(float(w.q[i].x),cells,connected);
    }
    float area=cells*g.dx*g.dx;
    float critical=(14.f-7.3f*opened)/sqrtf(area);
    if(g.processes&Mantled){
        // Connected runoff confined to channels under continuous turf.
        float soil=ramp(.83f,.43f,s)*ramp(3400,2000,h);
        critical*=1+8*soil;
    }
    float water=sqrtf(cells)*fmaxf(0,s-critical);
    float hollow=water/(3.5f+water)*ramp(160000,32000,area);
    float bed=g.rock[i]==2?.63f:g.rock[i]==1?.92f:1.13f;
    // Limit the detached layer by a physical weathering depth even
    // when a coarse cell spans several fracture domains.
    float scale=fminf(g.dx,10.f);
    float incision=scale*(.052f+.32f*opened)*hollow*bed;
    // Do not turn intermittent sheet wash over a covered flank
    // into bedrock gullies along every small drainage link.
    if(g.dx>2&&(g.processes&Mantled)){
        float incisionShare=ramp(23000,130000,area);
        float turf=ramp(.92f,.50f,s)*ramp(3500,2300,h);
        incision*=.06f+.94f*incisionShare*(1-.82f*turf);
    }
    float exposure=ramp(.50f,1.12f,s);
    float pluck=scale*(.017f+.14f*opened)*exposure*bed;
    // Local failures along an open plane. The two bounding fractures
    // must be open together to release a wedge.
    float wedge=ramp(.48f,.9f,fracture)*ramp(.3f,.9f,g.damage[i]);
    float scar=epoch==0?scale*1.82f*wedge*exposure:0;
    if(g.dx==2){
        // Frost detachment along persistent exposed joints. Give
        // intact slabs and weatherable fragments different runout.
        float frost=ramp(-.4f,-3.f,annual(h))*ramp(-12,-8,annual(h));
        float released=frost*ramp(.36f,.93f,s)*ramp(.26f,.74f,g.damage[i]);
        pluck+=scale*.165f*released;
        if(!epoch)scar+=scale*1.72f*released*ramp(.19f,.72f,fracture);
    }
    float shield=expf(-1.6f*(g.talus[i].x+g.talus[i].y)/g.dx);
    if(!legacy){
        // Only a steep free face can shed a joint-bounded wedge.
        float bare=ramp(.66f,1.02f,s)*ramp(.24f,.015f,g.soil[i]+g.fill[i]);
        float failed=ramp(.64f,.99f,s/g.strength[i])*bare;
        float frost=ramp(-.4f,-3.f,annual(h))*ramp(-12,-8,annual(h));
        // A 25 m pixel contains more sources side by side, not a
        // proportionately deeper weathering front.
        constexpr float depth=2;
        pluck=depth*bed*(.038f*bare+failed*(.105f+.19f*frost));
        scar=epoch==0?depth*.48f*failed:0;
        if(g.dx>2&&(g.processes&Mobile)&&!(g.processes&NoJoints)){
            // Remove finite unstable wedges, not a whole elevation band.
            // Use the exposed domains and climate range of parentFaces.
            float u=x+.37f*h,v=y-.49f*h;
            float contact=blockMargin(.65f*u-.76f*v,.76f*u+.65f*v,89,9411);
            float small=blockMargin(u+.28f*v,v-.28f*u,32,57131);
            float weather=.62f*variation(x,y,184,13972)+.38f*variation(x,y,47,73524);
            float weak=ramp(.32f,.78f,.51f*weather+.31f*contact+.18f*small);
            float friction=mixf(g.strength[i],.70f,weak);
            float unstable=ramp(.78f,1.08f,s/friction);
            float exposed=ramp(.24f,.015f,g.soil[i]+g.fill[i]);
            float frostBreak=exposed*unstable*frost*ramp(.55f,.81f,s);
            // Channel banks already retreat in the hydraulic solve.
            frostBreak*=ramp(16000,600,area);
            pluck+=.54f*depth*bed*frostBreak;
            if(epoch==0)scar+=2.5f*bed*frostBreak;
        }
    }
    float mask=collar(i)*shield;
    float broken=(pluck+scar)*mask;
    double wear=incision*mask;
    float coarse=.2f+.45f*(g.rock[i]==2)+.18f*(1-fracture);
    g.scar[i]+=scar*mask;
    g.gully[i]+=float(wear);
    // Detached wash exits along the catchment. Coarse and fine chips
    // take different paths and return to the bed below.
    g.cut[i]+=wear;w.ds[i]=wear;
    w.p[i]=make_double2(broken*(1.-coarse),broken*coarse);
}
__global__ void detach(Grid g,double2* p,double* wear){
    CELL;
    g.h[i]-=p[i].x+p[i].y+wear[i];
    if(g.processes&Mobile)g.soil[i]=fmax(0.,g.soil[i]-p[i].x-p[i].y-wear[i]);
    g.fill[i]=fmax(0.,g.fill[i]-p[i].x-p[i].y-wear[i]);
}
D double rockfallWeight(Grid g,int i,int j,int k){
    double s=(g.h[i]-g.h[j])/(g.dx*len(k));
    return fmax(0.,s)*fmax(0.,s);
}
__global__ void mobility(Grid g,Work w){
    CELL;
    double sum=0,s=0;
    if(!edge(i))for(int k=0;k<8;k++){
        int j=nb(i,k);
        double slope=(g.h[i]-g.h[j])/(g.dx*len(k));
        if(!(g.processes&Radial))s=fmax(s,slope);
        sum+=rockfallWeight(g,i,j,k);
    }
    if(g.processes&Radial)s=slopeDrop(g,i)/g.dx;
    // A lower effective travel angle for blocks with higher inertia.
    double fine=ramp(.48f,.83f,s),coarse=ramp(.27f,.67f,s);
    w.ds[i]=sum?fine/sum:0;
    w.dh[i]=sum?coarse/sum:0;
}
__global__ void cascade(Grid g,Work w){
    CELL;
    double2 a=w.p[i];
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(i%N+east(k)!=j%N||i/N+north(k)!=j/N)continue;
        double out=rockfallWeight(g,i,j,k),in=rockfallWeight(g,j,i,k);
        a.x+=in*w.ds[j]*w.p[j].x-out*w.ds[i]*w.p[i].x;
        a.y+=in*w.dh[j]*w.p[j].y-out*w.dh[i]*w.p[i].y;
    }
    w.q[i]=a;
}
__global__ void apron(Grid g,double2* p){
    CELL;
    double dz=p[i].x+p[i].y;
    if(edge(i)||(g.processes&NoApron)){g.exported[i]+=dz;return;}
    g.h[i]+=dz;
    g.talus[i].x+=float(p[i].x);
    g.talus[i].y+=float(p[i].y);
    g.fill[i]+=dz;
}
// (mode "given", 10 and 25 m): debris flows and snow avalanches below the
// fluvial area threshold (Stock and Dietrich 2003, 2006). The fluvial law
// (relief.cuh:254-255) and the chutes above (:51-53) work at x.06 below
// 21,000-23,000 m2; a planar flank drains A = L dx (15,000 m2 for L = 1.5 km on
// 10 m), so a whole flank sits below both. Host copies, no device plane. Three
// passes per epoch along the receivers, sources first:
//   scour  E = K (min(A,Af)/Ar)^.5 (S-Se)(1+1.6 weak) for A > A0 (ramp to 4 A0)
//          and S > Se; no member factor, so a couloir crosses the ledges; at most
//          half the drop above Se per pass; fill, then soil, then rock;
//   carry  the load along the receiver;
//   cones  off the river network (A < Af) where S < Sd: drop 1-exp(-L(Sd-S)/(30 Sd))
//          of the load, never above the receiver + Sd L (no dam); the debris grade
//          (.70, lithology) lets slip spread them. What reaches A >= Af is river load.
// K, Ar, A0, Se, Sd OURS: ~2 mm/yr at 20,000 m2 and 42 deg.
void couloirs(Grid g,double years){
    if(!g.frame||g.dx<=2)return;
    const double cell=double(g.dx)*g.dx,K=3.3e-3,Ar=1.e4,Af=164000.,Se=.47,Sd=.27;
    const double A0=fmax(2000.,8*cell);
    vector<double> z=copyBack(g.h),soil=copyBack(g.soil),fill=copyBack(g.fill);
    vector<double> cut=copyBack(g.cut),out=copyBack(g.exported);
    vector<int> r=copyBack(g.to),area=copyBack(g.area);
    vector<float> weak=copyBack(g.damage);
    vector<int> pending(M,0),order;
    order.reserve(M);
    for(int i=0;i<M;i++)if(r[i]>=0&&r[i]!=i)pending[r[i]]++;
    for(int i=0;i<M;i++)if(!pending[i])order.push_back(i);
    for(size_t k=0;k<order.size();k++){
        int i=order[k],j=r[i];
        if(j>=0&&j!=i&&!--pending[j])order.push_back(j);
    }
    if(order.size()!=size_t(M))throw runtime_error("couloir order");
    auto ease=[](double a,double b,double x){double u=fmin(1.,fmax(0.,(x-a)/(b-a)));return u*u*(3-2*u);};
    vector<double> load(M,0.);
    double scoured=0,dropped=0,leaving=0;
    for(int pass=0;pass<3;pass++){
        load.assign(M,0.);
        for(int i:order){
            int j=r[i];
            if(j<0||j==i||edge(i)){out[i]+=load[i]/cell;leaving+=load[i];continue;}
            int x=i%N,y=i/N;
            double L=g.dx*(abs(i-j)==1||abs(i-j)==N?1.:1.41421356);
            double s=(z[i]-z[j])/L,A=double(area[i])*cell;
            if(s>Se&&A>A0){
                double e=years/3*K*sqrt(fmin(A,Af)/Ar)*(s-Se)*(1+1.6*weak[i])*ease(A0,4*A0,A)
                         *ease(4,104,min(min(x,N-1-x),min(y,N-1-y)));
                e=fmin(e,.5*(z[i]-z[j]-Se*L));
                double rest=e,take=fmin(fill[i],rest);
                fill[i]-=take;rest-=take;
                take=fmin(soil[i],rest);soil[i]-=take;
                z[i]-=e;cut[i]+=e;
                load[i]+=e*cell;scoured+=e*cell;
            }else if(s<Sd&&A<Af&&load[i]>0){
                double d=fmax(0.,fmin(load[i]/cell*(1-exp(-L*(Sd-s)/(30*Sd))),z[j]+Sd*L-z[i]));
                z[i]+=d;fill[i]+=d;cut[i]-=d;
                load[i]-=d*cell;dropped+=d*cell;
            }
            load[j]+=load[i];
        }
    }
    GPU(cudaMemcpy(g.h,z.data(),M*sizeof(double),cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(g.soil,soil.data(),M*sizeof(double),cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(g.fill,fill.data(),M*sizeof(double),cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(g.cut,cut.data(),M*sizeof(double),cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(g.exported,out.data(),M*sizeof(double),cudaMemcpyHostToDevice));
    classify<<<G,B>>>(g);
    printf("%.0fm couloirs %.0f yr: scoured %.0f m3, cones %.0f m3, to rivers and rim %.0f m3\n",
           g.dx,years,scoured,dropped,leaving);
}
void dissect(Grid g,Work w){
    if(g.processes&NoRelease)return;
    double t=stamp();
    for(int epoch=0;epoch<6;epoch++){
        check();
        couloirs(g,9936./6); // no-op outside mode "given" and on 2 m
        if(g.processes&Continuum)continuumFlow(g,w);
        else if(g.processes&SplitFlow)sheetFlow(g,w);
        for(int start=0;start<M;start+=62500)loosen<<<245,B>>>(g,w,epoch,start);
        detach<<<G,B>>>(g,w.p,w.ds);
        mobility<<<G,B>>>(g,w);
        for(int k=0;k<32;k++){
            cascade<<<G,B>>>(g,w);
            swap(w.p,w.q);
        }
        apron<<<G,B>>>(g,w.p);
        relax(g,w,12,0);
        route(g,w);
    }
    printf("shared %.0fm chutes %.4f s (included)\n",g.dx,stamp()-t);
}
