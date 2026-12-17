#pragma once
#include "weather.cuh"
// Snow water equivalent, rainfall and mobile water are depths in metres.
// Redistribution takes fresh and old powder east. High convexities have
// greater entrainment. Concave lee cells retain the incoming snow.
// Winstral-style upwind skyline. Look into three sectors of a westerly,
// over a fixed physical fetch, independent of the heightfield pitch.
__global__ void exposureField(Grid g,double* exposed){
    CELL;
    float shelter=0;
    for(int sector=-1;sector<=1;sector++){
        float grade=-2;
        for(float d=100;d<=1600;d*=2){
            float dz=bilinear(g.h,i%N-d/g.dx,i/N+sector*.39f*d/g.dx)-g.h[i];
            grade=fmaxf(grade,dz/d);
        }
        shelter+=grade/3;
    }
    float r=240/g.dx;
    float x=i%N,y=i/N;
    float ridge=(4*g.h[i]-bilinear(g.h,x+r,y)-bilinear(g.h,x-r,y)
                 -bilinear(g.h,x,y+r)-bilinear(g.h,x,y-r))/240;
    exposed[i]=fmaxf(ramp(.37f,-.21f,shelter),ramp(.12f,.63f,ridge));
}
__global__ void precipitate(Grid g,Weather c,Melt m,int day,double* exposed){
    CELL;
    float t=daily(c.T[i],day)+.86f;
    double p=c.P[i]/365.;
    double fresh=p*sat((2-t)/3.f);
    m.total[i]+=p;m.rain[i]=p-fresh;
    double snow=m.snow[i]+fresh;
    int x=i%N,y=i/N;
    int reach=max(1,int(roundf((85+235*rnd(day+956))/g.dx)));
    int side=int(roundf(reach*1.41f*(rnd(day+5502)-.5f)));
    // Field wind at ten metres, not the wind-tunnel threshold. The
    // exposed crest feeds the first sheltered flank downwind.
    float U=(7+10*exposed[i])*(.84f+.23f*cosf(.79f*day));
    m.wind[i]=0;
    if(U>10&&x+reach<N&&unsigned(y+side)<N){
        int j=i+reach+side*N;
        // Windward snow remains in transit over an equally exposed
        // ridge. Decelerating flow deposits it on the lee side.
        float lee=sat(.19f+.79f*exposed[i]+1.25f*(exposed[i]-exposed[j]));
        float drift=ramp(10,14,U)*ramp(2,-2,t);
        // Old pack consolidates. An exposed fetch can entrain more
        // of the surface than a partially sheltered, crusted slope.
        double skin=.003+.011*ramp(.68f,1,exposed[i]);
        double moving=(.86*fresh+.38*fmin(skin,snow-fresh))*drift*lee;
        m.wind[i]=fmin(snow,moving);
    }
    m.snow[i]=snow;
}
// SnowSlide on the current snow surface, one parallel step per day.
// Reuse the consumed daily wind flux for the frozen top of the pack.
// Capacity at 30 degrees is .56 m SWE and declines exponentially.
__global__ void packTop(Grid g,Melt m){
    CELL;
    m.wind[i]=g.h[i]+g.lake[i]+4*m.snow[i];
}
__global__ void loose(Grid g,Melt m,double* mobile){
    CELL;
    mobile[i]=0;
    if(edge(i)||m.snow[i]<=.006)return;
    double* top=m.wind;
    float dx=top[i+1]-top[i-1],dy=top[i+N]-top[i-N];
    float slope=hypotf(dx,dy)/float(2*g.dx);
    // Bed, not just snow, sets the long-term angle of support.
    slope=fmaxf(slope,.84f*hypotf(g.h[i+1]-g.h[i-1],g.h[i+N]-g.h[i-N])/(2*g.dx));
    if(slope<.4663f)return;
    float angle=atanf(slope)*(180/pi);
    float holds=fmaxf(.006f,.56f*expf(-.096f*(angle-30)));
    // A recessed gully can shelter a deeper avalanche deposit.
    float hollow=(g.h[i-1]+g.h[i+1]+g.h[i-N]+g.h[i+N]-4*g.h[i])/g.dx;
    holds*=1+1.6f*ramp(.13f,.61f,hollow);
    if(m.snow[i]<=holds)return;
    double weights=0;
    for(int k=0;k<8;k++)weights+=fmax(0.,top[i]-top[nb(i,k)]);
    if(weights<=0)return;
    // Bound a synchronous transfer so two partly buried neighbours
    // cannot exchange a deeper layer than their available head.
    double amount=fmin(m.snow[i]-holds,weights/48.);
    mobile[i]=amount/weights;
    m.snow[i]-=amount;
    m.margin[i]=m.snow[i];
}
__global__ void drift(Grid g,Melt m,double* mobile){
    CELL;
    double add=0;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(mobile[j]>0)add+=mobile[j]*fmax(0.,m.wind[j]-m.wind[i]);
    }
    m.snow[i]+=add;
    if(add>0)m.margin[i]=m.snow[i];
}
__global__ void ablate(Grid g,Weather c,Melt m,int day,double* before){
    CELL;
    int reach=max(1,int(roundf((85+235*rnd(day+956))/g.dx)));
    int side=int(roundf(reach*1.41f*(rnd(day+5502)-.5f)));
    double incoming=i%N>=reach&&unsigned(i/N-side)<N?m.wind[i-reach-side*N]:0;
    double snow=before[i]-m.wind[i]+incoming;
    int r=max(1,int(roundf(55/g.dx)));
    int x=i%N,y=i/N;
    float bare=0;
    for(int k=0;k<8;k++){
        // Fraction of warm bare ground around a remnant. The
        // upwind sector contributes more of the advected heat.
        float f=east(k)<0?.22f:east(k)>0?.058f:.083f;
        bare+=f*ramp(.085f,.0f,before[ix(x+r*east(k),y+r*north(k))]);
    }
    // (mode "given"): 4.8 x bare doubled the degree-day factor (4.4 -> 9.2 mm/C/d) of any
    // deposit narrower than ~110 m, couloir fills and cones first. 1.5 = +34 % (OURS).
    double heat=.001*(2.35+4.18*sat(c.energy[i]/7)+(g.framed()?1.5:4.8)*bare)*fmaxf(0,daily(c.T[i],day)+.86f);
    if(g.dx>2&&g.dx<100&&snow>0&&heat>0){
        // Douville et al. (1995), melting snow, only while the
        // temperature is high enough that no new snow replenishes it.
        // Match the existing beam term at a reference albedo of .60.
        int days=0;
        while(days<20&&daily(c.T[i],day-days)+.86f>=2)days++;
        float albedo=physical::aging(float(days));
        float absorption=(1-albedo)/.40f;
        heat*=1+sat(c.energy[i]/7)*(absorption-1);
    }
    double thaw=fmin(snow,heat);
    // Signed SWE margin. Track unmet melt demand since melt-out so the
    // subcell snow line can cross between samples of positive and zero SWE.
    m.margin[i]=snow>heat?float(snow-heat):fmaxf(-.5f,fminf(0,m.margin[i])+float(thaw-heat));
    m.rain[i]+=thaw;m.snow[i]=snow-thaw;m.liquid[i]+=m.rain[i];
}
// Perched store over a weathered contact. Interflow and saturation excess
// travel one D8 link per step. Gather donors in a fixed order.
__global__ void recharge(Grid g,Weather c,Melt m,Water a,double* next,int day){
    CELL;
    double supply=m.rain[i]/8,lateral=0,sub=0;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        // Reject repeated clamped neighbours on the boundary.
        if(j%N!=i%N+east(k)||j/N!=i/N+north(k))continue;
        if(g.to[j]==i){lateral+=a.drain[j];sub+=a.inter[j];}
    }
    double inlet=.60*g.feed[i]*(c.P[i]/2920.);
    a.imported[i]+=inlet;
    double surface=fmax(0.,lateral-sub+inlet-.0001);
    double available=a.ground[i]+lateral+inlet+supply-surface;
    if(edge(i)){a.out[i]+=available+surface;next[i]=0;next[M+i]=0;return;}
    double capacity=.032+.245*g.soil[i];
    double loss=fmin(available,.00021/8*fmaxf(0,daily(c.T[i],day))*(.4+c.energy[i]/8));
    a.evap[i]+=loss;
    double water=available-loss;
    double spill=fmax(0.,water-capacity);
    water-=spill;
    double saturation=water/capacity;
    double through=water*fmin(.4,(.008+.24*c.slope[i])*saturation);
    a.ground[i]=water-through;next[i]=through+spill+surface;next[M+i]=through;
    a.depth[i]=(1-saturation)*(.13+g.soil[i]);
    if(spill>0&&sub>supply&&g.soil[i]>.025&&surface<.001)a.spring[i]+=fmin(spill,sub);
    if(day>lastDay-60){
        a.wet[i]+=float(saturation/480);
        a.stream[i]+=float((surface+spill)/60);
    }
}
// The flood, hydrology and solid ledger keep their bed. Only the
// winter pack travels over ice, so give it a temporary working DEM.
__global__ void snowBed(Grid g,Grid parent,Grid winter){
    CELL;
    float ice=iceDepth(g,parent,i);
    winter.h[i]=g.h[i]+ice;
    winter.lake[i]=fmaxf(0,g.lake[i]-ice);
}
__global__ void packWeather(Grid bed,Grid winter,Grid parent,Weather c){
    CELL;
    if(winter.h[i]<=bed.h[i])return;
    c.T[i]=annual(winter.h[i]);
    float dx=(winter.h[nb(i,0)]-winter.h[nb(i,1)])/(2*bed.dx);
    float dy=(winter.h[nb(i,2)]-winter.h[nb(i,3)])/(2*bed.dx);
    float beam=0;
    for(int k=0;k<26;k++){
        float3 s=solar(.5f*k-6.25f);
        float w=s.z-dx*s.x-dy*s.y;
        if(w>0&&s.z>0)beam+=.5f*w*horizon(winter,parent,i,s);
    }
    c.energy[i]=beam*rsqrtf(1+dx*dx+dy*dy);
}
void seasonCycle(Grid g,Weather c,Melt m,Water* storage,Work w,Grid parent){
    Grid winter=g;
    winter.h=reinterpret_cast<double*>(w.p);
    winter.lake=reinterpret_cast<float*>(w.a);
    snowBed<<<G,B>>>(g,parent,winter);
    Weather local=c;
    local.T=reinterpret_cast<float*>(w.b);
    local.energy=reinterpret_cast<float*>(w.c);
    GPU(cudaMemcpyAsync(local.T,c.T,M*4,cudaMemcpyDeviceToDevice));
    GPU(cudaMemcpyAsync(local.energy,c.energy,M*4,cudaMemcpyDeviceToDevice));
    packWeather<<<G,B>>>(g,winter,parent,local);
    double* flow=storage?device<double>(M*2):nullptr;
    exposureField<<<G,B>>>(winter,w.ds);
    for(int d=firstDay;d<=lastDay;d++){
        if(d%16==0)check();
        precipitate<<<G,B>>>(winter,local,m,d,w.ds);
        GPU(cudaMemcpyAsync(w.dh,m.snow,M*8,cudaMemcpyDeviceToDevice));
        ablate<<<G,B>>>(winter,local,m,d,w.dh);
        {
            packTop<<<G,B>>>(winter,m);
            loose<<<G,B>>>(winter,m,w.dh);
            drift<<<G,B>>>(winter,m,w.dh);
        }
        if(storage)for(int j=0;j<8;j++){
            recharge<<<G,B>>>(g,c,m,*storage,flow,d);
            GPU(cudaMemcpyAsync(storage->drain,flow,M*8,cudaMemcpyDeviceToDevice));
            GPU(cudaMemcpyAsync(storage->inter,flow+M,M*8,cudaMemcpyDeviceToDevice));
        }
    }
    if(flow){GPU(cudaFree(flow));reserved-=M*2*sizeof(double);}
}

void selectWindow(Grid g,Weather c,Key* b){window<<<G,B>>>(g,c,b);}
