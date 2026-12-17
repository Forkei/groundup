#pragma once
// Transport the coarsest surviving size and a supply proxy from rock
// faces, with separate travel scales for slope and fluvial transport.
__global__ void sortStones(Grid g,Weather c,Mantle m,float2* in,float2* out,int step){
    CELL;
    bool stream=g.area[i]>=2500;
    float source=ramp(.54f,.72f,c.slope[i])*(1-ramp(0,.04f,g.soil[i]));
    Bed b=g.framed()?layered(g,i,g.h[i]-g.soil[i]-g.fill[i],false):
                  section(g.x(i),g.y(i),g.h[i]-g.soil[i],g.contacts);
    float coarse=.47f*jointSpacing(b)*source;
    float debris=source;
    if(step)for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(g.to[j]!=i)continue;
        float d=g.dx*len(k);
        float2 q=in[j];
        coarse=fmaxf(coarse,q.x*expf(-d/(stream?340.f:39.f)));
        debris=fmaxf(debris,q.y*expf(-d/(stream?175.f:72.f)));
    }
    out[i]=make_float2(coarse,debris);
    if(step==255){
        m.debris[i]=sat(debris+.16f*ramp(.1f,25,m.moved[i]));
        float2 chips=g.talus[i];
        float stone=chips.x+chips.y;
        float large=chips.y/fmaxf(.001f,stone);
        m.debris[i]=fmaxf(m.debris[i],ramp(.01f,.26f,stone));
        // debris rests only below the talus angle (Carson 1977: 33-38 deg;
        // soil.cuh:75 critical .70) or inside a mantle; a bare face is its source.
        if(g.framed())m.debris[i]*=fmaxf(ramp(.84f,.66f,c.slope[i]),ramp(.05f,.25f,g.soil[i]));
        m.size[i]=mixf(.007f+coarse,.035f+.51f*large,ramp(.01f,.26f,stone));
        m.age[i]=18000/(1+m.moved[i]+.3f*c.slope[i]);
    }
}
// Start each channel with the coarse load delivered at its source.
// At confluences take the main stem by contributing area. Double its
// upstream travel distance, so long streams have no iteration cutoff.
__global__ void headwaters(Grid g,Mantle m,Work w){
    CELL;
    int donor=i,biggest=2499;
    if(g.area[i]>=2500)for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(g.to[j]==i&&g.area[j]>biggest){biggest=g.area[j];donor=j;}
    }
    w.a[i]=donor;
    w.p[i]=make_double2(donor==i?0:g.dx*stepLength(i,donor),donor==i?0:1);
    w.ds[i]=m.size[i];
}
__global__ void fluvial(Grid g,Mantle m,Work w){
    CELL;
    if(g.area[i]>=2500){
        float head=fminf(.225f,fmaxf(.007f,float(w.ds[w.a[i]])));
        m.size[i]=.007f+(head-.007f)*expf(-w.p[i].x/580.f);
    }
}
D float hat(float x,float low,float a,float b,float high){
    return fminf(ramp(low,a,x),ramp(high,b,x));
}
D float least(float a,float b,float c,float d){return fminf(fminf(a,b),fminf(c,d));}
__global__ void viability(Grid g,Weather c,Mantle m,Water water,Melt melt,Life life){
    CELL;
    float s=c.slope[i],e=c.energy[i],t=c.gs[i],sun=c.sun[i];
    bool fine=g.dx<10;
    // At 100 m use climatic potential and drainage as subgrid estimates.
    float soil=fine?g.soil[i]:.50f*ramp(.74f,.25f,s);
    float wet=sat(.22f+c.P[i]*.26f+.08f*logf(g.area[i])-.2f*s);
    if(fine){
        // Plant communities sample lateral seepage over a soil patch.
        // Leave the actual channel, infiltration and runoff ledger intact.
        float sum=0,mass=0;
        for(int y=-5;y<=5;y++)for(int x=-5;x<=5;x++){
            float weight=expf(-.103f*(x*x+y*y));
            sum+=weight*water.wet[ix(i%N+x,i/N+y)];
            mass+=weight;
        }
        wet=ramp(.12f,.72f,.91f*sum/mass+.09f*water.wet[i]);
    }
    float talus=fine?m.debris[i]:ramp(.3f,.6f,s);
    float channel=fine?fmaxf(g.stream.active[i],ramp(18,150,water.stream[i])):0;
    float river=fmaxf(channel,ramp(.015f,.22f,g.lake[i]));
    float snow=ramp(.006f,.13f,melt.snow[i])*(1-.95f*river);
    float hollow=least(ramp(.85f,1,wet),ramp(.46f,.09f,s),ramp(.03f,.35f,soil),ramp(3,5,t));
    float woody=least(thermalStand(c.T[i]),
        hat(wet,.05f,.37f,.87f,1.04f),ramp(4,10,sun),ramp(.07f,.32f,soil));
    if(!fine){
        // Available moisture includes lateral subsidy and evaporative
        // cost on sunlit slopes. No recruitment on active gravel.
        float supply=c.P[i]+.049f*logf(g.area[i])-.045f*e
            +.21f*ramp(.36f,.04f,s)+.11f*ramp(.1f,1,g.fill[i]);
        woody=least(thermalStand(c.T[i]),
                    ramp(.21f,.70f,supply),ramp(.93f,.47f,s),ramp(0,3.8f,sun));
        float bar=g.stream.active[i];
        life.humus[i]=bar;
        woody*=1-bar;
        life.moss[i]=ramp(.04f,2.4f,g.fill[i]);
        life.shade[i]=ramp(.56f,.92f,woody);
    }
    float turf=least(ramp(3.9f,6.6f,t),ramp(.09f,.48f,wet),ramp(1,5.6f,e),ramp(.02f,.22f,soil));
    float heath=least(hat(t,3.8f,5.9f,7.2f,11),hat(wet,.02f,.32f,.78f,1.1f),
                      ramp(.8f,3.9f,e),ramp(.03f,.24f,soil));
    if(!fine)hollow*=ramp(.77f,.04f,woody);
    Mix q{};
    q.w[Channel]=river;
    float left=1-river;
    q.w[Snow]=left*snow;left-=q.w[Snow];
    float cliff=(!fine&&g.framed())?left*hardFaces(g,i,s):0.f;left-=cliff;
    q.w[Hollow]=left*hollow;left-=q.w[Hollow];
    q.w[Forest]=left*.90f*woody;left-=q.w[Forest];
    float growing=ramp(3.92f,6.42f,t);
    float plants=left*fmaxf(turf,heath)*(1-.68f*talus)*growing;
    q.w[Grass]=plants*turf*turf/(.0001f+turf*turf+.79f*heath*heath);
    q.w[Shrub]=plants-q.w[Grass];left-=plants;
    float bare=1-ramp(.003f,.075f,soil);
    // a face steeper than ~50 deg is rock even with a few cm of soil in its joints.
    if(fine&&g.framed())bare=fmaxf(bare,ramp(.84f,1.19f,s)*ramp(.20f,.05f,soil));
    q.w[Rock]=left*bare*ramp(.2f,.69f,s);
    left-=q.w[Rock];q.w[Rock]+=cliff;
    q.w[Scree]=left*sat(talus*1.35f);q.w[Thin]=left-q.w[Scree];
    life.land[i]=q;
}
// Weighted recruitment at every site. Suppress weaker starts in the
// neighbourhood to leave growing space for the winning crown.
D float priority(Life l,int i,unsigned seed){
    return l.land[i].w[Forest]*rnd(i^seed);
}
__global__ void recruit(Life l,unsigned seed){
    CELL;
    float p=priority(l,i,seed);
    if(p<.11f||edge(i))return;
    for(int v=-2;v<=2;v++)for(int u=-2;u<=2;u++){
        if(u*u+v*v>2+5*rnd(i^seed^77))continue;
        int j=ix(i%N+u,i/N+v);
        if(priority(l,j,seed)>p)return;
    }
    l.tree[i]=1+int(rnd(i^seed^32131)*96);
}
// The fallAt turnover and SLA on 4 m2 cells. Advect leaf input by
// fall time, then route a slope-dependent share once before decay.
__global__ void litterfall(Life l,Grove g,double2* p){
    CELL;
    double input=0,stock=0,shade=0;
    for(int y=-4;y<=4;y++)for(int x=-4;x<=4;x++){
        int j=ix(i%N+x,i/N+y);
        if(!l.tree[j])continue;
        Form f=g.forms[l.tree[j]-1];
        float dx=2*x+.08f*f.height,dy=2*y-.045f*f.height;
        float spread=1.1f+.068f*f.height;
        float density=f.leaf*expf(-.5f*(dx*dx+dy*dy)/(spread*spread))/(2*pi*spread*spread);
        float annual=density/11.77f;
        input+=annual*f.years;stock+=annual*(1-expf(-.15f*f.years))/.15f;
        shade+=density*.52;
    }
    l.shade[i]=1-exp(-shade);l.incoming[i]=input;
    p[i]=make_double2(input,stock);
}
__global__ void forestFloor(Grid g,Weather c,Mantle m,Water a,Life l,double2* p){
    CELL;
    double keep=edge(i)?1:1-.38*sat(c.slope[i]);
    double input=keep*p[i].x,stock=keep*p[i].y;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(g.to[j]!=i||j%N!=i%N+east(k)||j/N!=i/N+north(k))continue;
        double part=.38*sat(c.slope[j]);
        input+=part*p[j].x;stock+=part*p[j].y;
    }
    l.litter[i]=stock;l.humus[i]=.24*(input-stock);l.respired[i]=.76*(input-stock);
    float shade=1-(1-l.shade[i])*sat(c.energy[i]/7);
    l.moss[i]=least(ramp(.63f,.99f,a.wet[i]),ramp(.16f,.75f,shade),
                    ramp(75,1600,m.age[i]),expf(-2*stock))*(1-l.land[i].w[Channel]);
}
// Parent avalanche disturbance. Reuse the two idle regional carbon
// buffers for a fixed-point passage count and fractional disturbance.
__global__ void tracks(Grid g,Weather c,Key* counts){
    CELL;
    if(edge(i)||g.h[i]<1650)return;
    float slope=c.slope[i];
    float released=ramp(.57f,.86f,slope)*ramp(1.5f,.95f,slope)
                  *ramp(.35f,1.3f,c.P[i])*ramp(1550,2450,g.h[i]);
    if(released<.04f)return;
    // Energy line along the path. Entrained area is a recurrence proxy.
    float head=g.h[i];
    int p=i;
    for(int k=0;k<50;k++){
        int j=g.to[p];
        if(j<0||g.lake[p]>2)break;
        head-=.43f*g.dx*stepLength(p,j);
        if(head<=g.h[j])break;
        atomicAdd(counts+j,Key(10000*released*ramp(0,100,head-g.h[j])));
        p=j;
    }
}
__global__ void disturbance(Life l,Key* counts){
    CELL;
    float motion=counts[i]*.0001f;
    float side=0;
    for(int k=0;k<8;k++)side=fmaxf(side,counts[nb(i,k)]*.0001f);
    float disturbed=ramp(.6f,3.8f,motion)+.33f*ramp(3,10,side);
    l.respired[i]=sat(disturbed);
    Mix& f=l.land[i];
    float lost=f.w[Forest]*sat(disturbed);
    f.w[Forest]-=lost;f.w[Grass]+=.84f*lost;f.w[Scree]+=.16f*lost;
    l.shade[i]*=1-sat(disturbed);
}
// Clusters inherit the stand extent. Competing seed colonies have
// finite dispersal radii, with gaps between source trees.
D float colonyLight(float x,float y,unsigned seed){
    int u=floorf(x/36),v=floorf(y/36);
    float p=0;
    for(int a=u-1;a<=u+1;a++)for(int b=v-1;b<=v+1;b++){
        unsigned h=hash32(seed^hash32(a+8192*b));
        float r=9+30*rnd(h+2);
        float d=hypotf(x-36*(a+rnd(h)),y-36*(b+rnd(h+1)));
        p=fmaxf(p,ramp(r,.42f*r,d));
    }
    return p;
}
__global__ void establish(Grid g,Weather c,Life l,Surface parent,unsigned seed){
    CELL;
    float x=g.x(i),y=g.y(i);
    float trees=bilinear(parent.l.litter,x*.01f,y*.01f);
    float path=bilinear(parent.l.respired,x*.01f,y*.01f);
    float clump=colonyLight(x,y,seed);
    Mix& f=l.land[i];
    float base=f.w[Forest]+f.w[Shrub]+f.w[Grass];
    float woody=thermalStand(c.T[i])*ramp(.91f,.38f,c.slope[i])*(1-path);
    float p=sat(1.45f*trees)*woody;
    float goal=mixf(f.w[Forest]*(1-path),base*p,.79f)*clump;
    float lost=f.w[Forest]-goal;
    float part=(f.w[Grass]+.001f)/(f.w[Shrub]+f.w[Grass]+.002f);
    if(lost<0)part=f.w[Grass]/fmaxf(1.e-9f,f.w[Shrub]+f.w[Grass]);
    f.w[Grass]=fmaxf(0,f.w[Grass]+lost*part);
    f.w[Shrub]=fmaxf(0,f.w[Shrub]+lost*(1-part));f.w[Forest]=goal;
}
void biology(Grid g,Weather c,Mantle m,Water a,Melt snow,Life l,Work w,Grove grove,unsigned seed,Surface region){
    auto old=(float2*)w.p,next=(float2*)w.q;
    for(int k=0;k<256;k++){sortStones<<<G,B>>>(g,c,m,old,next,k);swap(old,next);}
    headwaters<<<G,B>>>(g,m,w);
    for(int k=0;k<20;k++){
        compose<<<G,B>>>(w.a,w.b,w.p,w.q);swap(w.a,w.b);swap(w.p,w.q);
    }
    fluvial<<<G,B>>>(g,m,w);
    viability<<<G,B>>>(g,c,m,a,snow,l);
    establish<<<G,B>>>(g,c,l,region,seed);
    recruit<<<G,B>>>(l,seed);
    litterfall<<<G,B>>>(l,grove,w.p);
    forestFloor<<<G,B>>>(g,c,m,a,l,w.p);
}

// A 100 m cell is a stand. Occupancy depends on seed sources in the
// neighbouring stands as well as local climatic carrying capacity.
__global__ void advanceStand(Life life,float* from,float* to){
    CELL;
    float neighbours=0;
    for(int k=0;k<8;k++)neighbours+=from[nb(i,k)]*.125f;
    float capacity=life.land[i].w[Forest];
    to[i]=ramp(.015f,.47f,capacity)*(.29f+.71f*ramp(.05f,.53f,.41f*from[i]+.59f*neighbours));
}
__global__ void finishStand(Life life){
    CELL;
    Mix f=life.land[i];
    float gap=f.w[Forest]*(1-life.shade[i]);
    f.w[Forest]-=gap;
    f.w[Grass]+=.58f*gap;
    f.w[Shrub]+=.42f*gap;
    float alluvium=life.humus[i]*(1-f.w[Snow]);
    for(int k=0;k<Types;k++)f.w[k]*=1-alluvium;
    f.w[Channel]+=alluvium;
    life.litter[i]=f.w[Forest]; // B0 stand fraction after the seed passes
    life.land[i]=f;
}
void potentialCover(Grid g,Weather c,Mantle m,Water w,Melt s,Life l){
    viability<<<G,B>>>(g,c,m,w,s,l);
    auto counts=reinterpret_cast<Key*>(l.incoming);
    tracks<<<G,B>>>(g,c,counts);
    disturbance<<<G,B>>>(l,counts);
    dump("b0track",l.respired);
    for(int k=0;k<4;k++){
        advanceStand<<<G,B>>>(l,l.shade,l.litter);
        advanceStand<<<G,B>>>(l,l.litter,l.shade);
    }
    finishStand<<<G,B>>>(l);
}
