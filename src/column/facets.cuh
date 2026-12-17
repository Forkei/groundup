#pragma once
// Resolve the distribution of exposed faces inside a source cell.
// This is a material/normal calculation. Ray hits and the measured
// column still use the actual solutions, including B1 at the rim.
// The sampling pitches are fixed in the world and share the same contacts.
struct Facets {
    int w,h;
    float dx;
    float *z,*sun,*flow,*stand,*ledge;
    D int at(int x,int y)const{
        return max(0,min(w-1,x))+w*max(0,min(h-1,y));
    }
    D int adj(int i,int k)const{return at(i%w+east(k),i/w+north(k));}
    template<class T> D float sample(const T* a,float x,float y)const{
        int u=int(floorf(x)),v=int(floorf(y));
        return mixf(mixf(a[at(u,v)],a[at(u+1,v)],x-u),
                    mixf(a[at(u,v+1)],a[at(u+1,v+1)],x-u),y-v);
    }
    D float2 pos(const Scene& b,float x,float y)const{
        return make_float2((x-b.eye.x)*2/dx+.5f*w,(y-b.eye.y)*2/dx+.5f*h);
    }
};
constexpr int slice=65536;
#define FACET int i=start+blockIdx.x*B+threadIdx.x;if(i>=f.w*f.h)return
__global__ void parentFaces(const __grid_constant__ Scene b,Facets f,float2* layer,float* base,int start){
    FACET;
    float x=b.eye.x+(i%f.w-f.w/2)*(.5f*f.dx),y=b.eye.y+(i/f.w-f.h/2)*(.5f*f.dx);
    float wx=b.nearby.g.x0+2*x,wy=b.nearby.g.y0+2*y;
    float2 t=b.coarse(x,y),mid=b.belt(x,y);
    float z=smoothField(b.far.g.h,t.x,t.y),w=b.outside(mid);
    float water=fmaxf(0,smoothField(b.far.g.lake,t.x,t.y));
    if(w>0){
        z=mixf(z,smoothField(b.flank.g.h,mid.x,mid.y),w);
        water=mixf(water,fmaxf(0,smoothField(b.flank.g.lake,mid.x,mid.y)),w);
    }
    if(f.dx<10){
        float fine=b.local(x,y);
        if(fine>0){
            z=mixf(z,smoothField(b.nearby.g.h,x,y),fine);
            water=mixf(water,fmaxf(0,smoothField(b.nearby.g.lake,x,y)),fine);
        }
    }
    Bed bed=b.far.g.framed()?layeredAt(b.far.g,wx,wy,z):section(wx,wy,z,b.flank.g.contacts);
    if(b.flank.g.processes&Plain)bed={1,100,50};
    float a=traceDamage(wx+.42f*wy+.21f*z,wy,47,3181);
    float c=traceDamage(wy-.73f*wx-.16f*z,wx,74,731);
    float broken=traceDamage(.36f*wx+wy-.17f*z,wx,19,9331);
    if(f.dx<2){
        float j=jointSpacing(bed);
        float spacing=1.42f+3.72f*j;
        float slot=traceDamage(wx-.52f*wy+.19f*z,wy,spacing,1647);
        float cross=traceDamage(wy+.71f*wx+.33f*z,wx,spacing*1.6f,723);
        broken=.32f*broken+.46f*(slot+cross);
    }
    float damage=fminf(1,.70f*broken+.54f*fmaxf(a,c));
    if(f.dx<10){
        float r=.83f*wx+.56f*wy+.4f*z,s=.83f*wy-.56f*wx;
        float envelope=blockMargin(r,s,15*f.dx,10267);
        float joints=blockMargin(.65f*r-.76f*s,.65f*s+.76f*r,3.8f*f.dx,6118);
        // Open only the block boundaries intercepted by the two joint
        // families. Soil shelters exposed edges from frost detachment.
        float opening=traceDamage(r,s,2.7f*f.dx,8813);
        float cross=traceDamage(.63f*s-.78f*r,.63f*r+.78f*s,5.3f*f.dx,7201);
        float weather=sat(.15f+opening+.7f*cross+.4f*envelope);
        damage=sat(.52f*damage+.33f*opening+.19f*cross+.54f*weather*joints);
        if(f.dx<2){
            float soil=bilinear(b.nearby.g.soil,x,y);
            damage*=.16f+.84f*ramp(.36f,.02f,soil);
        }
    }
    if(b.nearby.g.processes&NoJoints)damage=0;
    float strength=1.12f+.46f*jointSpacing(bed);
    layer[i]=make_float2((.74f+.26f*erodibility(bed.unit)/.0000067f)*(.46f+2.42f*damage),
                         strength*(1-.39f*damage));
    if(!(b.nearby.g.processes&LegacyTraces)){
        float slope=bilinear(b.far.c.slope,t.x,t.y);
        if(w>0)slope=mixf(slope,bilinear(b.flank.c.slope,mid.x,mid.y),w);
        if(f.dx<2)slope=bilinear(b.nearby.c.slope,x,y);
        float weather=.62f*variation(wx,wy,184,13972)+.38f*variation(wx,wy,47,73524);
        if(f.dx<2)weather=.58f*weather+.42f*variation(wx,wy,9,7361);
        float bare=ramp(.62f,.99f,slope+.74f*(weather-.46f))*ramp(1.2f,.15f,water);
        if(b.far.g.framed()&&bed.unit==2)bare=fmaxf(bare,ramp(.66f,.74f,slope)*ramp(1.2f,.15f,water));
        if(f.dx<2){
            float bedrock=bilinear(b.nearby.g.soil,x,y);
            float frost=ramp(.1f,-3.f,annual(z))*ramp(-12,-7,annual(z));
            float susceptible=ramp(.45f,.85f,.5f*weather+.5f*variation(wy,wx,5.9f,6532));
            bare=fmaxf(bare,frost*ramp(.18f,.49f,slope)*ramp(.44f,0,water)*susceptible)
                     *ramp(.14f,.01f,bedrock);
        }
        // Joint intersections bound finite blocks. Open margins are
        // mechanically weak, intact cores stand above their neighbours.
        // Sample the size classes that the current grid can resolve.
        float u=wx+.37f*z,v=wy-.49f*z;
        float large=blockMargin(.65f*u-.76f*v,.76f*u+.65f*v,89,9411);
        float midSize=blockMargin(u+.28f*v,v-.28f*u,32,57131);
        float small=blockMargin(.83f*u+.56f*v,.83f*v-.56f*u,12,383);
        float rim=mixf(small,large,ramp(3,19,f.dx));
        float gap=sat(.48f*rim+.44f*midSize+.42f*large);
        if(f.dx<2){
            float wedge=blockMargin(v,u,3.8f,10267)*damage;
            gap=.59f*gap+.87f*wedge;
        }
        if(b.nearby.g.processes&NoJoints)gap=0;
        float broken=sat(1.07f*gap+.24f*damage+.59f*weather-.25f);
        float cement=ramp(1,18,bed.thickness)*(bed.unit==2);
        float stable=(1.03f+.41f*cement)*mixf(1,.34f,broken*bare);
        float slip=ramp(.44f,1.15f,slope/stable);
        layer[i].x=(.74f+.26f*erodibility(bed.unit)/.0000067f)*
                   (.26f+.36f*weather+(2.93f-.81f*cement)*slip*bare);
        layer[i].y=stable;
    }
    if(b.flank.g.processes&Mantled){
        // Suppress differential weathering below an unbroken mantle.
        float slope=bilinear(b.far.c.slope,t.x,t.y);
        float mobile=ramp(.79f,.39f,slope)*ramp(3250,2100,z);
        if(f.dx<2)mobile=fmaxf(mobile,ramp(.02f,.23f,bilinear(b.nearby.g.soil,x,y)));
        layer[i].x*=1-.53f*mobile;
    }
    float bedHeight,ice=b.iceAt(t,mid,w,bedHeight);
    layer[i].x*=ramp(.44f,.0f,water)*ramp(6,0,ice);
    if(ice>5)layer[i].y=4;
    f.z[i]=base[i]=z+water;
    f.flow[i]=1;
}
D float bearing(float a,float b,float length){
    float d=fmaxf(0,(a-b)/length);
    return d*d*d*d;
}
// Divergent surface flow, fixed gather. Follow several cell lengths,
// without assuming a direction for an unresolved rill.
__global__ void partitionFlow(Facets f,float* capacity,int start){
    FACET;
    float sum=0;
    for(int k=0;k<8;k++)sum+=bearing(f.z[i],f.z[f.adj(i,k)],len(k));
    capacity[i]=sum>1.e-6f?1/sum:0;
}
__global__ void feedFaces(Facets f,float* capacity,float* next,int start){
    FACET;
    float flow=1;
    for(int k=0;k<8;k++){
        int j=f.adj(i,k);
        flow+=f.flow[j]*capacity[j]*bearing(f.z[j],f.z[i],len(k));
    }
    next[i]=flow;
}
// E proportional to sqrt(A) S. A face can weather only as far as
// the adjoining half-cell of host rock. The excess over its stable
// gradient transfers pairwise down slope. These samples do not enter
// the basin erosion ledger or provide extra water to the river graph.
__global__ void cutFaces(Facets f,float* base,float2* layer,float* next,int start){
    FACET;
    float slope=0,net=0;
    for(int k=0;k<8;k++){
        int j=f.adj(i,k);
        float s=(f.z[i]-f.z[j])/(len(k)*f.dx);
        slope=fmaxf(slope,s);
        net+=fmaxf(0,-s-layer[j].y)-fmaxf(0,s-layer[i].y);
    }
    float rate=sqrtf(f.flow[i])*slope*layer[i].x;
    float retreat=.066f*rate/(1+.24f*rate);
    if(f.dx<10){
        // A residual core persists between joints. Weathered margins
        // and wedges bounded on both sides can detach much further.
        float broken=ramp(.32f,2.54f,layer[i].x);
        float accessible=.29f+.62f*broken;
        float remaining=sat(1+(f.z[i]-base[i])/(accessible*f.dx));
        retreat=(retreat+.19f*broken*broken*ramp(.28f,.89f,slope))*remaining;
    }
    float z=f.z[i]+f.dx*(.081f*net-retreat);
    next[i]=fmaxf(base[i]-(f.dx<10?.92f:.64f)*f.dx,fminf(base[i]+.47f*f.dx,z));
}
__global__ void standFaces(const __grid_constant__ Scene b,Facets f,Form* trees,
                           float* base,int start){
    FACET;
    // Measure differential retreat over a host cell. Plane tilt and
    // broad changes of datum cancel. Positive values are protrusions.
    float mean=0;
    for(int k=0;k<8;k++){
        int j=f.at(i%f.w+2*east(k),i/f.w+2*north(k));
        mean+=(f.z[j]-base[j])*.125f;
    }
    f.ledge[i]=(f.z[i]-base[i])-mean;
    float x=b.eye.x+(i%f.w-f.w/2)*(.5f*f.dx),y=b.eye.y+(i/f.w-f.h/2)*(.5f*f.dx);
    if(f.dx<2){
        float snow=bilinear(b.nearby.m.margin,x,y);
        float bed=ramp(.23f,.025f,bilinear(b.nearby.g.soil,x,y));
        f.ledge[i]*=b.local(x,y)*bed*ramp(.13f,.0f,snow)*(1-bilinear(b.nearby.g.stream.active,x,y));
    }
    float2 t=b.coarse(x,y);
    int reach=max(1,int(14/f.dx));
    int u=i%f.w,v=i/f.w;
    float grade=hypotf(f.z[f.at(u+reach,v)]-f.z[f.at(u-reach,v)],
                       f.z[f.at(u,v+reach)]-f.z[f.at(u,v-reach)])/(2*reach*f.dx);
    float seedlings=bilinear(b.far.l.litter,t.x,t.y);
    float eligible=thermalStand(annual(f.z[i]));
    float run=ramp(1,11,f.flow[i]);
    float wet=bilinear(b.far.c.P,t.x,t.y)+.24f*run-.054f*bilinear(b.far.c.energy,t.x,t.y);
    float viability=ramp(.94f,.48f,grade)*eligible*ramp(.18f,.59f,wet);
    float occupancy=viability*sat(1.46f*seedlings);
    // Use the same seed neighbourhoods for closed stands and the
    // groups at the thermal limit. Above the limit occupancy is zero.
    float wx=t.x*100,wy=t.y*100;
    float cohort=variation(wx,wy,56,21380);
    float gap=variation(wx,wy,19,87714);
    float tip=variation(wx,wy,6,3862);
    float threshold=.44f*cohort+.42f*gap+.14f*tip;
    float closed=ramp(-.13f,.10f,occupancy-threshold+.12f)*ramp(0,.15f,occupancy);
    if(f.dx>10){
        f.stand[i]=mixf(occupancy,closed,ramp(25,10,f.dx)*.67f);
    }else{
        unsigned id=hash32(unsigned(t.x*25)+25000*unsigned(t.y*25));
        float ht=trees[hash32(id+1)%96].height;
        // Isolated survivors beyond the closed stand, in small groups.
        float fringe=(1-closed)*ramp(.42f,.18f,occupancy);
        float lone=rnd(id)<occupancy*.67f*ramp(.68f,.13f,gap)?fringe:0;
        float top=mixf(ht,trees[hash32(id+2)%96].height,.38f);
        f.stand[i]=fmaxf(lone,closed)*top*(.53f+.47f*viability);
    }
}
// Differential heave of moist fine material over a cold season.
// Integrate freezing degree days from the same annual sinusoid as
// mass balance. A residual fraction of the offset survives thaw.
__global__ void heave(const __grid_constant__ Scene b,Facets f,float* roots,int start){
    FACET;
    float x=b.eye.x+(i%f.w-f.w/2)*(.5f*f.dx),y=b.eye.y+(i/f.w-f.h/2)*(.5f*f.dx);
    Grid g=b.nearby.g;
    float soil=bilinear(g.soil,x,y);
    float available=ramp(.015f,.22f,soil)*(1-cellAverage(g.stream.active,x,y));
    if(available<=0)return;
    float wet=bilinear(roots,x,y);
    float t=annual(f.z[i]),a=acosf(fminf(1,fmaxf(-1,t/11.5f)));
    float freezing=365/pi*(11.5f*sinf(a)-t*a);
    float u=g.x0+2*x,v=g.y0+2*y;
    float pocket=.57f*variation(u,v,4.7f,307181)+.43f*variation(u,v,1.4f,71142);
    float depth=fminf(soil,.024f*sqrtf(freezing));
    float heave=available*depth*ramp(.04f,.59f,wet)*(.42f*ramp(.25f,.76f,pocket)-.21f);
    f.ledge[i]+=heave;
    f.z[i]+=heave;
}
// Short-range occlusion along the exact solar direction. The longer
// march on the source DEM supplies shadows from outside the tile.
__global__ void shadeFaces(Facets f,int start){
    FACET;
    float x=i%f.w,y=i/f.w,z=f.z[i];
    V s=solar(-3.65f);
    float height=-1;
    for(float t=1;t<47;t+=fmaxf(1,.17f*t)){
        float h=f.sample(f.z,x+s.x*t,y+s.y*t);
        height=fmaxf(height,(h-z)/(t*f.dx)-s.z);
    }
    f.sun[i]=ramp(.06f,-.04f,height);
}
#undef FACET
struct FaceWork {
    static constexpr int count=2816*1664;
    float *base=device<float>(count),*capacity=device<float>(count),*next=device<float>(count);
    float2 *layer=device<float2>(count);
};
Facets expose(Scene b,FaceWork& w,int cols,int rows,float dx,Form* trees,Facets* reuse=nullptr,float* roots=nullptr){
    int n=cols*rows;
    if(n>FaceWork::count)throw runtime_error("face workspace");
    Facets f{};
    if(reuse){
        if(reuse->w*reuse->h<n)throw runtime_error("reuse too small");
        f=*reuse;f.w=cols;f.h=rows;f.dx=dx;
    }else f={cols,rows,dx,device<float>(n),device<float>(n),device<float>(n),
             device<float>(n),device<float>(n)};
    for(int i=0;i<n;i+=slice)parentFaces<<<slice/B,B>>>(b,f,w.layer,w.base,i);
    for(int r=0;r<8;r++){
        check();
        for(int i=0;i<n;i+=slice)partitionFlow<<<slice/B,B>>>(f,w.capacity,i);
        for(int l=0;l<7;l++){
            for(int i=0;i<n;i+=slice)feedFaces<<<slice/B,B>>>(f,w.capacity,w.next,i);
            swap(w.next,f.flow);
        }
        for(int i=0;i<n;i+=slice)cutFaces<<<slice/B,B>>>(f,w.base,w.layer,w.next,i);
        swap(w.next,f.z);
    }
    for(int i=0;i<n;i+=slice)standFaces<<<slice/B,B>>>(b,f,trees,w.base,i);
    if(dx<2&&roots)for(int i=0;i<n;i+=slice)heave<<<slice/B,B>>>(b,f,roots,i);
    for(int i=0;i<n;i+=slice)shadeFaces<<<slice/B,B>>>(f,i);
    return f;
}
