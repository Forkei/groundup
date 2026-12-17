#pragma once
// Ground stack. Distances and equivalent solid thicknesses are metres.
// The subcell surface is reconstructed separately. Each particle has a support,
// a size drawn from its transported class and a seeded fracture orientation.
D float fraction(Mix* f,float x,float y,int k){
    int u=floorf(x),v=floorf(y);
    return mixf(mixf(f[ix(u,v)].w[k],f[ix(u+1,v)].w[k],x-u),
                mixf(f[ix(u,v+1)].w[k],f[ix(u+1,v+1)].w[k],x-u),y-v);
}
// Resolve fractional understory cover into spreading colonies. Candidate
// centres are seeded in local metres. The expected number covering a point
// is pi*r^2 per unit square for unit density. A soft edge represents stems
// extending beyond the mat. This is a visual occupancy closure.
__device__ __noinline__ float colonies(float x,float y,float cover,float pitch,unsigned id){
    if(cover<.001f)return 0;
    x/=pitch;y/=pitch;
    int u=floorf(x),v=floorf(y);
    float d=4;
    #pragma unroll 1
    for(int k=0;k<9;k++){
        int i=u-1+k%3,j=v-1+k/3;
        unsigned h=grainKey(i,j,id);
        float rx=x-i-rnd(h),ry=y-j-rnd(h+1);
        float stretch=.52f+1.35f*rnd(h+4);
        float spread=.55f+1.24f*rnd(h+5);
        float along=rx+.71f*(rnd(h+6)-.5f)*ry;
        d=fminf(d,(along*along*stretch+ry*ry/stretch)/spread);
    }
    float r=sqrtf(-logf(fmaxf(.01f,1-cover))/pi);
    return ramp(r+.31f,r-.24f,sqrtf(d))*ramp(.0f,.08f,cover);
}
D Layer material(Surface a,Mantle m,Water w,float x,float y){

    Layer z{};
    z.bed=smoothField(a.g.h,x,y)-bilinear(a.g.soil,x,y);
    z.unit=(a.g.framed()?layeredAt(a.g,a.g.x0+2*x,a.g.y0+2*y,z.bed):
            section(a.g.x0+2*x,a.g.y0+2*y,z.bed,a.g.contacts)).unit;
    z.water=fraction(a.l.land,x,y,Channel);
    z.exposed=fraction(a.l.land,x,y,Rock);
    z.snow=4*fmaxf(0,cellAverage(a.m.margin,x,y));
    float cover=fraction(a.l.land,x,y,Scree);
    float soil=bilinear(a.g.soil,x,y),supply=bilinear(m.debris,x,y);
    float size=bilinear(m.size,x,y);
    float loose=.33f*supply+.18f*fraction(a.l.land,x,y,Thin);
    // no loose stones on exposed rock; debris only where it lies (Scree, water).
    if(a.g.framed())loose*=1-z.exposed;
    float stone=sat(cover+.6f*z.water+loose);
    float big=ramp(.048f,.195f,size);
    float mid=ramp(.009f,.082f,size)*(1-big);
    z.block=.18f*stone*big;
    z.pebble=.05f*stone*(mid+.36f*big);
    z.grit=.012f*stone*(1-.63f*big-.36f*mid);
    z.sand=fminf(.042f,soil)*sat(.18f+.67f*z.water+.21f*(1-big)*supply);
    z.humus=bilinear(a.l.humus,x,y)/250;
    z.litter=bilinear(a.l.litter,x,y)/54;
    z.moss=bilinear(a.l.moss,x,y);
    z.wet=bilinear(w.wet,x,y);
    z.shade=bilinear(a.l.shade,x,y);
    z.herb=fraction(a.l.land,x,y,Grass)+.64f*fraction(a.l.land,x,y,Hollow)
          +.28f*fraction(a.l.land,x,y,Forest)*(1-z.shade);
    z.shrub=fraction(a.l.land,x,y,Shrub);
    float u=2*(x-500),v=2*(y-500);
    z.moss=mixf(z.moss,colonies(u,v,z.moss,.37f,3397),.49f);
    z.herb=mixf(z.herb,colonies(u,v,z.herb,.72f,7243),.73f);
    z.shrub=mixf(z.shrub,colonies(u,v,z.shrub,1.22f,1309),.77f);
    return z;
}
// Fit a parabola through the left bank, thread and right bank perpendicular
// to the reach. Shift towards its low point by at most half a cell.
D int reachIndex(Eye eye,int i){
    return i%N-int(eye.x)+32+64*(i/N-int(eye.y)+32);
}
__global__ void fitThread(Grid g,Water w,Eye eye,float4* threads){
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    int x=int(eye.x)+q%64-32,y=int(eye.y)+q/64-32;
    int j=ix(x,y),k=g.to[j];
    float nx=(j/N-k/N)/stepLength(j,k),ny=(k%N-j%N)/stepLength(j,k);
    float l=smoothField(g.h,x+nx,y+ny)-g.h[j];
    float r=smoothField(g.h,x-nx,y-ny)-g.h[j];
    float offset=fminf(.5f,fmaxf(-.5f,.5f*(r-l)/fmaxf(.08f,l+r)));
    float slope=fmaxf(.008f,(g.h[j]-g.h[k])/(2*stepLength(j,k)));
    // Bank curvature narrows the active wetted bed even when the
    // potential hydraulic width exceeds the resolved reach radius.
    float confinement=ramp(.086f,.26f,l+r);
    float potential=.088f*powf(.04f*g.area[j],.35f);
    float width=fminf(3.75f,potential)*(1.24f-.59f*confinement);
    float discharge=w.stream[j]*4.f/86400;
    float d=fminf(.45f,powf(.052f*discharge/(width*sqrtf(slope)),.6f));
    threads[q]=make_float4(x+nx*offset,y+ny*offset,width,d);
}
// Smooth the stream only along its own connectivity. The strongest
// upstream link and the downstream link supply curvature. A steep or
// rocky bank limits relaxation, so it cannot cut across a spur.
__global__ void bendThread(Grid g,Eye eye,float4* old,float4* out){
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    float4 b=old[q];
    out[q]=b;
    if(q%64==0||q%64==63||q<64||q>=4032)return;
    int x=int(eye.x)+q%64-32,y=int(eye.y)+q/64-32;
    int i=ix(x,y),u=i;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(g.to[j]==i&&(u==i||g.area[j]>g.area[u]))u=j;
    }
    if(u==i||g.area[u]<10)return;
    auto a=old[reachIndex(eye,u)],c=old[reachIndex(eye,g.to[i])];
    // At a confluence the receiving width belongs to the main river.
    // It must not diffuse up a minor tributary.
    if(g.area[g.to[i]]>2*g.area[i]){c.z=b.z;c.w=b.w;}
    float dx=.26f*(a.x+c.x-2*b.x),dy=.26f*(a.y+c.y-2*b.y);
    float lift=smoothField(g.h,b.x+dx,b.y+dy)-smoothField(g.h,b.x,b.y);
    float limit=ramp(.29f,.015f,lift)*ramp(1.35f,.48f,hypotf(b.x-x+dx,b.y-y+dy));
    out[q]=make_float4(b.x+dx*limit,b.y+dy*limit,b.z+.14f*(a.z+c.z-2*b.z),
                       b.w+.14f*(a.w+c.w-2*b.w));
}
// Subgrid closure. Evaluate the distance to actual reaches. Where a reach
// bends, join edge midpoints through its vertex with a quadratic arc.
// The water surface follows the longitudinal bed, with depth from Manning.
__global__ void columnStack(Surface a,Mantle m,Water w,Eye eye,Layer* ground,float* micro,float* depths,float4* threads,int start){
    int i=start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M||i>=start+31250)return;
    float x=eye.x+(i%N-499.5f)*.05f,y=eye.y+(i/N-499.5f)*.05f;
    Grid g=a.g;
    Layer z=material(a,m,w,x,y);
    float h=smoothField(g.h,x,y),s=bilinear(a.c.slope,x,y);
    float soil=bilinear(g.soil,x,y);
    float delta=.085f*sat(soil*6)*bilinear(a.c.bowl,x,y);
    float wx=g.x0+2*x,wy=g.y0+2*y;
    Bed member=g.framed()?layeredAt(g,wx,wy,z.bed):section(wx,wy,z.bed,g.contacts);
    float interval=jointSpacing(member);
    float plane=member.depth/(2.3f*interval);
    float phase=plane-floorf(plane);
    float joint=(2*(x-eye.x)+.43f*2*(y-eye.y)+.21f*(h-eye.z))/interval;
    float cracks=ramp(.09f,0,fabsf(joint-roundf(joint)));
    if(z.unit==2)delta+=ramp(.42f,.83f,s)*z.exposed*interval*
        (.24f*(ramp(.38f,.62f,phase)-phase)-.042f*cracks);
    float bottom=h+delta,depth=0,cutDepth=0;
    float roots=sat(1.7f*fraction(a.l.land,x,y,Grass)+1.4f*fraction(a.l.land,x,y,Shrub)
                   +.5f*bilinear(a.l.moss,x,y));
    #pragma unroll 1
    for(int q=0;q<49;q++){
        int j=ix(int(x+.5f)+q%7-3,int(y+.5f)+q/7-3);
        int k=g.to[j];
        if(k<0||g.area[j]<12)continue;
        int u=j;
        for(int l=0;l<8;l++){
            int v=nb(j,l);
            if(g.to[v]==j&&(u==j||g.area[v]>g.area[u]))u=v;
        }
        auto prev=threads[reachIndex(eye,u)],curr=threads[reachIndex(eye,j)],next=threads[reachIndex(eye,k)];
        if(g.area[k]>2*g.area[j]){next.z=curr.z;next.w=curr.w;}
        float ax=curr.x+prev.x-2*x,ay=curr.y+prev.y-2*y;
        float bx=2*(curr.x-x),by=2*(curr.y-y);
        float cx=curr.x+next.x-2*x,cy=curr.y+next.y-2*y;
        float area=4*g.area[j];
        float px=ax,py=ay,nearest=1.75f;
        for(int l=1;l<=4;l++){
            float t=l*.25f,b=1-t;
            float dx=b*b*ax+2*b*t*bx+t*t*cx-px,dy=b*b*ay+2*b*t*by+t*t*cy-py;
            float f=sat(-(dx*px+dy*py)/fmaxf(.0001f,dx*dx+dy*dy));
            float xx=px+dx*f,yy=py+dy*f,dist=sqrtf(xx*xx+yy*yy);
            float alpha=.5f*(l-1+f)*.25f;
            float width=.5f*curr.z+(.5f-alpha)*prev.z+alpha*next.z;
            float d=.5f*curr.w+(.5f-alpha)*prev.w+alpha*next.w;
            float r=.09f+.57f*width;
            if(dist/r<nearest){
                nearest=dist/r;
                float cut=fminf(.32f,.022f+.097f*width)*ramp(920,18000,area);
                cut*=ramp(.004f,.024f,d)*(1-.84f*roots);
                float core=ramp(1.75f,.15f,dist/r);
                // Drop only the lateral slope within the wet section.
                // A finite arc end must never borrow bed elevation from
                // up/downstream. Shared endpoints have equal width/depth.
                float section=sat(1-4*dist*dist/(width*width));
                float along=(dx*xx+dy*yy)/fmaxf(.0001f,dx*dx+dy*dy);
                float bed=smoothField(g.h,x+.5f*(xx-dx*along),y+.5f*(yy-dy*along));
                float bank=fminf(.6f*cut,fmaxf(-.6f*cut,h-bed));
                float bar=ramp(.007f,.124f,z.block)*ramp(.3f,1.f,2*dist/width);
                float fill=bar*fminf(.12f,.67f*d);
                cutDepth=fmaxf(cutDepth,cut*core+section*(bank+d)-fill);
                depth=fmaxf(depth,d*section-fill);
            }
            px+=dx;py+=dy;
        }
    }
    bottom-=cutDepth;
    // At low stage the liquid between grains does not form a
    // continuous reflecting sheet. Preserve bed elevation plus stage.
    if(depth>0){
        float u=2*(x-eye.x),v=2*(y-eye.y);
        float grains=.005f+.005f*sat(z.grit*96)+.007f*sat(z.pebble*25);
        float packing=.46f*variation(u,v,1.42f,21476)+.34f*variation(u,v,.46f,69846)
                     +.20f*variation(u,v,.19f,89543);
        float storage=fminf(depth,grains*(.24f+1.6f*packing));
        z.wet=fmaxf(z.wet,ramp(.001f,.014f,depth));
        depth-=storage;
        bottom+=storage;
    }
    float lake=fmaxf(0,smoothField(g.lake,x,y));
    depth=fmaxf(depth,lake+cutDepth*ramp(0,.08f,lake));
    z.water=ramp(.0005f,.009f,depth);
    float mat=(.028f*z.moss+.038f*z.herb+.076f*z.shrub)*ramp(.075f,.0f,cutDepth);
    // At 10 cm resolve the supporting soil and porous root mat. The
    // keyed tussock fraction modulates mat thickness, not plant budgets.
    float u=2*(x-eye.x),v=2*(y-eye.y);
    float tufts=.63f*variation(v,u,.148f,6597)+.37f*variation(u,v,.28f,71435);
    float sod=mat*(.3f+2.7f*tufts);
    float earth=.034f*sat(8*soil)*(variation(u,v,.177f,6678)-.5f);
    bottom+=(sod+earth)*ramp(.002f,0,depth)*ramp(.075f,0,z.snow);
    z.bed=bottom-soil;
    ground[i]=z;
    micro[i]=bottom+depth-h-lake;
    depths[i]=depth;
}
D V cross3(V a,V b){return rgb(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
struct Chip {
    float distance,shade,ao;
    V normal,dye;
};
// Bounded power law in mass per size class, with the upper limit
// controlled by local surviving clasts. Nominal full lengths, metres.
D float4 axes(unsigned h,float pitch,float load){
    float upper=pitch*(.8f+.64f*load);
    float a=upper*powf(mixf(1,powf(2.9f,2.1f),rnd(h+7)),-1/2.1f);
    float b=a*(1.56f+.28f*(rnd(h+6)-.5f))/2.32f;
    float c=a*(1+.18f*(rnd(h+10)-.5f))/2.32f;
    return make_float4(c,b,a,upper);
}
__global__ void blockSample(Layer* stack,float4* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=470*470)return;
    int x=i%470-235,y=i/470-235;
    unsigned h=grainKey(x,y,7671);
    Layer z=stack[ix(int(500+2.12f*(x+.09f+.82f*rnd(h+4))),int(500+2.12f*(y+.09f+.82f*rnd(h+5))))];
    if(z.snow<.045f&&rnd(h+3)<sat(z.block*6.7f))out[i]=axes(h,.212f,sat(z.block*6.7f));
}
// Intersect a convex block cut by opposed joints and fracture planes.
// Inside the active bed, abrasion clips it to a rounded envelope.
__device__ __noinline__ void gravel(Chip& hit,V p,V ray,V n,V tangent,V bitangent,V sun,
              float pitch,float density,unsigned seed,V pigment,Layer* stack){
    int cx=floorf(p.x/pitch),cy=floorf(p.y/pitch);
    V dir=ray*(-1.f);
    float lift=dot3(dir,n);
    // The highest point cannot exceed 0.61 pitch above its support.
    // Shadows from chips on the bed must not be cast onto a boulder.
    if(hit.distance*lift>.61f*pitch)return;
    #pragma unroll 1
    for(int j=0;j<9;j++){
        int x=cx-1+j%3,y=cy-1+j/3;
        unsigned h=grainKey(x,y,seed);
        float dx=(x+.09f+.82f*rnd(h+4))*pitch-p.x;
        float dy=(y+.09f+.82f*rnd(h+5))*pitch-p.y;
        Layer deposit{};
        if(stack)deposit=stack[ix(int(500+10*(p.x+dx)),int(500+10*(p.y+dy)))];
        float load=seed==7671?sat(deposit.block*6.7f):density;
        if(rnd(h+3)>=load||deposit.snow>.045f)continue;
        float4 shape=axes(h,pitch,load);
        float radius=shape.z*.5f;
        float r2=dx*dx+dy*dy;
        if(r2>5*radius*radius)continue;
        V offset=rgb(-dx,-dy,(dx*n.x+dy*n.y)/n.z);
        float angle=rnd(h+12)*pi;
        float co=cosf(angle),si=sinf(angle);
        V ex=(tangent*co+bitangent*si)*(1/radius);
        V ey=(bitangent*co-tangent*si)*(2/shape.y);
        V ez=n*(2/shape.x);
        V q=rgb(dot3(ex,offset),dot3(ey,offset),-.06f-.26f*rnd(h+11));
        V l=rgb(dot3(ex,sun),dot3(ey,sun),dot3(ez,sun));
        float u=fmaxf(0,-dot3(q,l)/dot3(l,l));
        float projection=hit.distance*lift;
        V shadow=q+l*u;
        float occlusion=dot3(shadow,shadow);
        float previousShade=hit.shade,previousAO=hit.ao;
        if(projection<.5f*(sqrtf(2.16f)+.32f)*shape.x){
            hit.shade=fminf(hit.shade,ramp(.72f,1.35f,occlusion));
            hit.ao=fminf(hit.ao,.53f+.47f*ramp(.68f,2.7f,dot3(q,q)));
        }
        V v=rgb(dot3(ex,dir),dot3(ey,dir),dot3(ez,dir));
        float a=dot3(v,v),b=dot3(v,q);
        float envelope=deposit.water>.45f||pitch<.01f?1:1.32f+.84f*rnd(h+55);
        float disc=b*b-a*(dot3(q,q)-envelope);
        if(disc<=0)continue;
        float nearT=(-b+sqrtf(disc))/a,farT=(-b-sqrtf(disc))/a;
        if(nearT<hit.distance)continue;
        V normal=q+v*nearT;
        #pragma unroll 1
        for(int k=0;k<12;k++){
            float theta=2.0943951f*k+1.4f*rnd(h+60+k);
            float sign=k&1?-1.f:1.f;
            V face=k<6?rgb(k<2?sign:0,k/2==1?sign:0,k>=4?sign:0)
                      :norm(rgb(cosf(theta),sinf(theta),.09f+1.51f*rnd(h+65+k)));
            // Oblique cross joints truncate the axial faces.
            if(k<6)face=norm(face+rgb(rnd(h+94+3*k)-.5f,rnd(h+95+3*k)-.5f,
                                         rnd(h+96+3*k)-.5f)*.51f);
            float den=dot3(face,v);
            float limit=k<6?1.f:.61f+.55f*rnd(h+72+k);
            float d=(limit-dot3(face,q))/den;
            if(den>0&&d<nearT){nearT=d;normal=face;}
            if(den<0)farT=fmaxf(farT,d);
        }
        if(nearT<farT||nearT<hit.distance)continue;
        // The clipped face receives direct light according to its
        // normal. Only other grains can shadow a convex body.
        hit.shade=previousShade;
        hit.ao=previousAO;
        hit.distance=nearT;
        hit.normal=norm(ex*normal.x+ey*normal.y+ez*normal.z);
        float mica=rnd(h+13);
        V mineral=mica<.27f?rgb(.073f,.084f,.09f):mica<.69f?rgb(.182f,.163f,.142f):rgb(.315f,.306f,.283f);
        hit.dye=blend(pigment,mineral,.7f)*(.42f+.91f*rnd(h+19));
    }
}
// Perturbation to the free-surface normal, not a second discharge.
// Each emergent clast displaces a bow wave and two trailing lobes.
// The length and angle depend on local velocity relative to sqrt(gD).
__device__ __noinline__ V riffles(Layer* stack,V p,V flow,float film,float fr,
                                     float pitch,float density,unsigned seed){
    int cx=floorf(p.x/pitch),cy=floorf(p.y/pitch);
    V result=rgb(0,0,0),across=rgb(-flow.y,flow.x,0);
    float speed=ramp(.31f,1.28f,fr);
    #pragma unroll 1
    for(int j=0;j<49;j++){
        int x=cx-3+j%7,y=cy-3+j/7;
        unsigned h=grainKey(x,y,seed);
        if(seed!=7671&&rnd(h+3)>=density)continue;
        float u=(x+.09f+.82f*rnd(h+4))*pitch;
        float v=(y+.09f+.82f*rnd(h+5))*pitch;
        Layer z=stack[ix(int(500+10*u),int(500+10*v))];
        float load=seed==7671?sat(z.block*6.7f):density;
        if(rnd(h+3)>=load||z.snow>.045f)continue;
        float4 shape=axes(h,pitch,load);
        float radius=.5f*shape.z;
        V offset=rgb(p.x-u,p.y-v,0);
        float a=dot3(offset,flow),b=dot3(offset,across);
        float len=fminf(2.94f*pitch,(2.3f+2.2f*speed)*radius);
        if(a<-2*radius||a>len||fabsf(b)>len)continue;
        float curl=variation(p.y,p.x,.076f,22471)-.5f;
        b-=(.69f*curl+.51f*(rnd(h+13)-.5f))*fmaxf(a,0);
        float reach=sqrtf(b*b+.18f*radius*radius);
        float spread=(.33f+.52f*rnd(h+27))/fmaxf(1,fr);
        float w=.29f*radius+.004f;
        float crest=(reach-.71f*radius-a*spread)/w;
        float wake=expf(-crest*crest)*ramp(len,.6f*radius,a)*ramp(-radius,0,a);
        float d=sqrtf(a*a+b*b+1.e-7f);
        float bow=(d-radius)/w;
        float front=expf(-bow*bow)*ramp(.42f*radius,-.63f*radius,a);
        float emergence=ramp(2.3f,.21f,film/shape.x)*ramp(0,.009f,film);
        float steepness=(.135f+.41f*speed)*emergence;
        V gradient=(across*(b/reach)-flow*spread)*(crest*wake)+offset*(bow*front/d);
        result=result+gradient*(1.9f*steepness);
        // Air is entrained in separated flow in the lee. Intermittency
        // represents variations in the local supply of bubbles.
        float burst=ramp(.37f,.89f,variation(p.x,p.y,.061f,13458));
        result.z=fmaxf(result.z,steepness*speed*(.63f*front+.77f*wake)*burst);
    }
    return result;
}
D float splitDistance(float x){return fabsf(x-roundf(x));}
__device__ __noinline__ V closeGround(const Scene& b,Layer* ground,Mantle mantle,Water waterState,V p,V ray,V fallback,float& depth){
    Eye a=b.eye;
    float inside=ramp(49,39,fmaxf(fabsf(p.x),fabsf(p.y)));
    float x=a.x+p.x*.5f,y=a.y+p.y*.5f;
    Layer z=material(b.nearby,mantle,waterState,x,y);
    float film=fmaxf(0,b.detail(b.depth,x,y));
    if(inside>0){
        float u=499.5f+10*p.x,v=499.5f+10*p.y;
        int i=int(u),j=int(v);
        float nearWet=mixf(mixf(ground[ix(i,j)].wet,ground[ix(i+1,j)].wet,u-i),
                           mixf(ground[ix(i,j+1)].wet,ground[ix(i+1,j+1)].wet,u-i),v-j);
        z.wet=mixf(z.wet,nearWet,inside);
    }
    float dx=(b.ground(x+.022f,y)-b.ground(x-.022f,y))/.088f;
    float dy=(b.ground(x,y+.022f)-b.ground(x,y-.022f))/.088f;
    // The primary ray ends on the free surface. Continue to the
    // tangent plane of the submerged bed to intersect the clasts.
    dx-=(b.detail(b.depth,x+.022f,y)-b.detail(b.depth,x-.022f,y))/.088f;
    dy-=(b.detail(b.depth,x,y+.022f)-b.detail(b.depth,x,y-.022f))/.088f;
    float travel=film/fmaxf(.32f,dx*ray.x+dy*ray.y-ray.z);
    p=p+ray*travel;
    V n=norm(rgb(-dx,-dy,1)),ex=norm(rgb(1,0,dx)),ey=cross3(n,ex);
    V sun=solar(-3.65f);
    V rock=rockColor(int(z.unit));
    V soil=blend(rgb(.076f,.045f,.025f),rgb(.202f,.18f,.149f),sat(22*z.sand));
    float fines=variation(p.y,p.x,.183f,71217)*.52f+variation(p.x,p.y,.074f,6774)*.48f;
    V base=blend(soil,rgb(.061f,.037f,.021f),sat(z.humus*1000));
    base=blend(base,rgb(.137f,.079f,.037f),sat(z.litter*650));
    base=blend(base,rgb(.078f,.09f,.044f),sat(z.moss*1.35f));
    base=blend(base,rgb(.115f,.112f,.064f),sat(.65f*z.herb+.72f*z.shrub));
    Bed bed=b.nearby.g.framed()?layeredAt(b.nearby.g,b.nearby.g.x0+2*x,b.nearby.g.y0+2*y,z.bed):
            section(b.nearby.g.x0+2*x,b.nearby.g.y0+2*y,z.bed,b.nearby.g.contacts);
    float joints=jointSpacing(bed);
    float r=(p.x+.41f*p.y+.18f*p.z)/joints;
    float s=(p.y-.64f*p.x-.15f*p.z)/(.66f*joints);
    float gap=fminf(splitDistance(r+.22f*sinf(.6f*s)+.41f*rnd(int(floorf(r)))),
               .85f*splitDistance(s+.4f*sinf(.32f*r)+.38f*rnd(int(floorf(s)))));
    if(b.nearby.g.framed()){
        // finite, staggered traces of two joint sets (Scene::joint: own
        // intercept, length and aperture per joint), spacing of the member.
        float open=fmaxf(b.joint(r,s,4217),.85f*b.joint(s,r,6143));
        gap=.067f*(1-open);
    }
    float face=ramp(.31f,.83f,1/n.z-1+.3f)*z.exposed;
    base=blend(base,rock*(.57f+.43f*ramp(.002f,.067f,gap)),face);
    base=blend(base,rgb(.069f,.081f,.041f),z.moss*face);
    base=blend(base,rgb(.079f,.092f,.042f),.7f*z.shrub);
    base=base*(1+(.95f-.66f*face)*(fines-.5f));
    float pixel=a.alt*a.lens/640;
    Chip chip{0,1,1,n,base};
    if(z.snow<.045f){
        gravel(chip,p,ray,n,ex,ey,sun,.212f,sat(z.block*6.7f),7671,rock,ground);
        if(pixel<.095f)gravel(chip,p,ray,n,ex,ey,sun,.063f,sat(z.pebble*27),1653,rock,ground);
        if(pixel<.013f)gravel(chip,p,ray,n,ex,ey,sun,.016f,sat(z.grit*136),9823,rock,ground);
        float grains=b.nearby.g.framed()?.12f*(1-z.exposed):.12f;
        if(pixel<.003f)gravel(chip,p,ray,n,ex,ey,sun,.004f,sat(28*z.sand+grains),35133,soil,ground);
    }
    V point=p-ray*chip.distance;
    float cm=chip.distance;
    if(pixel<.02f){
        // Resolved grains only. No coordinate noise on the relief.
        float pitch=fmaxf(.0011f,pixel*.77f);
        unsigned j=grainKey(floorf(point.x/pitch),floorf(point.y/pitch),1163);
        float weathering=cm>0?.22f:.41f;
        chip.dye=chip.dye*(1+weathering*(rnd(j)-.5f));
        chip.normal=norm(chip.normal+ex*(weathering*(rnd(j+1)-.5f))+ey*(weathering*(rnd(j+2)-.5f)));
    }
    depth+=travel-cm;
    float sunlit=b.localSky.beam(x,y);
    float shadow=mixf(chip.shade,1,ramp(0,.023f,cm));
    float ao=mixf(chip.ao,1,ramp(0,.042f,cm));
    V color=light(chip.dye*(1-.27f*z.wet),chip.normal,sunlit*shadow,ao*(1-.35f*z.shade),b.localSky.at(x,y));
    V halfVec=norm(sun-norm(ray));
    float glint=powf(sat(dot3(halfVec,chip.normal)),44);
    color=color+rgb(1,.95f,.88f)*(.085f*glint*z.wet*sunlit*shadow);
    if(travel-cm>.0007f){
        float path=(travel-cm)*sqrtf(dot3(ray,ray))*(1+1/sun.z);
        V tr=rgb(expf(-7*path),expf(-4*path),expf(-3*path));
        V through=color*tr*.57f+rgb(.038f,.083f,.085f)*(rgb(1,1,1)-tr);
        auto h=b.nearby.g.h;
        float sx=(smoothField(h,x-.5f,y)-smoothField(h,x+.5f,y))*.5f;
        float sy=(smoothField(h,x,y-.5f)-smoothField(h,x,y+.5f))*.5f;
        float grade=hypotf(sx,sy);
        V flow=norm(rgb(sx,sy,0));
        float fr=powf(film,1.f/6)*sqrtf(grade/9.81f)/.052f;
        V at=p-ray*travel;
        V wave=riffles(ground,at,flow,film,fr,.212f,sat(z.block*6.7f),7671)
              +riffles(ground,at,flow,film,fr,.063f,sat(z.pebble*27),1653);
        // Unresolved grains below ripple size, keyed in world metres.
        float shear=ramp(.14f,1.15f,fr)*ramp(0,.007f,film);
        float ax=variation(at.x,at.y,.12f,79028)+variation(at.y,at.x,.047f,4905)-1;
        float ay=variation(at.y,at.x,.14f,7422)+variation(at.x,at.y,.053f,6630)-1;
        V normal=norm(rgb(sx+wave.x+.49f*ax*shear,sy+wave.y+.49f*ay*shear,1));
        float fresnel=.022f+.978f*powf(1-sat(dot3(normal,norm(ray)*(-1))),5);
        // Rough bed grains break the mirror where the uninterrupted
        // path over a clast is shorter than a capillary ripple.
        float open=ramp(.0007f,.008f,travel-cm);
        float sparkle=sunlit*open*powf(sat(dot3(normal,halfVec)),212);
        V reflected=rgb(.34f,.51f,.69f)+rgb(26,23,20)*sparkle;
        color=blend(through,reflected,fresnel);
        V air=light(rgb(.58f,.64f,.68f),normal,sunlit,1,b.localSky.at(x,y));
        color=blend(color,air,.38f*ramp(.065f,.52f,wave.z));
    }
    color=blend(color,light(rgb(.71f,.76f,.81f),n,sunlit,1,b.localSky.at(x,y)),ramp(.006f,.32f,z.snow));
    float resolved=ramp(.38f,.04f,pixel)*ramp(49.6f,45.5f,fmaxf(fabsf(p.x),fabsf(p.y)));
    return blend(fallback,color,resolved);
}
