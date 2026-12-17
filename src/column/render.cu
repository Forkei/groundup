#include "fields.cuh"
#include "draw.cuh"
#include "horizon.cuh"
#include "facets.cuh"
#include "aerial.cuh"
#include "ground.cuh"
// Raise the optical surface after every bare-earth ledger, river and
// boundary export. Children share the same absolute glacier surface.
__global__ void frozenSurface(Grid g,Grid parent){
    CELL;
    if(g.bareBed)g.bareBed[i]=g.h[i];
    float h=iceDepth(g,parent,i);
    if(h>0){
        g.h[i]+=h;
        g.lake[i]=fmaxf(0,g.lake[i]-h);
    }
}
__global__ void develop(Surface a,Water w){
    CELL;
    Grid g=a.g;Weather c=a.c;Life l=a.l;
    Mix f=l.land[i];
    float wet=g.dx<10?w.wet[i]:sat(.28f*c.P[i]);
    V stone=rgb(.182f,.178f,.17f);
    V rock=blend(stone,rockColor(g.rock[i]),.58f*ramp(.69f,1.15f,c.slope[i])*f.w[Rock]);
    float warm=ramp(4.5f,9,c.gs[i]);
    V grass=blend(rgb(.184f,.148f,.089f),rgb(.118f,.123f,.071f),warm);
    V base=rock*f.w[Rock]+stone*.83f*f.w[Scree]
        +rgb(.155f,.136f,.115f)*f.w[Thin]+grass*f.w[Grass]
        +rgb(.109f,.101f,.064f)*f.w[Shrub]+rgb(.080f,.113f,.052f)*f.w[Hollow]
        +rgb(.045f,.083f,.076f)*f.w[Channel];
    base=base*(1-.18f*wet);
    V forest=rgb(.048f,.072f,.033f);
    if(g.dx==100){
        // The airborne footprint sees crown gaps and the dark understory
        // as a mixture. Dry alpine grass retains its straw component.
        float moist=ramp(.18f,1.22f,c.P[i]-.035f*c.energy[i]);
        V herb=blend(rgb(.171f,.137f,.082f),rgb(.109f,.112f,.071f),moist);
        V bare=blend(rgb(.145f,.137f,.123f),rgb(.093f,.092f,.094f),
                     ramp(.30f,.93f,c.slope[i]));
        bare=blend(bare,rockColor((g.processes&Plain)?1:g.rock[i])*.53f,.52f);
        if(g.framed()&&!(g.processes&Plain)){
            // colour by formation (geology.h, the 100 m body at z - soil - fill - R):
            // weathered face, fresher where steep faces fail.
            geology::Stratum st=geology::rock(g.x(i)+240*(variation(g.x(i),g.y(i),420,77111)-.5f),g.y(i)+240*(variation(g.x(i),g.y(i),420,77112)-.5f),
                double(g.h[i])-g.soil[i]-g.fill[i]-g.raised(i)+60*(variation(g.x(i),g.y(i),310,77113)-.5f),true);
            double r0,g0,b0,r1,g1,b1;
            geology::reflectance(st,true,true,&r0,&g0,&b0);
            geology::reflectance(st,false,true,&r1,&g1,&b1);
            bare=blend(rgb(r0,g0,b0),rgb(r1,g1,b1),.4f*ramp(.6f,1.4f,c.slope[i]));
        }
        forest=blend(rgb(.029f,.041f,.029f),rgb(.017f,.033f,.025f),moist);
        base=bare*(f.w[Rock]+.92f*f.w[Scree])
            +herb*(f.w[Grass]+.62f*f.w[Shrub])+
            rgb(.156f,.138f,.111f)*f.w[Thin]+rgb(.059f,.074f,.047f)*f.w[Hollow]
            +blend(rgb(.066f,.093f,.044f),rgb(.166f,.158f,.132f),l.moss[i])*f.w[Channel];
    }
    if(g.dx==2){
        base=blend(base,rgb(.056f,.062f,.038f),.37f*l.moss[i]*(1-f.w[Snow]));
        // At resolved scales the crown itself supplies the upper layer.
        forest=blend(grass,rgb(.095f,.061f,.027f),sat(2*l.litter[i]));
    }
    base=base+forest*f.w[Forest];
    a.lit[i]=blend(stone,base*(1/fmaxf(.001f,1-f.w[Snow])),ramp(.0f,.12f,1-f.w[Snow]));
}
// Distant lighting is integrated over a world-space pixel footprint.
// Reuse the three retired solver planes only after export and evolution.
// Ray intersections always use the original, unfiltered surface.
__global__ void footprint(const __grid_constant__ Scene scene,Grid g,int offset){
    int i=offset+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M||i>=offset+62500)return;
    float u=(g.x(i)-scene.nearby.g.x0)*.5f,v=(g.y(i)-scene.nearby.g.y0)*.5f;
    g.base[i]=g.dx==2?scene.ground(u,v):float(g.h[i])+4*float(scene.flank.m.snow[i])+g.lake[i];
    float* m=g.dx==2?scene.nearby.m.margin:scene.flank.m.margin;
    float* light=g.dx==2?scene.nearby.c.shade:scene.flank.c.shade;
    g.damage[i]=g.dx>2?ramp(.021f,.23f,m[i]):ramp(-.003f,.13f,m[i]);
    g.strength[i]=light[i];
}
__global__ void filterFootprint(Grid g,float3* tmp,int radius,bool vertical,int offset){
    int i=offset+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M||i>=offset+62500)return;
    int x=i%N,y=i/N;
    V sum=rgb(0,0,0);
    for(int k=-radius;k<=radius;k++){
        int j=vertical?ix(x,y+k):ix(x+k,y);
        V v=vertical?tmp[j]:rgb(g.base[j],g.damage[j],g.strength[j]);
        sum=sum+v*float(radius+1-abs(k));
    }
    sum=sum*(1.f/((radius+1)*(radius+1)));
    if(!vertical)tmp[i]=sum;
    else {g.base[i]=sum.x;g.damage[i]=sum.y;g.strength[i]=sum.z;}
}
void integrate(Scene scene,Grid g,float3* tmp){
    float pixel=scene.eye.alt*scene.eye.lens/640;
    if(pixel<g.dx*.25f&&scene.eye.alt<10000)return;
    int r=max(1,min(55,int(1.48f*pixel/g.dx+.5f)));
    for(int i=0;i<M;i+=62500)footprint<<<245,B>>>(scene,g,i);
    if(g.dx>2&&pixel<.85f*g.dx)return;
    for(int k=0;k<2;k++)for(int i=0;i<M;i+=62500)
        filterFootprint<<<245,B>>>(g,tmp,r,k==1,i);
}
// The two high-altitude facet grids add back local relief after
// footprint integration on the two coarser solutions.
D float optical(const Scene& b,float x,float y,float pixel){
    if(b.eye.alt<10000){
        float a=b.local(x,y);
        float z=b.ground(x,y);
        return a>0?mixf(z,smoothField(b.nearby.g.base,x,y),a*ramp(.28f,1.08f,pixel)):z;
    }
    float2 m=b.belt(x,y);
    float2 t=b.coarse(x,y);
    float w=b.outside(m)*ramp(57,16,pixel);
    float z=b.level(b.far,t.x,t.y);
    if(w>0)z=mixf(z,smoothField(b.flank.g.base,m.x,m.y),w);
    return z;
}
// Use the interpolated surface normal at the ray hit. Reconstruct snow
// fraction from SWE, after interpolation, so it can taper into the soil.
__device__ __noinline__ V shadeHit(const Scene& b,float x,float y,Facets faces,Mantle mantle,Water w,V ray,float& height){
    float fine=b.local(x,y);
    float2 t=b.coarse(x,y);
    float u=t.x,v=t.y;
    float2 mid=b.belt(x,y);
    float wt=b.outside(mid);
    float pixel=b.eye.alt*b.eye.lens/640;
    bool high=b.eye.alt>=10000;
    if(high){
        wt*=ramp(57,16,pixel);
        fine=0;
    }
    float span=mixf(mixf(10.f,3.8f,wt),.32f+.27f*ramp(.15f,.64f,pixel),fine);
    span=fmaxf(span,.64f*pixel);
    float left,right,down,up,z;
    if(pixel>=.5f){
        left=optical(b,x-span,y,pixel);right=optical(b,x+span,y,pixel);
        down=optical(b,x,y-span,pixel);up=optical(b,x,y+span,pixel);z=optical(b,x,y,pixel);
    }else{
        left=b.ground(x-span,y);right=b.ground(x+span,y);
        down=b.ground(x,y-span);up=b.ground(x,y+span);z=b.ground(x,y);
    }
    V normal=norm(rgb(left-right,down-up,4*span));
    float bowl=(up+down+left+right-4*z)/(2*span);
    float sky=high?1.f:1-.52f*sat(bowl*.72f);
    float2 horizon=b.regional.at(u,v);
    if(wt>0)horizon=interpolateLight(horizon,b.mountain.at(mid.x,mid.y),wt);
    if(fine>0)horizon=interpolateLight(horizon,b.localSky.at(x,y),fine);
    if(high){
        return survey(b,x,y,normal,pixel,wt,sky,horizon,faces);
    }
    float sun=b.regional.beam(u,v);
    float snow=cellAverage(b.far.m.margin,u,v);
    if(wt>0&&fine<1){
        sun=mixf(sun,b.mountain.beam(mid.x,mid.y),wt);
        snow=mixf(snow,cellAverage(b.flank.m.margin,mid.x,mid.y),wt);
    }
    sun=mixf(sun,b.localSky.beam(x,y),fine);
    snow=mixf(snow,cellAverage(b.nearby.m.margin,x,y),fine);
    float canopy=fine*bilinear(b.nearby.l.shade,x,y);
    float cover=ramp(-.003f,.13f,snow);
    V albedo=blend(b.color(x,y,fine),rgb(.74f,.79f,.84f),cover);
    if(b.eye.alt<=1000&&fine>0){
        Grid g=b.nearby.g;
        V debris=rockDebris(g,x,y);
        // Rockfall from exposed sources travels farther than the
        // resolved two-size apron. Use the existing mantle transport
        // field to recover its population of isolated blocks.
        float boulders=bilinear(mantle.debris,x,y);
        float diameter=bilinear(mantle.size,x,y);
        float mantleDepth=bilinear(g.soil,x,y);
        // The pre-soil talus is not a veneer on top of mature turf.
        // Leave the actual channel, post-soil bars and bank solver alone.
        float exposedClasts=ramp(.12f+3*diameter,.015f+diameter,mantleDepth);
        float rest=1;
        if(g.framed()){
            // loose clasts rest only below the talus angle (Carson 1977:
            // 33-38 deg) or in a mantle; on a steeper bare face they are its source.
            float steep=hypotf(normal.x,normal.y)/fmaxf(.05f,normal.z);
            rest=fmaxf(ramp(.84f,.66f,steep),ramp(.05f,.25f,mantleDepth));
            exposedClasts*=rest;
        }
        boulders*=exposedClasts;
        debris.x*=exposedClasts;
        debris.z*=exposedClasts;
        float loose=boulders*ramp(.01f,.23f,mantleDepth);
        // Gross creep moves the same soil many times. Only exposed
        // rockfall lobes with a surviving coarse fraction read as scree.
        float coarse=ramp(.015f,.16f,diameter);
        float talusCover=coarse*boulders*ramp(.94f,.19f,mantleDepth);
        debris.x=fmaxf(debris.x,talusCover);
        debris.y=mixf(debris.y,sat(1.7f*diameter),loose*(1-debris.x));
        debris.x=fmaxf(debris.x,.81f*loose);
        float grade=hypotf(normal.x,normal.y)/fmaxf(.05f,normal.z);
        float bare=ramp(.52f,.91f,grade)*ramp(.19f,.015f,bilinear(g.soil,x,y));
        float mask=fine*(1-cover)*(1-.83f*cellAverage(g.stream.active,x,y));
        V bed=rockPatch(g,x,y)*(.63f-.23f*debris.z);
        V rubble=blend(rgb(.196f,.19f,.18f),rgb(.119f,.116f,.11f),debris.y);
        albedo=blend(albedo,blend(bed,rubble,debris.x),mask*fmaxf(bare,debris.x));
        if(b.eye.alt==1000){
            float2 uv=faces.pos(b,x,y);
            float a=uv.x,d=uv.y;
            float sx=faces.sample(faces.z,a+.53f,d)-faces.sample(faces.z,a-.53f,d);
            float sy=faces.sample(faces.z,a,d+.53f)-faces.sample(faces.z,a,d-.53f);
            V micro=norm(rgb(-sx,-sy,1.06f*faces.dx));
            float exposed=mask*(.68f+.23f*bare+.08f*debris.x);
            normal=norm(blend(normal,micro,exposed));
            float slot=ramp(1,8,faces.sample(faces.flow,a,d));
            float split=faces.sample(faces.ledge,a,d);
            float weathered=ramp(-.17f,.13f,split);
            float edge=ramp(.015f,.13f,fabsf(split));
            float steep=ramp(.51f,.98f,hypotf(micro.x,micro.y)/fmaxf(.1f,micro.z));
            albedo=blend(albedo,bed,mask*edge*steep);
            albedo=albedo*(1+exposed*(.39f*(weathered-.5f)-.22f*slot));
            sun=fminf(sun,mixf(1,faces.sample(faces.sun,a,d),.47f+.53f*bare));
        }
        if(b.eye.alt==1000){
            // Carry the B2 colony and fracture models up to this
            // footprint. Only the coarse tail resolves individual
            // intersections. The incident light is shared with the bed.
            float u=2*(x-500),v=2*(y-500);
            Mix* mix=b.nearby.l.land;
            float herbs=fraction(mix,x,y,Grass)+.64f*fraction(mix,x,y,Hollow)
                       +.28f*fraction(mix,x,y,Forest)*(1-canopy);
            float shrub=fraction(mix,x,y,Shrub);
            float mat=colonies(u,v,herbs,.72f,7243);
            float crown=colonies(u,v,shrub,1.22f,1309);
            // Germination spreads from seed colonies. A sheltered damp
            // hollow can maintain turf where the adjacent crest cannot.
            float wx=g.x0+2*x,wy=g.y0+2*y;
            float supply=bilinear(mantle.age,x,y);
            float shelter=variation(wx,wy,26,8271);
            float groups=variation(wx,wy,7.3f,41221);
            float supplyWet=cellAverage(w.wet,x,y);
            float2 uv=faces.pos(b,x,y);
            float relief=faces.sample(faces.ledge,uv.x,uv.y);
            float wet=ramp(.16f,.81f,supplyWet-1.6f*relief);
            float viable=sat(herbs+shrub)*ramp(.0f,.19f,mantleDepth);
            float seed=.45f*shelter+.35f*groups+.20f*variation(wx,wy,2.1f,88331);
            float trail=ramp(.01f,.65f,debris.z);
            float lifted=ramp(.036f,.15f,relief);
            trail=sat(trail+.59f*lifted*ramp(.17f,.54f,supplyWet));
            float patch=ramp(.27f,.72f,.91f*viable+.22f*wet+.09f*ramp(300,660,supply)
                             +1.24f*seed-.55f-.51f*trail)*ramp(.02f,.22f,viable);
            float leaf=sat(.79f*patch+.15f*mat+.23f*crown)*mask;
            V stem=blend(rgb(.136f,.115f,.066f),rgb(.041f,.058f,.034f),
                         sat(.17f+.42f*wet+.28f*crown+.3f*groups));
            V earth=blend(rgb(.169f,.145f,.108f),rgb(.093f,.088f,.071f),wet);
            albedo=blend(albedo,earth,mask*(1-bare)*(1-debris.x)*.58f);
            albedo=blend(albedo,stem,.82f*leaf);
            albedo=blend(albedo,rubble,.61f*sat(trail)*mask);
            // Frost sorting and wash expose the coarse tail of older
            // deposits where the younger mantle is thin or disturbed.
            float lag=ramp(.1f,2.4f,bilinear(b.far.g.fill,t.x,t.y))
                      *ramp(1.38f,.06f,mantleDepth)*ramp(.68f,.29f,groups);
            float slab=ramp(.16f,.018f,mantleDepth)*ramp(.26f,.58f,grade);
            float frost=ramp(.1f,-3.f,annual(bilinear(g.h,x,y)));
            float spall=slab*frost*ramp(.25f,.76f,.58f*groups+.42f*variation(wy,wx,2.1f,1518))*rest;
            float stones=sat(.49f*lag+.71f*trail+.41f*lifted+.95f*spall);
            float large=mask*(1-leaf)*sat(.80f*debris.x+.33f*boulders+stones);
            V tangent=norm(rgb(normal.z,0,-normal.x));
            V across=cross3(normal,tangent);
            Chip chip{0,1,1,normal,albedo};
            V p=rgb(2*(x-b.eye.x),2*(y-b.eye.y),height);
            V sunDir=solar(-3.65f);
            float load=large*fmaxf(ramp(.048f,.31f,diameter),stones);
            // The sparse upper tail remains in proximal aprons and
            // on jointed outcrops. Keep individual chip intersections.
            float blocks=sat(.23f*mask*bare*rest+.34f*load*ramp(.14f,.37f,diameter)+.13f*lag*large+.16f*mask*spall);
            if(blocks>.01f)gravel(chip,p,ray,normal,tangent,across,sunDir,2.38f,blocks,307611,bed,nullptr);
            if(load>.02f)gravel(chip,p,ray,normal,tangent,across,sunDir,1.26f,.58f*load,163221,bed,nullptr);
            if(load>.01f)gravel(chip,p,ray,normal,tangent,across,sunDir,.72f,load,305119,bed,nullptr);
            if(large>.025f)gravel(chip,p,ray,normal,tangent,across,sunDir,.32f,large,12435,bed,nullptr);
            if(chip.distance>0){
                height+=-ray.z*chip.distance;
                albedo=blend(bed,chip.dye,.75f);
                normal=chip.normal;
            }else{
                sun*=chip.shade;
                sky*=chip.ao;
            }
            albedo=blend(albedo,corridor(g,x,y,pixel,albedo),fine);
        }else normal=clastNormal(g,x,y,normal,debris,.68f*mask);
    }
    return light(albedo,normal,sun*(1-.65f*canopy),sky*(1-.49f*canopy),horizon);
}
__global__ void destination(Surface a,Mantle m,Water w,Key* best){
    CELL;
    int x=i%N,y=i/N;
    if(abs(x-500)>188||abs(y-500)>258||a.c.shade[i]==0||a.l.tree[i])return;
    Mix f=a.l.land[i];
    if(f.w[Snow]>.025f||f.w[Channel]>.3f)return;
    float diversity=0;
    for(int k=0;k<Types;k++){
        float p=0;
        for(int v=-4;v<=4;v+=2)for(int u=-4;u<=4;u+=2)p+=a.l.land[i+v*N+u].w[k];
        diversity+=sqrtf(p*.04f);
    }
    float reach=0;
    for(int v=-3;v<=3;v++)for(int u=-3;u<=3;u++){
        int j=i+u+N*v;
        int next=a.g.to[j];
        float drop=(a.g.h[j]-a.g.h[next])/(2*stepLength(j,next));
        float bank=ramp(.69f,.18f,drop)*ramp(.4f,.03f,a.g.lake[j]);
        reach=fmaxf(reach,(ramp(25,160,w.stream[j])+2.4f*bank*ramp(240,3700,w.stream[j]))
                          *ramp(.06f,.005f,a.m.snow[j])*ramp(16,4,float(u*u+v*v)));
    }
    float forest=0,rough=0;
    for(int v=-16;v<=16;v+=4)for(int u=-16;u<=16;u+=4){
        int j=i+u+N*v;
        if(a.g.lake[j]>.12f)return;
        forest+=a.l.land[j].w[Forest];
        rough+=ramp(.53f,.98f,a.c.slope[j]);
    }
    float score=diversity+1.34f*reach+(1.46f+2.35f*ramp(.36f,1,reach))*ramp(2190,2630,a.g.h[i])+.48f*ramp(.02f,.14f,m.size[i])+.36f*f.w[Scree]
             +.63f*ramp(.5f,6,forest)+.37f*ramp(4,17,rough)
             +.25f*a.l.moss[i]+.1f*sat(w.wet[i])-.2f*a.c.slope[i];
    atomicMax(best,(Key(__float_as_uint(score))<<32)+i);
}


// Convolve the optical thickness of the projected crown cells over a
// small footprint before Beer attenuation. Truncate at the frame edge.
D float transmission(Fragments f,int i,float alt){
    if(alt<50)return expf(-float(f.shadow[i])/2048.f);
    int r=alt<200?3:1;
    float tau=0,total=0;
    for(int y=-r;y<=r;y++)for(int x=-r;x<=r;x++){
        if(unsigned(i%W+x)>=W||unsigned(i/W+y)>=H)continue;
        float weight=float((r+1-abs(x))*(r+1-abs(y)));
        tau+=weight*f.shadow[i+x+W*y];
        total+=weight;
    }
    return expf(-tau/(total*2048));
}
__global__ void view(const __grid_constant__ Scene scene,Fragments f,Layer* ground,Mantle mantle,Water water,ws::png::Pixel* fb,int offset,int samples,Facets faces,unsigned* extent){
    int i=offset+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=PX||i>=offset+W*8)return;
    Eye a=scene.eye;
    V color=rgb(0,0,0);
    float shadow=a.alt<=1000?transmission(f,i,a.alt):1;
    for(int j=0;j<samples;j++)for(int k=0;k<samples;k++){
        V ray=a.dir(i%W+(j+.5f)/samples,i/W+(k+.5f)/samples);
        V p=a.origin();
        float h=0,x=0,y=0;
        float low=-2*a.alt,high=a.alt;
        #pragma unroll 1
        for(int n=0;n<22;n++){
            float distance=(h-a.alt)/ray.z;
            p=a.origin()+ray*distance;
            x=a.x+p.x*.5f;y=a.y+p.y*.5f;
            float next=scene.ground(x,y)-a.z;
            if(a.alt==1000){
                // Geometric differential retreat relative to adjacent
                // blocks. Suppress it under the resolved B2 ground.
                float2 uv=faces.pos(scene,x,y);
                next+=faces.sample(faces.ledge,uv.x,uv.y)*(1-scene.patch(x,y));
            }
            if(fabsf(next-h)<fmaxf(.00022f,.000009f*a.alt))break;
            if(next>h)low=h;else high=h;
            h=next>low&&next<high&&n<8?next:.5f*(low+high);
        }
        if(a.alt==10000){
            float2 uv=scene.belt(x,y);
            float reach=fmaxf(fabsf(uv.x-499.5f),fabsf(uv.y-499.5f));
            atomicMax(extent,__float_as_uint(reach));
        }
        V c=shadeHit(scene,x,y,faces,mantle,water,ray,h);
        if(a.alt<=1000){
            float floorDepth=(h-a.alt)/ray.z;
            if(a.alt<=100)c=closeGround(scene,ground,mantle,water,p,ray,c,floorDepth);
            c=c*(.49f+.51f*shadow);
            // A 4x4 bed shares the 2x2 projected vegetation samples.
            Key hit=f.top[(i/W*AA+k*AA/samples)*W*AA+i%W*AA+j*AA/samples];
            float depth=__uint_as_float(hit>>32);
            if(depth<floorDepth)c=unpackColor(hit);
        }
        color=color+atmosphere(c,a.z+h,a.alt-h,ray,a.alt,scene.far.g.lift!=nullptr);
    }
    fb[i]=tone(color*(1.f/(samples*samples)));
}
__global__ void anchor(const __grid_constant__ Scene b,float* z){
    *z=b.ground(b.eye.x,b.eye.y);
}
// Compare the very same surface points in both cameras. Height differences
// move the points in perspective even with a perfectly constant lens.
__global__ void landmarkScale(const __grid_constant__ Scene scene,Eye prev,float* ratios){
    int i=threadIdx.x;
    Eye eye=scene.eye;
    float angle=i*pi/32;
    V p[2];
    for(int k=0;k<2;k++){
        float r=(k?1:-1)*.12f*eye.alt;
        float x=r*cosf(angle),y=r*sinf(angle);
        p[k]=rgb(x,y,scene.ground(eye.x+x*.5f,eye.y+y*.5f)-eye.z);
    }
    V a=prev.project(p[1])-prev.project(p[0]);
    V b=eye.project(p[1])-eye.project(p[0]);
    ratios[i]=hypotf(b.x,b.y)/hypotf(a.x,a.y);
}
int destinationPoint(Surface nearby,Mantle m,Water w,Key* best){
    GPU(cudaMemset(best,0,sizeof(Key)));
    destination<<<G,B>>>(nearby,m,w,best);
    int target=int(copyBack(best,1)[0]);
    if(!target)throw runtime_error("no destination");
    return target;
}
// Lateral redistribution of near-surface moisture. Only the optical
// estimate changes. Keep the 60-day storage and discharge ledgers.
__global__ void rootWater(float* from,float* to,bool vertical){
    CELL;
    float sum=0,mass=0;
    for(int k=-10;k<=10;k++){
        float weight=expf(-.044f*k*k);
        sum+=weight*from[ix(i%N+(vertical?0:k),i/N+(vertical?k:0))];
        mass+=weight;
    }
    to[i]=sum/mass;
}
void shoot(Surface far,Surface nearby,Mantle m,Water w,Grove grove,int target,Flanks flanks,Flanks upper){
    Eye eye{float(target%N),float(target/N),float(copyBack(nearby.g.h+target,1)[0])};
    printf("destination %d %d %.3f\n",target%N,target/N,eye.z);
    ofstream(dir+"eye.txt")<<target%N<<" "<<target/N;
    auto fb=device<ws::png::Pixel>(PX);
    Fragments f;
    Layer* ground=device<Layer>();
    float *micro=device<float>(),*depth=device<float>();
    auto threads=device<float4>(4096);
    auto adjusted=device<float4>(4096);
    fitThread<<<16,256>>>(nearby.g,w,eye,threads);
    for(int k=0;k<6;k++){
        bendThread<<<16,256>>>(nearby.g,eye,threads,adjusted);
        swap(threads,adjusted);
    }
    for(int start=0;start<M;start+=31250)
        columnStack<<<123,B>>>(nearby,m,w,eye,ground,micro,depth,threads,start);
    dump("b2delta",micro);dump("b2depth",depth);
    auto height=device<float>(1);
    double horizonStart=stamp();
    for(Grid* grid:{&flanks.g,&upper.g,&far.g})grid->bareBed=device<float>();
    for(Grid grid:{nearby.g,flanks.g,upper.g,far.g})
        frozenSurface<<<G,B>>>(grid,far.g);
    Horizon regional=illumination(far.g,far.c,far.m,far);
    Horizon mountain=illumination(flanks.g,flanks.c,flanks.m,far);
    Horizon upland=illumination(upper.g,upper.c,upper.m,far);
    Horizon localSky=illumination(nearby.g,nearby.c,nearby.m,far);
    printf("shared sky + one bounce %.4f s\n",stamp()-horizonStart);
    Scene surface{far,nearby,eye,micro,depth,flanks,regional,mountain,localSky};
    Scene highScene=surface;highScene.flank=upper;highScene.mountain=upland;
    anchor<<<1,1>>>(surface,height);
    eye.z=copyBack(height,1)[0];
    printf("surface anchor %.3f %.3f %.4f m\n",nearby.g.x0+eye.x*2,nearby.g.y0+eye.y*2,eye.z);
    dump("b2stack",ground);
    auto blocks=device<float4>(470*470);
    blockSample<<<(470*470+B-1)/B,B>>>(ground,blocks);
    dump("blocks",blocks,470*470);
    auto scratch=device<float3>();
    Water roots=w;
    roots.wet=device<float>();
    rootWater<<<G,B>>>(w.wet,(float*)scratch,false);
    rootWater<<<G,B>>>((float*)scratch,roots.wet,true);
    auto ratios=device<float>(32);auto extent=device<unsigned>(1);
    double exposureStart=stamp();
    FaceWork faceWork;
    highScene.eye.alt=100000;
    Facets faces=expose(highScene,faceWork,2816,1664,25,grove.forms);
    printf("shared facets %.4f s\n",stamp()-exposureStart);
    for(int alt:{100000,30000,10000,1000,100,10,1}){
        Eye prev=eye;
        eye=camera(eye,alt);
        if(prev.alt>0){
            float width=.4f*alt;
            printf("projection %.0f to %d m: %.4f -> %.4f px, %.6fx\n",prev.alt,alt,
                   projectedSpan(prev,width),projectedSpan(eye,width),projectedSpan(eye,width)/projectedSpan(prev,width));
            surface.eye=eye;
            landmarkScale<<<1,32>>>(surface,prev,ratios);
            auto scales=copyBack(ratios,32);
            sort(scales.begin(),scales.end());
            printf("terrain %.0f to %d m: min %.5f median %.5f max %.5f\n",prev.alt,alt,
                   scales.front(),(scales[15]+scales[16])*.5f,scales.back());
        }
        double t=stamp();
        Scene scene=alt>=30000?highScene:surface;scene.eye=eye;
        // Reuse the same buffers in decreasing order of area.
        if(alt==30000||alt==10000||alt==1000){
            float pitch=alt==30000?10.5f:alt==10000?4.f:.60f;
            faces=expose(scene,faceWork,2048,1280,pitch,grove.forms,&faces,roots.wet);
            printf("shared %.1fm facets %.4f s (included in frame)\n",pitch,stamp()-t);
        }
        develop<<<G,B>>>(far,w);develop<<<G,B>>>(nearby,w);
        if(alt<10000)integrate(scene,nearby.g,scratch);
        integrate(scene,scene.flank.g,scratch);
        drawTrees(scene,f,grove);
        drawHerbs(scene,ground,f);
        int lines=alt>=10&&alt<=1000?2:8;
        for(int row=0;row<H;row+=lines){
            if(row%120==0)check();
            view<<<W*lines/B,B>>>(scene,f,ground,m,alt==1000?roots:w,fb,W*row,alt>=10000?3:alt>=10?4:2,faces,extent);
        }
        double ms=1000*(stamp()-t);
        if(alt==10000){
            float r=copyBack(reinterpret_cast<float*>(extent),1)[0];
            printf("10 km maximum refined coordinate %.3f cells from centre, full weight to 424\n",r);
            if(r>424)throw runtime_error("10km footprint outside refinement");
        }
        auto pixels=copyBack(fb,PX);
        auto png=ws::png::encode(W,H,pixels);
        ofstream file("out/"+to_string(alt)+"m.png",ios::binary);
        if(!file.write((char*)png.data(),png.size()))throw runtime_error("frame write");
        printf("shared %dm %.3f ms\n",alt,ms);
    }
}
