#pragma once
#include "view/png.h"
// One perspective camera, local metres about the destination. Each view is
// traced from the resident fields, with the same southward optical axis.
constexpr int W=1280,H=720,PX=W*H;
using V=float3;
D V rgb(float x,float y,float z){return make_float3(x,y,z);}
D V operator+(V a,V b){return rgb(a.x+b.x,a.y+b.y,a.z+b.z);}
D V operator-(V a,V b){return rgb(a.x-b.x,a.y-b.y,a.z-b.z);}
D V operator*(V a,V b){return rgb(a.x*b.x,a.y*b.y,a.z*b.z);}
D V operator*(V a,float b){return rgb(a.x*b,a.y*b,a.z*b);}
D float dot3(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D V norm(V a){return a*rsqrtf(fmaxf(1e-10f,dot3(a,a)));}
D V blend(V a,V b,float u){return a+(b-a)*u;}
D V rockColor(int k){
    return k==2?rgb(.228f,.226f,.222f):k==1?rgb(.177f,.169f,.161f):rgb(.105f,.109f,.114f);
}
struct Horizon {
    float *sky,*bounce,*clearance;
    D float beam(float x,float y)const{
        return ramp(-.005f,.005f,smoothField(clearance,x,y));
    }
    D float2 at(float x,float y)const{
        return make_float2(bilinear(sky,x,y),bilinear(bounce,x,y));
    }
};
D float2 interpolateLight(float2 a,float2 b,float w){
    return make_float2(mixf(a.x,b.x,w),mixf(a.y,b.y,w));
}
D V light(V base,V n,float direct,float ambient,float2 horizon){
    V s=solar(-3.65f);
    float incidence=sat(dot3(n,s));
    V beam=rgb(1.53f,1.31f,1.06f);
    V sky=rgb(.145f,.238f,.405f)*horizon.x;
    return base*(beam*(direct*incidence)+(sky+beam*horizon.y)*ambient);
}
// Filter a cell-average snow budget with a positive, unit-sum cubic
// footprint. Unlike interpolating a snow/no-snow bit this locates melt-out
// inside a cell and cannot generate new extrema at the snow line.
template<class T> D T spline(T a,T b,T c,T d,float t){
    float s=1-t;
    return (a*(s*s*s)+b*(4-6*t*t+3*t*t*t)+c*(4-6*s*s+3*s*s*s)+d*(t*t*t))*(1.f/6);
}
template<class T> D T cellAverage(T* p,float x,float y){
    int u=floorf(x),v=floorf(y);
    T row[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        int j=v+k-1;
        row[k]=spline(p[ix(u-1,j)],p[ix(u,j)],p[ix(u+1,j)],p[ix(u+2,j)],x-u);
    }
    return spline(row[0],row[1],row[2],row[3],y-v);
}
struct Eye {
    float x,y,z,alt,lens; // x, y are child indices
    float tilt=.215f;
    D float3 dir(float px,float py)const{
        float v=(360-py)*lens/640;
        return rgb((640-px)*lens*sqrtf(1+tilt*tilt)/640,-tilt-v,-1+tilt*v);
    }
    HD V origin()const{return make_float3(0,alt*tilt,alt);}
    HD V project(V p)const{
        V o=origin(),u=make_float3(o.x-p.x,o.y-p.y,p.z-o.z);
        float z=(u.y*tilt-u.z)/(1+tilt*tilt);
        return make_float3(640+640*u.x/(lens*z*sqrtf(1+tilt*tilt)),
                   360-640*(u.y+u.z*tilt)/(lens*z*(1+tilt*tilt)),z);
    }
};
inline Eye camera(Eye eye,int alt){
    eye.alt=alt;
    eye.lens=alt>=10000?.315f:alt==1000?.365f:alt==100?.395f:.78f;
    eye.tilt=alt==1000?.19f:alt==100?.37f:alt<=10?.25f:.215f;
    return eye;
}
inline float projectedSpan(Eye eye,float width){
    return eye.project(make_float3(-width*.5f,0,0)).x-eye.project(make_float3(width*.5f,0,0)).x;
}
struct Scene {
    Surface far,nearby;
    Eye eye;
    float *micro,*depth;
    Flanks flank;
    Horizon regional,mountain,localSky;
    D float2 belt(float x,float y)const{
        return make_float2((nearby.g.x0+2*x-flank.g.x0)/flank.g.dx,(nearby.g.y0+2*y-flank.g.y0)/flank.g.dx);
    }
    D float outside(float2 t)const{
        if(eye.alt>=100000)return 0;
        float u=fabsf(t.x-499.5f),v=fabsf(t.y-499.5f);
        return ramp(498,424,u)*ramp(498,424,v);
    }
    D float2 coarse(float x,float y)const{
        Grid g=nearby.g;
        return make_float2((g.x0+2*x)*.01f,(g.y0+2*y)*.01f);
    }
    D float local(float x,float y)const{
        float u=fabsf(x-499.5f),v=fabsf(y-499.5f);
        float u2=u*u,v2=v*v;
        return ramp(496,407,sqrtf(sqrtf(u2*u2+v2*v2)));
    }
    // Both terrain and optical depth are evaluated in world coordinates.
    D float patch(float x,float y)const{
        return ramp(495,455,20*fmaxf(fabsf(x-eye.x),fabsf(y-eye.y)));
    }
    D float detail(float* p,float x,float y)const{
        float w=patch(x,y);
        return w>0?w*smoothField(p,499.5f+20*(x-eye.x),499.5f+20*(y-eye.y)):0;
    }
    D float level(Surface a,float x,float y)const{
        return smoothField(a.g.h,x,y)+4.f*fmaxf(0,cellAverage(a.m.margin,x,y))
              +fmaxf(0,smoothField(a.g.lake,x,y));
    }
    // Evaluate the margin at the ray position, before either surface
    // is clipped. Interpolation after clipping rounds off the snout.
    D float iceAt(float2 t,float2 mid,float weight,float& bed)const{
        bed=smoothField(far.g.bareBed,t.x,t.y);
        if(weight>0)bed=mixf(bed,smoothField(flank.g.bareBed,mid.x,mid.y),weight);
        return interceptIce(far.g,t.x,t.y,bed);
    }
    // Finite fractures terminate within the bed. The strike families
    // have separate intercepts, dips, lengths and opening widths.
    D float joint(float across,float along,int id)const{
        int k=int(floorf(across));
        float u=across-k;
        unsigned seed=hash32(k^id);
        float a=.16f+.68f*rnd(seed);
        float aperture=.06f+.14f*rnd(seed+1);
        float length=1.6f+6*rnd(seed+2);
        float t=along/length+5*rnd(seed+3);
        t-=floorf(t);
        float mid=a+(.6f-t)*(.46f*rnd(seed+4)-.23f);
        return ramp(aperture,0,fabsf(u-mid))*ramp(.42f,.18f,fabsf(t-.5f));
    }
    // Exposed bench edges and recessed cross-joints on the 2 m surface.
    // Their amplitude goes to zero under mobile soil and snow.
    D float faces(float x,float y,float h)const{
        float s=bilinear(nearby.c.slope,x,y);
        float cover=bilinear(nearby.g.soil,x,y)+4*bilinear(nearby.m.snow,x,y);
        float open=ramp(.6f,1.08f,s)*ramp(.12f,.004f,cover);
        if(open==0)return 0;
        float wx=nearby.g.x0+2*x,wy=nearby.g.y0+2*y;
        Bed b=nearby.g.framed()?layeredAt(nearby.g,wx,wy,h):section(wx,wy,h,nearby.g.contacts);
        float j=jointSpacing(b);
        float bed=b.depth/(4.7f*j);
        float phase=bed-floorf(bed);
        float seam=(wx+.43f*wy+.21f*h)/(3*spacing(b.unit));
        float split=(wy-.6f*wx+.12f*h)/(5*spacing(b.unit));
        float cleft=joint(seam,split,103)+joint(split,seam,235);
        float bench=b.unit==2?cleft*(ramp(.4f,.6f,phase)-phase)*.085f:0;
        // ledges along the member's planes (bands, sheets, bedding) on every
        // exposed hard face, ~.3 joint spacings high every 4.7 (OURS amplitude).
        if(nearby.g.framed()&&b.unit==2)bench=(ramp(.4f,.6f,phase)-phase)*(.30f+.06f*cleft);
        return open*j*(bench-.058f*cleft);
    }
    __device__ __noinline__ float ground(float x,float y)const{
        float fine=local(x,y);
        float z=fine>0?level(nearby,x,y)+detail(micro,x,y):0;
        if(fine>0)z+=faces(x,y,z);
        if(fine>=1)return z;
        float2 t=coarse(x,y);
        float coarseZ=level(far,t.x,t.y);
        float2 mid=belt(x,y);
        float weight=outside(mid);
        if(eye.alt>=10000&&bilinear(far.g.ice,t.x,t.y)>0){
            float bed;
            float ice=iceAt(t,mid,weight,bed);
            float pack=cellAverage(far.m.margin,t.x,t.y);
            if(weight>0)pack=mixf(pack,cellAverage(flank.m.margin,mid.x,mid.y),weight);
            return bed+ice+4*fmaxf(0,pack);
        }
        if(weight>0){
            float a=mid.x,b=mid.y;
            float bed=smoothField(flank.g.h,a,b);
            // Both nests share the B0 bed datum on the 2 km rim. Bound
            // the 10 m residual by distance to it, retaining fine weather.
            float dist=fabsf(fmaxf(fabsf(x-499.5f),fabsf(y-499.5f))-499.5f);
            if(dist<200){
                float datum=smoothField(far.g.h,t.x,t.y);
                float limit=dist*.48f*ramp(2,42,dist);
                bed=datum+fminf(limit,fmaxf(-limit,bed-datum));
            }
            float m=bed+4*fmaxf(0,cellAverage(flank.m.margin,a,b))
                    +fmaxf(0,bilinear(flank.g.lake,a,b));
            coarseZ=mixf(coarseZ,m,weight);
        }
        return mixf(coarseZ,z,fine);
    }
    D V color(float x,float y,float fine)const{
        if(fine>=1)return cellAverage(nearby.lit,x,y);
        float2 t=coarse(x,y);V b=cellAverage(far.lit,t.x,t.y);
        return fine?blend(b,cellAverage(nearby.lit,x,y),fine):b;
    }
};
// Optical depth through two exponential density profiles, integrated
// vertically then corrected for viewing direction. Clear sky approximation.
D V atmosphere(V c,float z,float dz,V ray,float alt,bool given=false){
    float secant=sqrtf(dot3(ray,ray))/-ray.z;
    float r=expf(-z/8000)*(1-expf(-dz/8000))*secant;
    float a=expf(-z/1650)*(1-expf(-dz/1650))*secant;
    V gas=rgb(.061f,.126f,.29f)*r,haze=rgb(.165f,.141f,.121f)*a;
    V tau=gas+haze;
    V tr=rgb(expf(-tau.x),expf(-tau.y),expf(-tau.z));
    V source=rgb(.18f,.25f,.37f);
    if(alt>1000){
        // Above the local diffuse layer, resolve the solar angle of
        // single scattering (Rayleigh and Henyey-Greenstein).
        float mu=dot3(norm(ray),solar(-3.65f)),g=.72f;
        float pr=.75f*(1+mu*mu);
        float pm=(1-g*g)*powf(1+g*g-2*g*mu,-1.5f);
        V weight=(gas*pr+haze*pm)*rgb(1/tau.x,1/tau.y,1/tau.z);
        V scatter=weight*rgb(1.53f,1.31f,1.06f)*(1/(4*pi));
        // c is in units of the beam irradiance (light(): a Lambertian ground of
        // albedo a returns a*E = pi times its radiance), so the air must carry pi times
        // its radiance too: beam*p/4, not beam*p/(4 pi). Multiple scattering (~+20 %
        // for tau ~.15) is still left out.
        if(given)scatter=scatter*pi;
        source=blend(source,scatter,ramp(1000,9000,alt));
    }
    return c*tr+source*(rgb(1,1,1)-tr);
}
D unsigned char developChannel(float x){
    x=fmaxf(0,x);
    float y=(x*(2.51f*x+.03f))/(x*(2.43f*x+.59f)+.14f);
    return (unsigned char)(255*powf(sat(y),1/2.2f)+.5f);
}
D ws::png::Pixel tone(V c){
    c=c*1.14f;
    return {developChannel(c.x),developChannel(c.y),developChannel(c.z)};
}
constexpr int AA=2;
struct Fragments {
    Key *top=device<Key>(PX*AA*AA);
    unsigned *shadow=device<unsigned>(PX);
    int *roots=device<int>(),*count=device<int>(1);
};
D unsigned packColor(V c){
    return unsigned(sat(c.x)*1023+.5f)|(unsigned(sat(c.y)*1023+.5f)<<10)|(unsigned(sat(c.z)*1023+.5f)<<20);
}
D V unpackColor(Key word){
    return rgb(word&1023,(word>>10)&1023,(word>>20)&1023)*(1.f/1023);
}
D void put(Fragments f,int x,int y,float z,unsigned c){
    if(unsigned(x)>=W*AA||unsigned(y)>=H*AA||z<.02f)return;
    atomicMin(f.top+x+W*AA*y,(Key(__float_as_uint(z))<<32)|c);
}
struct Layer {
    float bed,block,pebble,grit,sand,humus,litter,snow;
    float moss,herb,shrub,wet,water,exposed,shade,unit;
};
D unsigned grainKey(int x,int y,unsigned seed){
    return hash32(unsigned(x)*0xd168aaadu^unsigned(y)*0xaf723597u^seed);
}
void drawTrees(Scene,Fragments,Grove);
void drawHerbs(Scene,Layer*,Fragments);
