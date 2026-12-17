// Positive elevations in metres, time in years. x east, y north.
#pragma once
#include <vector>
#include <algorithm>
#include <fstream>
#include <cuda_runtime.h>
#include <chrono>
#include <string>
#include <stdexcept>
using namespace std;
using Key=unsigned long long;
#ifdef COLUMN_CROP
constexpr int N=400;
static __device__ __constant__ float radiusCells;
#else
constexpr int N=1000;
#endif
constexpr int M=N*N,B=256,G=(M+B-1)/B;
constexpr float pi=3.14159265f;
const string dir="work/";
#define D __device__ inline
#define HD __host__ __device__ inline
#include "physical.cuh"
#include "geology.h"
#define CELL int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=M)return
#define GPU(call) do {cudaError_t err=(call);if(err!=cudaSuccess)throw runtime_error(string(#call)+" "+cudaGetErrorString(err));}while(0)
void check();
inline size_t reserved=0;
template<class T> T* device(size_t count=M){
    reserved+=count*sizeof(T);
    if(reserved>990000000)throw runtime_error("GPU budget");
    T* p;GPU(cudaMalloc(&p,count*sizeof(T)));GPU(cudaMemset(p,0,count*sizeof(T)));return p;
}
template<class T> vector<T> copyBack(T* p,int n=M){
    vector<T> v(n);GPU(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;
}
template<class T> void dump(string name,T* p,int count=M){
    ofstream out(dir+name+".bin",ios::binary);
    for(int start=0;start<count;start+=16384){
        auto v=copyBack(p+start,min(count-start,16384));
        if(!out.write((char*)v.data(),v.size()*sizeof(T)))throw runtime_error(name);
    }
}
inline double stamp(){
    GPU(cudaGetLastError());GPU(cudaDeviceSynchronize());check();
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
HD bool edge(int i){
#if defined(COLUMN_CROP) && defined(__CUDA_ARCH__)
    float x=i%N-(N-1)*.5f,y=i/N-(N-1)*.5f;
    return x*x+y*y>=radiusCells*radiusCells;
#endif
    return i<N||i>=M-N||i%N==0||i%N==N-1;}
HD int ix(int x,int y){return min(N-1,max(0,x))+N*min(N-1,max(0,y));}
D int east(int k){return k<4?(k==0)-(k==1):(k&1?1:-1);}
D int north(int k){return k<4?(k==2)-(k==3):(k&2?1:-1);}
D int nb(int i,int k){return ix(i%N+east(k),i/N+north(k));}
D float len(int k){return k<4?1.f:1.41421356f;}
D float stepLength(int i,int j){return abs(i-j)==1||abs(i-j)==N?1.f:1.41421356f;}
HD unsigned hash32(unsigned x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
HD float rnd(unsigned x){return (hash32(x)>>8)*(1.f/16777216);}
D float sat(float x){return fminf(1,fmaxf(0,x));}
D float ramp(float a,float b,float x){float u=sat((x-a)/(b-a));return u*u*(3-2*u);}
D float mixf(float a,float b,float t){return a+t*(b-a);}
template<class T> D float bilinear(T* p,float x,float y){
    int u=floorf(x),v=floorf(y);
    return mixf(mixf(p[ix(u,v)],p[ix(u+1,v)],x-u),
                mixf(p[ix(u,v+1)],p[ix(u+1,v+1)],x-u),y-v);
}
D float cubic(float a,float b,float c,float d,float t){
    return b+.5f*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(3*(b-c)+d-a)));
}
template<class T> D float smoothField(T* p,float x,float y){
    int u=floorf(x),v=floorf(y);
    float r[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        int j=v+k-1;
        r[k]=cubic(p[ix(u-1,j)],p[ix(u,j)],p[ix(u+1,j)],p[ix(u+2,j)],x-u);
    }
    return cubic(r[0],r[1],r[2],r[3],y-v);
}
template<class T> void restore(string name,T* p){
    vector<T> v(16384);
    ifstream in(dir+name+".bin",ios::binary);
    for(int start=0;start<M;start+=16384){
        size_t bytes=min(16384,M-start)*sizeof(T);
        if(!in.read((char*)v.data(),bytes))throw runtime_error(name);
        GPU(cudaMemcpy(p+start,v.data(),bytes,cudaMemcpyHostToDevice));
    }
}
enum Process : unsigned {
    Routing=1, Inherited=2, Blocks=4, Fabric=8, Slides=16, Ice=32, Rain=64,
    Valleys=128, Smooth=256, NoThreshold=512, Uniform=1024, NoCapture=2048,
    Faulted=4096, CompositeRock=8192, Early=16384, NoCreep=32768,
    Bedload=65536, Late=131072, Migration=262144, Scarps=524288,
    Banks=1048576, Outwash=2097152, Cycles=4194304, Confined=8388608,
    Shears=16777216, Intermittent=33554432, Segments=67108864,
    SoftLimit=134217728, FixedSweeps=268435456, SupplyBound=536870912, Slip=1073741824, Packages=2147483648u
};
constexpr unsigned rangeRules=Routing|Fabric|CompositeRock|Scarps|Slides|
    Rain|Ice|Valleys|Late|Banks|Outwash|Confined|Shears|Intermittent|Segments|SoftLimit|SupplyBound|Slip|Packages;
// Endpoints in grid coordinates. Widths and elevations in metres.
struct ThreadPoint {float x,y,z,width,apron,load,bankDepth;};
struct Reach {ThreadPoint a,b;};
constexpr int bins=250;
struct Watercourse {
    int *offset=nullptr,*index=nullptr;
    Reach* channel=nullptr;
    float *active=nullptr;
};
enum LandProcess : unsigned {
    Contacts=1,OldBlocks=2,Mantled=4,ChannelHeads=8,Permeable=16,Composite=32,
    Subgrid=4096,NoSmallFolds=8192,DryRock=16384,NoShortFold=32768,
    NoMiddleFold=65536,NoWear=131072,Planar=262144,MassStrength=524288,
    Mobile=1048576,Crest=2097152,
    Radial=4194304,Continuum=8388608,FaceRock=67108864,Support=268435456
};
constexpr unsigned landProcesses=Contacts|Mantled|Composite|NoSmallFolds;
constexpr unsigned parentProcesses=landProcesses|OldBlocks|Mobile|Subgrid|
    Radial|Continuum|FaceRock|Support;
// Paired experiments. These bits apply to the nests alone.
enum NestTrial : unsigned { NoJoints=64, SplitFlow=128, NoRelease=256, NoApron=512,
                            LegacyTraces=1024, Plain=2048 };
struct Grid {
    unsigned processes=landProcesses;
    float cold=0;
    Watercourse stream;
    float2* talus=nullptr;
    float *scar=nullptr,*gully=nullptr;
    void slopeFields(){
        talus=device<float2>();scar=device<float>();gully=device<float>();
    }
    void saveSlopes(string tag){
        dump(tag+"talus",talus);dump(tag+"scar",scar);dump(tag+"gully",gully);
    }
    void restoreSlopes(string tag){
        restore(tag+"talus",talus);restore(tag+"scar",scar);restore(tag+"gully",gully);
    }
    unsigned rules=0;
    float *resistance=nullptr,*runoff=nullptr,*ice=nullptr;
    float *inletHead=nullptr;
    float *iceX=nullptr,*iceY=nullptr,*strain=nullptr;
    float *iceTop=nullptr,*bareBed=nullptr;
    float firnLine=0;
    const float* contacts=nullptr;
    // Rock at each parent cell from the mesh solver (mode "given"). Null elsewhere.
    const int* given=nullptr;
    // Mode "given": rock uplift since the solver's start = this grid's rise. Null elsewhere.
    const double* frame=nullptr;
    const float* lift=nullptr; // the same for the drawing: every 4th cell (2nd at 100 m), single precision
    HD bool framed()const{return frame||lift;}
    HD int stride()const{return dx<100?4:2;}
    D double raised(int i)const;
    D double raisedAt(float x,float y)const;
    float band=1.12f;                               // how far from the treeline climate the camera may stand, deg C
    float site=2460;                                // lowest stream for the camera site, metres
    D bool has(unsigned mask)const{return (rules&mask)!=0;}
    float dx,x0,y0;
#ifdef COLUMN_CROP
    float cosine=1,sine=0;
    HD bool parent()const{return true;}
    HD float x(int i)const{return x0+dx*((i%N-199.5f)*cosine-(i/N-199.5f)*sine);}
    HD float y(int i)const{return y0+dx*((i%N-199.5f)*sine+(i/N-199.5f)*cosine);}
#else
    HD bool parent()const{return dx==100;}
    HD float x(int i)const{return x0+dx*(i%N);}
    HD float y(int i)const{return y0+dx*(i/N);}
#endif
    double *h=device<double>(),*soil=device<double>(),*rise=device<double>(),*cut=device<double>(),*exported=device<double>();
    double *fill=device<double>();
    float *strength=device<float>(),*damage=device<float>(),*u=device<float>(),*lake=device<float>(),*base=device<float>();
    int *rock=device<int>(),*to=device<int>(),*area=device<int>(),*feed=device<int>();
    Grid(float d,float x,float y):dx(d),x0(x),y0(y){if(dx<100)processes|=ChannelHeads;}
    void save(string tag){
        dump(tag+"fill",fill);dump(tag+"rise",rise);dump(tag+"h",h);dump(tag+"soil",soil);dump(tag+"cut",cut);dump(tag+"export",exported);
        dump(tag+"u",u);dump(tag+"lake",lake);dump(tag+"base",base);dump(tag+"unit",rock);
        dump(tag+"to",to);dump(tag+"area",area);dump(tag+"feed",feed);
    }
};
// Absolute top of the parent glacier above a child bed. Use the
// same interpolant for weather, transport and the ray intersection.
D float interceptIce(Grid parent,float x,float y,float bed){
    if(bilinear(parent.ice,x,y)<=0)return 0;
    return fmaxf(0,smoothField(parent.iceTop,x,y)-bed);
}
D float iceDepth(Grid g,Grid parent,int i){
    if(g.parent())return fmaxf(0,parent.iceTop[i]-float(g.h[i]));
    return interceptIce(parent,.01f*g.x(i),.01f*g.y(i),g.h[i]);
}
struct Work {
    Key *level=device<Key>();
    int *tag=device<int>(),*counts=device<int>(8192);
    int *a=device<int>(),*b=device<int>(),*c=device<int>(),*d=device<int>();
    double2 *p=device<double2>(),*q=device<double2>();
    double *dh=device<double>(),*ds=device<double>();
};
// Slow the local geological clock through a collar. The parent supplies
// the datum AND the incoming gradient. Transfer mobility depends on the
// donor at both ends, so the collar cannot create hillslope material.
D float collar(int i){
    int x=i%N,y=i/N;
    return ramp(4,104,min(min(x,999-x),min(y,999-y)));
}
// Finite curved thrust traces. Along-strike elliptical slip envelope,
// rapid footwall taper, broad hanging-wall uplift. Overlap transfers
// shortening between segments without a cross-cutting infinite belt.
D float arc(float x,float y,float x0,float y0,float rake,float bend,float halfLen,float width){
    float t=(y-y0)/halfLen;
    if(fabsf(t)>=1)return 0;
    float d=(x-x0-rake*(y-y0)-bend*t*t)/width;
    return (1-t*t)*expf(-d*d*(d>0?1.1f:3.6f));
}
D float uplift(float x,float y){
    x*=.001f;y*=.001f;
    float shortening=.68f*arc(x,y,58,18,-.34f,-8,27,19)
                    +.71f*arc(x,y,43,47,-.15f,11,30,18)
                    +.65f*arc(x,y,36,79,.24f,6,26,17)
                    +.47f*arc(x,y,66,59,-.41f,-5,32,14)
                    +.31f*arc(x,y,27,33,.36f,-6,23,11);
    float core=expf(-((x-49)*(x-49)+.55f*(y-54)*(y-54))/1570);
    return .00083f*(.081f+.32f*core+.83f*shortening);
}
// Folded stratigraphic coordinate in metres. Successive packages have
// different depositional durations and lens thicknesses. The keyed draws
// belong to a bed everywhere, never to a surface point.
D float stratZ(float x,float y,float z,unsigned flags=NoSmallFolds){
    float a=x+.32f*y+1900*sinf(.00016f*y);
    float b=.00073f*a+.6f*sinf(.00028f*y);
    return z+.16f*x-.065f*y-360*cosf(b)-((flags&(NoSmallFolds|NoMiddleFold))?0:54)*cosf(.0048f*a+.002f*y+2*sinf(b))
         -((flags&(NoSmallFolds|NoShortFold))?0:9)*sinf(.021f*x-.014f*y+1.6f*sinf(.017f*y+.004f*x));
}
struct Bed { int unit; float thickness,depth; };
D Bed section(float x,float y,float z,const float* contacts,bool regional=false,unsigned flags=NoSmallFolds){
    float a=stratZ(x,y,z,flags);
    int id;
    float start,end;
    if(contacts){
        int lo=0,hi=1024;
        for(int k=0;k<10;k++){
            int mid=(lo+hi)/2;
            if(contacts[mid]<=a)lo=mid;
            else hi=mid;
        }
        id=lo;start=contacts[lo];end=contacts[hi];
    }else{
        id=int(floorf(a/83));
        start=83*id+53*rnd(id^5933);
        if(start>a){--id;start=83*id+53*rnd(id^5933);}
        end=83*(id+1)+53*rnd((id+1)^5933);
    }
    float span=end-start;
    if(contacts&&!regional){
        // The parent carries a bulk erodibility for the package. Of its
        // individual members only a few cemented beds remain continuous
        // at outcrop. Others weather to the same mobile matrix.
        float u=rnd(id^4860);
        float d=a-start;
        if(u<.23f)return {0,span,d};
        if(u<.77f)return {1,span,d};
        float cement=rnd(id^519);
        float wedge=.5f+.5f*cosf(.0017f*x+.0034f*y+id*4.77f);
        float resistant=span*(.14f+.74f*cement)*(.54f+.46f*wedge);
        if(d<resistant)return {2,resistant,d};
        return {1,span-resistant,d-resistant};
    }
    float lens=.5f+.5f*sinf(.008f*x+.005f*y+id*2.71f);
    float hard=span*(.044f+(.065f+.39f*rnd(id^215))*lens);
    float soft=(span-hard)*(.25f+.54f*rnd(id^998));
    float d=a-start;
    if(d<hard)return {2,hard,d};
    if(d<hard+soft)return {0,soft,d-hard};
    return {1,span-hard-soft,d-hard-soft};
}
D double Grid::raisedAt(float x,float y)const{
    if(!lift)return bilinear(frame,x,y);
    int s=stride(),n=N/s;
    float u=fminf(n-1.001f,fmaxf(0,x/s)),v=fminf(n-1.001f,fmaxf(0,y/s));
    int a=int(u),b=int(v);const float* p=lift+a+b*n;
    return mixf(mixf(p[0],p[1],u-a),mixf(p[n],p[n+1],u-a),v-b);
}
D double Grid::raised(int i)const{return lift?raisedAt(i%N,i/N):frame[i];}
// Mode "given": geology.h is the rock of the solver and of every grid. The
// rock at height z started at z-frame (geology.h, FRAME).
D Bed layered(Grid g,int i,float z,bool regional){
    geology::Stratum s=geology::rock(g.x(i),g.y(i),double(z)-g.raised(i),regional);
    return {s.unit,s.thickness,s.depth};
}
D Bed layeredAt(Grid g,float wx,float wy,float z){
    float lift=g.raisedAt((wx-g.x0)/g.dx,(wy-g.y0)/g.dx);
    geology::Stratum s=geology::rock(wx,wy,double(z)-lift,false);
    return {s.unit,s.thickness,s.depth};
}
// Map-view share of a cell held by faces of hard members. They stand at the
// hard grade 1.49 (FaceRock, line 346), steeper than debris can lie (.70,
// soil.cuh:75), so they carry no cover: phi_hard * s / 1.49, none under fill.
D float hardFaces(Grid g,int i,float s){
    double base=g.h[i]-g.soil[i]-g.fill[i]-g.raised(i);
    float hard=0;
    for(int k=0;k<8;k++)
        hard+=geology::rock(g.x(i),g.y(i),base+(k-3.5)*s*g.dx/8,false).unit==2?.125f:0.f;
    return sat(hard*s/1.49f)*ramp(5,.1f,g.fill[i]);
}
D float erodibility(int unit){return unit==2?4.7e-6f:unit==1?6.7e-6f:8.4e-6f;}
D float spacing(int unit){return unit==2?.82f:unit==1?.36f:.14f;}
D float jointSpacing(Bed b){return spacing(b.unit)*(.43f+.82f*ramp(1,21,b.thickness));}
// Conjugate fracture zones. Vary offset and spacing between successive
// shear planes. Their intersections concentrate weathering and runoff.
D float fracture(float normal,float along,float interval){
    float u=normal/interval;
    int k=int(floorf(u));
    float d=1;
    for(int q=k-1;q<=k+1;q++){
        float shift=.78f*rnd(q^8371);
        float bend=.18f*sinf(along*.043f+q*3.2f)+.23f*sinf(along*.009f+q);
        d=fminf(d,fabsf(u-q-shift-bend));
    }
    return ramp(.16f,.012f,d);
}
// Only part of a joint trace is open. The segment may end in the
// adjacent bed and has an individual strike and aperture.
D float traceDamage(float cross,float along,float spacing,unsigned set){
    float width=spacing*2.7f,length=spacing*4.3f;
    int u=floorf(cross/width),v=floorf(along/length);
    float damage=0;
    for(int y=v-1;y<=v+1;y++)for(int x=u-1;x<=u+1;x++){
        unsigned id=hash32(set^hash32(x+8192*y));
        float s=along-length*(y+rnd(id));
        float span=length*(.19f+.67f*rnd(id+1));
        if(fabsf(s)>=span)continue;
        float d=cross-width*(x+rnd(id+2))+s*(rnd(id+3)-.5f)*.85f;
        float opening=spacing*(.12f+.27f*rnd(id+4));
        damage=fmaxf(damage,ramp(opening,0,fabsf(d))*ramp(span,.42f*span,fabsf(s)));
    }
    return damage;
}
// Interpolate a keyed material parameter in world metres. Mean 0.5.
// This represents unknown spatial variation, never adds height directly.
D float variation(float x,float y,float scale,unsigned salt){
    float u=(.8f*x+.6f*y)/scale,v=(.8f*y-.6f*x)/scale;
    int a=floorf(u),b=floorf(v);
    float s=ramp(0,1,u-a),t=ramp(0,1,v-b);
    unsigned key=salt+unsigned(a)+173411u*unsigned(b);
    return mixf(mixf(rnd(key),rnd(key+1),s),mixf(rnd(key+173411),rnd(key+173412),s),t);
}
// Finite rock blocks bounded by intersecting fractures. Nearest and
// second nearest nucleation sites determine the contact. Damage is
// concentrated there, with a higher resistance inside the block.
D float blockMargin(float x,float y,float scale,unsigned salt){
    float u=x/scale,v=y/scale;
    float first=10,second=10;
    for(int j=int(floorf(v))-1;j<=int(floorf(v))+1;j++)
    for(int i=int(floorf(u))-1;i<=int(floorf(u))+1;i++){
        unsigned id=hash32(salt^hash32(i+524287*j));
        float a=u-i-rnd(id),b=v-j-rnd(id+1);
        float d=a*a+b*b;
        second=fminf(second,fmaxf(first,d));first=fminf(first,d);
    }
    return ramp(.34f,.018f,sqrtf(second)-sqrtf(first));
}
// A bed narrower than the exposed rock mass cannot carry its
// full contrast. Taper over half the short package population
// median (36 m). Crystalline intrusions are a separate body.
D float columnBond(Bed b){
    return ramp(0,18,fminf(b.depth,b.thickness-b.depth));
}
D float intrusion(Grid g,int i){return ramp(1.05f,1.56f,g.resistance[i]);}
D void lithology(Grid g,int i){
    bool own=g.framed();
    geology::Stratum st{};
    if(own)st=geology::rock(g.x(i),g.y(i),double(float(g.h[i]-g.soil[i]-g.fill[i]))-g.raised(i),g.parent());
    Bed b=own?Bed{st.unit,st.thickness,st.depth}:
                  section(g.x(i),g.y(i),g.h[i]-g.soil[i],g.contacts,g.parent(),g.processes);
    if(!g.parent()&&(g.processes&Plain))b={1,100,50};
    if(g.parent()&&g.given&&!g.frame)b.unit=g.given[i];
    g.rock[i]=b.unit;
    float j=jointSpacing(b);
    // Stable grade rises in competent, thick interiors. Contacts fail first.
    float intact=ramp(0,3*j,fminf(b.depth,b.thickness-b.depth));
    if(g.parent()){
        if(g.processes&FaceRock){
            float body=intrusion(g,i);
            float bond=columnBond(b);
            float hard=mixf(b.unit==2?bond:0,1,body);
            float weak=b.unit==0?bond*(1-body):0;
            float grade=.576f-.086f*weak+hard*(.264f+.65f*ramp(5,.1f,g.fill[i]));
            if(g.frame&&g.area[i]>0){
                // the limit falls with the height of the face below
                // the cell (geology::slopeLimit, the solver's table), read along the
                // receivers to the channel head (90,000 m2 = 9 cells, relief.cuh:254).
                // Deposits keep the soil grade .576. Before the first routing: old grade.
                int j=i;
                for(int k=0;k<40&&g.area[j]<9;k++){int n=g.to[j];if(n<0||n==j)break;j=n;}
                float rockGrade=float(geology::slopeLimit(st.formation,fmax(0.,g.h[i]-g.h[j])));
                grade=mixf(.576f,rockGrade,ramp(5,.1f,g.fill[i]));
            }
            g.strength[i]=grade*(1-.38f*g.damage[i]);
            if(body>.48f)g.rock[i]=2;
            return;
        }
        if((g.processes&MassStrength)&&g.has(Fabric)){
            // Bulk continuity of the same formations used for incision.
            // Treat the contact interval as mixed rock across the face.
            float unit=stratZ(g.x(i),g.y(i),g.h[i]-g.soil[i],g.processes)/570.f;
            int k=int(floorf(unit));
            float cement=mixf(rnd((k-1)^89312),rnd(k^89312),ramp(0,.23f,unit-k));
            float strong=ramp(1.05f,1.56f,g.resistance[i]);
            float bonded=fmaxf(ramp(.51f,.98f,cement),strong);
            float grade=.576f+.91f*bonded*ramp(5,.1f,g.fill[i]);
            g.strength[i]=grade*(1-.38f*g.damage[i]);
            g.rock[i]=grade>.576f||strong>.48f?2:cement<.25f?0:1;
            return;
        }
        // A 100 m face crosses many beds and samples their weaker contacts.
        g.strength[i]=b.unit==2?.68f+.14f*j*intact:.49f+.078f*intact;
        if(g.has(Fabric)){
            float strong=ramp(1.05f,1.56f,g.resistance[i]);
            if(strong>.48f)g.rock[i]=2;
            g.strength[i]*=(1-.31f*g.damage[i])*(1+.69f*strong);
        }
        if(g.has(Scarps)){
            // Fractured soft beds keep the soil limit. Unweathered
            // packages have a cohesion contribution which disappears
            // at contacts and under thick mobile cover.
            float cohesive=ramp(.15f,.95f,intact)*ramp(5,.1f,g.fill[i]);
            float strength=g.rock[i]==2?.84f+.65f*cohesive:
                           g.rock[i]==1?.55f+.40f*cohesive:.49f+.078f*intact;
            g.strength[i]=strength*(1-.38f*g.damage[i]);
        }
        if(g.has(SoftLimit)&&g.rock[i]!=2)g.strength[i]=fminf(.576f,g.strength[i]);
    }else{
        float x=g.x(i),y=g.y(i),h=g.h[i];
        float joint=traceDamage(x+.42f*y+.21f*h,y,47,3181);
        float conjugate=traceDamage(y-.73f*x-.16f*h,x,74,731);
        float damage=(g.processes&NoJoints)?0:sat(joint+conjugate);
        // A buried plane must not steer runoff, creep or scour.
        bool legacy=g.processes&LegacyTraces;
        g.damage[i]=legacy?damage:0;
        // Do not enforce the same critical grade all the way round
        // a bedding contact. A bare, joint-bounded spur can stand
        // steeper than a soil mantle, even on a weaker bed.
        float fabric=traceDamage(.47f*x+y-.21f*h,x,138,5623);
        if(g.processes&NoJoints)fabric=0;
        float strength=.91f+.56f*j+.36f*(1-fabric);
        float exposed=ramp(.22f,.01f,g.soil[i]+g.fill[i]);
        g.strength[i]=legacy?strength*(1-.48f*damage):
            1.18f+.56f*j-exposed*(.12f*fabric+.31f*damage);
        if(own&&!legacy&&!(g.processes&Plain)){
            // the member's face grade (geology::faceGrade:
            // Culmann wedge with the member's c, phi and face height; soft members
            // at most .70, weathered zones weaker). Weak zones at an exposed rock top
            // (shear zones, dikes, fracture corridors) steer runoff and incision.
            // A crushed zone is worn out only where the ground is steep and bare; on gentle ground weathering and creep
            // keep it level with its sides (no ruts across meadows). A zone narrower than the cell counts by its share.
            int gx=i%N,gy=i/N,l=gx>0?i-1:i,r=gx<N-1?i+1:i,u=gy>0?i-N:i,d=gy<N-1?i+N:i;
            float steep=hypotf(float(g.h[r]-g.h[l]),float(g.h[d]-g.h[u]))/(2*g.dx);
            g.damage[i]=st.weak*ramp(2.f,.2f,g.soil[i]+g.fill[i])*ramp(.22f,.55f,steep)*fminf(1.f,st.thickness/g.dx);
            g.strength[i]=float(geology::faceGrade(st))*(1-exposed*(.08f*fabric+.22f*damage));
            // deposits (cones, talus, fill) stand at the debris grade, not at the grade of
            // the rock they bury: .70 = 35 deg (Carson 1977: talus 33-38 deg). 10 and 25 m only.
            if(g.dx>2)g.strength[i]=mixf(g.strength[i],fminf(g.strength[i],.70f),ramp(.3f,2.f,float(g.fill[i])));
        }
    }
}
static __global__ void compose(int* r,int* next,double2* p,double2* result){
    CELL;
    int j=r[i];double2 a=p[i],b=p[j];
    result[i]=make_double2(a.x+a.y*b.x,a.y*b.y);
    next[i]=r[j];
}
// Sea level climatology and seasonal amplitude are assumed.
D float annual(float z){return 12.5f-.0065f*z;}
D float daily(float t,int day){return t+11.5f*cosf((day-200)*2*pi/365);}
D float2 season(float t){
    // Integrate the sinusoid where t > 0.9 C.
    float p=acosf(fminf(1,fmaxf(-1,(.9f-t)/11.5f)));
    return make_float2(t+11.5f*sinf(p)/fmaxf(p,1.e-5f),365*p/pi);
}
D float thermalStand(float t){
    auto s=season(t);
    return ramp(6.4f,7.36f,s.x)*ramp(94,117,s.y);
}
struct Weather {
    float *T=device<float>(),*P=device<float>(),*sun=device<float>(),*energy=device<float>();
    float *shade=device<float>(),*gs=device<float>(),*slope=device<float>(),*bowl=device<float>();
    void save(string tag){
        dump(tag+"temp",T);dump(tag+"rain",P);dump(tag+"sun",sun);dump(tag+"energy",energy);

    }
};
D float3 solar(float hour){
    float a=hour*pi/12,lat=46*pi/180,dec=.16f;
    return make_float3(-cosf(dec)*sinf(a),cosf(lat)*sinf(dec)-sinf(lat)*cosf(dec)*cosf(a),
                         sinf(lat)*sinf(dec)+cosf(lat)*cosf(dec)*cosf(a));
}
struct Mantle {
    double *made=device<double>(),*moved=device<double>(),*lost=device<double>(),*runout=device<double>();
    float *debris=device<float>(),*size=device<float>(),*age=device<float>();
    void save(){
        dump("b1runout",runout);dump("b1made",made);dump("b1moved",moved);dump("b1lost",lost);
        dump("b1debris",debris);dump("b1size",size);dump("b1age",age);
    }
};
constexpr int firstDay=-90,lastDay=255;
struct Melt {
    double *snow=device<double>(),*wind=device<double>(),*rain=device<double>();
    double *total=device<double>(),*liquid=device<double>();
    float *margin=device<float>();
    void save(string tag){
        dump(tag+"snow",snow);dump(tag+"rainfall",total);dump(tag+"liquid",liquid);
    }
};
struct Water {
    double *ground=device<double>(),*drain=device<double>(),*evap=device<double>();
    double *spring=device<double>(),*out=device<double>(),*imported=device<double>(),*inter=device<double>();
    float *wet=device<float>(),*stream=device<float>(),*depth=device<float>();
    void save(){
        dump("b1water",ground);dump("b1drain",drain);dump("b1evap",evap);
        dump("b1spring",spring);dump("b1out",out);dump("b1import",imported);
        dump("b1wet",wet);dump("b1stream",stream);dump("b1depth",depth);
    }
};
enum Type {Rock,Scree,Thin,Grass,Shrub,Forest,Hollow,Channel,Snow,Types};
struct Mix {
    float w[Types];
};
struct Life {
    Mix* land=device<Mix>();
    int* tree=device<int>();
    float *shade=device<float>(),*litter=device<float>(),*humus=device<float>(),*moss=device<float>();
    double *incoming=device<double>(),*respired=device<double>();
    void save(string tag){
        dump(tag+"cover",land);
        if(tag=="b1"){
            dump(tag+"trees",tree);dump(tag+"shade",shade);dump(tag+"moss",moss);
            dump(tag+"litter",litter);dump(tag+"humus",humus);
            dump(tag+"input",incoming);dump(tag+"respired",respired);
        }
    }
};
namespace e1 {struct Cloud;}
struct Form {int offset,n;float leaf,height,years;};
struct Grove {Form* forms; e1::Cloud* cloud;};
struct Surface {
    Grid g; Weather c; Life l; Melt m;
    float3* lit=device<float3>();
};

void evolve(Grid,Work,int,double);
void initialize(Grid,unsigned);
void refine(Grid,Grid,int);
void mantle(Grid,Work,Mantle);
void modernIce(Grid&,Weather);
void weather(Grid,Grid,Weather,Weather);
void selectWindow(Grid,Weather,Key*);
void seasonCycle(Grid,Weather,Melt,Water*,Work,Grid);
void potentialCover(Grid,Weather,Mantle,Water,Melt,Life);
void biology(Grid,Weather,Mantle,Water,Melt,Life,Work,Grove,unsigned,Surface);
struct Flanks { Grid g; Weather c; Melt m; };
int destinationPoint(Surface,Mantle,Water,Key*);
void shoot(Surface,Surface,Mantle,Water,Grove,int,Flanks,Flanks);

void valley(Grid,Work);
void floodplain(Grid&,string,bool);
