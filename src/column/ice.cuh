#pragma once
// Shallow ice. Bed changes on the geological clock, H and suspended till
// on a shorter representative climate history. Fluxes in m per step on
// identical plan areas. Each face has exactly one writer.
namespace glacial {
constexpr float dt=.0125f;
constexpr int steps=4096;
struct Sheet {
    float *melt,*flush,*roundoff,*bed,*balance,*warm,*next,*maximum,*load,*cargo,*gain,*cut,*totalCut,*totalTill;
    double* net;
    float2 *flux,*slip;
    void start(){
        melt=device<float>();flush=device<float>();roundoff=device<float>();bed=device<float>();balance=device<float>();warm=device<float>();next=device<float>();
        maximum=device<float>();load=device<float>();cargo=device<float>();gain=device<float>();
        cut=device<float>();totalCut=device<float>();totalTill=device<float>();net=device<double>();
        flux=device<float2>();slip=device<float2>();
    }
    void close(){
        for(float* p:{melt,flush,roundoff,bed,balance,warm,next,maximum,load,cargo,gain,cut,totalCut,totalTill}){
            GPU(cudaFree(p));reserved-=M*sizeof(float);
        }
        GPU(cudaFree(net));reserved-=M*sizeof(double);
        GPU(cudaFree(flux));GPU(cudaFree(slip));reserved-=M*2*sizeof(float2);
    }
};
D float budget(float T,float P,float radiation){
    // Integrate positive degrees and solid precipitation on the
    // annual sinusoid. Exposed ice has a larger degree-day factor.
    float a=acosf(fminf(1,fmaxf(-1,-T/11.5f)));
    float pdd=365/pi*(T*a+11.5f*sinf(a));
    float b=P*(1-a/pi)-physical::melt(pdd,.0036f*radiation);
    return (b<0?1.72f:1)*b/.91f;
}
__global__ void climate(Grid g,Sheet s,float cooling){
    CELL;
    float h=g.ice[i],z=g.h[i],top=h+z;
    float p=(1.1f+.00040f*top)*expf(-.055f*cooling)*expf(-.00066f*fmaxf(0,top-3000));
    float t=annual(z+fminf(h,250))-cooling;
    float dx=(g.h[nb(i,0)]-g.h[nb(i,1)])/200;
    float dy=(g.h[nb(i,2)]-g.h[nb(i,3)])/200;
    float sun=1+.38f*dy;
    float retain=1-.86f*ramp(.54f,1.05f,hypotf(dx,dy))*ramp(95,0,h);
    s.bed[i]=z;
    s.balance[i]=edge(i)?-100:budget(t,p*retain,sun);
    float a=acosf(fminf(1,fmaxf(-1,-t/11.5f)));
    s.melt[i]=h<2?0:fminf(p+h/50,.004f*sun*365/pi*(t*a+11.5f*sinf(a)));
    s.flush[i]=s.melt[i];
    // Warm basal ice encouraged by insulation and meltwater supply.
    s.warm[i]=.06f+.94f*ramp(-12,-3,t+.033f*h);
}
// Short-scale proxy for the ability of subglacial water to remove
// abrasion products. Follow the gradient of hydraulic potential under
// near-overburden pressure, not the subsequent surface river tree.
__global__ void hydraulic(Sheet s,float* h){
    CELL;
    if(h[i]<2){s.flux[i]={0,0};return;}
    float head=s.bed[i]+.917f*h[i],sum=0;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        float fall=fmaxf(0,(head-(s.bed[j]+.917f*h[j]))/len(k));
        sum+=fall*fall;
    }
    s.flux[i]={head,sum>0?1/sum:0};
}
__global__ void throughflow(Sheet s,float* next){
    CELL;
    float2 here=s.flux[i];
    float q=s.melt[i];
    if(here.x>0&&!edge(i)){
        for(int k=0;k<8;k++){
            int j=nb(i,k);
            float2 donor=s.flux[j];
            float fall=fmaxf(0,(donor.x-here.x)/len(k));
            q+=s.flush[j]*donor.y*fall*fall;
        }
    }
    next[i]=q;
}
D float face(Sheet s,float* h,int i,int j,float diff,float cross,float& slip,bool modern){
    int u=diff>0?i:j;
    float H=h[u];
    slip=0;
    if(H<=0||diff==0)return 0;
    // Glen n=3, temperate A in Pa^-3 yr^-1. Stress in units 100 kPa.
    // Upwind thickness prevents drawing ice from a bare uphill face.
    float grad=hypotf(diff,cross)*.01f;
    // A wet interior face shares a stress between the two columns.
    // Keep donor thickness at a moving front and for transported mass.
    float effective=H;
    if(modern){
        float other=h[diff>0?j:i];
        effective=mixf(H,.5f*(H+other),ramp(.18f,.75f,other/H));
    }
    float tau=.08927f*effective*grad;
    float slide=physical::sliding(tau,s.warm[u]);
    float internal=physical::deformation(tau,s.warm[u],H);
    float speed=(slide+internal)*(.01f*fabsf(diff)/grad);
    // Monotone explicit diffusion and positivity bounds. Same limited
    // discharge for ice, bed velocity estimate and all advected debris.
    float q=copysignf(fminf(.22f*fminf(fabsf(diff),H),speed*dt*.01f*H),diff);
    slip=q*(100/dt)*slide/(H*fmaxf(1.e-10f,slide+internal));
    return q;
}
D float top(Sheet s,float* h,int i){return s.bed[i]+h[i];}
__global__ void discharge(Sheet s,float* h,bool modern=false){
    CELL;
    int e=nb(i,0),n=nb(i,2);
    float2 q={},v={};
    if(h[i]>0||h[e]>0||h[n]>0){
        float z=top(s,h,i),dx=top(s,h,nb(i,1))-top(s,h,e),dy=top(s,h,nb(i,3))-top(s,h,n);
        float ne=top(s,h,nb(e,2));
        q.x=face(s,h,i,e,z-top(s,h,e),.25f*(dy+top(s,h,nb(e,3))-ne),v.x,modern);
        q.y=face(s,h,i,n,z-top(s,h,n),.25f*(dx+top(s,h,nb(n,1))-ne),v.y,modern);
    }
    s.flux[i]=q;s.slip[i]=v;
}
D float carry(float q,int i,int j,float* h,float* load){
    if(q==0)return 0;
    int u=q>0?i:j;
    return (q/h[u])*load[u];
}
__global__ void advance(Sheet s,float* h,float* next){
    CELL;
    int w=nb(i,1),b=nb(i,3);
    float2 q=s.flux[i];
    float a=s.flux[w].x,c=s.flux[b].y;
    if(h[i]<=0&&a==0&&c==0&&q.x==0&&q.y==0&&s.balance[i]<=0){
        next[i]=0;s.cargo[i]=0;s.roundoff[i]=0;return;
    }
    // Preserve the sub-ulp remainder through many small balance steps.
    double H=(double(h[i])+s.roundoff[i])+((double(a)-q.x)+(double(c)-q.y));
    float L=s.load[i]+carry(a,w,i,h,s.load)+carry(c,b,i,h,s.load)
                     -carry(q.x,i,nb(i,0),h,s.load)-carry(q.y,i,nb(i,2),h,s.load);
    double change=fmax(-H,double(s.balance[i]*dt));
    next[i]=float(H+change);
    s.roundoff[i]=float((H+change)-next[i]);
    s.net[i]+=change;
    // Dispersed melt-out from ablation, remainder released on disappearance.
    float released=change<0?L*sat(-change/H):0;
    s.gain[i]+=released;
    s.cargo[i]=fmaxf(0,L-released);
}
__global__ void wear(Grid g,Sheet s,float years){
    CELL;
    float H=g.ice[i];
    if(edge(i)||H<1)return;
    s.maximum[i]=fmaxf(H,s.maximum[i]);
    if(g.processes&NoWear)return;
    float2 v=s.slip[i];
    float vx=.5f*(v.x+s.slip[i-1].x),vy=.5f*(v.y+s.slip[i-N].y);
    float speed=hypotf(vx,vy);
    float rock=g.resistance[i];
    float contact=.008927f*H*(1+.72f*speed/(speed+15)); // MPa
    float opening=ramp(.15f,spacing(g.rock[i])>.5f?2.f:3.f,contact);
    float joint=.34f+.66f*sat(1-spacing(g.rock[i])+g.damage[i]);
    float abrasion=.000044f*speed;
    float quarry=.000140f*speed*opening*joint;
    // Till shielding where meltwater evacuation is inefficient.
    // Rising discharge clears the bed. Saturation prevents runaway.
    float wet=s.flush[i]/(s.flush[i]+24);
    float flushing=.23f+2.67f*wet;
    float rate=(abrasion+quarry)*ramp(5,45,H)*flushing/rock;
    float dz=years*rate/(1+rate/(.002f+.008f*wet));
    s.cut[i]+=dz;
    // A mobile fraction survives comminution and evacuation by meltwater.
    s.cargo[i]+=.15f*dz;
}
// Lateral drag couples basal motion to submerged valley walls. Partition
// the work of each sliding column over contacts within two thicknesses.
// Deposit in integer micrometres so scatter order cannot affect the rock.
__global__ void lateral(Grid g,Sheet s,int* work){
    CELL;
    float dz=s.cut[i];
    if(dz<.00001f)return;
    float H=fmaxf(1,g.ice[i]);
    // The local bed must take the tangential traction. Share only
    // the remaining work with the walls across the direction of flow.
    float2 slip=s.slip[i];
    float vx=slip.x+s.slip[i-1].x,vy=slip.y+s.slip[i-N].y;
    float inv=rsqrtf(fmaxf(1.e-8f,vx*vx+vy*vy));
    vx*=inv;vy*=inv;
    float local=.2f+.25f*ramp(70,380,H);
    atomicAdd(work+i,int(1.e6f*dz*local+.5f));
    dz*=1-local;
    int radius=min(16,int(.02f*H));
    float sum=0;
    for(int pass=0;pass<2;pass++){
        for(int y=-radius;y<=radius;y++)for(int x=-radius;x<=radius;x++){
            int j=ix(i%N+x,i/N+y);
            float d=100*sqrtf(float(x*x+y*y));
            float wall=s.bed[j]-s.bed[i];
            if(wall>=H||d>2*H||edge(j))continue;
            float contact=ramp(H,.55f*H,wall)*ramp(-.35f*H,0,wall);
            float drag=.39f+6.f*ramp(0,.27f,wall/fmaxf(1,d));
            float along=100*fabsf(vx*x+vy*y);
            float weight=contact*drag*ramp(2*H,0,d)*ramp(100+.51f*H,0,along);
            if(!pass)sum+=weight;
            else atomicAdd(work+j,int(1.e6f*dz*weight/sum+.5f));
        }
    }
}
__global__ void bedChange(Grid g,Sheet s,int* work){
    CELL;
    float cut=work[i]*1.e-6f,gain=s.gain[i];
    s.cut[i]=s.gain[i]=0;
    if(edge(i))return;
    // Excess over local accommodation is exported as outwash.
    gain=fminf(gain,.045f*g.dx);
    double dz=double(gain)-cut;
    g.h[i]+=dz;g.fill[i]=fmax(0.,g.fill[i]+dz);g.cut[i]-=dz;
    if(g.processes&Mobile)g.soil[i]=fmax(0.,g.soil[i]-cut);
    s.totalCut[i]+=cut;s.totalTill[i]+=gain;
}
float anomaly(int k){
    int phase=(k-310)%26;
    float amplitude=k<336?7.4f:k<362?8.6f:8.1f;
    float cooling=amplitude*min(1.f,min((phase+1)/15.f,(25-phase)/5.f));
    return k<310||k>=388?0:cooling;
}
void epoch(Grid g,Sheet& s,int k,int* work){
    int phase=(k-310)%26;
    float cooling=anomaly(k);
    climate<<<G,B>>>(g,s,cooling);
    hydraulic<<<G,B>>>(s,g.ice);
    for(int link=0;link<48;link++){
        throughflow<<<G,B>>>(s,s.next);
        swap(s.flush,s.next);
    }
    for(int n=0;n<steps;n++){
        if(n%128==0)check();
        discharge<<<G,B>>>(s,g.ice);
        advance<<<G,B>>>(s,g.ice,s.next);
        if(n%8==7)wear<<<G,B>>>(g,s,4000.f*8/steps);
        swap(g.ice,s.next);swap(s.load,s.cargo);
    }
    GPU(cudaMemsetAsync(work,0,M*4));
    lateral<<<G,B>>>(g,s,work);
    bedChange<<<G,B>>>(g,s,work);
    if(phase==19||phase==25||k==389){
        auto h=copyBack(g.ice);
        double volume=0;int area=0;
        for(float v:h){if(!isfinite(v))throw runtime_error("ice");volume+=v;area+=v>5;}
        printf("ice %d cooling %.2f area>5m %.2f km2 volume %.3f km3 max %.1f m\n",
               k,cooling,area*.01,volume*.00001,*max_element(h.begin(),h.end()));
    }
}
void finish(Grid g,Sheet& s){
    dump("glMax",s.maximum);dump("glCut",s.totalCut);dump("glTill",s.totalTill);
    dump("glLate",g.ice);if(!g.given)dump("glBalance",s.net); // diagnostic only, 8 MB over the folder cap
    if(!g.given)dump("glLoad",s.load);
    s.close();
}
}

// Modern mass balance on the post-fluvial bed. Refresh elevation
// feedback each decade. Preserve the flux for surface pathlines.
namespace glacial {
__global__ void summer(Grid g,Weather c,Sheet s){
    CELL;
    float H=g.ice[i];
    float T=c.T[i]-.0065f*fminf(170,H)+.86f;
    float radiation=.69f+.59f*sat(c.energy[i]/7);
    float retain=1-.92f*ramp(.44f,.98f,c.slope[i])*ramp(80,0,H);
    int x=i%N,y=i/N;
    float convex=(4*g.h[i]-g.h[ix(x-3,y)]-g.h[ix(x+3,y)]-g.h[ix(x,y-3)]-g.h[ix(x,y+3)])/300;
    retain*=1-.97f*ramp(.06f,.55f,convex)*ramp(48,0,H);
    s.balance[i]=edge(i)?-100:budget(T,c.P[i]*retain,radiation);
    s.warm[i]=.06f+.94f*ramp(-12,-3,T+.033f*H);
    s.bed[i]=g.h[i];
}
__global__ void velocity(Grid g,Sheet s){
    CELL;
    float d=50/(dt*fmaxf(2,g.ice[i]));
    g.iceX[i]=d*(s.flux[i].x+s.flux[nb(i,1)].x);
    g.iceY[i]=d*(s.flux[i].y+s.flux[nb(i,3)].y);
}
__global__ void roof(Grid g){
    CELL;
    float h=g.ice[i],support=h;
    for(int k=0;k<8;k++)support=fmaxf(support,g.ice[nb(i,k)]);
    // Continue the moving surface below rock just outside its domain.
    // Otherwise an incised dry valley would fill with phantom ice.
    g.iceTop[i]=float(g.h[i])+(h>5&&support>12?h:-48.f);
}
__global__ void tension(Grid g){
    CELL;
    float xx=(g.iceX[nb(i,0)]-g.iceX[nb(i,1)])/200;
    float yy=(g.iceY[nb(i,2)]-g.iceY[nb(i,3)])/200;
    float xy=(g.iceX[nb(i,2)]-g.iceX[nb(i,3)]+g.iceY[nb(i,0)]-g.iceY[nb(i,1)])/400;
    g.strain[i]=.5f*(xx+yy+hypotf(xx-yy,2*xy));
}
}
void modernIce(Grid& g,Weather c){
    using namespace glacial;
    Sheet s{};s.start();
    g.iceX=g.resistance;g.iceY=g.runoff;g.strain=device<float>();
    for(int k=0;k<32;k++){
        summer<<<G,B>>>(g,c,s);
        for(int n=0;n<800;n++){
            if(n%128==0)check();
            glacial::discharge<<<G,B>>>(s,g.ice,true);
            advance<<<G,B>>>(s,g.ice,s.next);
            swap(g.ice,s.next);
        }
    }
    glacial::discharge<<<G,B>>>(s,g.ice,true);
    velocity<<<G,B>>>(g,s);
    tension<<<G,B>>>(g);
    g.iceTop=device<float>();
    roof<<<G,B>>>(g);
    // One late-summer line for the whole block. Estimate from the
    // nearly balanced part of the ice surface, excluding thin firn.
    auto mass=copyBack(s.balance),top=copyBack(g.iceTop),depth=copyBack(g.ice);
    vector<float> levels;
    for(int i=0;i<M;i++)if(depth[i]>5&&fabsf(mass[i])<.15f)levels.push_back(top[i]);
    sort(levels.begin(),levels.end());
    g.firnLine=levels.empty()?1.e6f:levels[levels.size()/2];
    printf("modern snow line %.2f m from %zu samples\n",g.firnLine,levels.size());
    dump("b0ice",g.ice);dump("b0iceX",g.iceX);dump("b0iceY",g.iceY);
    dump("b0strain",g.strain);dump("b0balance",s.balance);
    s.close();
}
