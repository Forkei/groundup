#pragma once
#include "orogen.cuh"
#include "soil.cuh"
__global__ void crust(Grid g,unsigned seed,int offset){
    int i=offset+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M||i>=offset+31250)return;
    g.base[i]=g.h[i]=edge(i)?0:.02*rnd(i^seed);
    float x=g.x(i)*.001f,y=g.y(i)*.001f;
    if(g.has(Inherited)&&!edge(i))g.base[i]=g.h[i]=float(g.h[i])+antecedent(x,y);
    if((g.has(Faulted)||(g.processes&OldBlocks))&&!edge(i))g.base[i]=g.h[i]=float(g.h[i])+faulted(x,y,seed);
    if(g.has(Fabric))country(g,i,x,y);
    g.u[i]=edge(i)?0:uplift(g.x(i),g.y(i));
}
D Key key(double z){return __double_as_longlong(z)&~1048575ull;}
D double height(Key z){return __longlong_as_double(z&~1048575ull);}
__global__ void natural(Grid g,int* jump){
    CELL;
    int j=i;
    if(!edge(i))for(int k=0;k<8;k++){
        // Compare with exactly the same precision used by the flood.
        // An apparent downhill edge inside one level key cannot seed
        // a known outlet. It needs the path-distance tie breaker.
        int n=nb(i,k);if(key(g.h[n])<key(g.h[j]))j=n;
    }
    jump[i]=j;
}
__global__ void compress(int* from,int* to){
    CELL;to[i]=from[from[i]];
}
// Minimax path to an outlet. Last 20 bits encode distance on a level surface,
// enough for a simple path on this grid. Round-off below a micrometre.
__global__ void outlets(Grid g,Work w,int* root){
    CELL;
    w.level[i]=edge(root[i])?key(g.h[i]):~0ull;
    if(g.inletHead&&edge(root[i])&&g.inletHead[root[i]]>g.h[root[i]])
        w.level[i]=edge(i)?key(g.inletHead[i]):~0ull;
    w.tag[i]=0;
}
__global__ void flood(Grid g,Work w,int step,int* in,int* out){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int count=step?w.counts[step]:M;
    for(int q=tid;q<count;q+=gridDim.x*blockDim.x){
        int i=step?in[q]:q;
        Key v=atomicAdd(w.level+i,0ull);
        if(v==~0ull)continue;
        for(int k=0;k<8;k++){
            int j=nb(i,k);
            double bed=g.h[j];
            if(g.inletHead&&edge(j))bed=fmax(bed,double(g.inletHead[j]));
            Key next=max(key(bed),v+1);
            if(next>=atomicAdd(w.level+j,0ull))continue;
            if(atomicMin(w.level+j,next)>next&&atomicExch(w.tag+j,step+1)!=step+1)
                out[atomicAdd(w.counts+step+1,1)]=j;
        }
    }
}
__global__ void receivers(Grid g,Work w,int* jump,int* sums){
    CELL;
    Key v=w.level[i];double z=height(v),best=-1;
    int r=-1;
    if(!edge(i))for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(w.level[j]>=v)continue;
        double s=(z-height(w.level[j]))/len(k);
        // Prefer open fractures where two downhill paths compete.
        // Read the prior, frozen damage field only on a refined grid.
        if(!g.parent())s*=1+.34*g.damage[j];
        // A link has unresolved bends. Freeze one path-length
        // multiplier per link rather than resolving every near-tie in
        // the cardinal or diagonal direction of the lattice.
        if(!g.parent()){
            // A fixed exponential race samples a receiver with a
            // probability proportional to the fourth power of grade.
            float u=fmaxf(1.e-6f,rnd(unsigned(i)*8+k+94891));
            s/=sqrtf(sqrtf(-logf(u)));
        }else if(g.has(Routing))s/=1+.78*rnd(unsigned(i)*8+k+94891);
        if(s>best||(s==best&&w.level[j]<w.level[r])){r=j;best=s;}
    }
    g.lake[i]=fmax(0.,z-g.h[i]);
    g.to[i]=jump[i]=r;
    sums[i]=1+g.feed[i];
}
__global__ void classify(Grid g){
    CELL;
    lithology(g,i);
}
// Double the length of the accumulated upstream path in each round.
// Integer sums are independent of atomic ordering. A terminal has no successor.
__global__ void collect(int* r,int* next,int* sum,int* dest,int* more){
    CELL;
    int j=r[i];int n=j<0?-1:r[j];next[i]=n;
    if(j>=0)atomicAdd(dest+j,sum[i]);
    if(n>=0&&more)atomicExch(more,1);
}
int route(Grid g,Work w){
    natural<<<G,B>>>(g,w.a);
    for(int k=0;k<12;k++){compress<<<G,B>>>(w.a,w.b);swap(w.a,w.b);}
    GPU(cudaMemset(w.counts,0,8192*4));
    outlets<<<G,B>>>(g,w,w.a);
    int step=0;
    do{
        int until=step+(!step?4:step<16?12:64);
        for(;step<until;step++){
            flood<<<step?128:G,B>>>(g,w,step,w.a,w.b);swap(w.a,w.b);
        }
        if(step>=8112)throw runtime_error("spill relaxation did not settle");
    }while(copyBack(w.counts+step,1)[0]);
    classify<<<G,B>>>(g);
    receivers<<<G,B>>>(g,w,w.a,w.c);
    // bound the doubling depth by an exact live-link flag
    int k=0;
    for(;k<20;k++){
        GPU(cudaMemcpyAsync(w.d,w.c,M*4,cudaMemcpyDeviceToDevice));
        bool test=k==10||k==13;
        collect<<<G,B>>>(w.a,w.b,w.c,w.d,test?w.counts:nullptr);
        swap(w.a,w.b);swap(w.c,w.d);
        if(test&&!copyBack(w.counts,1)[0])break;
        if(test)GPU(cudaMemsetAsync(w.counts,0,4));
    }
    GPU(cudaMemcpyAsync(g.area,w.c,M*4,cudaMemcpyDeviceToDevice));
    return k+1;
}
#include "transport.cuh"
#include "continuum.cuh"
#include "ice.cuh"
// Backward Euler for n=1, on the frozen tree. Each node represents the
// affine map h' = a + b h'_receiver. Compose towards outlets by doubling.
// Paired Harel experiment only. Normalized inverse-gamma flood
// distribution of Lague et al. (2005), k=.5, fixed mean one.
// Integrate on log discharge and precompute the two powers of Q.
constexpr int binsQ=64;
__constant__ float2 events[binsQ];
void quadrature(){
    double q[binsQ],w[binsQ],mass=0,mean=0;
    for(int k=0;k<binsQ;k++){
        q[k]=exp(-4.6+(k+.5)*(18.4/binsQ));
        w[k]=pow(q[k],-1.5)*exp(-.5/q[k]); // includes log Jacobian
        mass+=w[k];mean+=q[k]*w[k];
    }
    float2 table[binsQ];double total=0;
    for(int k=0;k<binsQ;k++){
        double r=q[k]*mass/mean;
        total+=r*w[k]/mass;
        table[k]=make_float2(sqrt(r)*w[k]/mass,pow(r,-.30));
    }
    printf("hydrograph k 0.5 points %d raw mean %.8f normalized mean %.8f\n",binsQ,mean/mass,total);
    GPU(cudaMemcpyToSymbol(events,table,sizeof(table)));
}
D float floodAverage(float shields){
    float ratio=.045f/fmaxf(1.e-7f,shields);
    float mean=0;
    #pragma unroll 4
    for(int b=0;b<binsQ;b++){
        float2 h=events[b];
        mean+=h.x*sat(1-ratio*h.y);
    }
    return mean;
}
// Unchannelled runoff. Partition by grade and gather in fixed order.
// x is equivalent contributing cells, y is the flux per unit grade.
// A 32-link storm window bounds the fetch. The through-channel ledger
// and the spill tree still use exact integer contributing areas.
__global__ void splitGrades(Grid g,Work w){
    CELL;
    double sum=0,square=0;
    if(!edge(i))for(int k=0;k<8;k++){
        double s=fmax(0.,(g.h[i]-g.h[nb(i,k)])/(g.dx*len(k)));
        sum+=s;square+=s*s;
    }
    double inv=sum>0?1/sum:0;
    w.ds[i]=inv;w.dh[i]=square*inv;
    w.q[i]=make_double2(1.,inv);
}
__global__ void splitGather(Grid g,double* inv,double2* in,double2* out){
    CELL;
    double q=1;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        q+=in[j].y*fmax(0.,(g.h[j]-g.h[i])/(g.dx*len(k)));
    }
    out[i]=make_double2(q,q*inv[i]);
}
void sheetFlow(Grid g,Work w){
    splitGrades<<<G,B>>>(g,w);
    int pairs=g.parent()?4:16;
    for(int n=0;n<pairs;n++){
        splitGather<<<G,B>>>(g,w.ds,w.q,w.p);
        splitGather<<<G,B>>>(g,w.ds,w.p,w.q);
    }
}
__global__ void affine(Grid g,Work w,double dt,bool pulses){
    CELL;
    int j=g.to[i];double z=g.h[i]+dt*g.u[i];
    bool radial=g.processes&Continuum;
    double cells=radial?w.q[i].x:g.area[i];
    double area=cells*g.dx*g.dx;
    double distance=radial?1.:stepLength(i,j);
    bool split=!radial&&(g.processes&SplitFlow)&&area<(g.dx==2?920:164000);
    if(split)area=w.q[i].x*g.dx*g.dx;
    double fraction=1;
    double f=(j<0||g.lake[i]>0)?0:physical::stream(cells,1.,dt*erodibility(g.rock[i]))/distance;
    if(split&&f>0)f=dt*erodibility(g.rock[i])*sqrt(w.q[i].x);
    if(f>0){
        if(g.processes&FaceRock){
            Bed b=g.frame?layered(g,i,g.h[i]-g.soil[i]-g.fill[i],true):
                          section(g.x(i),g.y(i),g.h[i]-g.soil[i],g.contacts,true,g.processes);
            float K=mixf(erodibility(1),erodibility(b.unit),columnBond(b));
            f*=mixf(K,erodibility(2),intrusion(g,i))/erodibility(g.rock[i]);
        }
        if(g.has(Uniform))f*=6.7e-6f/erodibility(g.rock[i]);
        if(g.has(Fabric))f/=g.resistance[i]*g.resistance[i];
        if((g.processes&Contacts)&&!g.frame){
            // Formation scale erodibility across tilted and folded
            // contacts, averaged through a weathered transition.
            float z=stratZ(g.x(i),g.y(i),g.h[i],g.processes);
            float unit=z/570.f;
            int k=int(floorf(unit));
            float a=rnd(k^89312),b=rnd((k-1)^89312);
            float strength=mixf(b,a,ramp(0,.23f,unit-k));
            // The composite arm uses a mean log multiplier of zero.
            f*=g.processes&Composite?expf(1.7f*(.5f-strength)):expf(1.7f*(.57f-strength));
        }
        double localK=f*distance/(dt*sqrt(cells));
        if(radial&&g.parent()){
            double wet=effectiveArea(g,w,i,localK);
            f*=sqrt(wet/area);
            area=wet;
        }
        if(!radial&&g.parent()&&(g.processes&Subgrid)){
            // L² = D/K for n=1, m=.5 (Perron et al. 2009). Separate
            // hillslope denudation from incision of a linear reach.
            double length2=.009/localK;
            double width=4.4*pow(area*1.e-6,.35);
            double occupied=fmin(1.,width*stepLength(i,j)/g.dx);
            // The critical length is a catchment scale. A head drain
            // under the five-cell limit represents a subgrid channel.
            // Use the order of head areas as an upper bound.
            double head=fmin(90000.,25*length2);
            if(length2<25*g.dx*g.dx)
                fraction=occupied+(1-occupied)*ramp(g.dx*g.dx,head+g.dx*g.dx,area);
        }
        if(g.has(Rain))f*=radial?sqrt(w.q[i].y/cells):sqrtf(g.runoff[i]/g.area[i]);
        // Freeze the excess-shear fraction on the current routed slope.
        // tau*=h S / (1.65 D). Incision is linear above threshold.
        float s=(g.h[i]-g.h[j])/(g.dx*stepLength(i,j));
        if(split)s=w.dh[i];
        if(radial)s=w.dh[i]/g.dx;
        if(g.processes&(ChannelHeads|Permeable)){
            // Shallow storm runoff reaches a channel only once
            // supply exceeds losses along the contributing slope.
            float loss=(g.processes&Permeable)?3.6f:1;
            // Larger pitches do not resolve individual rills. Only
            // incise when runoff connects across several hillslope cells.
            float threshold=loss*(g.dx==2?18000:g.parent()?90000:164000);
            f*=.06f+.94f*ramp(.13f*threshold,threshold,area);
        }
        float d50=.024f+.041f*spacing(g.rock[i]);
        float flow=.68f*powf(area*1.e-6f,.30f);
        float shields=flow*s/(1.65f*d50);
        float excess=pulses?floodAverage(shields):sat(1-.045f/fmaxf(1.e-7f,shields));
        // Below the debris-flow transition retain slope-driven transport.
        float armoured=g.parent()?ramp(850,1650,g.rise[i]):1;
        if(!g.has(NoThreshold))f*=mixf(1,excess,armoured*ramp(12000,100000,area));
        f*=expf(-.72f*fminf(2,g.fill[i]/(g.dx*.36f)));
        if(g.has(Ice))f*=ramp(45,0,g.ice[i]);
    }
    if(radial){
        if(!g.parent()){
            // Fine cells resolve the hillslope. A narrow reach cuts
            // only its own strip (width-discharge relation).
            double width=4.4*pow(area*1.e-6,.35);
            f*=collar(i)*(.83f+1.6f*g.damage[i])*fmin(1.,width/g.dx);
        }
        w.p[i]=make_double2(z,f);
        return;
    }
    if(fraction<1){
        // Multiple-flow sheet wash on the remainder of the cell.
        // Resolve orthogonal downhill components of a plane. Bound
        // the explicit lowering to half the one-cell gradient drop.
        double x=g.h[i]-fmin(g.h[nb(i,0)],g.h[nb(i,1)]);
        double y=g.h[i]-fmin(g.h[nb(i,2)],g.h[nb(i,3)]);
        double drop=hypot(fmax(0.,x),fmax(0.,y));
        double sheet=f*stepLength(i,j)*sqrt(w.q[i].x/g.area[i]);
        z-=(1-fraction)*drop*fmin(.5,sheet);
        f*=fraction;
    }
    if(g.dx>2&&!g.parent()){
        // Keep the weathered joint factor. The fourfold boost for
        // a narrow area class spaced the headwater incisions in rows.
        f*=collar(i)*(.83f+1.6f*g.damage[i]);
    }else if(g.dx==2){
        // Integrate channel incision only over the occupied reach.
        // Narrow streams cannot excavate the whole hillslope cell.
        if(!split&&j>=0&&(g.processes&SplitFlow)){
            double width=4.4*pow(area*1.e-6,.35);
            f*=fmin(1.,width*stepLength(i,j)/g.dx);
        }
        // Suppress intermittent runoff without an earlier 3.4x pulse
        // over one narrow catchment class.
        f*=collar(i)*(.82f+1.6f*g.damage[i])*(.46f+.54f*ramp(3000,35000,area));
    }
    if(split){
        w.p[i]=make_double2(z-g.dx*w.dh[i]*f/(1+f),0);
        w.a[i]=i;return;
    }
    w.p[i]=make_double2(z/(1+f),f/(1+f));
    w.a[i]=j<0?i:j;
}
__global__ void incise(Grid g,Work w,double dt){
    CELL;
    w.dh[i]=0;
    if(edge(i))return;
    double z=g.h[i]+dt*g.u[i];
    double cut=fmax(0.,z-w.p[i].x);
    if(g.has(Valleys))cut+=w.a[i]*.001;
    // Bank retreat where the width of the active channel spans neighbours.
    // Read frozen downstream solutions. Do not cut below the channel.
    if(g.dx==2){
        for(int k=0;k<8;k++){
            int j=nb(i,k);
            float width=4.4f*powf(4.e-6f*g.area[j],.35f);
            float flood=ramp(.36f,.96f,width/(2*g.dx*len(k)));
            cut=fmax(cut,.18*collar(i)*flood*(z-w.p[j].x));
        }
    }
    w.dh[i]=cut;
    g.rise[i]+=dt*g.u[i];g.cut[i]+=cut;g.h[i]=z-cut;
    g.fill[i]=fmax(0.,g.fill[i]-cut);
    if(g.processes&Mobile)g.soil[i]=fmax(0.,g.soil[i]-cut);
}
// Short-reach deposition on loss of transport capacity. The remainder
// exits as unresolved wash load. Keep the retained fraction in the bed
// and deduct its volume from net export, including on re-incision.
__global__ void capture(Grid g,Work w){
    CELL;
    int j=g.to[i];
    w.ds[i]=0;
    if(j<0||g.to[j]<0||w.dh[i]<=0)return;
    int b=g.to[j];
    float s=fmaxf(.001f,(g.h[i]-g.h[j])/(g.dx*stepLength(i,j)));
    float t=fmaxf(.001f,(g.h[j]-g.h[b])/(g.dx*stepLength(j,b)));
    float loss=1-sat(powf(t/s,1.4f));
    float fraction=.14f*loss*ramp(.55f,.08f,t);
    if(g.parent())fraction*=ramp(850,1650,g.rise[i]);
    if(g.has(Valleys)){
        float trunk=ramp(100,2500,g.area[j]);
        fraction+=trunk*ramp(.11f,.014f,t)*(.08f+.23f*loss);
    }
    if(g.dx==2)fraction*=collar(j);
    w.ds[i]=fmin(fraction*w.dh[i],.029*g.dx);
}
// When a confined reach spills onto a gentler floor, spread the retained
// load into the two adjacent downhill sectors as well as the thalweg.
// Evaluate each donor on the same frozen bed for all three recipients.
D double fanShare(Grid g,int donor,int receiver){
    int j=g.to[donor];
    int x=donor%N,y=donor/N,u=j%N-x,v=j/N-y;
    double spread=.29*ramp(.45f,.12f,(g.h[j]-g.h[g.to[j]])/(g.dx*stepLength(j,g.to[j])));
    double share=receiver==j?1.:0.;
    for(int s=-1;s<=1;s+=2){
        int side=ix(x+max(-1,min(1,u+s*v)),y+max(-1,min(1,v-s*u)));
        if(edge(side)||g.h[side]>=g.h[donor])continue;
        double p=spread*ramp(1.2f,.0f,g.h[side]-g.h[j]);
        if(receiver==side)share+=p;
        if(receiver==j)share-=p;
    }
    return share;
}
__global__ void catchLoad(Grid g,Work w){
    CELL;
    if(edge(i))return;
    double gain=0;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(w.ds[j]<=0)continue;
        if(g.dx==2)gain+=w.ds[j]*fanShare(g,j,i);
        else if(g.to[j]==i)gain+=w.ds[j];
    }
    w.dh[i]=gain;
}
__global__ void alluvium(Grid g,Work w){
    CELL;
    if(edge(i))return;
    double gain=w.dh[i];
    g.h[i]+=gain;g.fill[i]+=gain;g.cut[i]-=gain;
}
// Symmetric, signed pair flux. Closed solid balance including open boundary
// losses. Below failure use nonlinear creep, above failure shed excess relief.
// For a moving mantle on the regional grid, resolve the component
// along the donor slope. On a plane both orthogonal bases give
// the same absolute gradient even between neighbour directions.
__global__ void tilted(Grid g,double* fraction){
    CELL;
    if(g.processes&Radial){
        double drop=slopeDrop(g,i);
        fraction[i]=drop>0?fmax(0.,1-g.dx*faceGrade(g,i)/drop):0;
        return;
    }
    double strongest=0;
    for(int k=0;k<=4;k+=4){
        double x=fmax(0.,g.h[i]-fmin(g.h[nb(i,k)],g.h[nb(i,k+(k?3:1))]));
        double y=fmax(0.,g.h[i]-fmin(g.h[nb(i,k+2)],g.h[nb(i,k+(k?1:3))]));
        strongest=fmax(strongest,(x*x+y*y)/(k?2.:1.)/(g.dx*g.dx));
    }
    fraction[i]=fmax(0.,1-g.strength[i]/sqrt(fmax(.001,strongest)));
}
D double flux(Grid g,int i,int j,double d,double dt,double* fraction){
    double dz=g.h[i]-g.h[j],s=dz/d;
    // Soil creep responds to soil friction. Only the rock-failure
    // term below can see the joint-reduced rock strength.
    double limit=!g.parent()&&!(g.processes&LegacyTraces)?
        mixf(1.18f+.56f*spacing(g.rock[i]),.78f,ramp(.02f,.25f,g.soil[i]+g.fill[i])):g.strength[i];
    double diffusivity=g.dx==2?.00046+.0018*g.damage[i]:.003;
    double mantle=0;
    if(g.processes&Mantled){
        // Soil production limited by stripping on steep bedrock.
        mantle=ramp(.74f,.35f,s)*(.36+.64*ramp(3200,2100,g.h[i]));
        if(g.processes&Composite){
            // Making mobility collapse with the pair slope makes
            // transport decrease with grade and sharpens ripples.
            // Instead use material and elevation at the donor.
            mantle=(.18+.82*ramp(1.18f,.54f,limit))*
                   (.18+.82*ramp(3160,2050,g.h[i]));
            diffusivity+=(g.dx==2?.0015:.009)*mantle;
        }else diffusivity+=.010*mantle;
    }
    // Frost heave promotes transport of movable cover. The eight
    // pair stencil contributes three times the cardinal diffusivity.
    double frost=0;
    if(g.parent() && dt>0 && (g.processes&Composite)){
        float cold=annual(g.h[i])-g.cold;
        float soil=(.12f+.88f*ramp(1.27f,.53f,limit))*ramp(700,1600,g.rise[i]);
        frost=soil*ramp(9,0,fabsf(cold+6))*ramp(12,0,g.ice[i]);
        diffusivity+=frost*.04/3;
    }
    double a=diffusivity*dt/(g.dx*g.dx)/fmax(.09,1-s*s/(limit*limit));
    double mobility=!g.parent()?collar(i):1.;
    double creep=fmin(.058,a)*dz;
    if(g.processes&Composite){
        double linear=fmin(.04,diffusivity*dt/(g.dx*g.dx));
        double steep=fmin(1.,s/limit);
        creep=linear*dz*(1+.54*steep*steep);
    }
    if(g.has(SupplyBound))creep=fmin(creep,(.0002+.0008*mantle+.001*frost)*dt/8);
    if(g.processes&(DryRock|Mobile))creep=0;
    double slip=.112*fmax(0.,dz-g.strength[i]*d);
    if(fraction)slip=.38*slip+.052*dz*fraction[i];
    return mobility*(creep+slip);
}
// In the final zero-time sweeps only the contact neighbourhood
// changes. Cache the exact previous net flux even for stationary
// cells that still export sub-ulp increments. Re-evaluate the whole
// field whenever the material classification has been refreshed.
D int slopeTile(int i){return (i%N)/8+125*((i/N)/8);}
__global__ void activate(Work w,int epoch){
    int i=blockIdx.x*B+threadIdx.x;
    if(i>=125*125)return;
    int x=i%125,y=i/125;
    bool active=false;
    for(int v=max(y-1,0);v<=min(y+1,124);v++)
    for(int u=max(x-1,0);u<=min(x+1,124);u++)
        active|=w.a[u+125*v]==epoch;
    w.b[i]=active;
}
__global__ void moveSlope(Grid g,Work w,double dt,bool sparse=false,double* fraction=nullptr){
    CELL;
    if(sparse&&!w.b[slopeTile(i)])return;
    double net=0;
    for(int k=0;k<8;k++){
        int j=nb(i,k);
        if(g.h[i]==g.h[j])continue;
        if(g.processes&Radial){
            // Pairwise return of failed material. Isotropic through
            // the fourth stencil moment. At most .4 leaves.
            int donor=g.h[j]>g.h[i]?j:i;
            double mobile=g.parent()?1.:collar(donor);
            net+=.02*faceWeight(k)*(g.h[j]-g.h[i])*fraction[donor]*mobile;
            continue;
        }
        double d=g.dx*len(k);
        net+=g.h[j]>g.h[i]?flux(g,j,i,d,dt,fraction):-flux(g,i,j,d,dt,fraction);
    }
    w.dh[i]=net;
}
__global__ void settle(Grid g,Work w,int epoch=0){
    CELL;
    if(edge(i))g.exported[i]+=w.dh[i];
    else {
        double before=g.h[i];
        g.h[i]+=w.dh[i];
        if(epoch&&g.h[i]!=before)atomicExch(w.a+slopeTile(i),epoch);
        g.fill[i]=fmax(0.,g.fill[i]+fmin(0.,w.dh[i]));
        if(g.processes&Mobile)g.soil[i]=fmax(0.,g.soil[i]+fmin(0.,w.dh[i]));
        if(fabs(w.dh[i])>1.e-6)lithology(g,i);
    }
}
void relax(Grid g,Work w,int n,double dt){
    for(int k=0;k<n;k++){
        if((k&127)==127)stamp();
        double* fraction=(g.processes&Radial)?w.ds:g.parent()&&(g.processes&Composite)&&dt>0?w.ds:nullptr;
        if((g.processes&Mobile)&&dt>0&&g.dx!=2){
            mantleFlux<<<G,B>>>(g,w,dt/n);
            mantleNet<<<G,B>>>(g,w);
            mantleApply<<<G,B>>>(g,w);
        }
        if(fraction)tilted<<<G,B>>>(g,fraction);
        moveSlope<<<G,B>>>(g,w,dt/n,false,fraction);
        settle<<<G,B>>>(g,w);
    }
}
// A fixed 4096 sweeps could strand over-steepened contacts. Test
// the actual excess drop, refreshing material at the final elevation.
__global__ void unstable(Grid g,int* pending){
    CELL;
    if(edge(i))return;
    if(!(g.processes&Support))lithology(g,i);
    if(g.processes&Radial){
        if(slopeDrop(g,i)>g.dx*faceGrade(g,i)+.01)atomicExch(pending,1);
        return;
    }
    for(int k=0;k<8;k++)
        if(g.h[i]-g.h[nb(i,k)]>g.dx*len(k)*g.strength[i]+.01){
            atomicExch(pending,1);return;
        }
}
void localizedRelax(Grid g,Work w){
    GPU(cudaMemsetAsync(w.a,0,125*125*sizeof(int)));
    for(int k=1;k<=256;k++){
        if(k%128==0)stamp();
        if(k>1)activate<<<62,B>>>(w,k-1);
        double* fraction=(g.processes&Radial)?w.ds:nullptr;
        if(fraction)tilted<<<G,B>>>(g,fraction);
        moveSlope<<<G,B>>>(g,w,0,k>1,fraction);
        settle<<<G,B>>>(g,w,k);
    }
}
void finishSlopes(Grid g,Work w){
    // Use the full downhill gradient for failures oblique to D8.
    // Recheck the patch norm after updating contacts and after gravel.
    if(g.processes&Mobile){
        classify<<<G,B>>>(g);
        for(int k=0;k<512;k++){
            if(k%128==0)check();
            tilted<<<G,B>>>(g,w.ds);
            moveSlope<<<G,B>>>(g,w,0,false,w.ds);
            settle<<<G,B>>>(g,w);
        }
    }
    for(int n=0;n<=32768;n+=256){
        GPU(cudaMemsetAsync(w.counts,0,4));
        if(g.processes&Support)classify<<<G,B>>>(g);
        unstable<<<G,B>>>(g,w.counts);
        if(!copyBack(w.counts,1)[0]){
            printf("B0 stable in %d final sweeps\n",n);
            return;
        }
        if(n<32768)localizedRelax(g,w);
    }
    throw runtime_error("unsettled rock");
}
__global__ void shortening(Grid g,int k){
    CELL;
    if(g.given)return; // mode "given": g.u = inu (thrust pattern minus plate, >= 0)
    if(!edge(i))g.u[i]=mixf(.00039f,uplift(g.x(i),g.y(i)),ramp(65,165,k));
    if(edge(i))return;
    float x=g.x(i)*.001f,y=g.y(i)*.001f;
    if(g.has(Blocks))g.u[i]=history(x,y,k);
    if(g.has(Slip))g.u[i]*=partition(x,y,k);
    if(g.has(Early))g.u[i]=uplift(g.x(i),g.y(i));
    if(g.has(Migration))g.u[i]=migrate(x,y,k);
    if(g.has(Smooth))g.u[i]=mixf(.00039f,.000065f+.00082f*expf(-((x-50)*(x-50)+.23f*(y-50)*(y-50))/640),ramp(65,165,k));
}
void historyRun(Grid g,Work w,int first,int steps,double dt,bool pulses,string trial){
    int waves=0;
    unsigned enabled=g.rules;
    glacial::Sheet sheet{};
    if(enabled&Ice)sheet.start();
    for(int k=first;k<steps;k++){
        g.rules=enabled;
        if(enabled&Late){
            if(k<253)g.rules&=~Ice;
            if(k<215)g.rules&=~Valleys;
        }
        if((enabled&Cycles)&&k<310)g.rules&=~(Valleys|Ice);
        if((enabled&Intermittent)&&k<280)g.rules&=~(Valleys|Ice);
        check();
        if(g.parent()&&k==310&&getenv("WS_BEADS"))dump("early",g.h);
        if(g.parent()&&k==310&&trial.empty()&&getenv("WS_PULSES")){
            dump("b0past",g.h);dump("b0pastRise",g.rise);dump("b0pastFill",g.fill);
        }
        if(g.parent()&&k>=310&&(g.processes&Composite))g.processes|=ChannelHeads;
        g.cold=glacial::anomaly(k);
        if(g.parent())shortening<<<G,B>>>(g,k);
        if(k>=310&&(enabled&Ice))glacial::epoch(g,sheet,k,w.a);
        int depth=route(g,w);waves+=depth;
        if((g.rules&Rain)&&!(g.processes&Continuum))accumulate(g,w,depth);

        double interval=g.parent()&&k>=310?4000:dt;
        if(!g.parent()&&(g.processes&Mantled)){
            // Local dissection since retreat instead of replaying
            // tens of millennia of incision over a freshly scoured bed.
            interval*=g.dx==2?.41:.23;
        }
        bool radial=g.processes&Continuum;
        if(radial)depth=continuumFlow(g,w);
        else if((g.processes&SplitFlow)||(g.parent()&&(g.processes&Subgrid)))sheetFlow(g,w);
        affine<<<G,B>>>(g,w,interval,pulses);
        if(radial){
            for(int l=depth-1;l>=0;l--)lowerFlow<<<l<16?256:48,B>>>(w,l);
            // The topological sweep predicts a downstream solution.
            // Sixteen simultaneous corrections let grades and active
            // directions respond to the lowered bed within this step.
            for(int j=0;j<8;j++){
                viscousGrade<<<G,B>>>(g,interval,w.p,w.q);
                viscousGrade<<<G,B>>>(g,interval,w.q,w.p);
            }
        }else for(int l=0;l<depth;l++){
            compose<<<G,B>>>(w.a,w.b,w.p,w.q);swap(w.a,w.b);swap(w.p,w.q);
        }
        if(g.rules&Valleys){
            GPU(cudaMemsetAsync(w.a,0,M*4));
            for(int start=0;start<M;start+=62500)widen<<<245,B>>>(g,w,interval,start);
        }
        incise<<<G,B>>>(g,w,interval);
        if(g.rules&Outwash){
            if(k>=253)bedload(g,w,interval);
        }else if(g.rules&Bedload)bedload(g,w,interval);
        else if(!(g.rules&NoCapture)){
            capture<<<G,B>>>(g,w);
            catchLoad<<<G,B>>>(g,w);
            alluvium<<<G,B>>>(g,w);
        }
        if((g.rules&Slides)&&(interval>4000||k%10==0)){
            GPU(cudaMemsetAsync(w.a,0,M*4));
            failSlope<<<G,B>>>(g,w,k);
            displace<<<G,B>>>(g,w.a);
        }
        if(!(g.rules&NoCreep))relax(g,w,8,interval);
        if(!trial.empty()&&(k==329||k==389)){
            route(g,w);
            string tag="pulses/"+trial+to_string(k-309);
            dump(tag+"h",g.h);dump(tag+"rise",g.rise);dump(tag+"area",g.area);dump(tag+"to",g.to);
        }
        if(k%30==0)printf("shared step %d cumulative doubling passes %d\n",k,waves);
    }
    if(enabled&Ice)glacial::finish(g,sheet);
    if(!trial.empty())return;
    route(g,w);
    if(g.parent()&&getenv("WS_BEADS"))dump("before",g.h);
    if((g.rules&SoftLimit)&&!(g.rules&FixedSweeps))finishSlopes(g,w);
    else if(!(g.rules&NoCreep)){
#ifdef COLUMN_CROP
        if(getenv("WS_UNSETTLED"))return;
#endif
        relax(g,w,g.dx>2?256:512,0);
    }
    route(g,w);
}
void evolve(Grid g,Work w,int steps,double dt){historyRun(g,w,0,steps,dt,false,"");}
void testPulses(Grid g,Work w,bool pulses){
    restore("b0past",g.h);restore("b0pastRise",g.rise);restore("b0pastFill",g.fill);
    quadrature();
    historyRun(g,w,310,390,4000,pulses,pulses?"var":"fixed");
}
#include "nest.cuh"
