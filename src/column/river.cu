// Terminal flood sequence. One topological traversal, fixed donor order,
// no downstream hop limit. Units m, m3 of solid and years.
#include "fields.cuh"
#include <cmath>
#include <array>
#include <numeric>
namespace {
float unit(float x){return clamp(x,0.f,1.f);}
float ease(float a,float b,float x){
    x=unit((x-a)/(b-a));return x*x*(3-2*x);
}
float length(int i,int j){return abs(i-j)==1||abs(i-j)==N?1.f:1.41421356f;}
template<typename T> T* upload(const vector<T>& data,T* ptr=nullptr){
    if(!ptr)ptr=device<T>(max<size_t>(1,data.size()));
    if(!data.empty())GPU(cudaMemcpy(ptr,data.data(),sizeof(T)*data.size(),cudaMemcpyHostToDevice));
    return ptr;
}
using Flux=array<double,3>;
struct Section {
    float x,y,q,s,d50,h,width,floor,ratio,stored,mode,cover,valley;
};
struct Fan {int i;float slope,area,volume;};
struct Deposit {int fan,cell;float distance;};
struct Network {
    Grid g;
    float dx,cell;
    vector<int> r,area,rock,feed,order,main;
    vector<double> z;
    vector<float> lake;
    vector<Section> f;
    vector<Fan> fans;
    vector<Deposit> deposits;
    explicit Network(Grid grid):g(grid),dx(g.dx),cell(dx*dx),r(copyBack(g.to)),area(copyBack(g.area)),
        rock(copyBack(g.rock)),feed(copyBack(g.feed)),main(M,-1),z(copyBack(g.h)),lake(copyBack(g.lake)),f(M){
        vector<int> pending(M);
        order.reserve(M);
        for(int i=0;i<M;i++)if(r[i]>=0){
            int j=r[i];pending[j]++;
            if(main[j]<0||area[i]>area[main[j]])main[j]=i;
        }
        for(int i=0;i<M;i++)if(!pending[i])order.push_back(i);
        for(int k=0;k<int(order.size());k++){
            int i=order[k],j=r[i];
            if(j>=0&&!--pending[j])order.push_back(j);
        }
        if(order.size()!=M)throw runtime_error("cyclic load graph");
    }
    float km(int i)const{return area[i]*cell*1.e-6f;}
    // Reach scale, following the dominant donor above each junction.
    float slope(int i,float& valley)const{
        int u=i,v=i;float d=0;
        // Average pools and riffles over a longer baseline for large rivers.
        int span=min(80,max(2,int((90+23*sqrtf(km(i)))/dx)));
        for(int n=0;n<span;n++){
            if(main[u]>=0&&area[main[u]]>.36f*area[i]){
                d+=length(u,main[u]);u=main[u];
            }
            if(r[v]>=0&&area[r[v]]<2.8f*area[i]){d+=length(v,r[v]);v=r[v];}
        }
        if(!d&&r[i]>=0){v=r[i];d=length(i,v);}
        // The discriminator uses potential stream power along the
        // valley chord. Friction and capacity use the bed path instead.
        float drop=float(z[u]+lake[u]-z[v]-lake[v]);
        valley=max(.0001f,drop/(dx*max(1.f,hypotf(u%N-v%N,u/N-v/N))));
        return max(.0001f,drop/(dx*max(1.f,d)));
    }
    void transport(bool shape){
        vector<Flux> load(M);
        vector<double> runoff(M);
        auto cut=copyBack(g.cut);auto fill=copyBack(g.fill);
        double source=0,deposit=0,out=0,travel=0;
        // substrate. A terminal epoch redirects a fraction of previously
        // exported cut. Child edge sediment uses a regional yield proxy.
        double years=dx==100?12720000:dx==2?23040:43200;
        for(int i:order){
            int j=r[i];
            if(j<0){
                for(double l:load[i])out+=l;
                continue;
            }
            float a=km(i);
            float steep=unit(float(z[i]-z[j])/(dx*length(i,j)));
            float hard=rock[i]==2?1.f:rock[i]==1?.5f:0;
            float rockfall=unit(.7f*steep+.46f*hard);
            double delivered=cell*(.23*max(0.,cut[i])/years+.00011*feed[i]);
            source+=delivered;
            load[i][0]+=delivered*(.55-.39*rockfall);
            load[i][1]+=delivered*(.37-.04*rockfall);
            load[i][2]+=delivered*(.08+.43*rockfall);
            // Area reduction of the flood peak, local relief rainfall
            // and windward exposure on the same baseline as B0.
            float dz=z[i]-z[ix(i%N-int(4000/dx),i/N)];
            runoff[i]+=cell*1.e-6*(feed[i]+clamp(1+.00065*dz,.35,1.9));
            runoff[j]+=runoff[i];
            Section& c=f[i];c.x=i%N;c.y=i/N;
            if(a>=.08f){
                c.s=slope(i,c.valley);
                // Old fill is actual trapped load from previous events.
                // Under-capacity for THIS flood does not expose bedrock
                // until the flood can strip this store over its length.
                double blanket=max(0.,fill[i])*cell;
                c.q=1.65f*runoff[i]*powf(1+a,-.15f);
                double incoming=accumulate(load[i].begin(),load[i].end(),0.);
                // Interpolate the mass median within logarithmic sieve bins.
                constexpr float edgeD[]={.002f,.016f,.064f,.192f};
                constexpr float diam[]={.006f,.032f,.111f};
                double left=incoming*.5;
                c.d50=.032f;
                for(int l=0;l<3;l++){
                    if(left>load[i][l]){left-=load[i][l];continue;}
                    if(load[i][l]>0)c.d50=edgeD[l]*powf(edgeD[l+1]/edgeD[l],left/load[i][l]);
                    break;
                }
                // Manning, wide section. Iterate bank aspect once in
                // response to sediment cover and bank competence.
                double capacity=0;
                Flux cap{};
                c.cover=.5f;
                for(int pass=0;pass<2;pass++){
                    float aspect=(12+28*c.cover)/(1+.73f*hard*(1-c.cover));
                    float n=.028f+.042f*sqrtf(c.d50)+.034f*unit(c.s*6);
                    c.h=powf(c.q*n/(aspect*sqrtf(c.s)),.375f);
                    c.width=aspect*c.h;
                    capacity=0;
                    for(int l=0;l<3;l++){
                        float d=diam[l];
                        // Mobile grain stress discounted for form drag.
                        float shields=c.h*c.s/((1+9*c.s)*1.65f*d);
                        float critical=.0495f*powf(d/c.d50,-.34f);
                        double unitFlux=3.97*sqrt(1.65*9.81*d*d*d)*pow(max(0.f,shields-critical),1.5);
                        cap[l]=unitFlux*c.width*86400*load[i][l]/max(1.e-10,incoming);
                        capacity+=cap[l];
                    }
                    // At most two flow depths of loose bed within a migrating
                    // belt, bounded by the actual previous deposit.
                    double mobile=min(blanket,double(min(cell,6*c.width*dx)*2*c.h));
                    c.ratio=(incoming+mobile)/max(.00001,capacity);
                    c.cover=1-expf(-c.ratio);
                }
                // Approach equilibrium over several channel widths.
                double retained=0;
                for(int l=0;l<3;l++){
                    double excess=max(0.,load[i][l]-cap[l]);
                    double loss=excess*(1-exp(-dx*length(i,j)/(20+6*c.width)));
                    load[i][l]-=loss;retained+=loss;
                }
                c.stored=retained;deposit+=retained;
                // Wall migration competes with vertical bed lowering.
                // Dimensionless time available at this stage shortens
                // when excessive power can reach exposed bedrock.
                float mobility=c.cover/(.22f+(1-c.cover)*(.45f+9*c.s));
                float retreat=mobility*(1+unit(retained/max(1.,incoming)))/(.81f+.45f*hard);
                c.floor=c.width*(1.15f+2.7f*retreat);
                // Finite length available to exchange banks in one epoch.
                c.floor=min(c.floor,2*c.width+min(850.f,c.width*9));
                // van den Berg and Kleinhans, gravel-bed branch (SI).
                float power=9810*sqrtf(c.q)*c.valley/(3*powf(c.d50,.42f));
                c.mode=c.ratio<1||c.floor<2*c.width?0:power>=900?2:power>=90?1:0;
            }
            for(int l=0;l<3;l++){
                double v=load[i][l];
                // Fragmentation transfers one class, conserving solid volume.
                double broken=l?v*(1-exp(-length(i,j)*dx*(.000006+.00008*steep))):0;
                load[j][l]+=v-broken;if(l)load[j][l-1]+=broken;
                travel+=v*dx*length(i,j);
            }
        }
        if(abs(source-deposit-out)>1.e-7*source)throw runtime_error("sediment balance");
        printf("%.0fm %s solid m3/y source %.3f stored %.3f export %.3f residual %.3g mean travel %.1f m\n",
            dx,shape?"form":"stage",source,deposit,out,source-deposit-out,travel/source);
    }
    void positions();
    void form(string tag);
    void scour(Mantle,double*);
    void index(Grid& grid,string tag);
};

// The D8 graph determines tributary topology and flux. Locate a common
// bank-interpolated station, then relax the centre of flow through it.
// A downstream lag of curvature biases migration toward the outer bank.
void Network::positions(){
    vector<float2> centre(M),change(M);
    vector<float> bias(M);
    for(int i=0;i<M;i++){
        f[i].x=i%N;f[i].y=i/N;
        centre[i]=make_float2(f[i].x,f[i].y);
    }
    for(int i:order){
        int j=r[i];if(j<0||!f[i].q)continue;
        int a=main[i];
        if(a<0||!f[a].q)a=i;
        int x=i%N,y=i/N;
        int u=j%N-x,v=j/N-y;
        double l=z[ix(x-v,y+u)]-z[i],h=z[ix(x+v,y-u)]-z[i];
        float offset=clamp(float(.5*(h-l)/max(.001,l+h)),-.43f,.43f);
        // Unequal bank strength gives a persistently different retreat
        // distance even on a section where the two banks have equal head.
        float strength=(rock[ix(x+v,y-u)]-rock[ix(x-v,y+u)])*.5f;
        float turn=((x-a%N)*v-(y-a/N)*u)/(length(a,i)*length(i,j));
        float retain=expf(-dx/(3*max(dx,f[i].width)));
        bias[i]=retain*(a==i?0:bias[a])+(1-retain)*(strength*.27f-turn);
        float mobile=f[i].mode==1?1.f:.14f;
        float width=min(1.25f,.31f*f[i].floor/dx);
        offset+=width*bias[i]*mobile;
        offset=clamp(offset,-.49f-width*.21f,.49f+width*.21f);
        centre[i].x-=v*offset;centre[i].y+=u*offset;
        f[i].x=centre[i].x;f[i].y=centre[i].y;
    }
    for(int pass=0;pass<8;pass++){
        for(int i:order){
            int a=main[i],j=r[i];
            if(j<0||!f[i].q||a<0||!f[a].q)continue;
            // Do not straighten the tail of a tributary across its trunk.
            float mobility=.61f+.26f*f[i].cover;
            float x=.5f*(f[j].x+f[a].x)-centre[i].x;
            float y=.5f*(f[j].y+f[a].y)-centre[i].y;
            float scale=min(mobility,(.39f+.18f*min(3.f,f[i].floor/dx))/max(.001f,hypotf(x,y)));
            change[i]=make_float2(x*scale,y*scale);
        }
        for(int i:order)if(f[i].q){
            f[i].x=centre[i].x+change[i].x;
            f[i].y=centre[i].y+change[i].y;
        }
    }
}
void Network::form(string tag){
    vector<double> bed=z,add(M);
    vector<float> bench(M);
    auto cut=copyBack(g.cut),fill=copyBack(g.fill);
    double available=0,placed=0,excavated=0;
    for(int i:order){
        int j=r[i];auto c=f[i];
        if(!c.q||j<0)continue;
        float half=.5f*c.floor;
        int n=min(55,int(half*1.7f/dx+2));
        float distance=length(i,j)*dx;
        float depth=c.h,load=c.cover;
        float slope=(z[i]-z[j])/distance;
        float span=max(.001f,hypotf(f[j].y-c.y,c.x-f[j].x));
        float normalX=(f[j].y-c.y)/span,normalY=(c.x-f[j].x)/span;
        float retreat=half*(.5f+.5f*load);
        // A former high stand cuts a strath. Lower flow reworks only
        // the inner belt. Bounding by the upstream bed protects divides.
        for(int v=-n;v<=n;v++)for(int u=-n;u<=n;u++){
            int p=ix(i%N+u,i/N+v);
            if(edge(p)||p==i||area[p]>.35f*area[i])continue;
            float x=(p%N-c.x)*dx,y=(p/N-c.y)*dx;
            float along=y*normalX-x*normalY;
            if(fabsf(along)>.92f*distance)continue;
            float d=fabsf(x*normalX+y*normalY);
            if(d>1.55f*retreat)continue;
            float older=ease(.77f,1.08f,d/retreat);
            float datum=z[i]-clamp(slope,-c.s,1.5f*c.s)*along;
            float base=datum+depth*(.51f+older*2.35f)+.009f*d;
            float traction=ease(1.55f,1.06f,d/retreat);
            float removal=min(float(z[p]-base),.26f*retreat/(.82f+.36f*(rock[p]==2)));
            if(removal>0)bed[p]=min(bed[p],z[p]-traction*removal);
            if(older>.6f&&removal>0)bench[p]=1;
        }
    }
    if(dx<100){
        // A narrow inherited trough can trap all of a flood between two
        // samples. Compare damage across opposing banks at the scale of
        // a rock spur, then advect the bank preference along the valley.
        // Transfer failed bank material into the abandoned thalweg.
        auto damage=copyBack(g.damage);
        vector<float> drift(M),lateral(M);
        vector<double> refill(M);
        for(int i:order){
            int a=main[i],j=r[i];
            if(j<0||km(i)<.18f||a<0||!f[a].q)continue;
            int up=a,down=j;
            for(int k=1;k<max(2,int(70/dx));k++){
                if(main[up]>=0&&km(main[up])>.12f)up=main[up];
                if(r[down]>=0&&main[r[down]]==down)down=r[down];
            }
            float u=f[down].x-f[up].x,v=f[down].y-f[up].y;
            float len=max(.01f,hypotf(u,v));
            float nx=-v/len,ny=u/len;
            int x=i%N,y=i/N;
            float contrast=0;
            for(int k=1;k<=4;k++){
                float d=k*max(1.f,12.f/dx);
                int l=ix(roundf(x+nx*d),roundf(y+ny*d)),b=ix(roundf(x-nx*d),roundf(y-ny*d));
                contrast+=damage[l]-damage[b]+.21f*(rock[b]-rock[l]);
            }
            float keep=expf(-dx/85);
            drift[i]=keep*drift[a]+(1-keep)*contrast;
            // Include retreat over the entire interval, using the earlier
            // stream power rate on the reach rather than one flood.
            float lowering=6.7e-6f*sqrtf(km(i)*1.e6f)*f[i].s*(dx==2?23040:43200);
            float room=min(3.6f*dx,2.1f*f[i].width+.36f*f[i].floor+lowering);
            lateral[i]=tanhf(3.4f*drift[i])*room*ease(.18f,1.3f,km(i));
            float rim=min(min(x,999-x),min(y,999-y));
            lateral[i]*=ease(10,110,rim);
            if(dx>2)continue;
            float amount=lateral[i];
            float budget=abs(amount)*(.96f+min(.6f,3*f[i].s));
            double moved=0;
            for(int k=1;k<=4;k++){
                int p=ix(roundf(x+copysignf(float(k),amount)*nx),roundf(y+copysignf(float(k),amount)*ny));
                if(edge(p)||area[p]>.35f*area[i])break;
                float target=max(0.f,k*dx-abs(amount));
                float retreat=ease(1.25f,0,target/dx);
                double notch=z[i]+target*.38f+.03f*k*dx+min(.21f*abs(amount),2.4f);
                double take=min(double(budget),max(0.,bed[p]-notch)*retreat);
                if(take<=0)continue;
                bed[p]-=take;
                moved+=take;budget-=take;
            }
            refill[i]+=min(.72*moved,.43*abs(amount));
        }
        if(dx>2){
            // A resolved valley bends with the weakened bank. The old
            // implementation cut a shelf but kept its lowest grade in
            // the inherited trench. Instead excavate to the previous
            // thalweg grade *at the point of retreat*. Replace the
            // abandoned channel with the mobilized bank material.
            // Diffuse conflicting bank pulls over an adjacent spur.
            vector<float> aux(M);
            for(int pass=0;pass<14;pass++){
                for(int i:order){
                    int a=main[i],j=r[i];
                    if(a<0||j<0||km(i)<.18f||!f[a].q)continue;
                    float left=km(a)>.18f?lateral[a]:0.f;
                    float right=main[j]==i?lateral[j]:0.f;
                    aux[i]=.52f*lateral[i]+.24f*(left+right);
                }
                swap(aux,lateral);
            }
            vector<double> target(M,1.e9);
            vector<float> availableBank(M);
            vector<int> owner(M,-1);
            for(int i:order){
                int j=r[i],a=main[i];
                float amount=lateral[i];if(abs(amount)<.05f*dx||a<0||j<0)continue;
                int up=a,down=j;
                for(int k=1;k<5;k++){
                    if(main[up]>=0&&km(main[up])>.12f)up=main[up];
                    if(r[down]>=0&&main[r[down]]==down)down=r[down];
                }
                float u=f[down].x-f[up].x,v=f[down].y-f[up].y;
                float norm=1/max(.01f,hypotf(u,v));u*=norm;v*=norm;
                float slope=clamp(float(z[up]-z[down])/(dx*max(1.f,hypotf(f[down].x-f[up].x,f[down].y-f[up].y))),0.f,.45f);
                for(int y=-6;y<=6;y++)for(int x=-6;x<=6;x++){
                    int p=ix(i%N+x,i/N+y);
                    if(edge(p)||area[p]>2*area[i])continue;
                    float along=(x*u+y*v)*dx,across=(y*u-x*v)*dx;
                    if(abs(along)>1.1f*dx||abs(across-.5f*amount)>.5f*abs(amount)+1.55f*dx)continue;
                    float dist=abs(across-amount);
                    float wedge=max(0.f,dist-.23f*f[i].width);
                    double profile=z[i]-along*slope+.29f*wedge+.09f*abs(along);
                    if(profile<target[p]){target[p]=profile;owner[p]=i;}
                    availableBank[p]=max(availableBank[p],min(abs(amount)*.57f,1.15f*dx)*ease(.05f,.64f,abs(amount)/dx));
                }
            }
            // Match requests to upstream supply, including the rim
            // taper. No material can pay for a bar across a divide.
            double supply=0,placedBank=0;
            vector<double> loose(M),demand(M);
            for(int p=0;p<M;p++)if(owner[p]>=0){
                int station=owner[p];
                float rim=ease(5,100,min(min(p%N,999-p%N),min(p/N,999-p/N)));
                double scour=min(double(availableBank[p]),max(0.,bed[p]-target[p]));
                supply+=scour*rim;bed[p]-=scour;
                loose[station]+=.72*scour*rim;
                refill[p]=min(double(availableBank[p])*.72,max(0.,target[p]-z[p]));
                demand[station]+=refill[p]*rim;
            }
            for(int i:order){
                double paid=min(loose[i],demand[i]);
                if(r[i]>=0)loose[r[i]]+=loose[i]-paid;
                placedBank+=paid;
                demand[i]=demand[i]>0?paid/demand[i]:0;
            }
            for(int i=0;i<M;i++)if(owner[i]>=0)refill[i]*=demand[owner[i]];
            printf("%.0fm lateral scour %.0f bank return %.0f m3\n",dx,supply*cell,placedBank*cell);
        }
        // An abandoned reach cannot dam the still-active river above
        // its upstream stage. Flush excess back into the moving load.
        if(dx==2)for(int i:order){
            int j=r[i];if(j<0||km(i)<.18f)continue;
            double room=refill[i]+.37*max(0.,z[i]-z[j]);
            refill[j]=min(refill[j],room);
        }
        for(int i=0;i<M;i++){
            add[i]+=refill[i];
            available+=refill[i]*cell;placed+=refill[i]*cell;
        }
    }
    int junctions=0,fronts=0;
    vector<double> budget(M);
    for(int i:order)budget[i]=f[i].stored;
    for(int i:order){
        auto c=f[i];int j=r[i];
        if(!c.q||j<0)continue;
        // A falling grade at an unconfined junction or mountain front
        // releases gravel into a downstream sector. Infer a transport
        // slope at incipient motion from Manning and Shields.
        bool mouth=main[j]!=i&&km(j)>2*km(i);
        int a=main[i];
        float upstream=a<0?c.s:f[a].s;
        float receiving=f[j].s;
        double mass=budget[i];
        if(mouth&&receiving<c.s&&f[j].stored>0)
        {
            double share=double(f[j].stored)*area[i]/area[j];
            mass+=share;budget[j]-=share;
        }
        if(mass<=0)continue;
        float years=dx==100?1800:dx==2?38:200;
        double volume=years*mass;
        available+=volume;
        bool fan=receiving>0&&((mouth&&c.s>1.5f*receiving)||
                  (upstream>1.35f*receiving&&upstream>.019f&&c.s<upstream));
        float grade=clamp(.0495f*1.65f*c.d50/c.h,.003f,.19f);
        float radius=fan?cbrtf(6*volume/(1.86f*grade)):min(.56f*c.floor,dx*7);
        radius=clamp(radius,dx*.65f,dx*48);
        float ax=f[j].x-c.x,ay=f[j].y-c.y;
        if(a>=0&&f[a].q){ax=c.x-f[a].x;ay=c.y-f[a].y;}
        float inv=1/max(.01f,hypotf(ax,ay));ax*=inv;ay*=inv;
        float summit=z[i]+min(grade*radius,5*c.h);
        int n=int(radius/dx+1);
        size_t first=deposits.size();
        float footprint=0;
        double local=0;
        struct Patch {int p;float d;double head;};
        vector<Patch> sites;
        for(int y=-n;y<=n;y++)for(int x=-n;x<=n;x++){
            if(unsigned(i%N+x)>=N||unsigned(i/N+y)>=N)continue;
            int p=i+x+N*y;
            if(edge(p)||area[p]>2*area[i])continue;
            float d=hypotf(x,y)*dx;
            if(d>=radius||(fan&&dx*(x*ax+y*ay)<.60f*d))continue;
            // Do not jump a scarp or fill the receiving trunk.
            double base=bed[p]+add[p];
            if(fan){
                double head=base+d*grade;
                if(head<summit&&base>z[i]-grade*radius-3*c.h)sites.push_back({p,d,head});
                continue;
            }
            double m=3*volume*(1-d/radius)/(pi*radius*radius);
            m=min(m,min(z[i]+1.4*c.h-base,2.*c.h));
            m=min(m,(volume-local)/cell);
            if(m<=0)continue;
            add[p]+=m;local+=m*cell;
        }
        // Raise the apex to the highest level that the available volume
        // supports. The toe pinches out where the cone meets the old bed.
        if(!sites.empty()){
            double hi=summit,lo=hi;
            for(auto p:sites)lo=min(lo,p.head);
            for(int t=0;t<27;t++){
                double mid=(lo+hi)*.5,need=0;
                for(auto p:sites)need+=max(0.,mid-p.head);
                if(need*cell<=volume)lo=mid;else hi=mid;
            }
            for(auto p:sites)if(lo>p.head){
                add[p.p]+=lo-p.head;local+=(lo-p.head)*cell;footprint+=cell;
                deposits.push_back({int(fans.size()),p.p,p.d});
            }
        }
        placed+=local;
        if(fan&&footprint>=3*cell){
            fans.push_back({i,grade,footprint,float(local)});
            if(mouth)junctions++;else fronts++;
        }else deposits.resize(first);
    }
    if(dx==2){
        // Steep tributaries can bypass the capacity-limited main-river
        // store entirely. Route a small separate pulse of their angular
        // colluvium. Count each upstream debit in just one catchment.
        vector<double> chips(M);
        vector<float> fresh(M);
        double source=0,retained=0,passed=0;
        int patches=0;
        for(int i:order){
            int j=r[i];
            if(j<0){passed+=chips[i];continue;}
            double yield=.004*max(0.,cut[i])*cell;
            chips[i]+=yield;source+=yield;
            if(main[j]!=i&&km(i)>.008f&&km(j)>3*km(i)&&chips[i]>1&&f[j].q){
                int a=i;
                for(int n=0;n<12&&main[a]>=0;n++)a=main[a];
                float len=dx*hypotf(i%N-a%N,i/N-a/N);
                float rise=z[a]-z[i];
                float upstream=rise/max(dx,len);
                if(upstream>1.3f*f[j].s&&upstream>.045f){
                    float slope=clamp(.42f*upstream,.018f,.26f);
                    float radius=clamp(cbrtf(6*chips[i]/(1.86f*slope)),4.f,58.f);
                    int apex=i;
                    for(int k=0;k<.36f*radius/dx&&main[apex]>=0;k++)apex=main[apex];
                    float u=j%N-apex%N,v=j/N-apex/N;
                    float inv=1/max(1.f,hypotf(u,v));
                    u*=inv;v*=inv;
                    struct Site{int p;double level;};
                    vector<Site> sites;
                    int n=int(ceilf(radius/dx));
                    double hi=z[apex]+min(2.f,.67f*radius*slope),lo=hi;
                    for(int y=-n;y<=n;y++)for(int x=-n;x<=n;x++){
                        float d=dx*hypotf(x,y);
                        if(d>radius||dx*(x*u+y*v)<.54f*d)continue;
                        int p=ix(apex%N+x,apex/N+y);
                        if(edge(p)||area[p]>.35f*area[i])continue;
                        double height=bed[p]+add[p]+d*slope;
                        if(height>=hi||height<z[j]-f[j].h)continue;
                        sites.push_back({p,height});lo=min(lo,height);
                    }
                    for(int t=0;t<25;t++){
                        double mid=.5*(lo+hi),vol=0;
                        for(auto p:sites)vol+=max(0.,mid-p.level);
                        if(vol*cell<=chips[i])lo=mid;else hi=mid;
                    }
                    int covered=0;
                    for(auto p:sites){
                        double depth=max(0.,lo-p.level);
                        if(depth<=0)continue;
                        add[p.p]+=depth;fresh[p.p]+=float(depth);
                        retained+=depth*cell;chips[i]-=depth*cell;
                        covered++;
                    }
                    if(covered>=3)patches++;
                }
            }
            chips[j]+=chips[i];
        }
        placed+=retained;available+=source;
        printf("2m tributary fans %d pulse %.2f placed %.2f passed %.2f residual %.4g m3\n",
               patches,source,retained,passed,source-retained-passed);
        if(abs(source-retained-passed)>1.e-6*source)throw runtime_error("fan budget");
        ofstream cone(dir+"b1cone.bin",ios::binary);
        cone.write((char*)fresh.data(),M*sizeof(float));
    }
    int terraces=0;
    for(int i=0;i<M;i++){
        float rim=min(min(i%N,999-i%N),min(i/N,999-i/N));
        float active=dx==100?1:ease(5,100,rim);
        double loss=(z[i]-bed[i])*active,gain=add[i]*active;
        if(bench[i]&&loss>0)terraces++;
        placed-=(add[i]-gain)*cell;
        excavated+=loss*cell;
        bed[i]=z[i]+gain-loss;
        cut[i]+=loss-gain;
        fill[i]=max(0.,fill[i]-loss)+gain;
    }
    printf("%.0fm placed %.0f of %.0f m3 cut %.0f strath cells %d fan sites %d mouths %d breaks\n",
         dx,placed,available,excavated,terraces,junctions,fronts);

    if(dx==100){
        dump(tag+"pre",g.h); // matched pre-flood widths in rivers.py
        // Keep the terminal deposit separate from the inherited fill.
        ofstream layers(dir+"b0gravel.bin",ios::binary);
        if(!layers.write((char*)add.data(),M*sizeof(double)))throw runtime_error("gravel");
        ofstream terrace(dir+"b0bench.bin",ios::binary);
        if(!terrace.write((char*)bench.data(),M*sizeof(float)))throw runtime_error("bench");
    }
    ofstream fanFile(dir+tag+"fans.bin",ios::binary);
    fanFile.write((char*)fans.data(),sizeof(Fan)*fans.size());
    ofstream samples(dir+tag+"deposits.bin",ios::binary);
    samples.write((char*)deposits.data(),sizeof(Deposit)*deposits.size());
    upload(bed,g.h);upload(cut,g.cut);upload(fill,g.fill);
}

// A mobile mantle responds to secondary circulation. Estimate signed
// bend angle over a channel width, retain upstream momentum, and exchange
// sediment between opposite sides of each section. Heights are equivalent
// solid depths. Each exact debit has a matching credit in the same grid.
void Network::scour(Mantle m,double* scratch){
    auto soil=copyBack(g.soil),moved=copyBack(m.moved);
    vector<double> change(M);
    vector<float> bias(M);
    double sum=0;
    for(int i:order){
        int a=main[i],j=r[i];
        auto c=f[i];
        if(a<0||j<0||!f[a].q||c.width<dx||c.s<.001f)continue;
        int up=a,down=j;
        for(int k=1;k<c.width/dx;k++){
            if(main[up]>=0&&f[main[up]].q&&area[main[up]]>.44f*area[i])up=main[up];
            if(r[down]>=0&&main[r[down]]==down)down=r[down];
        }
        float u=c.x-f[up].x,v=c.y-f[up].y;
        float x=f[down].x-c.x,y=f[down].y-c.y;
        float turn=(u*y-v*x)/max(.01f,hypotf(u,v)*hypotf(x,y));
        float retain=expf(-dx/c.width);
        bias[i]=retain*bias[a]+(1-retain)*turn;
        float side=tanhf(4*bias[i]);
        float d=hypotf(x+u,y+v);
        if(d<1)continue;
        float nx=-(y+v)/d,ny=(x+u)/d;
        float tau=c.h*c.s/((1+9*c.s)*1.65f*c.d50);
        float mobile=unit(1-.0495f/tau);
        float room=min(min(i%N,999-i%N),min(i/N,999-i/N));
        float work=mobile*c.h*abs(side)*ease(12,65,room);
        for(int k=1;k<=ceilf(.6f*c.width/dx);k++){
            float r=copysignf(float(k),side);
            int src=ix(roundf(c.x-nx*r),roundf(c.y-ny*r));
            int dst=ix(roundf(c.x+nx*r),roundf(c.y+ny*r));
            if(edge(src)||edge(dst)||src==dst||area[dst]>.48f*area[i])continue;
            double take=work*.71f*ease(.79f,.24f,k*dx/c.width);
            take=min(take,max(0.,soil[src]+change[src]));
            take=min(take,max(0.,z[i]+1.12*c.h-z[dst]-change[dst]));
            change[src]-=take;change[dst]+=take;
            moved[src]+=take;sum+=take;
        }
    }
    for(int i=0;i<M;i++){z[i]+=change[i];soil[i]=max(0.,soil[i]+change[i]);}
    upload(z,g.h);upload(moved,m.moved);
    dump("b1exchange",upload(change,scratch));
    upload(soil,g.soil);
    printf("2m bank exchange %.3f m3\n",sum*cell);
}

// Ordered spatial bins let the renderer integrate actual wetted widths
// and exposed bars even where the floodplain spans many simulation cells.
void Network::index(Grid& grid,string tag){
    vector<Reach> lines;
    vector<vector<int>> cells(bins*bins);
    vector<float> active(M);
    vector<float> season;
    // Inundation of low straths and recently aggraded fan surfaces.
    // Use the nearest downstream channel as datum. Abandoned benches
    // above several flood depths retain their mature stand.
    if(dx==100){
        auto fill=copyBack(g.fill);
        vector<double> gravel(M);
        ifstream layers(dir+"b0gravel.bin",ios::binary);
        if(!layers.read((char*)gravel.data(),M*sizeof(double)))throw runtime_error("gravel");
        for(int i=0;i<M;i++){
            // Recent burial also disrupts the canopy away from the
            // present trunk. Count at most the surviving loose layer.
            float recent=ease(.03f,1.3f,min(fill[i],gravel[i]));
            active[i]=.75f*recent;
            int j=i;
            for(int n=0;n<10&&j>=0&&km(j)<6.f;n++)j=r[j];
            if(j<0||!f[j].q||km(j)<6.f)continue;
            Section c=f[j];
            float d=dx*hypotf(i%N-c.x,i/N-c.y);
            float dz=z[i]-z[j]-lake[j];
            float floor=ease(.64f*c.floor+dx,.19f*c.floor,d)*ease(3*c.h,.58f*c.h,dz);
            float scour=unit(c.floor/dx)*floor*.88f*c.cover;
            active[i]+=scour*(1-active[i]);
        }
    }
    if(dx==2&&g.runoff){
        season=copyBack(g.runoff);
        ifstream cone(dir+"b1cone.bin",ios::binary);
        if(!cone.read((char*)active.data(),M*sizeof(float)))throw runtime_error("fan surface");
        for(auto& d:active)d=.92f*ease(.001f,.12f,d);
    }
    auto point=[&](int i,int from){
        Section c=f[from];
        float width=c.width*(.83f-.16f*c.cover); // falling stage below the formative flood
        float work=unit(c.stored/(c.width*dx*.02f));
        float gravel=min(.46f*c.floor,c.width*(.37f+c.cover*(c.mode==2?1.36f:.38f)+1.7f*work));
        float level=z[i]+lake[i];
        if(!season.empty()){
            // Mean of 60 days of routed surface water. A parabolic
            // channel gives W proportional to sqrt(depth), hence
            // Q proportional to depth^(13/6) in wide Manning flow.
            float q=season[from]*cell/86400;
            float stage=powf(unit(q/c.q),6.f/13.f);
            // Bank relief over one formative width limits lateral
            // expansion. For fixed Q, deeper flow compensates W^-3/5.
            int up=main[from],down=r[from];
            if(up<0)up=from;
            float ax=down%N-up%N,ay=down/N-up/N;
            float span=clamp(.65f*c.width/dx,1.f,9.f)/max(1.f,hypotf(ax,ay));
            int left=ix(roundf(c.x-ay*span),roundf(c.y+ax*span));
            int right=ix(roundf(c.x+ay*span),roundf(c.y-ax*span));
            float banks=.5f*(z[left]+z[right])-z[from];
            float wide=1.42f-.83f*ease(.46f*c.h,2.1f*c.h,banks);
            width=c.width*sqrtf(stage)*wide;
            float depth=stage*c.h*powf(wide,-.6f);
            level+=depth;
            c.h=depth;
            gravel=min(.5f*c.floor,c.width*(.63f+.54f*c.cover));
        }
        return ThreadPoint{f[i].x,f[i].y,level,width,gravel,c.cover,c.h};
    };
    // Gravel bar fronts migrate down the main branch. A bifurcation
    // opens gradually across one bar and closes at its tail. Tributaries
    // enter the main thread. The two widths partition the stage width.
    vector<float> station(M),split(M),ox(M),oy(M);
    for(int i:order){
        int j=r[i];if(j<0||!f[i].q)continue;
        int a=main[i];
        if(a>=0&&f[a].q){
            station[i]=station[a]+dx*length(i,a)/max(dx*3,11*f[i].width);
            if(f[i].mode==2&&f[j].q){
                int bar=int(station[i]);
                float progress=station[i]-bar;
                float sign=rnd(bar+106)<.5f?-1.f:1.f;
                float bulge=4*progress*(1-progress);
                float u=f[j].x-f[a].x,v=f[j].y-f[a].y;
                float d=sign*bulge*min(.39f*f[i].floor,3.8f*f[i].width)/(dx*max(.1f,hypotf(u,v)));
                split[i]=.39f*sqrtf(bulge);ox[i]=-v*d;oy[i]=u*d;
            }
        }
    }
    int forks=0;
    for(int i:order){
        int j=r[i];if(j<0||!f[i].q)continue;
        int next=(main[j]==i&&f[j].q&&area[j]<2*area[i])?j:i;
        ThreadPoint a=point(i,i),b=point(j,next);
        bool through=main[j]==i;
        int branches=split[i]>0||(through&&split[j]>0)?2:1;
        forks+=branches-1;
        for(int branch=0;branch<branches;branch++){
        auto moveBank=[&](ThreadPoint p,int k,bool active){
            float share=active?split[k]:0;
            float offset=branch?1-share:-share;
            if(active){p.x+=offset*ox[k];p.y+=offset*oy[k];}
            p.width*=branch?share:1-share;
            if(branch)p.apron*=share;
            else p.apron*=1-.76f*share;
            return p;
        };
        ThreadPoint a0=a,b0=b;
        a=moveBank(a,i,true);b=moveBank(b,j,through);
        float radius=max(a.apron,b.apron)/dx;
        int id=int(lines.size());
        lines.push_back({a,b});
        int x0=max(0,int(min(a.x,b.x)-radius-1)),y0=max(0,int(min(a.y,b.y)-radius-1));
        int x1=min(999,int(max(a.x,b.x)+radius+1)),y1=min(999,int(max(a.y,b.y)+radius+1));
        for(int y=y0/4;y<=y1/4;y++)for(int x=x0/4;x<=x1/4;x++)
            cells[x+bins*y].push_back(id);
        float u=b.x-a.x,v=b.y-a.y;
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            int p=x+N*y;
            float t=unit(((x-a.x)*u+(y-a.y)*v)/max(.001f,u*u+v*v));
            float d=hypotf(x-a.x-t*u,y-a.y-t*v);
            float dz=z[p]-a.z-t*(b.z-a.z);
            float score=ease(radius+.5f,radius-.5f,d)*unit(radius*2)*ease(3*f[i].h,.3f*f[i].h,dz);
            if(dx==2)score*=ease(.08f,-.04f,dz);
            active[p]=max(active[p],score);
        }
        a=a0;b=b0;
        }
    }
    if(dx==2){
        ofstream profile(dir+"b1stage.bin",ios::binary);
        if(!profile.write((char*)lines.data(),lines.size()*sizeof(Reach)))throw runtime_error("stage profile");
    }
    printf("%.0fm branching links %d\n",dx,forks);
    vector<int> offset,index;
    for(auto& bin:cells){
        offset.push_back(int(index.size()));index.insert(index.end(),bin.begin(),bin.end());
    }
    offset.push_back(int(index.size()));
    grid.stream={upload(offset),upload(index),upload(lines),upload(active)};
    ofstream data(dir+tag+"sections.bin",ios::binary);
    for(int i:order)if(f[i].q){
        data.write((char*)&i,4);data.write((char*)&r[i],4);
        data.write((char*)&area[i],4);data.write((char*)&f[i],sizeof(Section));
    }
    dump(tag+"active",grid.stream.active);
    printf("%.0fm spatial index %zu links %zu entries\n",dx,lines.size(),index.size());
}
}
void floodplain(Grid& g,string tag,bool shape){
    double t=stamp();
    Network network(g);
    network.transport(shape);
    network.positions();
    if(shape)network.form(tag);
    else network.index(g,tag);
    printf("shared %.0fm %s %.4f s\n",g.dx,shape?"earthwork":"hydraulics",stamp()-t);
}

void scourBends(Grid g,Mantle m,double* scratch){
    Network net(g);
    net.transport(false);
    net.positions();
    net.scour(m,scratch);
}

// Late paraglacial evacuation of part of the unretained grindings.
// Debit the source cut once. Accommodation is solved by volume along
// each reach on the actual bed. Leave the residual for lower reaches.
void outwash(Grid g){
    Network net(g);
    auto h=net.z;
    auto cut=copyBack(g.cut),fill=copyBack(g.fill);
    auto grinding=device<float>(),thick=device<float>();
    restore("glCut",grinding);restore("glMax",thick);
    auto generated=copyBack(grinding),ice=copyBack(thick);
    GPU(cudaFree(grinding));GPU(cudaFree(thick));reserved-=M*8;
    vector<double> load(M);
    double source=0,placed=0,out=0;
    for(int i:net.order){
        int j=net.r[i];
        if(j<0){out+=load[i];continue;}
        double released=.18*generated[i];
        source+=released;load[i]+=released;
        if(net.area[i]>=100 && load[i]>.01){
            float valley=0;
            net.slope(i,valley);
            // Exchange length increases with valley gradient. Thick
            // streams of former ice leave more lateral accommodation.
            float settle=ease(.115f,.006f,valley);
            // Aggradation continues below the terminus as long as
            // there is still supply. The local valley scale follows
            // the square root of the upstream catchment area.
            float relief=fmaxf(ice[i],fminf(350,16*sqrtf(net.km(i))));
            float reach=100+2.25f*relief;
            int n=min(19,int(ceilf(reach/100)));
            int u=i,v=i;
            for(int t=0;t<6;t++){
                if(net.main[u]>=0)u=net.main[u];
                if(net.r[v]>=0)v=net.r[v];
            }
            float dx=v%N-u%N,dy=v/N-u/N,d=max(1.f,hypotf(dx,dy));
            dx/=d;dy/=d;
            double stage=net.z[i]+net.lake[i];
            // An unconfined gravel train cannot grow a vertical dam
            // across a low-gradient trunk. Stop accepting suspended
            // load when the upstream stage plus a bankfull depth is
            // reached. The bypassed fraction travels to the next site.
            double bankfull=.68*pow(net.km(i),.30);
            double head=max(0.,net.z[u]+net.lake[u]-stage);
            double maxRise=.44*relief*settle;
            if(g.processes&Subgrid)maxRise=min(maxRise,head+bankfull);
            // Exchange is high in freshly exposed troughs. On the
            // lowland plain most remaining silt bypasses the bed.
            double parcel=load[i]*(.0002+.014*settle)*(.073+.927*ease(0,120,ice[i]));
            if(net.lake[i]>1)parcel=.049*load[i];
            struct Cell{int index;double level;};
            vector<Cell> section;
            for(int y=-n;y<=n;y++)for(int x=-n;x<=n;x++){
                float along=(dx*x+dy*y)*100;
                if(abs(along)>185||hypotf(x,y)*100>reach)continue;
                int p=ix(i%N+x,i/N+y);
                if(edge(p))continue;
                double level=h[p]+along*min(valley,.06f);
                if(level>stage+maxRise||level<net.z[i]-60)continue;
                section.push_back({p,level});
            }
            sort(section.begin(),section.end(),[](Cell a,Cell b){return a.level<b.level;});
            double sum=0,top=0;int size=0;
            for(auto p:section){
                if(size && p.level>=top)break;
                sum+=p.level;
                top=min(stage+maxRise,(sum+parcel)/++size);
            }
            for(int k=0;k<size;k++){
                int p=section[k].index;
                double dz=max(0.,top-section[k].level);
                h[p]+=dz;fill[p]+=dz;cut[p]-=dz;
                placed+=dz;load[i]-=dz;
            }
        }
        load[j]+=load[i];
    }
    printf("outwash km3 mobilized %.5f placed %.5f out %.5f residual %.4g\n",source*1.e-5,placed*1.e-5,out*1.e-5,(source-placed-out)*1.e-5);
    if(abs(source-placed-out)>1.e-6*source)throw runtime_error("outwash budget");
    upload(h,g.h);upload(fill,g.fill);upload(cut,g.cut);
}
