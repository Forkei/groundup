#include "world/device.h"
#include "world/forest.h"
#undef far
#include "fields.cuh"
// DXGI accounts for resident driver and kernel storage in addition to
// the arrays allocated here. Query this process on CUDA's own adapter.
static e1::ComPtr<IDXGIAdapter3> adapter;
static size_t localPeak=0;
void watchCard(){
    LUID id{};
    cudaDeviceProp props{};
    GPU(cudaGetDeviceProperties(&props,0));
    memcpy(&id,props.luid,sizeof(id));
    e1::ComPtr<IDXGIFactory4> factory;
    using e1::checked;
    DX(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    DX(factory->EnumAdapterByLuid(id,IID_PPV_ARGS(&adapter)));
}
void check(){
    if(adapter){
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        using e1::checked;
        DX(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&info));
        localPeak=max(localPeak,size_t(info.CurrentUsage));
        if(const char* mb=getenv("WS_GPU_LIMIT_MB"))if(localPeak>stoull(mb)*1000000)throw runtime_error("GPU memory above WS_GPU_LIMIT_MB: "+to_string(localPeak));
    }
    e1::cardBoundary();
}
template<class T> void releasePlane(T*& ptr,size_t count=M){
    GPU(cudaFree(ptr));ptr=nullptr;
    reserved-=sizeof(T)*count;
}
__global__ void thin(const double* a,float* b,int s){
    CELL;if(i%N%s||i/N%s)return;
    b[i%N/s+(i/N/s)*(N/s)]=float(a[i]);
}
void retire(Grid& g,Weather& sky,Melt& m){
    releasePlane(g.cut);releasePlane(g.exported);
    if(g.frame){int s=g.stride();float* lift=device<float>(M/(s*s));thin<<<G,B>>>(g.rise,lift,s);g.lift=lift;g.frame=nullptr;}
    releasePlane(g.rise);
    if(g.dx<100)releasePlane(g.fill); // inherited deposits supply surface clasts
    releasePlane(g.feed);releasePlane(g.u);
    releasePlane(m.wind);releasePlane(m.rain);releasePlane(m.total);releasePlane(m.liquid);
    releasePlane(sky.T);releasePlane(sky.sun); // aerial exposure still needs sky.energy
}
Grove readCrowns(){
    ifstream f(dir+"crowns/trees.bin",ios::binary);
    if(!f)f.open("data/trees.bin",ios::binary);
    vector<Form> forms;
    vector<e1::Cloud> clouds;
    while(forms.size()<96){
        e1::Crown c;
        if(!f.read((char*)&c,sizeof c)||c.version!=12||c.size()>20000000)throw runtime_error("crown file");
        if(c.site.dead()||c.height<3||c.used[0]==0){f.seekg(c.size(),ios::cur);continue;}
        f.seekg(28*c.site.age(),ios::cur);
        int start=int(clouds.size()),n=c.used[0];
        clouds.resize(start+n);
        if(!f.read((char*)&clouds[start],n*32))throw runtime_error("short cloud");
        f.seekg(c.size()-28*c.site.age()-32*n,ios::cur);
        float leaf=0;
        for(int k=start;k<start+n;k++){
            auto a=clouds[k].za>>16;int exp=(a>>10)&31;
            leaf+=ldexpf(float((a&1023)+(exp?1024:0)),max(1,exp)-25)*(clouds[k].material&255)/255;
        }
        forms.push_back({start,n,leaf,c.height,.64f*c.site.age()});
    }
    Grove g{device<Form>(forms.size()),device<e1::Cloud>(clouds.size())};
    GPU(cudaMemcpy(g.forms,forms.data(),forms.size()*sizeof(Form),cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(g.cloud,clouds.data(),clouds.size()*sizeof(e1::Cloud),cudaMemcpyHostToDevice));
    return g;
}
// Two sediment package populations. Accumulate thickness instead
// of displacing one contact from each station of a regular clock.
float* deposition(unsigned seed){
    vector<float> table(1025);
    table[0]=-18000;
    for(int k=0;k<1024;k++){
        unsigned id=hash32(seed^hash32(k+137));
        float r=sqrtf(-2*logf(fmaxf(.000001f,rnd(id))));
        float normal=r*cosf(2*pi*rnd(id+1));
        float median=rnd(id+2)<.60f?36.f:119.f;
        float dz=fminf(440,fmaxf(7,median*expf(.63f*normal)));
        table[k+1]=table[k]+dz;
    }
    if(table.back()<40000)throw runtime_error("short stratigraphic column");
    vector<float> dz;
    for(int k=0;k<1024;k++)dz.push_back(table[k+1]-table[k]);
    sort(dz.begin(),dz.end());
    printf("depositional package thickness metres p10/50/90 %.2f %.2f %.2f\n",dz[102],dz[512],dz[921]);
    auto levels=device<float>(1025);
    GPU(cudaMemcpy(levels,table.data(),1025*sizeof(float),cudaMemcpyHostToDevice));
    return levels;
}
#ifndef COLUMN_CROP
void testPulses(Grid,Work,bool);
int main(int argc,char** argv)try{
    e1::guard();check();watchCard();
    unsigned seed=argc>1?stoul(argv[1]):12073;
    Grid coarse(100,0,0);
    Work w;
    double t=stamp();
    string mode=argc>2?argv[2]:"all";
    if(mode=="laws"){void laws();laws();check();GPU(cudaDeviceReset());return 0;}
    bool trial=mode=="test";
    if(trial&&argc!=5)throw runtime_error("test requires a nest mask and a fixed destination");
    if(mode=="short"&&argc<4)throw runtime_error("short requires a process mask");
    unsigned arm=trial?stoul(argv[3]):SplitFlow|Mobile|Crest;
    int fixed=trial?stoi(argv[4]):0;
    constexpr unsigned switches=NoJoints|SplitFlow|NoRelease|NoApron|LegacyTraces|Plain|DryRock|Planar|Mobile|Crest;
    if(trial&&((arm&~switches)||fixed<0||fixed>=M||
              abs(fixed%N-500)>188||abs(fixed/N-500)>258))
        throw runtime_error("unknown switch or destination outside camera search");
    coarse.rules=argc>3&&!trial&&mode!="short"?stoul(argv[3]):rangeRules;
    coarse.processes=argc>4&&!trial?stoul(argv[4]):parentProcesses;
    if(mode=="short"){
        coarse.rules&=~Ice;
        coarse.rules|=FixedSweeps;
        coarse.processes=stoul(argv[3]);
    }
    printf("land processes %u\n",coarse.processes);
    if(mode=="twin")coarse.rules&=~Ice;
    auto contacts=deposition(seed);
    if(coarse.rules&Packages)coarse.contacts=contacts;
    coarse.resistance=device<float>();
    coarse.runoff=device<float>();
    coarse.ice=device<float>();
    printf("B0 process mask %u\n",coarse.rules);
    if(mode=="fixed"||mode=="var"){
        filesystem::create_directories(dir+"pulses");
        initialize(coarse,seed);
        testPulses(coarse,w,mode=="var");
        printf("shared %s 80 periods %.4f s DXGI local peak %zu\n",mode.c_str(),stamp()-t,localPeak);
        GPU(cudaDeviceReset());
        return 0;
    }
    bool resume=trial||mode=="resume"||mode=="look"||mode=="refine"||mode=="flanks";
    if(resume){
        restore("glLate",coarse.ice);restore("b0cut",coarse.cut);restore("b0fill",coarse.fill);restore("b0h",coarse.h);restore("b0to",coarse.to);restore("b0area",coarse.area);
        restore("b0lake",coarse.lake);restore("b0unit",coarse.rock);restore("b0u",coarse.u);
    }else if(mode=="given"){
        // Land of the irregular mesh solver (join.cpp): 12.72 Myr under the
        // same uplift. The last 320 kyr with ice then run on it here.
        initialize(coarse,seed);
        int* unit=device<int>();
        restore("inunit",unit);restore("inh",coarse.h);restore("inu",coarse.u);
        restore("inrise",coarse.rise);restore("inresist",coarse.resistance);
        restore("infill",coarse.fill);
        GPU(cudaMemset(coarse.base,0,M*sizeof(float)));
        coarse.given=unit;coarse.frame=coarse.rise;
        void historyRun(Grid,Work,int,int,double,bool,string);
        historyRun(coarse,w,310,390,40000,false,"");
        dump("glSpill",coarse.lake);
        valley(coarse,w);
        printf("shared given B0 %.4f s\n",stamp()-t);
        coarse.save("b0");
        coarse.given=nullptr;releasePlane(unit);
    }else{
        initialize(coarse,seed);
        if(mode=="short"){
            evolve(coarse,w,176,40000);
            auto tag="short"+to_string(coarse.processes);
            dump(tag+"h",coarse.h);dump(tag+"a",coarse.area);dump(tag+"r",coarse.to);
            printf("shared short B0 %.4f s DXGI local peak %zu\n",stamp()-t,localPeak);
            GPU(cudaDeviceReset());
            return 0;
        }
        evolve(coarse,w,390,40000);
        // Separate pre-outwash basins from any subsequent dams.
        if(mode=="twin")dump("twSpill",coarse.lake);
        else if(coarse.rules&Ice)dump("glSpill",coarse.lake);
        // Matched parent-only control. Change only the outwash
        // head cap, after the last erosion and failure step.
        if(mode=="uncapped")coarse.processes&=~Subgrid;
        valley(coarse,w);
        double seconds=stamp()-t;
        printf("shared B0 %.4f s %.2f yr/s\n",seconds,12720000/seconds);
        coarse.save("b0");
        if(mode=="twin"){
            dump("twH",coarse.h);dump("twA",coarse.area);dump("twL",coarse.lake);dump("twR",coarse.to);
        }
        if(mode=="b0"||mode=="uncapped"||mode=="twin"){
            printf("DXGI local peak %zu\n",localPeak);
            GPU(cudaDeviceReset());
            return 0;
        }
    }
    floodplain(coarse,"b0",false);
    Weather sky;
    Key* best=device<Key>(1);
    t=stamp();weather(coarse,coarse,sky,sky);
    double glacierStart=stamp();
    modernIce(coarse,sky);
    printf("shared present ice %.4f s (included in B0 weather)\n",stamp()-glacierStart);
    selectWindow(coarse,sky,best);
    int centre=int(copyBack(best,1)[0]);
    if(mode=="given")while(!centre&&coarse.site>1260){
        // Lower land than the one the rule was set for: step down by 100 m.
        coarse.site-=100;if(coarse.site<1960)coarse.band+=.35f;
        selectWindow(coarse,sky,best);
        centre=int(copyBack(best,1)[0]);
    }
    printf("camera site: stream above %.0f m, climate band %.2f\n",coarse.site,coarse.band);
    if(!centre)throw runtime_error("no treeline crossing");
    printf("shared B0 weather %.4f s centre %d,%d\n",stamp()-t,centre%N,centre/N);
    sky.save("b0");
    Grid fine(2,(centre%N-10)*100-49,(centre/N-10)*100-49);
    if(mode=="given")fine.frame=fine.rise;
    fine.processes|=arm;
    if(arm&Plain)fine.processes&=~Contacts;
    fine.inletHead=device<float>();
    fine.contacts=contacts;fine.slopeFields();
    Weather local;
    Mantle mantleState;
    t=stamp();
    double tileStart=t;
    if(mode=="look"||mode=="flanks"){
        fine.restoreSlopes("b1");restore("b1fill",fine.fill);restore("b1cut",fine.cut);restore("b1h",fine.h);restore("b1to",fine.to);restore("b1area",fine.area);
        restore("b1lake",fine.lake);restore("b1unit",fine.rock);restore("b1soil",fine.soil);
        restore("b1made",mantleState.made);restore("b1runout",mantleState.runout);restore("b1lost",mantleState.lost);
        restore("b1feed",fine.feed);restore("b1moved",mantleState.moved);
        weather(fine,coarse,local,sky);
    }else{
        refine(fine,coarse,centre);
        evolve(fine,w,96,240);
        valley(fine,w);
        printf("shared B1 refinement %.4f s\n",stamp()-t);
        t=stamp();
        mantle(fine,w,mantleState);
        weather(fine,coarse,local,sky);
        printf("shared B1 soil and weather %.4f s\n",stamp()-t);
        fine.saveSlopes("b1");fine.save("b1");local.save("b1");
        if(mode=="refine"||mode=="form")mantleState.save();
    }
    ofstream(dir+"centre.txt")<<centre%N<<" "<<centre/N;
    if(mode=="form"||mode=="refine"){
        e1::memory("host");
        GPU(cudaDeviceReset());
        return 0;
    }
    double tileSeconds=stamp()-tileStart;
    Melt winter,snow;
    Water water;
    t=stamp();
    seasonCycle(coarse,sky,winter,nullptr,w,coarse);
    winter.save("b0");
    tileStart=stamp();
    seasonCycle(fine,local,snow,&water,w,coarse);
    printf("shared snow + liquid %.4f s\n",stamp()-t);
    fine.runoff=water.stream;
    floodplain(fine,"b1",false);
    snow.save("b1");water.save();
    tileSeconds+=stamp()-tileStart;
    Life alpine,patch;
    Grove grove=readCrowns();
    t=stamp();
    potentialCover(coarse,sky,mantleState,water,winter,alpine);
    alpine.save("b0");
    tileStart=stamp();
    biology(fine,local,mantleState,water,snow,patch,w,grove,seed,{coarse,sky,alpine,winter,nullptr});
    printf("shared cover and litter %.4f s\n",stamp()-t);
    mantleState.save();patch.save("b1");
    if(mode!="look"&&mode!="flanks")
        printf("shared 2m tile including exports %.4f s\n",tileSeconds+stamp()-tileStart);
    // Resolve the flanks outside the 2 km patch with the same solver.
    // B1 still takes its datum and through-flow directly from B0.
    Surface site{fine,local,patch,snow};
    int target=destinationPoint(site,mantleState,water,best);
    if(trial)target=fixed;
    int cx=int(roundf(fine.x(target)/100)),cy=int(roundf(fine.y(target)/100));
    releasePlane(water.ground);releasePlane(water.evap);releasePlane(water.spring);
    releasePlane(water.out);releasePlane(water.imported);releasePlane(water.inter);releasePlane(water.drain);
    releasePlane(mantleState.lost);releasePlane(mantleState.made);
    releasePlane(mantleState.runout); // cumulative soil movement drives the near scree layer
    // The parent ice surface and two velocity planes stay resident.
    releasePlane(patch.incoming);releasePlane(patch.respired);
    releasePlane(alpine.incoming);releasePlane(alpine.respired);
    releasePlane(fine.inletHead);
    retire(coarse,sky,winter);retire(fine,local,snow);
    site.g.frame=fine.frame;site.g.lift=fine.lift; // the copy made above keeps the live uplift map
    auto solveFlanks=[&](Flanks& tile,string tag){
        t=stamp();
        tile.g.processes|=arm|Continuum|Radial|Support;
        if(arm&Plain)tile.g.processes&=~Contacts;
        tile.g.contacts=contacts;tile.g.slopeFields();if(mode=="given")tile.g.frame=tile.g.rise;
        if(mode=="look" && filesystem::exists(dir+tag+"to.bin")){
            restore(tag+"rise",tile.g.rise);restore(tag+"export",tile.g.exported);restore(tag+"base",tile.g.base);
            tile.g.restoreSlopes(tag);restore(tag+"fill",tile.g.fill);restore(tag+"unit",tile.g.rock);restore(tag+"feed",tile.g.feed);restore(tag+"cut",tile.g.cut);
            restore(tag+"to",tile.g.to);restore(tag+"area",tile.g.area);
            restore(tag+"h",tile.g.h);restore(tag+"lake",tile.g.lake);
        }else{
            refine(tile.g,coarse,cx+cy*N);
            evolve(tile.g,w,48,900);
            valley(tile.g,w);
            tile.g.saveSlopes(tag);dump(tag+"fill",tile.g.fill);dump(tag+"unit",tile.g.rock);dump(tag+"feed",tile.g.feed);dump(tag+"cut",tile.g.cut);
            dump(tag+"to",tile.g.to);dump(tag+"area",tile.g.area);
            dump(tag+"h",tile.g.h);dump(tag+"lake",tile.g.lake);
        }
        floodplain(tile.g,tag,false);
        weather(tile.g,coarse,tile.c,sky);
        seasonCycle(tile.g,tile.c,tile.m,nullptr,w,coarse);
        dump(tag+"energy",tile.c.energy);
        dump(tag+"snow",tile.m.snow);
        dump(tag+"rainfall",tile.m.total);dump(tag+"liquid",tile.m.liquid);
        dump(tag+"rise",tile.g.rise);dump(tag+"export",tile.g.exported);dump(tag+"base",tile.g.base);
        printf("shared %.0fm flanks %.4f s\n",tile.g.dx,stamp()-t);
        printf("solver allocations %zu\n",reserved);
        retire(tile.g,tile.c,tile.m);
    };
    Flanks flanks{Grid(10,(cx-50)*100-45,(cy-50)*100-45)};
    solveFlanks(flanks,"flank");
    Flanks upper{Grid(25,(cx-125)*100-37.5f,(cy-125)*100-37.5f)};
    solveFlanks(upper,"upper");
    releasePlane(w.a);releasePlane(w.b);releasePlane(w.c);releasePlane(w.d);
    releasePlane(w.p);releasePlane(w.q);releasePlane(w.dh);releasePlane(w.ds);
    releasePlane(w.level);releasePlane(w.tag);releasePlane(w.counts,8192);
    if(arm&Plain)coarse.processes|=Plain;
    shoot({coarse,sky,alpine,winter},site,mantleState,water,grove,target,flanks,upper);
    check();
    printf("render allocations %zu DXGI local peak %zu\n",reserved,localPeak);e1::memory("host");
    GPU(cudaDeviceReset());
}catch(exception& e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
#endif
