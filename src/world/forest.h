#pragma once
#include "pool.h"
#include <cstddef>
namespace e1 {
constexpr u32 crownVersion=12;
struct SiteRecord {
    u32 key; float warmth; u32 history; Vec root; float productivity;
    u32 downhill=0,neighbour=0;
    float soil=0,water=0,snow=0;
    static Vec unpack(u32 x){
        return {(float(x&65535)-32768)/32767,(float(x>>16)-32768)/32767,0};
    }
    float potential()const{
        float moisture=clamp01(1-1.6f*fabsf(water-.61f));
        float supply=.78f+.16f*clamp01(soil/.22f)+.15f*moisture;
        return fminf(1.13f,(.35f+.65f*warmth)*productivity*supply);
    }
    template<class Tree> void configure(Tree& g,float pressure,u32 version=crownVersion)const{
        g.stand=version>=12;g.detailed=true;g.conditions.pressure=pressure;
        g.sheltered=version>=9;g.localExposure=version>=10;g.boundedExposure=version>=11;
        g.slope=unpack(downhill);g.neighbour=unpack(neighbour);
        g.snow=.65f+.93f*snow;
    }
    u32 age()const{return history&255;}
    bool dead()const{return history&65280;}
};
static_assert(sizeof(SiteRecord)==48);
inline bool readable(u32 version){return version>=8 && version<=crownVersion;}
struct Cloud {u32 xy,za,material,tensor,spread,cell,lo,hi;};
static_assert(sizeof(Cloud)==32);
struct Crown {
    SiteRecord site;
    float height,pressure;
    u32 nodes,used[4];
    float dbh;
    u32 baseMm,browsed,tops,snaps,deadAxes;
    u32 version=crownVersion;
    // Signed x/y supports of the living crown and of its top tenth.
    // Last two entries are maximum living lateral z and live branch count.
    u32 form[10]{};
    u32 size()const{return 28*site.age()+sizeof(Cloud)*(used[0]+used[1]+used[2]+used[3]);}
};
static_assert(sizeof(Crown)==144 && offsetof(Crown,baseMm)==80);

struct Slot {
    Crown crown;
    u32 index;
    float distance;
};
inline std::vector<Slot> pins;
inline u32 published=0;
inline std::function<void()> planDetails;
inline Crown focusCrown{};
inline std::vector<char> focusData;
struct Joint {Vec end;float r;u32 section,low,high;};
static_assert(sizeof(Joint)==28);
}
