#pragma once
#include "core/budget.h"
#include <functional>
#include "core/elements.h"
namespace e1 {
using namespace ws;
// Decimal bytes. Leave 850 MB of 2 GB for runtime, command and driver allocations.
constexpr u64 ceiling=1'150'000'000;
constexpr u32 seeds=8, limit=400000, atlas=256, side=512, rows=768;
// Paired depth atlases preserve wood behind needles when a tree dies.
constexpr u32 atlasWords=seeds*8*side*rows;
constexpr u32 dataStart=atlas+2*atlasWords*4;

struct Range { u32 base,n,seed,age,visible; float height; u32 list; float pixel; };
static_assert(sizeof(Range)==32);
struct Trial { u32 seed=0; float heights[4]{}; };
extern Trial trial;
struct Specimen {
    u32 seed=0,age=40,closed=0,n=0;
    float height=0,base=0;
    Vec focus{},lean{};
    u32 offset=0;
};
extern Specimen specimen;
inline bool seriesMode=false;
inline std::vector<Specimen> snapshots;
constexpr u32 maxNodes=1400000;
// Study masks always use the full graph and never sample either depth atlas.
inline u32 stateStart(){return trial.seed?atlas:dataStart;}
inline u32 poolBytes(){return specimen.seed?(seriesMode?3000000:maxNodes)*96:stateStart()+(trial.seed?310000000:210000000);}
void populate(void* memory,void* fence,u64 allocation,const void* luid,Budget& budget,
              bool compare,std::vector<Segment>& reference,std::function<void()> sample);
}
