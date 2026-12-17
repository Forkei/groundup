#pragma once
#include "pools.h"

namespace ws {
// One work item per existing segment. A writer owns only its segment and
// the three disjoint spans it requested. Never inspect a neighbour mid-write.
template<class Rule> struct CountOutputs {
    Rule rule;
    const Segment* segments;
    Counts* prefix;
    WS_HD void operator()(u32 i) const {
        // Rank outputs by stable parent ID, including after a spatial reorder.
        const Segment& s = segments[i];
        prefix[s.id] = rule.count(s);
    }
};
template<class Rule> struct WriteOutputs {
    Rule rule;
    State state;
    Counts old;
    const Counts* prefix;
    WS_HD void operator()(u32 i) const {
        u32 id = state.segments[i].id;
        Counts begin = id ? old + prefix[id-1] : old;
        rule.write(state.segments[i],state,begin);
    }
};
template<class Backend, class Rule> void step(World<Backend>& world, Rule rule) {
    u32 n = world.segments.count;
    Buffer<Backend,Counts> prefix(world.budget,"step prefix",n);
    Backend::each(n,CountOutputs<Rule>{rule,world.segments.data,prefix.data});
    Counts extra = Backend::scan(prefix.data,n,world.budget);
    world.require(extra);
    Backend::each(n,WriteOutputs<Rule>{rule,world.state(),world.counts(),prefix.data});
    Backend::finish();
    world.segments.count += u32(extra.segments);
    world.buds.count += u32(extra.buds);
    world.rings.count += u32(extra.rings);
}
} // namespace ws
