#pragma once
#include "pools.h"

namespace ws {
// SplitMix64 finalizer. Unsigned arithmetic wraps on both targets.
WS_HD inline u64 mix(u64 x) {
    x = (x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x = (x^(x>>27))*0x94d049bb133111ebull;
    return x^(x>>31);
}
WS_HD inline u64 bytes(u64 seed, const void* ptr, u64 n) {
    auto p = static_cast<const unsigned char*>(ptr);
    for (u64 i=0; i<n; ++i) seed = (seed^p[i])*1099511628211ull;
    return seed;
}
struct SegmentHash {
    State state;
    WS_HD u64 operator()(u32 i) const {
        // Hash every logical byte in year/sector order, never the storage offset.
        static_assert(sizeof(Segment)==64);
        Segment s = state.segments[i];
        u32 offset = s.rings.offset;
        s.rings.offset = 0;
        u64 h = bytes(mix((1ull<<32)|s.id),&s,sizeof(s));
        if (s.rings.size()) h = bytes(h,state.rings+offset,s.rings.size()*sizeof(Ring));
        return mix(h);
    }
};
struct BudHash {
    const Bud* buds;
    WS_HD u64 operator()(u32 i) const {
        static_assert(sizeof(Bud)==28);
        return mix(bytes(mix((2ull<<32)|buds[i].id),buds+i,sizeof(Bud)));
    }
};
template<class Backend> u64 hash(World<Backend>& world) {
    return Backend::sum(world.segments.count,SegmentHash{world.state()},world.budget)
         + Backend::sum(world.buds.count,BudHash{world.buds.data},world.budget);
}
} // namespace ws
