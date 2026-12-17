#pragma once
#include "elements.h"
#include "budget.h"

namespace ws {
template<class Backend, class T> struct Pool : Buffer<Backend,T> {
    const char* name;
    u32 count = 0;
    Pool(Budget& b, const char* label, u64 capacity_) :
        Buffer<Backend,T>(b,label,checked(label,capacity_)), name(label) {}
    static u64 checked(const char* label, u64 n) {
        if (n>none) throw std::runtime_error(std::string(label)+" capacity="+
            std::to_string(n)+" exceeds 32-bit index range");
        return n;
    }
    void require(u64 extra) const {
        if (extra > this->capacity-count)
            throw std::runtime_error(std::string(name)+" overflow: used="+
                std::to_string(count)+" requested="+std::to_string(extra)+
                " capacity="+std::to_string(this->capacity));
    }
    void load(const std::vector<T>& src) {
        require(src.size());
        Backend::upload(this->data,src.data(),src.size()*sizeof(T));
        count = u32(src.size());
    }
};

template<class Backend> struct World {
    Budget budget;
    Pool<Backend,Segment> segments;
    Pool<Backend,Bud> buds;
    Pool<Backend,Ring> rings;

    World(const Snapshot& src, Counts caps, u64 bytes) :
        budget{bytes}, segments(budget,"segments",caps.segments),
        buds(budget,"buds",caps.buds), rings(budget,"rings",caps.rings) {
        // Dense IDs permit append by prefix rank even after storage permutation.
        require({src.segments.size(),src.buds.size(),src.rings.size()});
        std::vector<bool> seen(src.segments.size()), owned(src.rings.size());
        u64 records = 0;
        for (const auto& s : src.segments) {
            auto h = s.rings;
            u64 size = u64(h.years)*h.sectors;
            if (s.id>=seen.size() || seen[s.id] || size+h.offset>src.rings.size() ||
                (s.parent!=none && s.parent>=seen.size()))
                throw std::runtime_error("invalid segment ID or ring span");
            for (u64 j=h.offset; j<h.offset+size; ++j) {
                if (owned[j]) throw std::runtime_error("overlapping ring spans");
                owned[j] = true;
            }
            seen[s.id] = true;
            records += size;
        }
        if (records != src.rings.size()) throw std::runtime_error("ring count mismatch");
        seen.assign(src.buds.size(),false);
        for (const auto& b : src.buds) {
            if (b.id>=seen.size() || seen[b.id] || b.segment>=src.segments.size())
                throw std::runtime_error("invalid bud ID or attachment");
            seen[b.id] = true;
        }
        segments.load(src.segments);
        buds.load(src.buds);
        rings.load(src.rings);
    }
    State state() const { return {segments.data,buds.data,rings.data}; }
    Counts counts() const { return {segments.count,buds.count,rings.count}; }
    void require(Counts c) const {
        segments.require(c.segments);
        buds.require(c.buds);
        rings.require(c.rings);
    }
};
} // namespace ws
