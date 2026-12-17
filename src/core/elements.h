#pragma once
#include "rings.h"
#include <vector>

namespace ws {
// Positions in local metres. The radial record refers to the start section.
// Parents and bud attachments are stable IDs, never addresses.
struct Segment {
    Vec start, end;
    float r0, r1;
    u32 id, age, parent, order, flags;
    History rings;
};
struct Bud {
    Vec direction;
    u32 id, segment, age, flags;
};
struct Snapshot {
    std::vector<Segment> segments;
    std::vector<Bud> buds;
    std::vector<Ring> rings;
};
struct Counts {
    u64 segments, buds, rings;
    WS_HD Counts operator+(Counts b) const {
        return {segments+b.segments, buds+b.buds, rings+b.rings};
    }
};
struct State {
    Segment* segments;
    Bud* buds;
    Ring* rings;
};
} // namespace ws
