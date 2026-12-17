#pragma once
#include "rules/parameters.h"

namespace ws {
// Year-major. One unit = 50 micrometres. Quantize at the writer, never at display.
struct Ring {
    std::uint8_t early, late;
    WS_HD u32 width() const { return u32(early) + late; }
};
static_assert(sizeof(Ring) == 2);
constexpr float units_per_metre = 1.e6f/larch::p::ringMicrons;
WS_HD inline float metres(u32 units) { return float(units) / units_per_metre; }

struct History {
    u32 offset, years, sectors;
    WS_HD u32 size() const { return years * sectors; }
    WS_HD Ring at(const Ring* pool, u32 year, u32 sector) const {
        return pool[offset + year*sectors + sector];
    }
};
} // namespace ws
