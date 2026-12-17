#pragma once
#include "types.h"

namespace ws {
// Philox4x32-10. Four counter lanes, no mutable stream state.
struct Words { u32 x, y, z, w; };
WS_HD inline Words philox(Words c, u32 k0, u32 k1) {
    for (int i=0; i<10; ++i) {
        u64 a = 0xD2511F53ull*c.x, b = 0xCD9E8D57ull*c.z;
        c = {u32(b>>32) ^ c.y ^ k0, u32(b), u32(a>>32) ^ c.w ^ k1, u32(a)};
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c;
}
WS_HD inline u32 random_word(u32 id, u64 time, u32 rule, u32 draw=0) {
    return philox({id, u32(time), u32(time>>32), draw}, rule, 0).x;
}
} // namespace ws
