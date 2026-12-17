#pragma once
#include "elements.h"
#include "budget.h"
#include <cstring>

namespace ws {
struct Cpu {
    static void zero(void* p,u64 n) { std::memset(p,0,n); }
    static void finish() {}
    static void* allocate(u64 bytes) { return ::operator new(bytes); }
    static void release(void* p) { ::operator delete(p); }
    static void upload(void* dst, const void* src, u64 bytes) {
        if (bytes) std::memcpy(dst,src,bytes);
    }
    static void download(void* dst, const void* src, u64 n) { upload(dst,src,n); }
    template<class F> static void each(u32 n, F f) {
        for (u32 i=0; i<n; ++i) f(i);
    }
    static Counts scan(Counts* a, u32 n, Budget&) {
        Counts total{};
        for (u32 i=0; i<n; ++i) a[i] = total = total+a[i];
        return total;
    }
    template<class F> static u64 sum(u32 n, F f, Budget&) {
        u64 total = 0;
        for (u32 i=0; i<n; ++i) total += f(i);
        return total;
    }
};
} // namespace ws
