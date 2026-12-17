#pragma once
#include <cstdint>
#include <cmath>

#ifdef __CUDACC__
#define WS_HD __host__ __device__
#else
#define WS_HD
#endif

namespace ws {
using u32 = std::uint32_t;
using u64 = unsigned long long;
constexpr u32 none = ~u32{0};

struct Vec {
    float x, y, z;
    WS_HD Vec operator+(Vec v) const { return {x+v.x, y+v.y, z+v.z}; }
    WS_HD Vec operator-(Vec v) const { return {x-v.x, y-v.y, z-v.z}; }
    WS_HD Vec operator*(float s) const { return {x*s, y*s, z*s}; }
};
WS_HD inline float dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
WS_HD inline Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
WS_HD inline float length(Vec v) { return sqrtf(dot(v,v)); }
WS_HD inline Vec unit(Vec v) { return v * (1.f / length(v)); }
WS_HD inline float clamp01(float x) { return fminf(1, fmaxf(0,x)); }
WS_HD inline float lerp(float a, float b, float t) { return a + (b-a)*t; }
WS_HD inline Vec lerp(Vec a, Vec b, float t) { return a + (b-a)*t; }
} // namespace ws
