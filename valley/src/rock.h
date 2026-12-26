// Value noise and the layered, faulted rock every later step reads.
#pragma once
#include "common.h"

// The mixing constants are from Chris Wellons' hash-prospector (public domain).
inline float hash2(int x, int y) {
    uint h = uint(x) * 0x9e3779b9u + uint(y) * 0x85ebca6bu + 163;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (h >> 8) / 8388608.f - 1;
}

inline float noise(float x, float y, float s) {
    float a = (.8f * x + .6f * y) / s, b = (.8f * y - .6f * x) / s;
    int i = int(floor(a)), j = int(floor(b));
    a -= i;
    b -= j;
    a *= a * (3 - 2 * a);
    b *= b * (3 - 2 * b);
    return lerp(lerp(hash2(i, j), hash2(i + 1, j), a), lerp(hash2(i, j + 1), hash2(i + 1, j + 1), a), b);
}

#define GNOISE noise
#define GFUNC inline
#include "strata.inc"

// Erodibility of the rock at a point: thin partings, thick beds, faults and joints.
inline float weakness(float x, float y, float h) {
    float u = horizon(x, y, h);
    float t = (u + 11 * sin(.048f * u) + 4 * sin(.077f * u)) / 32;
    int k = int(floor(t));
    float parting = max(0.f, 1 - 12 * min(t - k, 1 - (t - k)));
    // Thick competent packages separated by more erodible units.
    float unit = clamp(.5f + 1.6f * noise(u, 77, 165), 0.f, 1.f);
    return clamp(.18f + .53f * unit + .17f * hash2(k, 71) + .31f * parting + .92f * damage(x, y), .08f, 1.3f);
}
