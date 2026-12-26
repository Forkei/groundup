// Random numbers for the stone steps. The rock pieces were first laid out with NumPy and Python,
// so these two generators follow theirs exactly and give the same stones.
#pragma once
#include "common.h"
#include <intrin.h>

// PCG64 (O'Neill 2014) with NumPy's seeding.
class Random {
    uint64_t hi = 0, lo = 0, incHi = 0, incLo = 0;
    uint32_t spare = 0;
    bool hasSpare = false;

    void add(uint64_t h, uint64_t l) {
        lo += l;
        hi += h + (lo < l);
    }
    void step() {
        const uint64_t mulHi = 2549297995355413924ull, mulLo = 4865540595714422341ull;
        uint64_t carry, low = _umul128(lo, mulLo, &carry);
        hi = carry + hi * mulLo + lo * mulHi;
        lo = low;
        add(incHi, incLo);
    }

public:
    explicit Random(uint32_t seed) {
        uint32_t pool[4], k = 0x43b0d7e5;
        auto hash = [](uint32_t v, uint32_t &key, uint32_t factor) {
            v ^= key;
            key *= factor;
            v *= key;
            return v ^ v >> 16;
        };
        for (int i = 0; i < 4; i++) pool[i] = hash(i ? 0 : seed, k, 0x931e8875);
        for (int from = 0; from < 4; from++)
            for (int to = 0; to < 4; to++)
                if (from != to) {
                    uint32_t v = 0xca01f9dd * pool[to] - 0x4973f715 * hash(pool[from], k, 0x931e8875);
                    pool[to] = v ^ v >> 16;
                }
        uint32_t word[8];
        k = 0x8b51f9dd;
        for (int i = 0; i < 8; i++) word[i] = hash(pool[i % 4], k, 0x58f38ded);
        auto wide = [&](int i) { return word[i] | uint64_t(word[i + 1]) << 32; };
        incHi = wide(4) << 1 | wide(6) >> 63;
        incLo = wide(6) << 1 | 1;
        step();
        add(wide(0), wide(2));
        step();
    }
    uint64_t next() {
        step();
        return _rotr64(hi ^ lo, int(hi >> 58));
    }
    double unit() { return double(next() >> 11) / 9007199254740992.; }
    double uniform(double a, double b) { return a + (b - a) * unit(); }
    // Each 64 bit number gives two of 32, the low half first.
    uint32_t half() {
        hasSpare = !hasSpare;
        if (!hasSpare) return spare;
        uint64_t v = next();
        spare = uint32_t(v >> 32);
        return uint32_t(v);
    }
    int sign() { return half() >> 31 ? 1 : -1; }
    template <class T> void shuffle(vector<T> &v) {
        for (uint32_t i = uint32_t(v.size()) - 1; i > 0; i--) {
            uint32_t mask = 1, j;
            while (mask < i) mask = mask * 2 + 1;
            do j = half() & mask;
            while (j > i);
            swap(v[i], v[j]);
        }
    }
    // Normal distribution by the ziggurat method (Marsaglia and Tsang 2000), 256 layers.
    double normal() {
        struct Tables {
            double w[256], f[256];
            uint64_t k[256];
            Tables() {
                const double r = 3.6541528853610088, v = 0.00492867323399, scale = 4503599627370496.;
                auto density = [](double x) { return exp(-.5 * x * x); };
                double x = r;
                k[0] = uint64_t(r * density(r) / v * scale);
                k[1] = 0;
                w[0] = v / density(r) / scale;
                w[255] = r / scale;
                f[0] = 1;
                f[255] = density(r);
                for (int i = 254; i > 0; i--) {
                    double inner = sqrt(-2 * log(v / x + density(x)));
                    k[i + 1] = uint64_t(inner / x * scale);
                    x = inner;
                    w[i] = x / scale;
                    f[i] = density(x);
                }
            }
        };
        static const Tables t;
        while (true) {
            uint64_t bits = next();
            int i = bits & 255;
            uint64_t size = bits >> 9 & 0xfffffffffffffull;
            double x = double(size) * t.w[i];
            if (bits >> 8 & 1) x = -x;
            if (size < t.k[i]) return x;
            if (i == 0) {
                const double r = 3.6541528853610088;
                while (true) {
                    double a = -log1p(-unit()) / r, b = -log1p(-unit());
                    if (b + b > a * a) return size >> 8 & 1 ? -(r + a) : r + a;
                }
            }
            if ((t.f[i - 1] - t.f[i]) * unit() + t.f[i] < exp(-.5 * x * x)) return x;
        }
    }
};

// Mersenne Twister (Matsumoto and Nishimura 1998) with Python's seeding.
class Twister {
    array<uint32_t, 624> s;
    int at = 624;

public:
    explicit Twister(uint32_t seed) {
        s[0] = 19650218;
        for (int i = 1; i < 624; i++) s[i] = 1812433253u * (s[i - 1] ^ s[i - 1] >> 30) + i;
        int i = 1;
        auto wrap = [&]() {
            if (++i >= 624) {
                s[0] = s[623];
                i = 1;
            }
        };
        for (int k = 0; k < 624; k++, wrap()) s[i] = (s[i] ^ (s[i - 1] ^ s[i - 1] >> 30) * 1664525u) + seed;
        for (int k = 0; k < 623; k++, wrap()) s[i] = (s[i] ^ (s[i - 1] ^ s[i - 1] >> 30) * 1566083941u) - i;
        s[0] = 0x80000000u;
    }
    uint32_t next() {
        if (at == 624) {
            for (int i = 0; i < 624; i++) {
                uint32_t y = (s[i] & 0x80000000u) | (s[(i + 1) % 624] & 0x7fffffffu);
                s[i] = s[(i + 397) % 624] ^ y >> 1 ^ (y & 1 ? 0x9908b0dfu : 0);
            }
            at = 0;
        }
        uint32_t y = s[at++];
        y ^= y >> 11;
        y ^= y << 7 & 0x9d2c5680u;
        y ^= y << 15 & 0xefc60000u;
        return y ^ y >> 18;
    }
    double unit() {
        uint32_t a = next() >> 5, b = next() >> 6;
        return (a * 67108864. + b) / 9007199254740992.;
    }
    double uniform(double a, double b) { return a + (b - a) * unit(); }
    // A whole number below n.
    uint32_t below(uint32_t n) {
        int bits = 0;
        while (bits < 32 && n >> bits) bits++;
        uint32_t v = next() >> (32 - bits);
        while (v >= n) v = next() >> (32 - bits);
        return v;
    }
};
