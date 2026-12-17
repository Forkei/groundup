// geology.h - one rock for every scale: the join.cpp solver (CPU) and the
// engine (CUDA, every grid: 100, 25, 10, 2 m and the drawing).
//
// Plain C++. Under nvcc every function is __host__ __device__ (the engine's
// HD, fields.cuh:22), so the engine's device code and host checks share it.
// Only local arrays (< 1 kB), no global tables, no state.
//
// FRAME (how the offset by uplift enters)
//   Rock moves only vertically (the solver's and the engine's uplift are
//   vertical). Let R(x,y) be the rock uplift accumulated since the solver's
//   start at that column (thrust uplift minus flexural sinking; m). A point
//   at height z today holds the rock that was at zd = z - R at the start, so
//       rock(x, y, z) = geology::rock(x, y, z - R(x, y), ...)
//   Solver: R is integrated on the 100 m engine grid (R_grid, double) and
//   read bilinearly at every mesh node, the same interpolant the engine uses.
//   Engine: R is Grid::rise. In mode "given" it is restored from inrise.bin
//   (= R_grid at the end of the solver run) and keeps growing by dt*u in
//   incise() (relief.cuh:327), exactly as h does, so z - rise of a rock
//   particle never changes. Child grids start from the parent's rise
//   (nest.cuh, raisedAt) and add their own dt*u.
//   z is the top of the rock: surface minus soil minus fill (deposits).
//
// CONTENT
//   formation(): the land solver's rock_at(): 16 unequal folded
//   beds (380-680 m) over crystalline basement, folded and thrown by the
//   engine's five thrust arcs (fields.cuh:209-213), plus three granite stocks.
//   rock(..., regional=true): the formation as one body (100 m cells),
//   unchanged (basement/granite: unit 2, 1000 m, depth 500 m).
//   rock(..., regional=false), sediments: the members of each bed
//   (column.cu:88-91 thickness populations, fields.cuh:250-258 classes and
//   cemented base; class mix OURS except sandstone).
//   rock(..., regional=false), basement and granite: inner
//   structure, every element a plane family in the frame (x, y, zd), keyed
//   by plane index, deterministic (see crystalline()).
//   faceGrade(): the grade a member's face holds. slopeLimit(): the land's
//   law per formation. balanced(): height remap of the fine grids' start.
//
// JOIN 4 (regional=false only; formation(), strat(), the regional body,
//   slopeLimit() and faceGrade() are unchanged, so the 100 m land and the
//   solver's law do not move):
//   - members change laterally: each member 0..2.5 x its thickness over its
//     own 0.6-4 km lens, pinching out where the lens is low (memberLateral);
//   - two steep fault families in the cover offset the beds block by block
//     (+-30 m, +-45 m) and carry a damage zone (sedimentFaults);
//   - basement banding in packages (massive / banded / laminated) instead of
//     one 40 m lattice; every contact has its own lateral lens instead of one
//     25 m x 700 m bend in phase for all bands (banding, contactFamily);
//   - shear zones and fracture corridors offset the banding (blockShift);
//   - the 240 m windows of balanced() wander laterally (no fixed levels);
//   - Stratum.key (member / band key) and reflectance() for the drawing.
//   All numbers OURS unless cited.
#pragma once
#include <math.h>

#if defined(__CUDACC__)
#define GEO_FN __host__ __device__ inline
#else
#define GEO_FN inline
#endif

namespace geology {

enum Formation { Shale = 0, Sandstone = 1, Limestone = 2, Basement = 3, Granite = 4 };

struct Stratum {
    int formation;   // Shale .. Granite (join.cpp 5-rock classes)
    int bed;         // 0..15 folded beds, 16 capping sandstone, -1 basement, -2 granite
    int unit;        // engine unit of this point: 0 soft, 1 medium, 2 hard
    float thickness; // thickness of the member (regional: of the bed), m
    float depth;     // height of the point above the base of that member, m
    float weak;      // 0..1 weathered / damaged zone at this point
    float joint;     // mean joint spacing, m (cube root of three sets)
    float relief;    // vertical extent of the member = face height it can hold, m
    unsigned key;    // key of the member or band (0 for the regional body)
};

GEO_FN Stratum make(int formation, int bed, int unit, double thickness, double depth,
                    double weak, double joint, double relief) {
    Stratum r;
    r.formation = formation; r.bed = bed; r.unit = unit;
    r.thickness = float(thickness); r.depth = float(depth);
    r.weak = float(weak); r.joint = float(joint); r.relief = float(relief);
    r.key = 0u;
    return r;
}

// Same mixer as the engine's hash32/rnd (fields.cuh:59-62).
GEO_FN unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
GEO_FN double uniform(unsigned x) { return double(mix(x) >> 8) * (1.0 / 16777216.0); }
GEO_FN double hashU(unsigned salt, int k) {
    return uniform(mix(salt * 0x9e3779b9u) ^ (unsigned(k) * 2654435761u));
}
GEO_FN double smooth01(double a, double b, double x) {   // the engine's ramp (fields.cuh:65)
    double u = (x - a) / (b - a);
    u = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
    return u * u * (3.0 - 2.0 * u);
}

// Engine unit of a formation (join.cpp map_rock_to_unit, fields.cuh:268).
GEO_FN int unitOf(int formation) {
    return formation == Shale ? 0 : (formation == Sandstone ? 1 : 2);
}

// Granite stocks: vertical below -6800 m, domed roofs (OURS).
GEO_FN bool inGranite(double x, double y, double zd) {
    const double cx[3] = {47.0, 39.0, 57.0}, cy[3] = {50.0, 77.0, 20.0};
    const double ax[3] = {8.5, 7.0, 7.5}, ay[3] = {5.0, 4.2, 4.5};
    const double ca[3] = {0.9659258262890683, 0.9135454576426009, 0.8660254037844386};
    const double sa[3] = {-0.2588190451025207, 0.4067366430758002, -0.5};
    const double dome[3] = {2200.0, 2400.0, 2400.0};
    const double root = -6800.0;
    const double xk = x * 0.001, yk = y * 0.001;
    for (int p = 0; p < 3; ++p) {
        double gx = xk - cx[p], gy = yk - cy[p];
        double rx = gx * ca[p] + gy * sa[p];
        double ry = -gx * sa[p] + gy * ca[p];
        double ze = (zd > root) ? (zd - root) : 0.0;
        double q = (rx * rx) / (ax[p] * ax[p]) + (ry * ry) / (ay[p] * ay[p]) +
                   (ze * ze) / (dome[p] * dome[p]) + 0.08 * ::sin(rx / 1.8) * ::cos(ry / 1.5);
        if (q < 1.0) return true;
    }
    return false;
}

// Height above the folded basement top (m) of a point at frame height zd.
// Arcs: fields.cuh:209-213. Ramp dip cot 1.4 anchored at -4000 m, fold,
// buckle and throw amplitudes OURS.
GEO_FN double strat(double x, double y, double zd) {
    const double PI = 3.14159265358979323846;
    const double X0[5] = {58.0, 43.0, 36.0, 66.0, 27.0};
    const double Y0[5] = {18.0, 47.0, 79.0, 59.0, 33.0};
    const double RAKE[5] = {-0.34, -0.15, 0.24, -0.41, 0.36};
    const double BEND[5] = {-8.0, 11.0, 6.0, -5.0, -6.0};
    const double HALF[5] = {27.0, 30.0, 26.0, 32.0, 23.0};
    const double WIDTH[5] = {19.0, 18.0, 17.0, 14.0, 11.0};
    const double AMP[5] = {0.68, 0.71, 0.65, 0.47, 0.31};
    const double xk = x * 0.001, yk = y * 0.001;
    double fold = 0.0, offset = 0.0;
    const double shift = (-4000.0 - zd) * 0.0014;
    for (int k = 0; k < 5; ++k) {
        double t = (yk - Y0[k]) / HALF[k];
        if (::fabs(t) >= 1.0) continue;
        double env = 1.0 - t * t;
        double trace = X0[k] + RAKE[k] * (yk - Y0[k]) + BEND[k] * t * t + shift;
        double dkm = xk - trace;
        double d = dkm / WIDTH[k];
        double d2 = d * d;
        fold += 900.0 * AMP[k] * env * ::exp(-d2 * (d > 0.0 ? 1.1 : 3.6));
        fold += 280.0 * AMP[k] * env * ::exp(-d2 * 1.5) * ::sin((2.0 * PI / 7.5) * dkm + 1.3 * k);
        if (dkm > 0.0) offset += 550.0 * AMP[k] * env * ::exp(-0.25 * d2);
    }
    double dxc = xk - 49.0, dyc = yk - 54.0;
    fold += 750.0 * ::exp(-(dxc * dxc + 0.55 * dyc * dyc) / 1570.0);
    double dip = 0.04 * (x - 50000.0) - 0.015 * (y - 50000.0);
    double reg = 320.0 * ::sin((2.0 * PI / 24000.0) * x + 0.45 * ::sin((2.0 * PI / 38000.0) * y)) +
                 160.0 * ::cos((2.0 * PI / 42000.0) * y);
    return zd - (-7000.0 + dip + reg + fold + offset);
}

// Bed containing stratigraphic height s >= 0; base and top in m.
GEO_FN int bedAt(double s, double* base, double* top) {
    const double TOP[16] = {420.0, 1040.0, 1500.0, 2180.0, 2600.0, 3020.0, 3560.0, 4040.0,
                            4720.0, 5140.0, 5780.0, 6220.0, 6740.0, 7120.0, 7760.0, 8380.0};
    double lo = 0.0;
    for (int b = 0; b < 16; ++b) {
        if (s < TOP[b]) { *base = lo; *top = TOP[b]; return b; }
        lo = TOP[b];
    }
    *base = 8380.0; *top = 10380.0; // capping sandstone, nominal 2 km
    return 16;
}
GEO_FN int bedFormation(int b) {
    const int R[17] = {1, 0, 2, 0, 1, 0, 2, 1, 0, 2, 0, 1, 0, 2, 0, 1, 1};
    return R[b];
}

// Formation at frame height zd (the same as rock_at in land/join.cpp).
GEO_FN int formation(double x, double y, double zd) {
    if (inGranite(x, y, zd)) return Granite;
    double s = strat(x, y, zd);
    if (s < 0.0) return Basement;
    double base, top;
    return bedFormation(bedAt(s, &base, &top));
}

// Thickness of member k of bed b (column.cu:88-91 populations).
GEO_FN double memberThickness(int b, int k) {
    const double PI = 3.14159265358979323846;
    unsigned id = mix(0x2f6b1d3u ^ mix(unsigned(b) * 7919u + unsigned(k) + 137u));
    double u0 = uniform(id);
    if (u0 < 1e-6) u0 = 1e-6;
    double r = ::sqrt(-2.0 * ::log(u0));
    double normal = r * ::cos(2.0 * PI * uniform(id + 1u));
    double median = uniform(id + 2u) < 0.60 ? 36.0 : 119.0;
    double dz = median * ::exp(0.63 * normal);
    return dz < 7.0 ? 7.0 : (dz > 440.0 ? 440.0 : dz);
}

// Joint spacing of a sedimentary member: the engine's own numbers
// (fields.cuh:306-307), so solver, engine and drawing agree.
GEO_FN double sedimentJoint(int unit, double thickness) {
    double s = unit == 2 ? 0.82 : (unit == 1 ? 0.36 : 0.14);
    return s * (0.43 + 0.82 * smooth01(1.0, 21.0, thickness));
}

// ---------------------------------------------------------------------------
// keyed smooth material fields (unknown lateral variation of a
// keyed member or contact, never added to a surface).
// wave(): 1-D along s, -0.5..0.5, nodes every L. lens(): 2-D, 0..1, on the
// rotated lattice of the engine's variation() (fields.cuh:341).
// ---------------------------------------------------------------------------
GEO_FN double wave(double s, double L, unsigned key) {
    const double u = s / L, fu = ::floor(u);
    const int k = int(fu);
    const double a = hashU(key, k), b = hashU(key, k + 1);
    return a + (b - a) * smooth01(0.0, 1.0, u - fu) - 0.5;
}
GEO_FN double lens(double x, double y, double L, unsigned key) {
    const double u = (0.8 * x + 0.6 * y) / L, v = (0.8 * y - 0.6 * x) / L;
    const double fu = ::floor(u), fv = ::floor(v);
    const int a = int(fu), b = int(fv);
    const double s = smooth01(0.0, 1.0, u - fu), t = smooth01(0.0, 1.0, v - fv);
    const unsigned r0 = mix(key ^ (unsigned(b) * 2246822519u));
    const unsigned r1 = mix(key ^ (unsigned(b + 1) * 2246822519u));
    const double p = hashU(r0, a) + (hashU(r0, a + 1) - hashU(r0, a)) * s;
    const double q = hashU(r1, a) + (hashU(r1, a + 1) - hashU(r1, a)) * s;
    return p + (q - p) * t;
}

// lateral thickness of member k of bed b at (x, y), as a factor of
// memberThickness: 1 + 3 (lens - .5), clipped at 0 (pinch-out). Lens length
// 0.6-4 km per member (OURS: channel and lobe bodies, shelf beds; members
// thin and swell 0-2.5x and vanish where the lens is below .17).
GEO_FN double memberLateral(int b, int k, double x, double y) {
    const unsigned id = mix(0x6d2b79f5u ^ mix(unsigned(b) * 7919u + unsigned(k) + 911u));
    const double L = 600.0 + 3400.0 * uniform(id);
    const double w = 1.0 + 3.0 * (lens(x, y, L, id) - 0.5);
    return w > 0.0 ? w : 0.0;
}

// ---------------------------------------------------------------------------
// Crystalline structure. A plane family is n.p = const with the unit
// normal of dip direction az (rad, counter-clockwise from east) and dip d.
// ---------------------------------------------------------------------------
GEO_FN double planeCoord(double az, double dip, double x, double y, double zd) {
    const double sd = ::sin(dip);
    return sd * ::cos(az) * x + sd * ::sin(az) * y + ::cos(dip) * zd;
}

// Basement foliation (OURS): strike along the thrust arcs (their rakes
// -0.41..0.36, fields.cuh:217-221; here -0.36..0.12), dipping east under the
// hanging walls; dip 35 deg (nappe domains) to 85 deg (root domains),
// domains 23 km across strike.
GEO_FN void foliation(double x, double y, double* az, double* dip) {
    const double PI = 3.14159265358979323846;
    const double rake = -0.12 + 0.24 * ::sin(2.0 * PI * y / 41000.0 + 0.8);
    *az = ::atan2(-rake, 1.0);
    const double w = 0.5 + 0.5 * ::sin(2.0 * PI * x / 23000.0 + 0.9 * ::sin(2.0 * PI * y / 17000.0));
    *dip = (35.0 + 50.0 * w * w * (3.0 - 2.0 * w)) * (PI / 180.0);
}

// Nearest zone of a family of parallel planes along coordinate g: one
// candidate per cell (present with probability 'share'), centre jittered
// over the middle 60 % of the cell, full width wmin..wmax. Returns the
// distance from the zone's edge (< 0 inside), the half width and the key.
GEO_FN double nearestZone(double g, double cell, double share, double wmin, double wmax,
                          unsigned salt, double* halfWidth, unsigned* key) {
    const int k0 = int(::floor(g / cell));
    double best = 1e30;
    *halfWidth = 0.5 * wmin; *key = 0u;
    for (int k = k0 - 1; k <= k0 + 1; ++k) {
        if (hashU(salt, k) >= share) continue;
        const double c = cell * (k + 0.2 + 0.6 * hashU(salt + 1u, k));
        const double hw = 0.5 * (wmin + (wmax - wmin) * hashU(salt + 2u, k));
        const double d = ::fabs(g - c) - hw;
        if (d < best) { best = d; *halfWidth = hw; *key = mix(salt * 31u + unsigned(k)); }
    }
    return best;
}

// throw of the fault block holding g. The blocks are bounded by the
// centres of the present zones of the same family (same keys as
// nearestZone); each block is moved by its own throw, uniform in
// +-throwMax, so every zone offsets what crosses it (OURS amplitudes,
// D/L ~ 0.01-0.1: Schlische et al. 1996; Kim and Sanderson 2005).
GEO_FN double blockShift(double g, double cell, double share, unsigned salt, double throwMax) {
    const int k0 = int(::floor(g / cell));
    for (int k = k0; k >= k0 - 6; --k) {
        if (hashU(salt, k) >= share) continue;
        const double c = cell * (k + 0.2 + 0.6 * hashU(salt + 1u, k));
        if (c <= g) return throwMax * (2.0 * hashU(salt + 5u, k) - 1.0);
    }
    return 0.0;
}

// contacts (kept for reference; banding() is used).
GEO_FN void band(double f, double* lower, double* upper, unsigned* key) {
    const double cell[2] = {40.0, 13.0};
    const unsigned salt[2] = {0x51u, 0x7c3u};
    double lo = -1e30, hi = 1e30;
    unsigned kl = 0u;
    for (int fam = 0; fam < 2; ++fam) {
        const int k0 = int(::floor(f / cell[fam]));
        for (int k = k0 - 1; k <= k0 + 1; ++k) {
            if (fam == 1 && hashU(salt[1] + 9u, k) >= 0.4) continue;
            const double c = cell[fam] * (k + 0.12 + 0.76 * hashU(salt[fam], k));
            if (c <= f && c > lo) { lo = c; kl = mix(salt[fam] * 131u + unsigned(k)); }
            if (c > f && c < hi) hi = c;
        }
    }
    *lower = lo; *upper = hi; *key = kl;
}

// one family of contacts along f. A candidate per cell, present with
// probability 'share', jittered over the middle 76 %, and moved along strike
// by its own lens (+-0.45 cell over 0.3-2.4 km), so neighbouring contacts
// converge and bands pinch out. Keeps the nearest contact below (lo, key)
// and above (hi) inside the bounds passed in (OURS).
GEO_FN void contactFamily(double f, double along, double cell, double share, unsigned salt,
                          double* lo, double* hi, unsigned* key) {
    const int k0 = int(::floor(f / cell));
    for (int k = k0 - 2; k <= k0 + 2; ++k) {
        if (hashU(salt + 9u, k) >= share) continue;
        const double L = 300.0 + 2100.0 * hashU(salt + 3u, k);
        const double c = cell * (k + 0.12 + 0.76 * hashU(salt, k) +
                                 0.9 * wave(along, L, mix(salt * 7u + unsigned(k))));
        if (c <= f && c > *lo) { *lo = c; *key = mix(salt * 131u + unsigned(k)); }
        if (c > f && c < *hi) *hi = c;
    }
}

// basement banding (OURS; pattern: Alpine basement nappes, metre-scale
// laminated schist packages next to massive ortho-gneiss / amphibolite bodies).
// Packages: 150 m cells, 70 % present. Style by package key: massive 35 %,
// banded 45 %, laminated 20 %. Inside: contacts of 24 m cells (share .15 /
// .55 / .90) and of 6 m cells (0 / .20 / .50). Band thickness then spans
// ~1-300 m instead of the single 40 m lattice used before. Returns the style.
GEO_FN int banding(double f, double along, double* lower, double* upper, unsigned* key) {
    double lo = -1e30, hi = 1e30;
    unsigned pk = 0u;
    contactFamily(f, along, 150.0, 0.7, 0x51u, &lo, &hi, &pk);
    const double us = uniform(pk ^ 0x2d1u);
    const int style = us < 0.35 ? 0 : (us < 0.80 ? 1 : 2);
    const double shareA[3] = {0.15, 0.55, 0.90}, shareB[3] = {0.0, 0.20, 0.50};
    unsigned k = pk;
    contactFamily(f, along, 24.0, shareA[style], 0x7c3u, &lo, &hi, &k);
    if (shareB[style] > 0.0) contactFamily(f, along, 6.0, shareB[style], 0x2a9u, &lo, &hi, &k);
    if (lo < f - 600.0) lo = f - 600.0;
    if (hi > f + 600.0) hi = f + 600.0;
    *lower = lo; *upper = hi; *key = k;
    return style;
}

// Member and structure of a crystalline point (regional=false).
GEO_FN Stratum crystalline(double x, double y, double zd, bool granite) {
    const double PI = 3.14159265358979323846;
    double az, dip;
    foliation(x, y, &az, &dip);
    const double along = -::sin(az) * x + ::cos(az) * y;
    const double azs = az + 0.35, dips = dip > 0.96 ? dip - 0.26 : dip + 0.17, azd = az + 1.75;
    const double gs = planeCoord(azs, dips, x, y, zd);
    const double g1 = planeCoord(azd, 1.48, x, y, zd), g2 = planeCoord(azd + 0.5 * PI, 1.40, x, y, zd);
    const double cellS = granite ? 700.0 : 380.0;
    // fault blocks. Shear zones offset the banding by +-25 m (granite
    // sheets +-15 m), corridors by +-5 m (OURS), so bands stop at them.
    const double shift = blockShift(gs, cellS, 0.7, 0x5e1u, granite ? 15.0 : 25.0) +
                         blockShift(g1, 95.0, 0.6, 0x4f1u, 5.0) +
                         blockShift(g2, 130.0, 0.6, 0x6a7u, 5.0);
    int unit = 2;
    double thick, depth, relief = 300.0, j1, weak = 0.0, jz = 1.0, lo = -1e30, hi = 1e30, w, d;
    unsigned key = 0u;
    if (!granite) {
        // Banding along the foliation in packages; unit by
        // band key and package style: hard (ortho-gneiss, amphibolite), medium
        // (paragneiss), soft (mica schist). Mean shares ~.47/.35/.18 (OURS;
        // .45/.40/.15).
        const double f = planeCoord(az, dip, x, y, zd) + shift;
        const int style = banding(f, along, &lo, &hi, &key);
        const double hardTop[3] = {0.80, 0.35, 0.15}, mediumTop[3] = {0.95, 0.85, 0.50};
        const double u = uniform(key ^ 0x3a7u);
        unit = u < hardTop[style] ? 2 : (u < mediumTop[style] ? 1 : 0);
        thick = hi - lo; depth = f - lo;
        const double c = ::cos(dip);
        relief = thick / (c > 0.2 ? c : 0.2);           // vertical extent in a column
        j1 = unit == 2 ? 1.2 : (unit == 1 ? 0.6 : 0.3);  // foliation-parallel joints, m (OURS)
    } else {
        // Massive body (face height 300 m = the cap of faceGrade); sheets between
        // low-angle sheeting joints (14 deg, OURS) give the drawing its ledges.
        const double g = planeCoord(az + PI, 0.25, x, y, zd) + shift;
        contactFamily(g, along, 40.0, 0.85, 0x5b1u, &lo, &hi, &key);
        contactFamily(g, along, 13.0, 0.30, 0x6c3u, &lo, &hi, &key);
        if (lo < g - 600.0) lo = g - 600.0;
        if (hi > g + 600.0) hi = g + 600.0;
        thick = hi - lo; depth = g - lo;
        j1 = 3.0;                                        // sheeting joints, m (OURS)
    }
    const unsigned member = key;
    // Shear zones oblique to the foliation: mylonite/phyllonite cores 3-21 m,
    // 380 m apart (700 m in granite), 70 % present, damage halo 2.5 core
    // half-widths (OURS).
    d = nearestZone(gs, cellS, 0.7, 3.0, 21.0, 0x5e1u, &w, &key);
    if (d < 0.0) {
        unit = 0; weak = 1.0; thick = 2.0 * w; depth = -d;
        const double c = ::cos(dips);
        relief = thick / (c > 0.2 ? c : 0.2);
    } else weak = ::fmax(weak, 1.0 - d / (2.5 * w));
    // Low-angle zones, 12-28 deg, 210 m apart, 50 % present, 2-12 m (OURS):
    // 60 % shear zones (soft, halo 1.5 half-widths), 40 % aplite-pegmatite
    // sheets (hard ribs).
    const double dipl = 0.21 + 0.28 * (0.5 + 0.5 * ::sin(2.0 * PI * y / 29000.0 + 1.9));
    d = nearestZone(planeCoord(az + PI, dipl, x, y, zd), 210.0, 0.5, 2.0, 12.0, 0x2b9u, &w, &key);
    const bool sheet = uniform(key ^ 0x77u) < 0.4;
    if (d < 0.0) {
        unit = sheet ? 2 : 0; weak = sheet ? 0.0 : 1.0; thick = 2.0 * w; depth = -d;
        relief = thick / ::cos(dipl);
    } else if (!sheet) weak = ::fmax(weak, 1.0 - d / (1.5 * w));
    // Dikes, 80 deg, striking across the foliation, 560 m apart, 55 % present,
    // 1-10 m (OURS). Mafic 60 %: weather out (medium, weak .8); aplite/quartz
    // 40 %: ribs. A weathered margin as wide as the dike, weak up to .5 (OURS).
    d = nearestZone(planeCoord(azd, 1.396, x, y, zd), 560.0, 0.55, 1.0, 10.0, 0x9d3u, &w, &key);
    const bool mafic = uniform(key ^ 0x15u) < 0.6;
    if (d < 0.0) {
        unit = mafic ? 1 : 2; weak = mafic ? 0.8 : 0.0; thick = 2.0 * w; depth = -d;
        relief = thick / 0.2;
    } else if (d < 2.0 * w) weak = ::fmax(weak, 0.5 * (1.0 - d / (2.0 * w)));
    // Fracture corridors of the two steep joint sets, 95 and 130 m apart,
    // 60 % present, 1.5-5 m wide (OURS): one class weaker, joints 5x closer,
    // weathered (weak at least .65).
    double w2;
    unsigned key2;
    const double c1 = nearestZone(g1, 95.0, 0.6, 1.5, 5.0, 0x4f1u, &w, &key);
    const double c2 = nearestZone(g2, 130.0, 0.6, 1.5, 5.0, 0x6a7u, &w2, &key2);
    if (c1 < 0.0 || c2 < 0.0) { unit = unit > 0 ? unit - 1 : 0; weak = ::fmax(weak, 0.65); jz = 0.2; }
    weak = weak < 0.0 ? 0.0 : (weak > 1.0 ? 1.0 : weak);
    // Steep joint sets: 1.6 and 2.4 m in gneiss, 1.8 and 2.6 m in granite (OURS).
    const double j2 = granite ? 1.8 : 1.6, j3 = granite ? 2.6 : 2.4;
    const double joint = ::cbrt(j1 * j2 * j3) * jz * (1.0 - 0.5 * weak);
    Stratum r = make(granite ? Granite : Basement, granite ? -2 : -1, unit, thick, depth, weak, joint, relief);
    r.key = member;
    return r;
}

// two steep fault families in the cover (OURS): transverse tear
// faults (normal azimuth 100 deg, dip 80, 450 m cells, 55 % present, cores
// 2-8 m, throw +-30 m) and faults along the arcs (normal azimuth -9 deg,
// dip 70, 800 m cells, 50 %, cores 3-12 m, throw +-45 m). Shift of the
// stratigraphic height, damage (halo 2 half-widths) and core flag.
GEO_FN void sedimentFaults(double x, double y, double zd, double* shift, double* weak, double* core) {
    const double gT = planeCoord(1.75, 1.40, x, y, zd), gL = planeCoord(-0.15, 1.22, x, y, zd);
    *shift = blockShift(gT, 450.0, 0.55, 0x3e7u, 30.0) + blockShift(gL, 800.0, 0.50, 0x6d9u, 45.0);
    double w, wk = 0.0, c = 0.0;
    unsigned key;
    double d = nearestZone(gT, 450.0, 0.55, 2.0, 8.0, 0x3e7u, &w, &key);
    if (d < 0.0) { c = 1.0; wk = 1.0; } else wk = ::fmax(wk, 1.0 - d / (2.0 * w));
    d = nearestZone(gL, 800.0, 0.50, 3.0, 12.0, 0x6d9u, &w, &key);
    if (d < 0.0) { c = 1.0; wk = 1.0; } else wk = ::fmax(wk, 1.0 - d / (2.0 * w));
    *weak = wk < 0.0 ? 0.0 : (wk > 1.0 ? 1.0 : wk);
    *core = c;
}

// Full description at frame height zd = z - R. regional=true: the formation
// as one body (100 m cells, unchanged); false: the member at this point.
GEO_FN Stratum rock(double x, double y, double zd, bool regional) {
    if (inGranite(x, y, zd)) {
        if (regional) return make(Granite, -2, 2, 1000.0, 500.0, 0.0, 2.41, 300.0);
        return crystalline(x, y, zd, true);
    }
    double s = strat(x, y, zd);
    double weak = 0.0, core = 0.0;
    if (!regional) {
        // the faults offset the beds at member scale. The regional body
        // keeps formation() (a 100 m cell spans the throws).
        double shift = 0.0;
        sedimentFaults(x, y, zd, &shift, &weak, &core);
        s += shift;
    }
    if (s < 0.0) {
        if (regional) return make(Basement, -1, 2, 1000.0, 500.0, 0.0, 1.45, 300.0);
        return crystalline(x, y, zd, false);
    }
    double base, top;
    const int b = bedAt(s, &base, &top);
    const int f = bedFormation(b);
    double span = top - base, d = s - base;
    if (d > span) d = span;
    if (regional) return make(f, b, unitOf(f), span, d, 0.0, sedimentJoint(unitOf(f), span), span);
    // Members, bottom up, each with its lateral thickness. The last
    // member is cut by the top of the bed; a pinched member has no thickness.
    double start = 0.0, t = memberThickness(b, 0) * memberLateral(b, 0, x, y);
    int k = 0;
    while (start + t <= d && k < 255) { start += t; ++k; t = memberThickness(b, k) * memberLateral(b, k, x, y); }
    double end = start + t;
    if (end > span || k >= 255) end = span;
    if (end <= d) end = d + 1.0;
    const double mspan = end - start, md = d - start;
    const unsigned key = unsigned(b) * 104729u + unsigned(k) * 7919u;
    const double u = uniform(key ^ 4860u);
    // Member classes per formation: soft below lo, medium below hi, else hard.
    double lo = 0.23, hi = 0.77;                                 // sandstone: fields.cuh:252-253
    if (f == Shale) { lo = 0.70; hi = 0.92; }                    // OURS
    else if (f == Limestone) { lo = 0.25; hi = 0.35; }           // OURS (marl partings)
    int unit;
    double th, dep;
    if (u < lo) { unit = 0; th = mspan; dep = md; }
    else if (u < hi) { unit = 1; th = mspan; dep = md; }
    else {
        // Cemented base of a hard member, lateral wedge (fields.cuh:254-258).
        const double cement = uniform(key ^ 519u);
        const double wedge = 0.5 + 0.5 * ::cos(0.0017 * x + 0.0034 * y + double(b * 64 + k) * 4.77);
        const double resistant = mspan * (0.14 + 0.74 * cement) * (0.54 + 0.46 * wedge);
        if (md < resistant) { unit = 2; th = resistant; dep = md; }
        else { unit = 1; th = mspan - resistant; dep = md - resistant; }
    }
    if (core > 0.0 && unit > 0) --unit;                          // gouge in a fault core
    Stratum r = make(f, b, unit, th, dep, weak, sedimentJoint(unit, th) * (1.0 - 0.5 * weak), th);
    r.key = key;
    return r;
}

// ---------------------------------------------------------------------------
// Strength. Culmann wedge through the toe (Schmidt & Montgomery
// 1995): H = 4c/gamma sin(b) cos(phi) / (1 - cos(b - phi)). With
// u = cot((b - phi)/2): u = (sqrt(1 + 2 H tan(phi)/Hc) - cos(phi)) / sin(phi),
// Hc = 4c/gamma. gamma = 2700 kg/m3 x 9.81 (join.cpp RHO_C, GRAV).
// ---------------------------------------------------------------------------
GEO_FN double culmannAngle(double H, double cKPa, double phiDeg) {
    const double PI = 3.14159265358979323846;
    const double GAMMA = 26.487;                    // kN/m^3
    const double phi = phiDeg * (PI / 180.0);
    const double Hc = 4.0 * cKPa / GAMMA;
    const double u = (::sqrt(1.0 + 2.0 * (H > 0.0 ? H : 0.0) * ::tan(phi) / Hc) - ::cos(phi)) / ::sin(phi);
    const double b = phi + 2.0 * ::atan(1.0 / u);
    return b < 0.5 * PI ? b : 0.5 * PI;
}

// Rock mass of a whole formation (kPa, deg). table: OURS, fitted to
// a 30 m hard face near vertical, a 1000 m flank at 35-40 deg and threshold
// hillslopes of high ranges near 32-38 deg (Burbank et al. 1996).
GEO_FN void massFormation(int f, double* c, double* phi) {
    const double C[5] = {25.0, 50.0, 80.0, 100.0, 100.0};
    const double P[5] = {22.0, 30.0, 32.0, 31.0, 33.0};
    const int k = f < 0 ? 0 : (f > 4 ? 4 : f);
    *c = C[k]; *phi = P[k];
}

// Rock mass of one member (kPa, deg), OURS: hard members far stronger than
// their formation, whose strength the weak members and joints set.
GEO_FN void massMember(int f, int unit, double* c, double* phi) {
    const bool xl = f >= Basement;
    if (unit == 2) { *c = xl ? 120.0 : 150.0; *phi = xl ? 33.0 : 35.0; }
    else if (unit == 1) { *c = xl ? 30.0 : 20.0; *phi = 30.0; }
    else { *c = xl ? 15.0 : 10.0; *phi = xl ? 25.0 : 26.0; }
}

// Land's law: local limit grade dh/dX of a point H metres above its channel.
// The face below it keeps the Culmann angle b(H) on average if its length is
// X(H) = H cot b(H). Capped at tan 70 deg (OURS: steepest face a 100 m node
// resolves). join.cpp tabulates it in 1 m steps; the engine parent reads it.
GEO_FN double slopeLimit(int f, double H) {
    double c, phi;
    massFormation(f, &c, &phi);
    const double h0 = H > 0.5 ? H - 0.5 : 0.0, h1 = h0 + 1.0;
    const double X0 = h0 / ::tan(culmannAngle(h0, c, phi));
    const double X1 = h1 / ::tan(culmannAngle(h1, c, phi));
    const double steep = 2.7474774194546216;
    const double dX = X1 - X0;
    return dX * steep > 1.0 ? 1.0 / dX : steep;
}

// Grade a member's face holds: Culmann with the member's c, phi and face
// height = vertical extent (3..300 m, OURS: 300 m ~ the flanks of a fine
// grid). Soft members weather to debris and lie at most at .70 (35 deg;
// Carson 1977 talus 33-38 deg; soil.cuh:75). Weathered zones lose up to
// 35 % (OURS). Cap 3.0 (71.6 deg, OURS: one 10 m cell per 30 m of face).
GEO_FN double faceGrade(const Stratum& s) {
    double c, phi;
    massMember(s.formation, s.unit, &c, &phi);
    const double H = s.relief < 3.0f ? 3.0 : (s.relief > 300.0f ? 300.0 : double(s.relief));
    const double b = culmannAngle(H, c, phi);
    double S = b < 1.2490457723982544 ? ::tan(b) : 3.0;
    if (s.unit == 0 && S > 0.70) S = 0.70;
    S *= 1.0 - 0.35 * s.weak;
    return S;
}

// Start of a fine grid in balance with its members. Each member keeps its
// own grade S (faceGrade); a window of 240 m in frame height (OURS) keeps
// its total height: dPsi/dz = S(Psi) / S_harm, S_harm = harmonic mean of S
// over the window, Psi = z at both window ends. On a flank of grade G every
// member then stands at G S / S_harm: hard members steep, soft ones lie
// back, the mean flank keeps G. Monotone in z (no pits, no reversed
// drainage). 96 samples of 2.5 m (OURS), local array 384 bytes.
// the window bounds wander laterally (phase 0..240 m over ~1.8 km,
// OURS). Fixed bounds at k x 240 m drew a slope break at the same frame
// heights over the whole grid; Psi stays continuous where a bound moves
// through zd (Psi = z on both sides).
GEO_FN double balanced(double x, double y, double zd) {
    const double W = 240.0;
    const int n = 96;
    const double step = W / n;
    const double phase = W * lens(x, y, 1800.0, 0x7e57u);
    const double lo = ::floor((zd - phase) / W) * W + phase;
    float inv[96];
    double total = 0.0;
    for (int k = 0; k < n; ++k) {
        const double S = faceGrade(rock(x, y, lo + (k + 0.5) * step, false));
        inv[k] = float(step / S);
        total += inv[k];
    }
    const double target = total * (zd - lo) / W;
    double acc = 0.0;
    for (int k = 0; k < n; ++k) {
        if (acc + inv[k] >= target) return lo + step * (k + (target - acc) / inv[k]);
        acc += inv[k];
    }
    return lo + W;
}

// ---------------------------------------------------------------------------
// visible reflectance (R, G, B ~ 650, 550, 450 nm) of the rock, for
// the drawing. Fresh broken surface per formation and unit, or the formation
// mean (regional). Values OURS, inside the ranges of rock spectra (USGS
// spectral library v7, Kokaly et al. 2017; ASTER library, Baldridge et al.
// 2009; from memory, not re-checked here): limestone .3-.55, shale .05-.15,
// sandstone .2-.4 rising to the red (iron oxide coatings), granite .25-.4,
// gneiss .15-.3, amphibolite < .1. Weathered faces (crustose lichen, varnish,
// oxidation) darker by 30-45 % and redder, limestone greyer; weak zones
// rustier. Member to member +-10 % by key; 30 % of the hard basement bands
// are amphibolite.
// ---------------------------------------------------------------------------
GEO_FN void reflectance(const Stratum& s, bool weathered, bool regional, double* r, double* g, double* b) {
    const double F[5][3][3] = {
        {{0.11, 0.11, 0.11}, {0.16, 0.15, 0.14}, {0.24, 0.22, 0.19}},   // shale, siltstone, cemented bed
        {{0.18, 0.15, 0.12}, {0.32, 0.25, 0.18}, {0.38, 0.32, 0.25}},   // shaly, iron-stained, quartz-cemented
        {{0.30, 0.29, 0.26}, {0.45, 0.44, 0.41}, {0.52, 0.51, 0.48}},   // marl, limestone, massive limestone
        {{0.19, 0.19, 0.19}, {0.22, 0.22, 0.215}, {0.30, 0.29, 0.28}},   // mica schist, paragneiss, ortho-gneiss
        {{0.29, 0.275, 0.255}, {0.31, 0.30, 0.29}, {0.33, 0.32, 0.31}}};  // granite: altered, jointed, massive
    const double R5[5][3] = {{0.13, 0.125, 0.12}, {0.30, 0.24, 0.18}, {0.42, 0.41, 0.38},
                             {0.20, 0.20, 0.20}, {0.34, 0.33, 0.32}};
    const int f = s.formation < 0 ? 0 : (s.formation > 4 ? 4 : s.formation);
    const int u = s.unit < 0 ? 0 : (s.unit > 2 ? 2 : s.unit);
    double c[3];
    for (int i = 0; i < 3; ++i) c[i] = regional ? R5[f][i] : F[f][u][i];
    if (!regional) {
        if (f == Basement && u == 2 && uniform(s.key ^ 0x61u) < 0.3) { c[0] = 0.09; c[1] = 0.10; c[2] = 0.09; }
        const double k = 0.9 + 0.2 * uniform(s.key ^ 0x5bu);
        for (int i = 0; i < 3; ++i) c[i] *= k;
    }
    if (weathered) {
        const double lime[3] = {0.74, 0.73, 0.72}, other[3] = {0.66, 0.62, 0.56}, rust[3] = {0.08, 0.11, 0.14};
        for (int i = 0; i < 3; ++i) c[i] *= (f == Limestone ? lime[i] : other[i]) * (1.0 - rust[i] * s.weak);
    }
    *r = c[0]; *g = c[1]; *b = c[2];
}

} // namespace geology
