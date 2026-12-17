// join.cpp - the land: 12.72 Myr of uplift, river incision, debris flows, landslides
//   and hillslope transport on an irregular (Voronoi) mesh, 100 x 100 km at ~100 m,
//   one geology (geology.h), thin elastic plate under the growing load, foreland
//   filled by routed sediment. Writes the files the engine reads in mode "given".
// C++17, standard library only.
//
// Build (MSVC): cl /O2 /std:c++17 /EHsc join.cpp        (/I ../src/column for geology.h)
// Build (g++):  g++ -O3 -std=c++17 -pthread -I../src/column join.cpp -o land
// Usage:        land [uplift_file] [out_dir]     run (12.72 Myr)
//               land check [dir]                     CPU check of the written files
//
// Engine contract (fields.cuh, relief.cuh, column.cu given branch):
//   Grid 1000 x 1000, dx = 100 m, x = 100*(i%N) east, y = 100*(i/N) north.
//   Open edges i<N || i>=M-N || i%N==0 || i%N==N-1 held at h = 0, u = 0.
//   Input  data/uplift.bin  float32 m/yr, the tectonic uplift rate.
//   Output (raw little-endian, read by restore() in mode "given"):
//     inh.bin      f64  surface h = z_b + h_d [m]
//     infill.bin   f64  deposits h_d [m]
//     inrise.bin   f64  R = rock uplift since start [m] (geology frame)
//     inunit.bin   i32  unit of the formation at the rock top {0,1,2}
//     inu.bin      f32  final rate for the last 320 kyr [m/yr], >= 0
//     inresist.bin f32  1.75 in granite stocks, 1 elsewhere (orogen.cuh:49)
//   Diagnostics: join_rock5.u8, join_hillshade_rock.bmp, join_hillshade_grey.bmp
//
// Rock: rock_at(x, y, z - R) = geology::formation(), see geology.h for the frame.
// Uplift: b0u = 0.00083*(0.081 + 0.32*core + 0.83*S)*partition (fields.cuh:215,
//   relief.cuh:563-567). Kept: thrust term 0.83*S (the five arcs, with the
//   partition faults); core dome only where the crust is shortened, weight
//   1-exp(-0.83 S/0.081) (form OURS, scale = the engine's own ratio of thrust
//   to uniform term). Dropped: the uniform term 0.081. Added: flexure of a
//   thin elastic plate, Te = 25 km (Karner & Watts 1983, Alps/Molasse foreland,
//   25-50 km), E = 70 GPa, nu = 0.25, rho_m = 3300 (Turcotte & Schubert 2002),
//   load = rock (2700) and deposits (2400) above the undeflected datum.
// Time step: dt = 12,000 yr in one substep. 62.5 yr/m at K_SCALE 0.5 was stable; the knickpoint
//   Courant number K*A^m*dt/dx scales with K, so DT_DX_MAX scales as 0.5/K_SCALE.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include "geology.h"

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double DEG2RAD = PI / 180.0;
constexpr double RAD2DEG = 180.0 / PI;

// ============================================================================
// Domain, time-stepping & solver parameters (with sources or OURS)
// ============================================================================
constexpr uint32_t SEED = 20261217u;          // OURS
constexpr int ENG_N = 1000;                   // src/column/fields.cuh:16
constexpr size_t ENG_M = size_t(ENG_N) * ENG_N;
constexpr double DX = 100.0;                  // m, src/column/column.cu:108
constexpr int PAD = 3;                        // OURS: ghost ring for exact 5x5 Voronoi clipping to edge
constexpr int VN = ENG_N + 2 * PAD;           // 1006
constexpr size_t VM = size_t(VN) * VN;        // 1,012,036

// 0.5 left peaks at 1.4 km after 5 Myr. One number set from one
// observation: ranges rising 1 to 1.7 mm per year stand near 4 km. OURS
constexpr double K_SCALE = 0.13;

constexpr double TOTAL_TIME_YR = 12.72e6;     // yr, src/column/column.cu:159,168 & relief.cuh:597
constexpr double DT_ROUTE_YR = 12000.0;       // yr, OURS (1060 outer steps = 12.72 Myr exact)
constexpr double DT_DX_MAX = 62.5 * (0.5 / K_SCALE); // yr/m, round-1 Courant number at K_SCALE (header)
constexpr double M_EXP = 0.45;                // Stock & Montgomery 1999 range

constexpr double JITTER_FRAC = 0.42;          // Braun & Sambridge 1997
constexpr int MAX_NB = 10;
constexpr double H_STAR = 0.5;                // m, Heimsath et al. (1997)
constexpr double H_SHIELD = 0.5;              // m, OURS
constexpr double D0_YR = 0.003;               // m^2/yr, Roering et al. (1999, from memory)
constexpr double J_REF = 0.40;                // m, OURS (sandstone joint spacing)
constexpr double R_DIFF_MAX = 0.80;           // OURS
constexpr double SC_TALUS = 0.6494075931975106; // tan(33 deg), Carson & Kirkby (1972, from memory)
constexpr double K_TRANS_0_YR = 1.0e-4;       // yr^-1, OURS
constexpr double A_CRIT_TRANS = 90000.0;      // m^2, src/column/relief.cuh:253 (Montgomery & Dietrich 1988 range)
// valleys cut by debris flows below ~1 km^2 (Stock & Dietrich 2003: slope falls with area as S0/(1+a1 A^a2)).
// Steady at rate DF_U: S = DF_SMIN + DF_S0/(1+sqrt(A/DF_A1)); rate linear in (S - DF_SMIN); values OURS within the published curves.
constexpr double DF_U = 4.5e-4;                   // m/yr
constexpr double DF_S0 = 0.80, DF_A1 = 1.0e5, DF_SMIN = 0.12, DF_A0 = 1.0e4, DF_SHIELD = 2.0;
constexpr double DF_FAN = 0.35;                // grade of debris left in a debris-flow valley (about 19 deg)
constexpr int MAX_SWEEP_CYCLES = 6;
constexpr double EIK_TOL_FRAC = 1e-5;         // OURS: 1 mm on 100 m cell (final substep uses 1e-10)
constexpr int N_THREADS = 12;

// Engine uplift composition, fields.cuh:215: .00083*(.081 + .32 core + .83 S)
constexpr double U_UNIFORM = 0.081;
constexpr double U_CORE = 0.32;
constexpr double U_THRUST = 0.83;

// Thin elastic plate (sources in header)
constexpr double TE_M = 25000.0;              // m, Karner & Watts (1983), lower bound for the Alps
constexpr double E_PA = 7.0e10;               // Pa, Turcotte & Schubert (2002)
constexpr double NU = 0.25;                   // Turcotte & Schubert (2002)
constexpr double RHO_M = 3300.0;              // kg/m^3 mantle
constexpr double RHO_C = 2700.0;              // kg/m^3 rock
constexpr double RHO_S = 2400.0;              // kg/m^3 deposits (porous), OURS from typical 10-20 % porosity
constexpr double GRAV = 9.81;                 // m/s^2
constexpr int FN = 100;                       // flexure grid 100 x 100 cells of 1 km (l ~ 42 km >> 1 km)
constexpr double FDX = 1000.0;                // m

constexpr double RESIST_GRANITE = 1.75;       // src/column/orogen.cuh:49 value inside intrusions

struct RockProps {
    const char* name;
    double K_yr;      // m^0.1 yr^-1
    double angle_deg; // deg
    double sc;        // tan(angle_deg)
    double joint_m;   // m
    double P0_yr;     // m yr^-1
    double D_yr;      // m^2 yr^-1
    uint8_t r, g, b;
};

constexpr int N_ROCKS = 5;
// Base values from earlier calibration runs; K scaled by K_SCALE.
const std::array<RockProps, N_ROCKS> ROCKS = {{
    {"Shale",      1.8e-4 * K_SCALE, 24.0, 0.4452286853085361, 0.05, 2.50e-4, D0_YR * 2.070529847682752, 125, 130, 120},
    {"Sandstone",  5.5e-5 * K_SCALE, 34.0, 0.6745085168424265, 0.40, 1.00e-4, D0_YR * 1.000000000000000, 212, 178, 120},
    {"Limestone",  2.5e-5 * K_SCALE, 42.0, 0.9004040442978399, 0.70, 6.00e-5, D0_YR * 0.822130329954670, 135, 175, 200},
    {"Basement",   1.4e-5 * K_SCALE, 46.0, 1.0355303137905696, 0.90, 4.50e-5, D0_YR * 0.752906458732005, 150, 120, 145},
    {"Granite",    0.8e-5 * K_SCALE, 52.0, 1.2799416321930788, 1.50, 3.00e-5, D0_YR * 0.629594494356817, 215, 140, 135}
}};

// the limit grade of a slope falls with its height (Culmann wedge
// through the toe, geology::slopeLimit; c and phi per formation in geology.h,
// table in geology.h). A node h metres above the channel its water reaches
// (area >= A_CRIT_TRANS) lies on a face of height h. ROCKS[].angle_deg and
// .sc stay for talus and creep only. Table in 1 m steps, 0..6000 m.
constexpr int H_TAB = 6001;
std::vector<double> SC_TAB;

void build_sc_table() {
    SC_TAB.assign(size_t(N_ROCKS) * H_TAB, 0.0);
    for (int r = 0; r < N_ROCKS; ++r)
        for (int k = 0; k < H_TAB; ++k)
            SC_TAB[size_t(r) * H_TAB + size_t(k)] = geology::slopeLimit(r, double(k));
}

inline double sc_limit(int r, double h) {
    const double t = std::min(double(H_TAB - 2), std::max(0.0, h));
    const int k = static_cast<int>(t);
    const double* p = &SC_TAB[size_t(r) * H_TAB + size_t(k)];
    return p[0] + (p[1] - p[0]) * (t - k);
}

inline int32_t map_rock_to_unit(uint8_t r) {
    return static_cast<int32_t>(geology::unitOf(static_cast<int>(r)));
}

// ============================================================================
// Deterministic hashing & initial noise
// ============================================================================
inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

inline double hash2_unit(int ix, int iy, uint32_t seed) {
    uint32_t h = hash32(static_cast<uint32_t>(ix) * 374761393u +
                        static_cast<uint32_t>(iy) * 668265263u + seed * 1442695041u);
    return static_cast<double>(h) * (1.0 / 4294967296.0);
}

inline double smoothstep(double t) { return t * t * (3.0 - 2.0 * t); }

double value_noise(double x, double y, double wavelength, uint32_t seed) {
    double fx = x / wavelength, fy = y / wavelength;
    int ix = static_cast<int>(std::floor(fx)), iy = static_cast<int>(std::floor(fy));
    double tx = smoothstep(fx - ix), ty = smoothstep(fy - iy);
    double v00 = hash2_unit(ix, iy, seed), v10 = hash2_unit(ix + 1, iy, seed);
    double v01 = hash2_unit(ix, iy + 1, seed), v11 = hash2_unit(ix + 1, iy + 1, seed);
    return (v00 + (v10 - v00) * tx) + ((v01 + (v11 - v01) * tx) - (v00 + (v10 - v00) * tx)) * ty;
}

double initial_noise(double wx, double wy, uint32_t seed) {
    double n1 = value_noise(wx, wy, 400.0, seed);
    double n2 = value_noise(wx + 3133.0, wy - 1971.0, 1200.0, seed + 17u);
    double n3 = value_noise(wx - 7109.0, wy + 5237.0, 3600.0, seed + 53u);
    return 0.2 + 0.4 * n1 + 0.5 * n2 + 0.9 * n3; // [0.2, 2.0] m, OURS
}

// ============================================================================
// Rock: one geology (geology.h). zd = z - R(x, y), the frame height.
// ============================================================================
inline uint8_t rock_at(double wx, double wy, double zd) {
    return static_cast<uint8_t>(geology::formation(wx, wy, zd));
}

// Engine uplift parts in double (fields.cuh:201-214): S = shortening, core dome.
inline double eng_arc(double x, double y, double x0, double y0, double rake, double bend,
                      double halfLen, double width) {
    double t = (y - y0) / halfLen;
    if (std::abs(t) >= 1.0) return 0.0;
    double d = (x - x0 - rake * (y - y0) - bend * t * t) / width;
    return (1.0 - t * t) * std::exp(-d * d * (d > 0.0 ? 1.1 : 3.6));
}

inline void eng_uplift_parts(double wx, double wy, double& S, double& core) {
    const double x = wx * 0.001, y = wy * 0.001;
    S = 0.68 * eng_arc(x, y, 58, 18, -0.34, -8, 27, 19)
      + 0.71 * eng_arc(x, y, 43, 47, -0.15, 11, 30, 18)
      + 0.65 * eng_arc(x, y, 36, 79, 0.24, 6, 26, 17)
      + 0.47 * eng_arc(x, y, 66, 59, -0.41, -5, 32, 14)
      + 0.31 * eng_arc(x, y, 27, 33, 0.36, -6, 23, 11);
    core = std::exp(-((x - 49) * (x - 49) + 0.55 * (y - 54) * (y - 54)) / 1570.0);
}

// Share of b0u kept as tectonic rock uplift (header): thrust term, plus the
// core dome where the crust is shortened; uniform term replaced by flexure.
inline double tectonic_share(double wx, double wy) {
    double S = 0.0, core = 0.0;
    eng_uplift_parts(wx, wy, S, core);
    const double shortened = 1.0 - std::exp(-U_THRUST * S / U_UNIFORM);
    const double total = U_UNIFORM + U_CORE * core + U_THRUST * S;
    return (U_THRUST * S + U_CORE * core * shortened) / total;
}

// ============================================================================
// Kelvin function kei (Abramowitz & Stegun 9.9.10-12), series, x <= ~8.
// Point load P on a continuous plate: w(r) = -P l^2/(2 pi D) kei(r/l),
// l^4 = D/(rho_m g) (Hertz 1884; Brotchie & Silvester 1969). w(0) = P l^2/(8D).
// ============================================================================
double kelvin_kei(double x) {
    if (x <= 0.0) return -0.25 * PI;
    const double q = 0.25 * x * x;
    const double EULER = 0.57721566490153286;
    double ber = 0.0, bei = 0.0, extra = 0.0;
    double tb = 1.0;   // q^(2k)   / ((2k)!)^2
    double harm = 1.0; // H_(2k+1), psi(2k+2) = harm - EULER
    for (int k = 0; k < 80; ++k) {
        const double n1 = 2.0 * k + 1.0;
        const double ti = tb * q / (n1 * n1); // q^(2k+1) / ((2k+1)!)^2
        const double sgn = (k & 1) ? -1.0 : 1.0;
        ber += sgn * tb;
        bei += sgn * ti;
        extra += sgn * (harm - EULER) * ti;
        if (k > 2 && tb < 1e-18 && ti < 1e-18) break;
        const double n2 = 2.0 * k + 2.0, n3 = 2.0 * k + 3.0;
        tb = ti * q / (n2 * n2);
        harm += 1.0 / n2 + 1.0 / n3;
    }
    return -std::log(0.5 * x) * bei - 0.25 * PI * ber + extra;
}

// ============================================================================
// Deterministic fixed-size thread pool
// ============================================================================
class ThreadPool {
public:
    explicit ThreadPool(int n_threads)
        : n_(std::min(16, std::max(1, n_threads))), stop_(false), gen_(0), remaining_(0) {
        workers_.reserve(static_cast<size_t>(n_ - 1));
        for (int t = 1; t < n_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            gen_++;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) w.join();
    }
    int size() const { return n_; }

    template <typename Fn>
    void run(Fn&& fn) {
        if (n_ <= 1) { fn(0, 1); return; }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            task_ = [&fn](int tid, int nt) { fn(tid, nt); };
            remaining_ = n_ - 1;
            gen_++;
        }
        cv_start_.notify_all();
        fn(0, n_);
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        task_ = nullptr;
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            std::function<void(int, int)> fn;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [this, my_gen]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                fn = task_;
            }
            fn(tid, n_);
            fn = nullptr;
            bool last = false;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--remaining_ == 0) last = true;
            }
            if (last) cv_done_.notify_one();
        }
    }

    int n_;
    bool stop_;
    uint64_t gen_;
    int remaining_;
    std::mutex mtx_;
    std::condition_variable cv_start_, cv_done_;
    std::function<void(int, int)> task_;
    std::vector<std::thread> workers_;
};

// ============================================================================
// Local 2D Voronoi mesh (Sutherland-Hodgman on 5x5 stencil, padded VN=1006)
// ============================================================================
struct PolyVert {
    double x, y;
    int nb_code;
};

inline void clip_halfplane(const PolyVert* in, int n_in, PolyVert* out, int& n_out,
                           double nx, double ny, double rhs, int cand_code) {
    n_out = 0;
    if (n_in < 3) return;
    for (int k = 0; k < n_in; ++k) {
        const PolyVert& A = in[k];
        const PolyVert& B = in[(k + 1 == n_in) ? 0 : (k + 1)];
        double dA = nx * A.x + ny * A.y - rhs;
        double dB = nx * B.x + ny * B.y - rhs;
        bool inA = (dA <= 0.0), inB = (dB <= 0.0);
        if (inA && inB) {
            out[n_out++] = A;
        } else if (inA && !inB) {
            out[n_out++] = A;
            double t = dA / (dA - dB);
            out[n_out++] = {A.x + t * (B.x - A.x), A.y + t * (B.y - A.y), cand_code};
        } else if (!inA && inB) {
            double t = dA / (dA - dB);
            out[n_out++] = {A.x + t * (B.x - A.x), A.y + t * (B.y - A.y), A.nb_code};
        }
    }
}

struct VoronoiMesh {
    int off25[25]{};
    std::vector<double> px, py;     // jittered engine-space coords [m]
    std::vector<float> cell_area;   // exact Voronoi polygon area [m^2]
    std::vector<uint8_t> deg;       // neighbor count (<= MAX_NB)
    std::vector<uint8_t> nb_code;   // flat [i * MAX_NB + e] -> 0..24
    std::vector<float> nb_L;        // true Euclidean distance |p_j - p_i| [m]
    std::vector<float> nb_w_over_L; // Voronoi edge length / L
};

void build_voronoi_mesh(VoronoiMesh& m, ThreadPool& pool) {
    for (int oy = -2; oy <= 2; ++oy)
        for (int ox = -2; ox <= 2; ++ox)
            m.off25[(oy + 2) * 5 + (ox + 2)] = oy * VN + ox;

    m.px.resize(VM);
    m.py.resize(VM);
    m.cell_area.assign(VM, static_cast<float>(DX * DX));
    m.deg.assign(VM, uint8_t(0));
    m.nb_code.assign(VM * MAX_NB, uint8_t(12));
    m.nb_L.assign(VM * MAX_NB, static_cast<float>(DX));
    m.nb_w_over_L.assign(VM * MAX_NB, 0.0f);

    // Engine coords: x(ex) = ex * DX, y(ey) = ey * DX (fields.cuh:160-161)
    for (int vy = 0; vy < VN; ++vy) {
        int ey = vy - PAD;
        double cy = ey * DX;
        for (int vx = 0; vx < VN; ++vx) {
            int ex = vx - PAD;
            double cx = ex * DX;
            size_t i = static_cast<size_t>(vy) * VN + vx;
            double jx = (hash2_unit(ex, ey, SEED ^ 0x51a7u) * 2.0 - 1.0) * JITTER_FRAC * DX;
            double jy = (hash2_unit(ex, ey, SEED ^ 0x9e37u) * 2.0 - 1.0) * JITTER_FRAC * DX;
            m.px[i] = cx + jx;
            m.py[i] = cy + jy;
        }
    }

    const double box = 2.0 * DX;
    const double eps_len = 1e-8 * DX;

    pool.run([&](int tid, int nt) {
        int y0 = 2 + ((VN - 4) * tid) / nt;
        int y1 = 2 + ((VN - 4) * (tid + 1)) / nt;
        PolyVert bufA[48], bufB[48];
        for (int y = y0; y < y1; ++y) {
            for (int x = 2; x < VN - 2; ++x) {
                size_t i = static_cast<size_t>(y) * VN + x;
                double xi = m.px[i], yi = m.py[i];
                int nv = 4;
                bufA[0] = {-box, -box, -1};
                bufA[1] = { box, -box, -1};
                bufA[2] = { box,  box, -1};
                bufA[3] = {-box,  box, -1};
                PolyVert* cur = bufA;
                PolyVert* nxt = bufB;

                for (int code = 0; code < 25; ++code) {
                    if (code == 12) continue;
                    size_t j = static_cast<size_t>(static_cast<int>(i) + m.off25[code]);
                    double ddx = m.px[j] - xi, ddy = m.py[j] - yi;
                    double rhs = 0.5 * (ddx * ddx + ddy * ddy);
                    int n_out = 0;
                    clip_halfplane(cur, nv, nxt, n_out, ddx, ddy, rhs, code);
                    nv = n_out;
                    std::swap(cur, nxt);
                    if (nv < 3) break;
                }
                if (nv < 3) continue;

                double area2 = 0.0;
                uint8_t ecodes[48];
                double ew[48], eL[48];
                int ecnt = 0;
                for (int k = 0; k < nv; ++k) {
                    const PolyVert& A = cur[k];
                    const PolyVert& B = cur[(k + 1 == nv) ? 0 : (k + 1)];
                    area2 += A.x * B.y - B.x * A.y;
                    if (A.nb_code < 0) continue;
                    double wl = std::sqrt((B.x - A.x) * (B.x - A.x) + (B.y - A.y) * (B.y - A.y));
                    if (wl <= eps_len) continue;
                    uint8_t c = static_cast<uint8_t>(A.nb_code);
                    if (ecnt > 0 && ecodes[ecnt - 1] == c) { ew[ecnt - 1] += wl; continue; }
                    size_t j = static_cast<size_t>(static_cast<int>(i) + m.off25[c]);
                    double dist = std::sqrt((m.px[j] - xi) * (m.px[j] - xi) + (m.py[j] - yi) * (m.py[j] - yi));
                    ecodes[ecnt] = c;
                    ew[ecnt] = wl;
                    eL[ecnt] = std::max(dist, 1e-6 * DX);
                    ecnt++;
                }
                if (ecnt > 1 && ecodes[0] == ecodes[ecnt - 1]) {
                    ew[0] += ew[ecnt - 1];
                    ecnt--;
                }
                while (ecnt > MAX_NB) {
                    int mk = 0;
                    for (int k = 1; k < ecnt; ++k) if (ew[k] < ew[mk]) mk = k;
                    for (int k = mk; k + 1 < ecnt; ++k) {
                        ecodes[k] = ecodes[k + 1]; ew[k] = ew[k + 1]; eL[k] = eL[k + 1];
                    }
                    ecnt--;
                }
                m.cell_area[i] = static_cast<float>(std::max(0.01 * DX * DX, 0.5 * std::abs(area2)));
                m.deg[i] = static_cast<uint8_t>(ecnt);
                size_t base = i * MAX_NB;
                for (int k = 0; k < ecnt; ++k) {
                    m.nb_code[base + k] = ecodes[k];
                    m.nb_L[base + k] = static_cast<float>(eL[k]);
                    m.nb_w_over_L[base + k] = static_cast<float>(ew[k] / eL[k]);
                }
            }
        }
    });
}

// ============================================================================
// Priority-Flood+eps (Barnes et al. 2014) & Voronoi steepest-descent routing
// ============================================================================
struct PFNode {
    double z;
    uint32_t idx;
    uint32_t tie;
    bool operator>(const PFNode& o) const {
        return (z != o.z) ? (z > o.z) : (tie > o.tie);
    }
};

void priority_flood_vor(
    const VoronoiMesh& m,
    const std::vector<uint8_t>& active,
    const std::vector<uint8_t>& is_seed_boundary,
    const std::vector<double>& z_b,
    const std::vector<double>& h_d,
    std::vector<double>& z_fill,
    std::vector<uint8_t>& closed,
    std::vector<uint32_t>& order,
    std::priority_queue<PFNode, std::vector<PFNode>, std::greater<PFNode>>& open,
    std::deque<uint32_t>& pit
) {
    std::fill(closed.begin(), closed.end(), uint8_t(0));
    order.clear();
    pit.clear();
    while (!open.empty()) open.pop();
    const double inf = std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < VM; ++i) {
        if (is_seed_boundary[i]) {
            closed[i] = 1;
            double z = z_b[i] + h_d[i];
            z_fill[i] = z;
            uint32_t u = static_cast<uint32_t>(i);
            open.push({z, u, hash32(u)});
        }
    }
    while (!open.empty() || !pit.empty()) {
        uint32_t c = 0;
        if (!pit.empty()) {
            uint32_t pf = pit.front();
            double zp = z_fill[pf];
            if (open.empty() || zp < open.top().z ||
                (zp == open.top().z && hash32(pf) < open.top().tie)) {
                c = pf; pit.pop_front();
            } else {
                c = open.top().idx; open.pop();
            }
        } else {
            c = open.top().idx; open.pop();
        }
        order.push_back(c);
        const double zc = z_fill[c];
        const double z_next = std::nextafter(zc, inf);
        const int deg = m.deg[c];
        if (deg == 0) continue;
        const size_t base = static_cast<size_t>(c) * MAX_NB;
        const int e0 = static_cast<int>(hash32(c) % static_cast<uint32_t>(deg));
        for (int ee = 0; ee < deg; ++ee) {
            int e = e0 + ee;
            if (e >= deg) e -= deg;
            uint32_t ni = static_cast<uint32_t>(static_cast<int>(c) + m.off25[m.nb_code[base + e]]);
            if (closed[ni] || !active[ni]) continue;
            closed[ni] = 1;
            double zn = z_b[ni] + h_d[ni];
            if (zn <= zc) {
                z_fill[ni] = z_next;
                if (pit.empty() || z_next >= z_fill[pit.back()]) pit.push_back(ni);
                else open.push({z_next, ni, hash32(ni)});
            } else {
                z_fill[ni] = zn;
                open.push({zn, ni, hash32(ni)});
            }
        }
    }
}

void route_voronoi(
    const VoronoiMesh& m,
    const std::vector<uint8_t>& active,
    const std::vector<double>& z_fill,
    const std::vector<uint32_t>& order,
    std::vector<uint32_t>& rec,
    std::vector<float>& rec_L,
    std::vector<double>& area
) {
    for (uint32_t i : order) {
        area[i] = active[i] ? static_cast<double>(m.cell_area[i]) : 0.0;
    }
    for (uint32_t i : order) {
        if (!active[i]) { rec[i] = i; rec_L[i] = static_cast<float>(DX); continue; }
        const double e0 = z_fill[i];
        const int deg = m.deg[i];
        const size_t base = static_cast<size_t>(i) * MAX_NB;
        const int s0 = (deg > 0) ? static_cast<int>(hash32(i) % static_cast<uint32_t>(deg)) : 0;
        double best_s = -1.0;
        uint32_t best_j = i;
        float best_L = static_cast<float>(DX);
        for (int ee = 0; ee < deg; ++ee) {
            int e = s0 + ee;
            if (e >= deg) e -= deg;
            uint32_t j = static_cast<uint32_t>(static_cast<int>(i) + m.off25[m.nb_code[base + e]]);
            double dz = e0 - z_fill[j];
            if (dz <= 0.0) continue;
            float L = m.nb_L[base + e];
            double s = dz / static_cast<double>(L);
            if (s > best_s) { best_s = s; best_j = j; best_L = L; }
        }
        rec[i] = best_j;
        rec_L[i] = best_L;
    }
    for (size_t k = order.size(); k-- > 0;) {
        uint32_t i = order[k];
        if (active[i] && rec[i] != i) area[rec[i]] += area[i];
    }
}

// ============================================================================
// Regular-grid helpers, resampling, binary & BMP I/O
// ============================================================================
constexpr int DX8[8] = { 1,  1,  0, -1, -1, -1,  0,  1};
constexpr int DY8[8] = { 0,  1,  1,  1,  0, -1, -1, -1};

inline bool is_edge_cell(int ex, int ey) {
    return ex == 0 || ey == 0 || ex == ENG_N - 1 || ey == ENG_N - 1;
}

inline void horn_grad(int n, double inv_8dx, const std::vector<double>& z_b,
                      const std::vector<double>& h_d, int x, int y,
                      double& gx, double& gy) {
    auto Z = [&](int ix, int iy) -> double {
        size_t idx = static_cast<size_t>(iy) * n + ix;
        return z_b[idx] + h_d[idx];
    };
    double z00 = Z(x - 1, y - 1), z10 = Z(x, y - 1), z20 = Z(x + 1, y - 1);
    double z01 = Z(x - 1, y),                        z21 = Z(x + 1, y);
    double z02 = Z(x - 1, y + 1), z12 = Z(x, y + 1), z22 = Z(x + 1, y + 1);
    gx = ((z20 + 2.0 * z21 + z22) - (z00 + 2.0 * z01 + z02)) * inv_8dx;
    gy = ((z02 + 2.0 * z12 + z22) - (z00 + 2.0 * z10 + z20)) * inv_8dx;
}

inline bool try_bary(double x0, double y0, double x1, double y1, double x2, double y2,
                     double qx, double qy, double eps_det, double& l0, double& l1, double& l2) {
    double det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    if (std::abs(det) < eps_det) return false;
    double inv_d = 1.0 / det;
    l0 = ((y1 - y2) * (qx - x2) + (x2 - x1) * (qy - y2)) * inv_d;
    l1 = ((y2 - y0) * (qx - x2) + (x0 - x2) * (qy - y2)) * inv_d;
    l2 = 1.0 - l0 - l1;
    if (l0 >= -1e-6 && l1 >= -1e-6 && l2 >= -1e-6) {
        l0 = std::max(0.0, l0); l1 = std::max(0.0, l1); l2 = std::max(0.0, l2);
        double s = l0 + l1 + l2;
        if (s > 0.0) { l0 /= s; l1 /= s; l2 /= s; return true; }
    }
    return false;
}

// Bilinear read of an engine-grid field at world metres (the engine's
// bilinear(), fields.cuh:66, on x/100, y/100). Used for u, dW and R.
inline double bilin_d(const std::vector<double>& g, double wx, double wy) {
    double fx = std::max(0.0, std::min(static_cast<double>(ENG_N - 1), wx / DX));
    double fy = std::max(0.0, std::min(static_cast<double>(ENG_N - 1), wy / DX));
    int x0 = std::min(ENG_N - 2, static_cast<int>(fx));
    int y0 = std::min(ENG_N - 2, static_cast<int>(fy));
    double tx = fx - x0, ty = fy - y0;
    size_t i = static_cast<size_t>(y0) * ENG_N + x0;
    double v0 = g[i] + (g[i + 1] - g[i]) * tx;
    double v1 = g[i + ENG_N] + (g[i + ENG_N + 1] - g[i + ENG_N]) * tx;
    return v0 + (v1 - v0) * ty;
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty() || dir == ".") return name;
    char back = dir.back();
    if (back == '/' || back == '\\') return dir + name;
    return dir + "/" + name;
}

std::string parent_dir(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? "." : (pos == 0 ? "/" : path.substr(0, pos));
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

void put_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int k = 0; k < 4; ++k) b.push_back(static_cast<uint8_t>((v >> (8 * k)) & 0xFFu));
}

void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int k = 0; k < 8; ++k) b.push_back(static_cast<uint8_t>((v >> (8 * k)) & 0xFFu));
}

bool write_raw_f64(const std::string& path, const std::vector<double>& a) {
    std::ofstream f(path, std::ios::binary | std::ios::out);
    if (!f) { std::cerr << "Failed to open " << path << "\n"; return false; }
    std::vector<uint8_t> out;
    out.reserve(a.size() * 8);
    for (double v : a) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, 8);
        put_u64(out, bits);
    }
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

bool write_raw_f32(const std::string& path, const std::vector<float>& a) {
    std::ofstream f(path, std::ios::binary | std::ios::out);
    if (!f) { std::cerr << "Failed to open " << path << "\n"; return false; }
    std::vector<uint8_t> out;
    out.reserve(a.size() * 4);
    for (float v : a) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        put_u32(out, bits);
    }
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

bool write_raw_i32(const std::string& path, const std::vector<int32_t>& a) {
    std::ofstream f(path, std::ios::binary | std::ios::out);
    if (!f) { std::cerr << "Failed to open " << path << "\n"; return false; }
    std::vector<uint8_t> out;
    out.reserve(a.size() * 4);
    for (int32_t v : a) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        put_u32(out, bits);
    }
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

bool write_raw_u8(const std::string& path, const std::vector<uint8_t>& a) {
    std::ofstream f(path, std::ios::binary | std::ios::out);
    if (!f) { std::cerr << "Failed to open " << path << "\n"; return false; }
    f.write(reinterpret_cast<const char*>(a.data()), static_cast<std::streamsize>(a.size()));
    return static_cast<bool>(f);
}

// Raw little-endian read (x86 host), exact size required.
template <class T>
bool read_raw(const std::string& path, std::vector<T>& a, size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = static_cast<std::streamoff>(f.tellg());
    if (sz != static_cast<std::streamoff>(n * sizeof(T))) return false;
    f.seekg(0, std::ios::beg);
    a.resize(n);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(a.data()),
                                    static_cast<std::streamsize>(n * sizeof(T))));
}

bool write_bmp(const std::string& path, int w, int h, const std::vector<uint8_t>& rgb) {
    const uint32_t stride = static_cast<uint32_t>((w * 3 + 3) & ~3);
    const uint32_t img_bytes = stride * static_cast<uint32_t>(h);
    std::vector<uint8_t> hdr;
    hdr.reserve(54);
    hdr.push_back('B'); hdr.push_back('M');
    put_u32(hdr, 54u + img_bytes);
    put_u16(hdr, 0); put_u16(hdr, 0);
    put_u32(hdr, 54u); put_u32(hdr, 40u);
    put_u32(hdr, static_cast<uint32_t>(w));
    put_u32(hdr, static_cast<uint32_t>(h)); // positive -> bottom-up (y=0 south, matches engine)
    put_u16(hdr, 1); put_u16(hdr, 24);
    put_u32(hdr, 0); put_u32(hdr, img_bytes);
    put_u32(hdr, 2835u); put_u32(hdr, 2835u);
    put_u32(hdr, 0); put_u32(hdr, 0);

    std::ofstream f(path, std::ios::binary | std::ios::out);
    if (!f) { std::cerr << "Failed to open " << path << "\n"; return false; }
    f.write(reinterpret_cast<const char*>(hdr.data()), 54);
    std::vector<uint8_t> row(stride, 0);
    for (int y = 0; y < h; ++y) {
        const size_t src = static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            row[x * 3 + 0] = rgb[src + x * 3 + 2];
            row[x * 3 + 1] = rgb[src + x * 3 + 1];
            row[x * 3 + 2] = rgb[src + x * 3 + 0];
        }
        f.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(stride));
    }
    return static_cast<bool>(f);
}

inline uint8_t clamp_u8(double v) {
    return (v <= 0.0) ? 0 : ((v >= 255.0) ? 255 : static_cast<uint8_t>(v + 0.5));
}

inline double compute_shade(double gx, double gy) {
    double nx = -gx, ny = -gy, nz = 1.0;
    double inv_n = 1.0 / std::sqrt(nx * nx + ny * ny + nz * nz);
    nx *= inv_n; ny *= inv_n; nz *= inv_n;
    double d1 = std::max(0.0, nx * (-0.557206) + ny * 0.557206 + nz * 0.615661);
    double d2 = std::max(0.0, nx * 0.405580 + ny * 0.405580 + nz * 0.819152);
    return std::min(1.15, 0.72 * d1 + 0.20 * d2 + 0.22 * nz);
}

// ============================================================================
// Thin elastic plate on a 1 km grid. Load: rock above the undeflected datum
// (z_b + Wn, rho_c) and deposits (h_d, rho_s). The restoring term is rho_m
// because the load counts all mass above the undeflected datum, so a lagged
// update has no feedback on itself (stable). Long wavelengths: w = 0.82 T
// (Airy); short ones are carried by the plate.
// ============================================================================
struct Flexure {
    double D = 0.0, ell = 0.0;
    std::vector<double> G2;     // [dy * FN + dx], m per N
    std::vector<double> P0, P;  // load per 1 km cell [N]
    std::vector<double> wF;     // deflection at 1 km cell centroids [m]

    void init() {
        D = E_PA * TE_M * TE_M * TE_M / (12.0 * (1.0 - NU * NU));
        ell = std::pow(D / (RHO_M * GRAV), 0.25);
        G2.assign(size_t(FN) * FN, 0.0);
        const double c = ell * ell / (2.0 * PI * D);
        for (int dy = 0; dy < FN; ++dy) {
            for (int dx = 0; dx < FN; ++dx) {
                double r = FDX * std::sqrt(static_cast<double>(dx * dx + dy * dy));
                G2[size_t(dy) * FN + dx] = -c * kelvin_kei(r / ell);
            }
        }
        P0.assign(size_t(FN) * FN, 0.0);
        P.assign(size_t(FN) * FN, 0.0);
        wF.assign(size_t(FN) * FN, 0.0);
    }

    // 1 km cell (fx, fy) gathers engine cells ex in [10fx, 10fx+9] (same for y).
    void load(const VoronoiMesh& m, const std::vector<uint8_t>& active,
              const std::vector<double>& z_b, const std::vector<double>& h_d,
              const std::vector<double>& Wn, std::vector<double>& out, ThreadPool& pool) const {
        std::fill(out.begin(), out.end(), 0.0);
        pool.run([&](int tid, int nt) {
            int f0 = (FN * tid) / nt, f1 = (FN * (tid + 1)) / nt;
            for (int fy = f0; fy < f1; ++fy) {
                for (int ey = fy * 10; ey < fy * 10 + 10; ++ey) {
                    size_t row = static_cast<size_t>(ey + PAD) * VN;
                    for (int ex = 0; ex < ENG_N; ++ex) {
                        size_t i = row + static_cast<size_t>(ex + PAD);
                        if (!active[i]) continue;
                        double mass = (RHO_C * (z_b[i] + Wn[i]) + RHO_S * h_d[i]) *
                                      static_cast<double>(m.cell_area[i]);
                        out[static_cast<size_t>(fy) * FN + static_cast<size_t>(ex / 10)] += GRAV * mass;
                    }
                }
            }
        });
    }

    void deflect(ThreadPool& pool) {
        std::vector<double> dP(size_t(FN) * FN);
        for (size_t k = 0; k < dP.size(); ++k) dP[k] = P[k] - P0[k];
        pool.run([&](int tid, int nt) {
            int k0 = (FN * FN * tid) / nt, k1 = (FN * FN * (tid + 1)) / nt;
            for (int k = k0; k < k1; ++k) {
                int ky = k / FN, kx = k % FN;
                double acc = 0.0;
                for (int jy = 0; jy < FN; ++jy) {
                    const double* g = &G2[static_cast<size_t>(std::abs(ky - jy)) * FN];
                    const double* p = &dP[static_cast<size_t>(jy) * FN];
                    for (int jx = 0; jx < FN; ++jx) acc += p[jx] * g[std::abs(kx - jx)];
                }
                wF[static_cast<size_t>(k)] = acc;
            }
        });
    }

    // Bilinear from 1 km centroids (cell fx centroid at fx + 0.45 km) to the
    // engine grid. Edges held at 0 like h and u.
    void to_grid(std::vector<double>& W100, ThreadPool& pool) const {
        pool.run([&](int tid, int nt) {
            int y0r = (ENG_N * tid) / nt, y1r = (ENG_N * (tid + 1)) / nt;
            for (int ey = y0r; ey < y1r; ++ey) {
                double fy = std::min(static_cast<double>(FN - 1), std::max(0.0, ey * 0.1 - 0.45));
                int y0 = std::min(FN - 2, static_cast<int>(fy));
                double ty = fy - y0;
                for (int ex = 0; ex < ENG_N; ++ex) {
                    size_t e = static_cast<size_t>(ey) * ENG_N + ex;
                    if (is_edge_cell(ex, ey)) { W100[e] = 0.0; continue; }
                    double fx = std::min(static_cast<double>(FN - 1), std::max(0.0, ex * 0.1 - 0.45));
                    int x0 = std::min(FN - 2, static_cast<int>(fx));
                    double tx = fx - x0;
                    const double* r0 = &wF[static_cast<size_t>(y0) * FN];
                    const double* r1 = &wF[static_cast<size_t>(y0 + 1) * FN];
                    double a = r0[x0] + (r0[x0 + 1] - r0[x0]) * tx;
                    double b = r1[x0] + (r1[x0 + 1] - r1[x0]) * tx;
                    W100[e] = a + (b - a) * ty;
                }
            }
        });
    }
};

// ============================================================================
// Required diagnostics: sliding-window relief & B4/B5 structure tensor
// ============================================================================
double mean_window_relief(int n, const std::vector<double>& z, int w) {
    if (w <= 1 || w > n) return 0.0;
    const int out_n = n - w + 1;
    std::vector<double> rmin(static_cast<size_t>(n) * out_n);
    std::vector<double> rmax(static_cast<size_t>(n) * out_n);
    std::deque<int> dq_min, dq_max;
    for (int y = 0; y < n; ++y) {
        dq_min.clear(); dq_max.clear();
        const size_t row = static_cast<size_t>(y) * n;
        const size_t orow = static_cast<size_t>(y) * out_n;
        for (int x = 0; x < n; ++x) {
            double v = z[row + x];
            while (!dq_min.empty() && z[row + dq_min.back()] >= v) dq_min.pop_back();
            dq_min.push_back(x);
            if (dq_min.front() <= x - w) dq_min.pop_front();
            while (!dq_max.empty() && z[row + dq_max.back()] <= v) dq_max.pop_back();
            dq_max.push_back(x);
            if (dq_max.front() <= x - w) dq_max.pop_front();
            if (x >= w - 1) {
                rmin[orow + (x - w + 1)] = z[row + dq_min.front()];
                rmax[orow + (x - w + 1)] = z[row + dq_max.front()];
            }
        }
    }
    double sum = 0.0;
    for (int x = 0; x < out_n; ++x) {
        dq_min.clear(); dq_max.clear();
        for (int y = 0; y < n; ++y) {
            double vmin = rmin[static_cast<size_t>(y) * out_n + x];
            double vmax = rmax[static_cast<size_t>(y) * out_n + x];
            while (!dq_min.empty() && rmin[static_cast<size_t>(dq_min.back()) * out_n + x] >= vmin) dq_min.pop_back();
            dq_min.push_back(y);
            if (dq_min.front() <= y - w) dq_min.pop_front();
            while (!dq_max.empty() && rmax[static_cast<size_t>(dq_max.back()) * out_n + x] <= vmax) dq_max.pop_back();
            dq_max.push_back(y);
            if (dq_max.front() <= y - w) dq_max.pop_front();
            if (y >= w - 1) {
                sum += rmax[static_cast<size_t>(dq_max.front()) * out_n + x] -
                       rmin[static_cast<size_t>(dq_min.front()) * out_n + x];
            }
        }
    }
    return sum / (static_cast<double>(out_n) * static_cast<double>(out_n));
}

struct OrientStats {
    size_t cells = 0;
    double share_axes = 0.0; // B4: within 5 deg of 0/90 (chance 0.111)
    double share_dir8 = 0.0; // B5: within 5 deg of 0/45/90/135 (chance 0.222)
};

// Structure tensor of the surface
OrientStats compute_orient_stats(int n, double dx, const std::vector<double>& z_in,
                                 double sig_m, int margin) {
    const size_t total = static_cast<size_t>(n) * n;
    std::vector<double> z(total);
    for (size_t i = 0; i < total; ++i) z[i] = static_cast<double>(static_cast<float>(z_in[i]));

    std::vector<double> J11(total, 0.0), J22(total, 0.0), J12(total, 0.0);
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            size_t i = static_cast<size_t>(y) * n + x;
            double gx = (x == 0) ? ((z[i + 1] - z[i]) / dx)
                      : (x == n - 1) ? ((z[i] - z[i - 1]) / dx)
                      : ((z[i + 1] - z[i - 1]) / (2.0 * dx));
            double gy = (y == 0) ? ((z[i + n] - z[i]) / dx)
                      : (y == n - 1) ? ((z[i] - z[i - n]) / dx)
                      : ((z[i + n] - z[i - n]) / (2.0 * dx));
            J11[i] = gx * gx; J22[i] = gy * gy; J12[i] = gx * gy;
        }
    }
    const double sig = sig_m / dx;
    const int rad = static_cast<int>(3.0 * sig);
    if (rad > 0) {
        std::vector<double> ker(static_cast<size_t>(2 * rad + 1), 0.0);
        double ksum = 0.0;
        for (int t = -rad; t <= rad; ++t) {
            ker[static_cast<size_t>(t + rad)] = std::exp(-double(t * t) / (2.0 * sig * sig));
            ksum += ker[static_cast<size_t>(t + rad)];
        }
        for (double& v : ker) v /= ksum;
        std::vector<double> tmp(total, 0.0);
        auto blur = [&](std::vector<double>& a) {
            for (int y = 0; y < n; ++y) {
                size_t row = static_cast<size_t>(y) * n;
                for (int x = 0; x < n; ++x) {
                    double s = 0.0;
                    int t0 = std::max(-rad, -x), t1 = std::min(rad, n - 1 - x);
                    for (int t = t0; t <= t1; ++t) s += a[row + x + t] * ker[static_cast<size_t>(t + rad)];
                    tmp[row + x] = s;
                }
            }
            for (int y = 0; y < n; ++y) {
                int t0 = std::max(-rad, -y), t1 = std::min(rad, n - 1 - y);
                size_t row = static_cast<size_t>(y) * n;
                for (int x = 0; x < n; ++x) {
                    double s = 0.0;
                    for (int t = t0; t <= t1; ++t) s += tmp[static_cast<size_t>(y + t) * n + x] * ker[static_cast<size_t>(t + rad)];
                    a[row + x] = s;
                }
            }
        };
        blur(J11); blur(J22); blur(J12);
    }

    OrientStats os;
    size_t cnt_ax = 0, cnt_d8 = 0;
    for (int y = margin; y < n - margin; ++y) {
        for (int x = margin; x < n - margin; ++x) {
            size_t i = static_cast<size_t>(y) * n + x;
            double tr = J11[i] + J22[i];
            if (std::sqrt(tr) <= 0.15) continue;
            double diff = J11[i] - J22[i];
            double coh = std::sqrt(diff * diff + 4.0 * J12[i] * J12[i]) / (tr + 1e-12);
            if (coh <= 0.5) continue;
            double ang = std::fmod(0.5 * std::atan2(2.0 * J12[i], diff) * RAD2DEG + 90.0, 180.0);
            if (ang < 0.0) ang += 180.0;
            double a90 = std::fmod(ang, 90.0);
            double ax = std::min(a90, 90.0 - a90);
            double d45 = std::fmod(ang + 22.5, 45.0);
            if (d45 < 0.0) d45 += 45.0;
            double d8 = std::abs(d45 - 22.5);
            os.cells++;
            if (ax < 5.0) cnt_ax++;
            if (d8 < 5.0) cnt_d8++;
        }
    }
    if (os.cells > 0) {
        os.share_axes = double(cnt_ax) / double(os.cells);
        os.share_dir8 = double(cnt_d8) / double(os.cells);
    }
    return os;
}

double percentile(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * static_cast<double>(v.size() - 1);
    size_t i0 = static_cast<size_t>(idx);
    size_t i1 = std::min(v.size() - 1, i0 + 1);
    return v[i0] + (v[i1] - v[i0]) * (idx - static_cast<double>(i0));
}

// ============================================================================
// "join check [dir]": the engine's own equation at the parent cells after the
// hand-off, rock = geology(x, y, h - fill - rise) (lithology patch, soil = 0),
// against the solver's rock, at 100,000 random interior cells. Line 99.5 %.
// ============================================================================
int run_file_check(const std::string& dir) {
    std::vector<double> h, fill, rise;
    std::vector<uint8_t> r5;
    std::vector<int32_t> unit;
    if (!read_raw(join_path(dir, "inh.bin"), h, ENG_M) ||
        !read_raw(join_path(dir, "infill.bin"), fill, ENG_M) ||
        !read_raw(join_path(dir, "inrise.bin"), rise, ENG_M) ||
        !read_raw(join_path(dir, "inunit.bin"), unit, ENG_M) ||
        !read_raw(join_path(dir, "join_rock5.u8"), r5, ENG_M)) {
        std::cerr << "FAIL: cannot read inh/infill/inrise/inunit.bin or join_rock5.u8 in " << dir << "\n";
        return 1;
    }
    size_t n = 0, ok = 0, ok_unit = 0;
    for (uint32_t k = 0; n < 100000u; ++k) {
        uint32_t hs = hash32(k * 2654435761u + 0x5bd1e995u);
        size_t e = static_cast<size_t>(hs % static_cast<uint32_t>(ENG_M));
        int ex = static_cast<int>(e % ENG_N), ey = static_cast<int>(e / ENG_N);
        if (is_edge_cell(ex, ey)) continue;
        double zd = (h[e] - fill[e]) - rise[e];
        int g = geology::formation(ex * DX, ey * DX, zd);
        ++n;
        if (g == static_cast<int>(r5[e])) ++ok;
        if (geology::unitOf(g) == unit[e]) ++ok_unit;
    }
    const double share = double(ok) / double(n);
    std::cout << std::fixed << std::setprecision(3)
              << "[Check] files vs geology.h, " << n << " random interior cells: formation agrees "
              << (100.0 * share) << " %, engine unit agrees " << (100.0 * double(ok_unit) / double(n))
              << " % (line 99.5 %): " << (share >= 0.995 ? "PASS" : "FAIL") << "\n";
    return share >= 0.995 ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed_s = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    if (argc >= 2 && std::string(argv[1]) == "check") {
        return run_file_check(argc >= 3 ? std::string(argv[2]) : std::string("."));
    }

    std::string u_path = "b0u.bin";
    std::string out_dir = ".";
    if (argc >= 2) {
        std::string a1 = argv[1];
        if (ends_with(a1, ".bin")) {
            u_path = a1;
            out_dir = parent_dir(a1);
        } else {
            u_path = join_path(a1, "b0u.bin");
            out_dir = a1;
        }
    }
    if (argc >= 3) out_dir = argv[2];

    // Read b0u.bin (float32[1,000,000], m/yr)
    std::vector<float> b0u(ENG_M, 0.0f);
    {
        std::ifstream f(u_path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::cerr << "FAIL: cannot open uplift file: " << u_path << "\n"
                      << "Usage: land [uplift_file] [out_dir] | join check [dir]\n";
            return 1;
        }
        std::streamsize sz = f.tellg();
        const std::streamsize expected = static_cast<std::streamsize>(ENG_M * sizeof(float));
        if (sz != expected) {
            std::cerr << "FAIL: " << u_path << " size is " << sz << " bytes, expected " << expected << "\n";
            return 1;
        }
        f.seekg(0, std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(b0u.data()), expected)) {
            std::cerr << "FAIL: short read on " << u_path << "\n";
            return 1;
        }
    }
    double u_min = 1e30, u_max = -1e30, u_sum = 0.0;
    size_t u_neg = 0;
    for (float& v : b0u) {
        if (!std::isfinite(v)) { std::cerr << "FAIL: non-finite value in b0u.bin\n"; return 1; }
        if (v < 0.0f) { v = 0.0f; u_neg++; }
        if (v < u_min) u_min = v;
        if (v > u_max) u_max = v;
        u_sum += v;
    }
    std::cout << "[Input] " << u_path << " (float32, 1000x1000, m/yr)\n"
              << "        min=" << std::scientific << std::setprecision(3) << u_min
              << " mean=" << (u_sum / double(ENG_M)) << " max=" << u_max << " m/yr";
    if (u_neg > 0) std::cout << " [clamped " << u_neg << " negative cells to 0]";
    std::cout << "\n[Output dir] " << out_dir << "\n";

    const int n_outer = std::max(1, static_cast<int>(std::llround(TOTAL_TIME_YR / DT_ROUTE_YR)));
    const double dt_outer = TOTAL_TIME_YR / static_cast<double>(n_outer);
    const int n_sp_sub = std::max(1, static_cast<int>(std::ceil(dt_outer / (DT_DX_MAX * DX))));
    const double dt_sp = dt_outer / static_cast<double>(n_sp_sub);

    std::cout << "[Sim] 100x100 km, dx=" << std::fixed << std::setprecision(0) << DX
              << " m, Voronoi " << VN << "x" << VN << " (PAD=" << PAD << "), T="
              << std::setprecision(2) << (TOTAL_TIME_YR * 1e-6) << " Myr, n_outer="
              << n_outer << ", dt_outer=" << std::setprecision(0) << dt_outer
              << " yr, n_sub=" << n_sp_sub << ", dt_sp=" << dt_sp
              << " yr, K_SCALE=" << std::setprecision(2) << K_SCALE
              << ", A_crit=" << std::setprecision(0) << A_CRIT_TRANS
              << " m^2, threads=" << N_THREADS << "\n" << std::flush;

    // ------------------------------------------------------------------
    // Tectonic rate on the engine grid: thrust pattern kept, uniform lift out.
    // ------------------------------------------------------------------
    std::vector<double> u_tect(ENG_M, 0.0), u_total(ENG_M, 0.0), R_grid(ENG_M, 0.0);
    std::vector<double> W100(ENG_M, 0.0), W100_new(ENG_M, 0.0), dW(ENG_M, 0.0);
    {
        std::vector<double> pb, pt;
        pb.reserve(ENG_M); pt.reserve(ENG_M);
        size_t still = 0, interior = 0;
        for (int ey = 0; ey < ENG_N; ++ey) {
            for (int ex = 0; ex < ENG_N; ++ex) {
                size_t e = static_cast<size_t>(ey) * ENG_N + ex;
                if (is_edge_cell(ex, ey)) { u_tect[e] = 0.0; continue; }
                u_tect[e] = static_cast<double>(b0u[e]) * tectonic_share(ex * DX, ey * DX);
                pb.push_back(b0u[e]); pt.push_back(u_tect[e]);
                interior++;
                if (u_tect[e] < 1.0e-5) still++;
            }
        }
        double pb5 = percentile(pb, 0.05), pb50 = percentile(pb, 0.50);
        double pt5 = percentile(pt, 0.05), pt50 = percentile(pt, 0.50), pt99 = percentile(pt, 0.99);
        std::cout << std::fixed << std::setprecision(4)
                  << "[Uplift] b0u p5=" << pb5 * 1e3 << " p50=" << pb50 * 1e3 << " mm/yr;"
                  << " tectonic part p5=" << pt5 * 1e3 << " p50=" << pt50 * 1e3
                  << " p99=" << pt99 * 1e3 << " mm/yr; share < 0.01 mm/yr = "
                  << std::setprecision(2) << (100.0 * double(still) / double(interior)) << " %\n";
    }

    build_sc_table();
    std::cout << std::fixed << std::setprecision(1)
              << "[Slopes] limit (deg) at 50/100/300/1000 m above the channel:";
    for (int r = 0; r < N_ROCKS; ++r) {
        std::cout << " " << ROCKS[r].name;
        for (double hh : {50.0, 100.0, 300.0, 1000.0}) std::cout << " " << std::atan(sc_limit(r, hh)) * RAD2DEG;
    }
    std::cout << "\n" << std::flush;
    ThreadPool pool(N_THREADS);
    VoronoiMesh m;
    build_voronoi_mesh(m, pool);
    std::cout << "[Mesh] Built in " << std::fixed << std::setprecision(2) << elapsed_s() << " s\n" << std::flush;

    std::vector<uint8_t> active(VM, 0), rock(VM, 0);
    std::vector<double> z_b(VM, 0.0), h_d(VM, 0.0), Rn(VM, 0.0), Wn(VM, 0.0);
    double vol_init = 0.0;

    // Active interior: engine 1 <= ex, ey <= 998 (open edges ex/ey in {0,999} held at z=0)
    for (int ey = 1; ey <= ENG_N - 2; ++ey) {
        int vy = ey + PAD;
        for (int ex = 1; ex <= ENG_N - 2; ++ex) {
            int vx = ex + PAD;
            size_t i = static_cast<size_t>(vy) * VN + vx;
            if (m.deg[i] < 3) continue;
            active[i] = 1;
            double wx = m.px[i], wy = m.py[i];
            z_b[i] = initial_noise(wx, wy, SEED);
            rock[i] = rock_at(wx, wy, z_b[i]); // R = 0 at the start
            vol_init += z_b[i] * static_cast<double>(m.cell_area[i]);
        }
    }

    std::vector<uint8_t> is_seed_boundary(VM, 0);
    for (size_t i = 0; i < VM; ++i) {
        if (active[i] || m.deg[i] == 0) continue;
        size_t base = i * MAX_NB;
        for (int e = 0; e < m.deg[i]; ++e) {
            size_t j = static_cast<size_t>(static_cast<int>(i) + m.off25[m.nb_code[base + e]]);
            if (active[j]) { is_seed_boundary[i] = 1; break; }
        }
    }

    // Plate
    Flexure flex;
    flex.init();
    flex.load(m, active, z_b, h_d, Wn, flex.P0, pool);
    std::cout << "[Plate] Te=" << std::setprecision(0) << TE_M << " m, D=" << std::scientific
              << std::setprecision(3) << flex.D << " N m, l=" << std::fixed << std::setprecision(0)
              << flex.ell << " m, w(0) under 1 km^3 of rock on one 1 km cell=" << std::setprecision(4)
              << (flex.G2[0] * RHO_C * GRAV * 1e9) << " m\n" << std::flush;

    // Solver work buffers
    std::vector<double> z_fill(VM, 0.0), area(VM, 0.0), area_m(VM, 0.0);
    std::vector<double> V_in(VM, 0.0), V_slide(VM, 0.0), dp_step(VM, 0.0);
    std::vector<double> z_cap(VM, 0.0), delta_h(VM, 0.0);
    std::vector<uint8_t> closed(VM, 0);
    std::vector<uint32_t> order, rec(VM, 0u);
    order.reserve(VM);
    std::vector<float> rec_L(VM, static_cast<float>(DX)), D_eff(VM, 0.0f);
    // height of each node above the channel its water reaches
    // (area >= A_CRIT_TRANS) along the routing; receivers come first in 'order'.
    std::vector<double> H_node(VM, 0.0), base_node(VM, 0.0);
    auto height_above_channel = [&]() {
        for (uint32_t i : order) {
            const uint32_t r = rec[i];
            const double zi = z_b[i] + h_d[i];
            base_node[i] = (!active[i] || r == i || area[i] >= A_CRIT_TRANS) ? zi : base_node[r];
            H_node[i] = std::max(0.0, zi - base_node[i]);
        }
    };
    std::vector<PFNode> heap_buf;
    heap_buf.reserve(VM / 4);
    std::priority_queue<PFNode, std::vector<PFNode>, std::greater<PFNode>> open(
        std::greater<PFNode>(), std::move(heap_buf));
    std::deque<uint32_t> pit;
    std::array<std::vector<double>, 4> z_cap_d;
    const bool use_par4 = (pool.size() >= 4);
    if (use_par4) for (int d = 0; d < 4; ++d) z_cap_d[d].assign(VM, 0.0);

    double Kt_rock[N_ROCKS];
    for (int r = 0; r < N_ROCKS; ++r) {
        Kt_rock[r] = K_TRANS_0_YR / std::sqrt(ROCKS[r].joint_m / J_REF);
    }

    const double eps_det_tri = 1e-6 * DX * DX;

    // Kimmel & Sethian (1998) exact Eikonal update over general Delaunay 1-ring
    auto eikonal_vor_cell = [&](uint32_t i, double sc, const std::vector<double>& z_arr, double cur_best) -> double {
        double best = cur_best;
        const int deg = m.deg[i];
        const size_t base = static_cast<size_t>(i) * MAX_NB;
        uint32_t nb_id[MAX_NB];
        double nb_z[MAX_NB];
        double nb_min = std::numeric_limits<double>::infinity();
        for (int e = 0; e < deg; ++e) {
            uint32_t j = static_cast<uint32_t>(static_cast<int>(i) + m.off25[m.nb_code[base + e]]);
            nb_id[e] = j;
            double zj = z_arr[j];
            nb_z[e] = zj;
            if (zj < nb_min) nb_min = zj;
        }
        if (nb_min >= best) return best;
        for (int e = 0; e < deg; ++e) {
            double c = nb_z[e] + sc * static_cast<double>(m.nb_L[base + e]);
            if (c < best) best = c;
        }
        if (nb_min >= best) return best;
        const double xi = m.px[i], yi = m.py[i];
        const double sc2 = sc * sc;
        for (int e = 0; e < deg; ++e) {
            int e2 = (e + 1 == deg) ? 0 : (e + 1);
            double za = nb_z[e], zb_v = nb_z[e2];
            if (std::min(za, zb_v) >= best) continue;
            uint32_t ia = nb_id[e], ib = nb_id[e2];
            double ux = m.px[ia] - xi, uy = m.py[ia] - yi;
            double vx = m.px[ib] - xi, vy = m.py[ib] - yi;
            double det = ux * vy - uy * vx;
            if (det <= eps_det_tri) continue;
            double inv_det = 1.0 / det;
            double px_v = (vy - uy) * inv_det, py_v = (-vx + ux) * inv_det;
            double qx_v = (za * vy - zb_v * uy) * inv_det, qy_v = (-za * vx + zb_v * ux) * inv_det;
            double Aq = px_v * px_v + py_v * py_v;
            double Bq = px_v * qx_v + py_v * qy_v;
            double Cq = qx_v * qx_v + qy_v * qy_v - sc2;
            double disc = Bq * Bq - Aq * Cq;
            if (disc <= 0.0 || Aq <= 0.0) continue;
            double zc = (Bq + std::sqrt(disc)) / Aq;
            if (zc >= best || zc <= za || zc <= zb_v) continue;
            double sx = zc * px_v - qx_v, sy = zc * py_v - qy_v;
            double al = (sx * vy - sy * vx) * inv_det;
            double be = (ux * sy - uy * sx) * inv_det;
            if (al >= -1e-9 && be >= -1e-9) best = zc;
        }
        return best;
    };

    // Active sweep box: vx, vy in [PAD + 1, VN - PAD - 2] = [4, 1001]
    constexpr int SW_LO = PAD + 1;
    constexpr int SW_HI = VN - PAD - 1; // exclusive upper bound (1002)

    auto run_one_sweep = [&](int dir, bool talus_only, std::vector<double>& arr) -> double {
        double max_drop = 0.0;
        int y0 = (dir == 0 || dir == 1) ? SW_LO : (SW_HI - 1);
        int y1 = (dir == 0 || dir == 1) ? SW_HI : (SW_LO - 1);
        int dy = (dir == 0 || dir == 1) ? 1 : -1;
        int x0 = (dir == 0 || dir == 3) ? SW_LO : (SW_HI - 1);
        int x1 = (dir == 0 || dir == 3) ? SW_HI : (SW_LO - 1);
        int dx_s = (dir == 0 || dir == 3) ? 1 : -1;
        for (int y = y0; y != y1; y += dy) {
            uint32_t row = static_cast<uint32_t>(y * VN);
            for (int x = x0; x != x1; x += dx_s) {
                uint32_t i = row + static_cast<uint32_t>(x);
                if (!active[i]) continue;
                if (talus_only && arr[i] <= z_b[i]) continue;
                double sc = sc_limit(rock[i], H_node[i]);
                if (talus_only) sc = std::min(SC_TALUS, sc);
                double old_v = arr[i];
                double new_v = eikonal_vor_cell(i, sc, arr, old_v);
                if (talus_only && new_v < z_b[i]) new_v = z_b[i];
                double drop = old_v - new_v;
                if (drop > 0.0) {
                    arr[i] = new_v;
                    if (drop > max_drop) max_drop = drop;
                }
            }
        }
        return max_drop;
    };

    auto fast_sweep_eikonal = [&](bool talus_only, int max_cyc, double tol) {
        for (int cyc = 0; cyc < max_cyc; ++cyc) {
            double max_drop = 0.0;
            if (use_par4) {
                pool.run([&](int tid, int) {
                    if (tid < 4) {
                        std::copy(z_cap.begin(), z_cap.end(), z_cap_d[tid].begin());
                        run_one_sweep(tid, talus_only, z_cap_d[tid]);
                    }
                });
                double loc_max[16] = {};
                pool.run([&](int tid, int nt) {
                    size_t i0 = (VM * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                    size_t i1 = (VM * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                    double md = 0.0;
                    for (size_t i = i0; i < i1; ++i) {
                        if (!active[i]) continue;
                        double v = std::min(std::min(z_cap_d[0][i], z_cap_d[1][i]),
                                            std::min(z_cap_d[2][i], z_cap_d[3][i]));
                        double d = z_cap[i] - v;
                        if (d > 0.0) { z_cap[i] = v; if (d > md) md = d; }
                    }
                    loc_max[tid] = md;
                });
                for (int t = 0; t < pool.size(); ++t) if (loc_max[t] > max_drop) max_drop = loc_max[t];
            } else {
                for (int dir = 0; dir < 4; ++dir) {
                    double md = run_one_sweep(dir, talus_only, z_cap);
                    if (md > max_drop) max_drop = md;
                }
            }
            if (max_drop <= tol) break;
        }
    };

    double total_uplifted = 0.0;   // net vertical rock flux, thrust minus flexure [m^3]
    double total_eroded = 0.0;     // volume that left through the open edges [m^3]

    auto run_exner = [&](double dt_ex, bool use_zfill, bool sub_dp, const std::vector<double>* slide_vol) {
        for (uint32_t i : order) V_in[i] = 0.0;
        for (size_t k = order.size(); k-- > 0;) {
            uint32_t i = order[k];
            double v_sl = slide_vol ? (*slide_vol)[i] : 0.0;
            if (!active[i]) { total_eroded += V_in[i] + v_sl; continue; }
            double ca = static_cast<double>(m.cell_area[i]);
            double zb = z_b[i];
            double V_avail = V_in[i] + v_sl + h_d[i] * ca;
            double hd_new = 0.0;
            uint32_t r = rec[i];
            if (V_avail > 0.0) {
                double z_max_in = zb + V_avail / ca;
                double sc_tal = std::min(SC_TALUS, ROCKS[rock[i]].sc);
                double z_tal_cap = z_max_in;
                const double sc_fan = sc_tal + (DF_FAN - sc_tal) * std::clamp((area[i] - 1.5 * DF_A0) / (3.0 * DF_A0), 0.0, 1.0);
                const int deg = m.deg[i];
                const size_t base = static_cast<size_t>(i) * MAX_NB;
                double nb_min = std::numeric_limits<double>::infinity();
                double nb_z[MAX_NB];
                for (int e = 0; e < deg; ++e) {
                    uint32_t j = static_cast<uint32_t>(static_cast<int>(i) + m.off25[m.nb_code[base + e]]);
                    double zj = z_b[j] + h_d[j];
                    nb_z[e] = zj;
                    if (zj < nb_min) nb_min = zj;
                }
                if (nb_min < z_max_in) {
                    double nb_cap = z_max_in;
                    for (int e = 0; e < deg; ++e) {
                        double c = nb_z[e] + sc_fan * static_cast<double>(m.nb_L[base + e]);
                        if (c < nb_cap) nb_cap = c;
                    }
                    z_tal_cap = std::max(zb, nb_cap);
                }
                double z_new = z_max_in;
                if (area[i] >= A_CRIT_TRANS && dt_ex > 0.0 && r != i) {
                    double z_down = use_zfill ? z_fill[r] : (z_b[r] + h_d[r]);
                    if (sub_dp) z_down = std::max(z_b[r], z_down - dp_step[r]);
                    double A = area[i];
                    double C = Kt_rock[rock[i]] * (A * std::sqrt(A)) * dt_ex;
                    double alpha = C / (static_cast<double>(rec_L[i]) * ca);
                    z_new = z_down + (z_max_in - z_down) / (1.0 + alpha);
                    if (z_new > z_max_in) z_new = z_max_in;
                    if (z_new < zb) z_new = zb;
                }
                if (z_new > z_tal_cap) z_new = z_tal_cap;
                if (z_new < zb) z_new = zb;
                hd_new = z_new - zb;
            }
            double V_out = V_avail - hd_new * ca;
            if (V_out < 0.0) { hd_new = V_avail / ca; V_out = 0.0; }
            h_d[i] = hd_new;
            if (r != i) V_in[r] += V_out;
            else total_eroded += V_out;
        }
    };

    const int log_every = std::max(1, n_outer / 10);
    const int last10_start = std::max(0, n_outer - std::max(1, n_outer / 10));
    double last10_up = 0.0, last10_er = 0.0;
    double t_yr = 0.0;
    double flex_s = 0.0;

    for (int step = 0; step < n_outer; ++step) {
        const double up_before = total_uplifted;
        const double er_before = total_eroded;

        // 0. Plate: deflection under the present load; the change is applied
        //    as sinking over this step. Edges held at 0.
        {
            const auto tf0 = std::chrono::steady_clock::now();
            flex.load(m, active, z_b, h_d, Wn, flex.P, pool);
            flex.deflect(pool);
            flex.to_grid(W100_new, pool);
            const double inv_dt = 1.0 / dt_outer;
            pool.run([&](int tid, int nt) {
                size_t e0 = (ENG_M * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                size_t e1 = (ENG_M * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                for (size_t e = e0; e < e1; ++e) {
                    dW[e] = W100_new[e] - W100[e];
                    W100[e] = W100_new[e];
                    int ex = static_cast<int>(e % ENG_N), ey = static_cast<int>(e / ENG_N);
                    u_total[e] = is_edge_cell(ex, ey) ? 0.0 : (u_tect[e] - dW[e] * inv_dt);
                }
            });
            flex_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
        }

        for (int sp = 0; sp < n_sp_sub; ++sp) {
            t_yr += dt_sp;
            const bool is_final_sub = (step == n_outer - 1 && sp == n_sp_sub - 1);
            const double sub_frac = dt_sp / dt_outer;

            // 1. Rock uplift (thrust minus plate) + exact-integral soil production
            {
                double p_up[16] = {};
                pool.run([&](int tid, int nt) {
                    size_t i0 = (VM * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                    size_t i1 = (VM * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                    double acc = 0.0;
                    for (size_t i = i0; i < i1; ++i) {
                        if (!active[i]) continue;
                        double ca = static_cast<double>(m.cell_area[i]);
                        double du = bilin_d(u_total, m.px[i], m.py[i]) * dt_sp;
                        z_b[i] += du;
                        Rn[i] += du;
                        Wn[i] += bilin_d(dW, m.px[i], m.py[i]) * sub_frac;
                        acc += du * ca;
                        uint8_t rk = rock[i];
                        double hd_old = h_d[i];
                        double dp = 0.0;
                        if (hd_old < 30.0 * H_STAR) {
                            dp = H_STAR * std::log1p(((ROCKS[rk].P0_yr * dt_sp) / H_STAR) * std::exp(-hd_old / H_STAR));
                        }
                        if (z_b[i] <= 0.0) dp = 0.0;
                        else if (dp > z_b[i]) dp = z_b[i];
                        dp_step[i] = dp;
                        if (dp > 0.0) {
                            z_b[i] -= dp;
                            h_d[i] += dp;
                            rock[i] = rock_at(m.px[i], m.py[i], z_b[i] - Rn[i]);
                        }
                    }
                    p_up[tid] = acc;
                });
                for (int t = 0; t < pool.size(); ++t) total_uplifted += p_up[t];
                pool.run([&](int tid, int nt) {
                    size_t e0 = (ENG_M * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                    size_t e1 = (ENG_M * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                    for (size_t e = e0; e < e1; ++e) R_grid[e] += u_total[e] * dt_sp;
                });
            }

            // 2. Nonlinear Roering (1999) hillslope diffusion (Voronoi finite volume)
            std::fill(delta_h.begin(), delta_h.end(), 0.0);
            pool.run([&](int tid, int nt) {
                size_t i0 = (VM * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                size_t i1 = (VM * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                for (size_t i = i0; i < i1; ++i) {
                    if (!active[i] || h_d[i] <= 1e-12) { D_eff[i] = 0.0f; continue; }
                    double zi = z_b[i] + h_d[i];
                    double xi = m.px[i], yi = m.py[i];
                    double gx = 0.0, gy = 0.0;
                    const int deg = m.deg[i];
                    const size_t base = i * MAX_NB;
                    for (int e = 0; e < deg; ++e) {
                        size_t j = static_cast<size_t>(static_cast<int>(i) + m.off25[m.nb_code[base + e]]);
                        double fac = 0.5 * static_cast<double>(m.nb_w_over_L[base + e]) * ((z_b[j] + h_d[j]) - zi);
                        gx += fac * (m.px[j] - xi);
                        gy += fac * (m.py[j] - yi);
                    }
                    double s = std::sqrt(gx * gx + gy * gy) / static_cast<double>(m.cell_area[i]);
                    uint8_t rk = rock[i];
                    double sc = (h_d[i] >= 0.5) ? std::min(SC_TALUS, ROCKS[rk].sc) : ROCKS[rk].sc;
                    double rr = std::min(R_DIFF_MAX, s / sc);
                    D_eff[i] = static_cast<float>(ROCKS[rk].D_yr / (1.0 - rr * rr));
                }
            });
            for (size_t i = 0; i < VM; ++i) {
                if (!active[i] || h_d[i] <= 1e-12) continue;
                double zi = z_b[i] + h_d[i];
                double ca_i = static_cast<double>(m.cell_area[i]);
                double di = static_cast<double>(D_eff[i]);
                const int deg = m.deg[i];
                const size_t base = i * MAX_NB;
                double flux[MAX_NB];
                double f_sum = 0.0;
                for (int e = 0; e < deg; ++e) {
                    size_t j = static_cast<size_t>(static_cast<int>(i) + m.off25[m.nb_code[base + e]]);
                    double dz = zi - (z_b[j] + h_d[j]);
                    if (dz <= 0.0) { flux[e] = 0.0; continue; }
                    double dj = (active[j] && D_eff[j] > 0.0f) ? static_cast<double>(D_eff[j]) : di;
                    double f = 0.5 * (di + dj) * static_cast<double>(m.nb_w_over_L[base + e]) * dz * dt_sp / ca_i;
                    double ca_j = active[j] ? static_cast<double>(m.cell_area[j]) : ca_i;
                    double f_cap = 0.2 * dz * std::min(1.0, ca_j / ca_i);
                    if (f > f_cap) f = f_cap;
                    flux[e] = f;
                    f_sum += f;
                }
                if (f_sum > 0.0) {
                    double scale = (f_sum > 0.99 * h_d[i]) ? (0.99 * h_d[i] / f_sum) : 1.0;
                    double moved = 0.0;
                    for (int e = 0; e < deg; ++e) {
                        if (flux[e] <= 0.0) continue;
                        double f = flux[e] * scale;
                        double vol = f * ca_i;
                        moved += f;
                        size_t j = static_cast<size_t>(static_cast<int>(i) + m.off25[m.nb_code[base + e]]);
                        if (active[j]) delta_h[j] += vol / static_cast<double>(m.cell_area[j]);
                        else total_eroded += vol;
                    }
                    delta_h[i] -= moved;
                }
            }
            for (size_t i = 0; i < VM; ++i) {
                if (active[i]) {
                    h_d[i] += delta_h[i];
                    if (h_d[i] < 0.0) {
                        total_eroded += h_d[i] * static_cast<double>(m.cell_area[i]);
                        h_d[i] = 0.0;
                    }
                }
            }

            // 3. Priority-Flood + routing + parallel precompute of A^m (once per dt_outer)
            if (sp == 0) {
                priority_flood_vor(m, active, is_seed_boundary, z_b, h_d, z_fill, closed, order, open, pit);
                route_voronoi(m, active, z_fill, order, rec, rec_L, area);
                pool.run([&](int tid, int nt) {
                    size_t i0 = (VM * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                    size_t i1 = (VM * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                    for (size_t i = i0; i < i1; ++i) {
                        area_m[i] = (active[i] && area[i] > 0.0) ? std::pow(area[i], M_EXP) : 0.0;
                    }
                });
            }

            // 4. First half-step fluvial transport (subtracts Step 1 dp_step);
            //    pits below the spill level trap what reaches them (foredeep fill).
            run_exner(0.5 * dt_sp, (sp == 0), true, nullptr);

            // 5. Implicit detachment-limited stream power (Braun & Willett 2013, n=1)
            const double a_ramp0 = 0.5 * A_CRIT_TRANS;
            for (size_t k = 0; k < order.size(); ++k) {
                uint32_t i = order[k];
                if (!active[i]) continue;
                double A = area[i];
                if (A <= DF_A0 * 1.05) continue;
                uint32_t r = rec[i];
                if (r == i) continue;
                double zb = z_b[i];
                double zr = z_b[r] + h_d[r];
                if (zr >= zb) continue;
                double frac_ch = (A >= A_CRIT_TRANS) ? 1.0 : std::max(0.0, (A - a_ramp0) / a_ramp0);
                uint8_t rk = rock[i];
                double K_eff = frac_ch * ROCKS[rk].K_yr * std::exp(-h_d[i] / H_SHIELD);
                double c = K_eff * area_m[i] * dt_sp / static_cast<double>(rec_L[i]);
                double zb_new = (zb + c * zr) / (1.0 + c);
                {   // the stronger of river and debris flow cuts
                    const double zd = zr + DF_SMIN * static_cast<double>(rec_L[i]);
                    if (zb > zd) {
                        const double on = std::min(1.0, (A - DF_A0) / DF_A0);
                        const double kd = on * DF_U * (1.0 + std::sqrt(A / DF_A1)) / DF_S0
                                        * std::sqrt(ROCKS[rk].K_yr / ROCKS[3].K_yr) * std::exp(-h_d[i] / DF_SHIELD);
                        const double cd = kd * dt_sp / static_cast<double>(rec_L[i]);
                        zb_new = std::min(zb_new, (zb + cd * zd) / (1.0 + cd));
                    }
                }
                if (zb_new < zb) {
                    total_eroded += (zb - zb_new) * static_cast<double>(m.cell_area[i]);
                    z_b[i] = zb_new;
                    rock[i] = rock_at(m.px[i], m.py[i], zb_new - Rn[i]);
                }
            }

            // 6. Eikonal Fast Sweeping on general Delaunay 1-ring (Kimmel & Sethian 1998)
            height_above_channel(); // routing of step 3, heights after incision
            std::fill(V_slide.begin(), V_slide.end(), 0.0);
            const int eik_cyc = is_final_sub ? 12 : MAX_SWEEP_CYCLES;
            const double eik_tol = (is_final_sub ? 1e-10 : EIK_TOL_FRAC) * DX;
            for (int rep = 0; rep < 2; ++rep) {
                for (size_t i = 0; i < VM; ++i) z_cap[i] = active[i] ? (z_b[i] + h_d[i]) : 0.0;
                fast_sweep_eikonal(false, eik_cyc, eik_tol);
                bool p_weak[16] = {};
                pool.run([&](int tid, int nt) {
                    size_t i0 = (VM * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                    size_t i1 = (VM * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                    bool weak = false;
                    for (size_t i = i0; i < i1; ++i) {
                        if (!active[i]) continue;
                        double drop = (z_b[i] + h_d[i]) - z_cap[i];
                        if (drop > 0.0) {
                            double from_d = std::min(h_d[i], drop);
                            double from_b = std::min(std::max(0.0, z_b[i]), drop - from_d);
                            h_d[i] -= from_d;
                            z_b[i] -= from_b;
                            V_slide[i] += (from_d + from_b) * static_cast<double>(m.cell_area[i]);
                            if (from_b > 0.0) {
                                uint8_t old_rk = rock[i];
                                uint8_t new_rk = rock_at(m.px[i], m.py[i], z_b[i] - Rn[i]);
                                rock[i] = new_rk;
                                if (sc_limit(new_rk, H_node[i]) < sc_limit(old_rk, H_node[i])) weak = true;
                            }
                        }
                    }
                    p_weak[tid] = weak;
                });
                bool any_weak = false;
                for (int t = 0; t < pool.size(); ++t) if (p_weak[t]) any_weak = true;
                if (!any_weak) break;
            }
            bool any_hd = false;
            for (size_t i = 0; i < VM; ++i) {
                if (active[i]) {
                    z_cap[i] = z_b[i] + h_d[i];
                    if (h_d[i] > 1e-6) any_hd = true;
                } else {
                    z_cap[i] = 0.0;
                }
            }
            if (any_hd) {
                fast_sweep_eikonal(true, eik_cyc, eik_tol);
                for (size_t i = 0; i < VM; ++i) {
                    if (!active[i]) continue;
                    double drop_d = (z_b[i] + h_d[i]) - z_cap[i];
                    if (drop_d > 0.0) {
                        drop_d = std::min(h_d[i], drop_d);
                        h_d[i] -= drop_d;
                        V_slide[i] += drop_d * static_cast<double>(m.cell_area[i]);
                    }
                }
            }

            // 7. Second half-step: downstream talus runout + fluvial debris transport
            run_exner(0.5 * dt_sp, false, false, &V_slide);
        }

        double s_up = total_uplifted - up_before;
        double s_er = total_eroded - er_before;
        if (step >= last10_start) { last10_up += s_up; last10_er += s_er; }

        if ((step + 1) % log_every == 0 || step == n_outer - 1) {
            double zpk = 0.0, wmax = 0.0;
            for (size_t i = 0; i < VM; ++i) {
                if (active[i]) { double z = z_b[i] + h_d[i]; if (z > zpk) zpk = z; }
            }
            for (size_t e = 0; e < ENG_M; ++e) if (W100[e] > wmax) wmax = W100[e];
            std::cout << "  step " << std::setw(4) << (step + 1) << "/" << n_outer
                      << "  t=" << std::fixed << std::setprecision(2) << (t_yr * 1e-6) << " Myr"
                      << "  er/up=" << std::setprecision(3) << (s_up > 0.0 ? s_er / s_up : 0.0)
                      << "  z_max=" << std::setprecision(0) << zpk << " m"
                      << "  w_max=" << wmax << " m"
                      << "  wall=" << std::setprecision(1) << elapsed_s() << " s\n" << std::flush;
        }
    }

    // CPU check of the solver's rock against geology.h at 100,000 random
    // surface points (mesh nodes, rock top z_b), with R read from R_grid by
    // the engine's interpolant. Run before any refresh of rock[].
    size_t chk_n = 0, chk_ok = 0;
    for (uint32_t k = 0; chk_n < 100000u && k < 100000000u; ++k) {
        uint32_t hs = hash32(k * 2654435761u + 0x68e31da4u);
        size_t i = static_cast<size_t>(hs % static_cast<uint32_t>(VM));
        if (!active[i]) continue;
        double Rg = bilin_d(R_grid, m.px[i], m.py[i]);
        uint8_t g = rock_at(m.px[i], m.py[i], z_b[i] - Rg);
        chk_n++;
        if (g == rock[i]) chk_ok++;
    }
    const double chk_share = chk_n ? double(chk_ok) / double(chk_n) : 0.0;

    // Final exact Voronoi volume & routing (for BMP river tint)
    double vol_final = 0.0;
    for (size_t i = 0; i < VM; ++i) {
        if (active[i]) {
            rock[i] = rock_at(m.px[i], m.py[i], z_b[i] - Rn[i]);
            vol_final += (z_b[i] + h_d[i]) * static_cast<double>(m.cell_area[i]);
        }
    }
    priority_flood_vor(m, active, is_seed_boundary, z_b, h_d, z_fill, closed, order, open, pit);
    route_voronoi(m, active, z_fill, order, rec, rec_L, area);

    height_above_channel(); // final routing, read by the Horn pass below
    // Resample to engine's regular 1000 x 1000 grid via Delaunay barycentric interpolation
    std::vector<double> out_zb(ENG_M, 0.0), out_hd(ENG_M, 0.0), out_area(ENG_M, 0.0);
    std::vector<uint8_t> out_rock(ENG_M, 0), out_act(ENG_M, 0);
    const double eps_bary = 1e-12 * DX * DX;

    pool.run([&](int tid, int nt) {
        int y0 = 1 + ((ENG_N - 2) * tid) / nt;
        int y1 = 1 + ((ENG_N - 2) * (tid + 1)) / nt;
        for (int ey = y0; ey < y1; ++ey) {
            int vy = ey + PAD;
            double gy = ey * DX;
            for (int ex = 1; ex <= ENG_N - 2; ++ex) {
                int vx = ex + PAD;
                double gx = ex * DX;
                size_t ei = static_cast<size_t>(ey) * ENG_N + ex;
                size_t vi = static_cast<size_t>(vy) * VN + vx;
                out_act[ei] = 1;

                bool found = false;
                double zb_val = 0.0, hd_val = 0.0;
                uint32_t nearest_id = static_cast<uint32_t>(vi);
                double best_d2 = 1e30;
                auto check_center = [&](uint32_t c) {
                    double d2 = (m.px[c] - gx) * (m.px[c] - gx) + (m.py[c] - gy) * (m.py[c] - gy);
                    if (d2 < best_d2) { best_d2 = d2; nearest_id = c; }
                    if (found) return;
                    int deg = m.deg[c];
                    size_t base = static_cast<size_t>(c) * MAX_NB;
                    for (int e = 0; e < deg; ++e) {
                        int e2 = (e + 1 == deg) ? 0 : (e + 1);
                        uint32_t ia = static_cast<uint32_t>(static_cast<int>(c) + m.off25[m.nb_code[base + e]]);
                        uint32_t ib = static_cast<uint32_t>(static_cast<int>(c) + m.off25[m.nb_code[base + e2]]);
                        double l0, l1, l2;
                        if (try_bary(m.px[c], m.py[c], m.px[ia], m.py[ia], m.px[ib], m.py[ib],
                                     gx, gy, eps_bary, l0, l1, l2)) {
                            zb_val = l0 * z_b[c] + l1 * z_b[ia] + l2 * z_b[ib];
                            hd_val = l0 * h_d[c] + l1 * h_d[ia] + l2 * h_d[ib];
                            found = true;
                            return;
                        }
                    }
                };
                check_center(static_cast<uint32_t>(vi));
                for (int d = 0; d < 8; ++d) {
                    check_center(static_cast<uint32_t>((vy + DY8[d]) * VN + (vx + DX8[d])));
                }
                if (!found) {
                    double wsum = 0.0;
                    for (int oy = -1; oy <= 1; ++oy) {
                        for (int ox = -1; ox <= 1; ++ox) {
                            uint32_t c = static_cast<uint32_t>((vy + oy) * VN + (vx + ox));
                            double d2 = (m.px[c] - gx) * (m.px[c] - gx) + (m.py[c] - gy) * (m.py[c] - gy) + 1e-9;
                            double w = 1.0 / d2;
                            zb_val += w * z_b[c]; hd_val += w * h_d[c]; wsum += w;
                        }
                    }
                    if (wsum > 0.0) { zb_val /= wsum; hd_val /= wsum; }
                }
                out_zb[ei] = zb_val;                 // may be < 0 under foredeep fill
                out_hd[ei] = std::max(0.0, hd_val);
                out_area[ei] = area[nearest_id];
                out_rock[ei] = rock_at(gx, gy, out_zb[ei] - R_grid[ei]);
            }
        }
    });

    // Edge cells held at h = 0 (fields.cuh:52); R = 0 there
    for (int i = 0; i < ENG_N; ++i) {
        size_t e[4] = {
            static_cast<size_t>(i),
            static_cast<size_t>(ENG_N - 1) * ENG_N + i,
            static_cast<size_t>(i) * ENG_N,
            static_cast<size_t>(i) * ENG_N + (ENG_N - 1)
        };
        for (size_t idx : e) {
            int ex = static_cast<int>(idx % ENG_N), ey = static_cast<int>(idx / ENG_N);
            out_zb[idx] = 0.0; out_hd[idx] = 0.0;
            out_rock[idx] = rock_at(ex * DX, ey * DX, 0.0 - R_grid[idx]);
        }
    }

    // One-shot post-resample uphill-only Horn 3x3 relaxation (exact S_c)
    // limit from the face height of the cell's own mesh node, talus on deposits.
    auto horn_limit = [&](uint8_t rk, double hd, int x, int y) -> double {
        const double sc_h = sc_limit(rk, H_node[static_cast<size_t>(y + PAD) * VN + static_cast<size_t>(x + PAD)]);
        return (hd >= 0.5) ? std::min(SC_TALUS, sc_h) : sc_h;
    };
    double horn_trim_frac = 0.0;
    {
        constexpr double CX[8] = { 2.0,  1.0,  0.0, -1.0, -2.0, -1.0,  0.0,  1.0};
        constexpr double CY[8] = { 0.0,  1.0,  2.0,  1.0,  0.0, -1.0, -2.0, -1.0};
        const int n_off8[8] = {1, ENG_N + 1, ENG_N, ENG_N - 1, -1, -ENG_N - 1, -ENG_N, -ENG_N + 1};
        const double inv_8dx = 1.0 / (8.0 * DX);
        const double omega = 0.60;
        std::vector<uint8_t> dirty(ENG_M, 0);
        std::vector<uint32_t> hwork, hnext;
        for (int y = 1; y < ENG_N - 1; ++y) {
            for (int x = 1; x < ENG_N - 1; ++x) {
                uint32_t i = static_cast<uint32_t>(y * ENG_N + x);
                double gx = 0.0, gy = 0.0;
                horn_grad(ENG_N, inv_8dx, out_zb, out_hd, x, y, gx, gy);
                double sc_r = ROCKS[out_rock[i]].sc;
                double sc_eff = (out_hd[i] >= 0.5) ? std::min(SC_TALUS, sc_r) : sc_r;
                if (std::sqrt(gx * gx + gy * gy) > horn_limit(out_rock[i], out_hd[i], x, y)) hwork.push_back(i);
            }
        }
        std::sort(hwork.begin(), hwork.end(), [&](uint32_t a, uint32_t b) {
            double za = out_zb[a] + out_hd[a], zb2 = out_zb[b] + out_hd[b];
            return (za != zb2) ? (za < zb2) : (a < b);
        });
        double trimmed_vol = 0.0;
        const double reg_ca = DX * DX;
        for (int pass = 0; pass < 250 && !hwork.empty(); ++pass) {
            hnext.clear();
            auto mark_h = [&](int mx, int my) {
                if (mx < 1 || mx >= ENG_N - 1 || my < 1 || my >= ENG_N - 1) return;
                uint32_t mi = static_cast<uint32_t>(my * ENG_N + mx);
                if (!dirty[mi]) { dirty[mi] = 1; hnext.push_back(mi); }
            };
            for (uint32_t i : hwork) {
                int x = static_cast<int>(i % ENG_N), y = static_cast<int>(i / ENG_N);
                double gx = 0.0, gy = 0.0;
                horn_grad(ENG_N, inv_8dx, out_zb, out_hd, x, y, gx, gy);
                double s = std::sqrt(gx * gx + gy * gy);
                double sc_r = ROCKS[out_rock[i]].sc;
                double sc_eff = (out_hd[i] >= 0.5) ? std::min(SC_TALUS, sc_r) : sc_r;
                double ex = s - horn_limit(out_rock[i], out_hd[i], x, y);
                if (ex <= 0.0) continue;
                double vp[8], sum_v2 = 0.0;
                for (int d = 0; d < 8; ++d) {
                    uint32_t j = static_cast<uint32_t>(static_cast<int>(i) + n_off8[d]);
                    double v = gx * CX[d] + gy * CY[d];
                    if (v > 0.0 && out_act[j]) { vp[d] = v; sum_v2 += v * v; }
                    else vp[d] = 0.0;
                }
                if (sum_v2 <= 0.0) continue;
                double mult = omega * ex * (8.0 * DX * s) / sum_v2;
                double taken = 0.0;
                for (int d = 0; d < 8; ++d) {
                    if (vp[d] <= 0.0) continue;
                    uint32_t j = static_cast<uint32_t>(static_cast<int>(i) + n_off8[d]);
                    double need = mult * vp[d];
                    double from_d = std::min(out_hd[j], need);
                    double from_b = std::min(std::max(0.0, out_zb[j]), need - from_d);
                    out_hd[j] -= from_d; out_zb[j] -= from_b;
                    taken += from_d + from_b;
                    if (from_b > 0.0) {
                        int jx = static_cast<int>(j % ENG_N), jy = static_cast<int>(j / ENG_N);
                        out_rock[j] = rock_at(jx * DX, jy * DX, out_zb[j] - R_grid[j]);
                    }
                }
                trimmed_vol += taken * reg_ca;
                if (taken > 0.0 && ex > 1e-12 * sc_eff) {
                    for (int oy = -2; oy <= 2; ++oy)
                        for (int ox = -2; ox <= 2; ++ox) mark_h(x + ox, y + oy);
                }
            }
            for (uint32_t idx : hnext) dirty[idx] = 0;
            hwork.swap(hnext);
        }
        horn_trim_frac = (vol_final > 0.0) ? (trimmed_vol / vol_final) : 0.0;
    }

    // The engine's flood keys need h >= 0 (relief.cuh:14 orders the raw bits).
    // A pit left below the spill level holds water, not rock: record it as
    // deposit thickness so the bedrock surface (h - fill) is unchanged.
    double lake_vol = 0.0;
    size_t lake_cells = 0;
    for (size_t i = 0; i < ENG_M; ++i) {
        double h = out_zb[i] + out_hd[i];
        if (h < 0.0) { out_hd[i] -= h; lake_vol -= h * DX * DX; lake_cells++; }
    }

    // Build final engine-format arrays
    std::vector<double> out_h(ENG_M, 0.0);
    std::vector<int32_t> out_unit(ENG_M, 0);
    std::vector<float> out_u(ENG_M, 0.0f), out_res(ENG_M, 1.0f);
    size_t u_clipped = 0;
    for (size_t i = 0; i < ENG_M; ++i) {
        out_h[i] = out_zb[i] + out_hd[i];
        out_unit[i] = map_rock_to_unit(out_rock[i]);
        double u = u_total[i];
        if (u < 0.0) { u = 0.0; if (out_act[i]) u_clipped++; }
        out_u[i] = static_cast<float>(u);
        out_res[i] = (out_rock[i] == geology::Granite) ? static_cast<float>(RESIST_GRANITE) : 1.0f;
    }

    // Write engine restore() files (mode "given") + diagnostics
    bool ok = true;
    ok &= write_raw_f64(join_path(out_dir, "inh.bin"), out_h);
    ok &= write_raw_f64(join_path(out_dir, "infill.bin"), out_hd);
    ok &= write_raw_f64(join_path(out_dir, "inrise.bin"), R_grid);
    ok &= write_raw_i32(join_path(out_dir, "inunit.bin"), out_unit);
    ok &= write_raw_f32(join_path(out_dir, "inu.bin"), out_u);
    ok &= write_raw_f32(join_path(out_dir, "inresist.bin"), out_res);
    ok &= write_raw_u8(join_path(out_dir, "join_rock5.u8"), out_rock);

    {
        const double inv_8dx = 1.0 / (8.0 * DX);
        std::vector<uint8_t> rgb_rock(ENG_M * 3, 0), rgb_grey(ENG_M * 3, 0);
        for (int y = 0; y < ENG_N; ++y) {
            for (int x = 0; x < ENG_N; ++x) {
                size_t i = static_cast<size_t>(y) * ENG_N + x;
                double gx = 0.0, gy = 0.0;
                if (x > 0 && x < ENG_N - 1 && y > 0 && y < ENG_N - 1)
                    horn_grad(ENG_N, inv_8dx, out_zb, out_hd, x, y, gx, gy);
                double sh = compute_shade(gx, gy);
                uint8_t gv = clamp_u8(sh * 225.0);
                rgb_grey[i*3] = rgb_grey[i*3+1] = rgb_grey[i*3+2] = gv;
                const auto& rk = ROCKS[out_rock[i]];
                double r = rk.r, g = rk.g, b = rk.b;
                double tal = std::min(1.0, std::max(0.0, (out_hd[i] - 0.5) / 2.5)) * 0.55;
                r = r * (1.0 - tal) + 155.0 * tal;
                g = g * (1.0 - tal) + 148.0 * tal;
                b = b * (1.0 - tal) + 135.0 * tal;
                if (out_area[i] > 5.0e6) {
                    double wt = std::min(0.45, 0.12 * std::log10(out_area[i] / 5.0e6));
                    r = r * (1.0 - wt) + 60.0 * wt;
                    g = g * (1.0 - wt) + 95.0 * wt;
                    b = b * (1.0 - wt) + 130.0 * wt;
                }
                rgb_rock[i*3] = clamp_u8(r * sh);
                rgb_rock[i*3+1] = clamp_u8(g * sh);
                rgb_rock[i*3+2] = clamp_u8(b * sh);
            }
        }
        ok &= write_bmp(join_path(out_dir, "join_hillshade_rock.bmp"), ENG_N, ENG_N, rgb_rock);
        ok &= write_bmp(join_path(out_dir, "join_hillshade_grey.bmp"), ENG_N, ENG_N, rgb_grey);
    }
    if (!ok) { std::cerr << "FAIL: error writing one or more output files.\n"; return 1; }
    std::cout << "[Out] Wrote inh, infill, inrise (f64), inunit (i32), inu, inresist (f32), "
              << "join_rock5.u8, join_hillshade_rock.bmp, join_hillshade_grey.bmp\n";

    // Diagnostics: window relief, flat shares, B4/B5, elevation, rock shares, mass balance
    const double rel_1  = mean_window_relief(ENG_N, out_h, 10);
    const double rel_3  = mean_window_relief(ENG_N, out_h, 30);
    const double rel_10 = mean_window_relief(ENG_N, out_h, 100);
    const double rel_30 = mean_window_relief(ENG_N, out_h, 300);

    const double inv_8dx = 1.0 / (8.0 * DX);
    const double tan3 = std::tan(3.0 * DEG2RAD);
    std::vector<uint8_t> flat(ENG_M, 0);
    size_t flat3 = 0, interior = 0, above_treeline = 0;
    size_t rk5_cnt[N_ROCKS] = {}, u3_cnt[3] = {};
    std::vector<double> h_vals;
    h_vals.reserve(size_t(ENG_N - 2) * (ENG_N - 2));
    double h_sum = 0.0;
    for (int y = 1; y < ENG_N - 1; ++y) {
        for (int x = 1; x < ENG_N - 1; ++x) {
            size_t i = static_cast<size_t>(y) * ENG_N + x;
            interior++;
            double gx = 0.0, gy = 0.0;
            horn_grad(ENG_N, inv_8dx, out_zb, out_hd, x, y, gx, gy);
            if (std::sqrt(gx * gx + gy * gy) < tan3) { flat3++; flat[i] = 1; }
            double h = out_h[i];
            h_vals.push_back(h);
            h_sum += h;
            if (h >= 2100.0) above_treeline++;
            rk5_cnt[out_rock[i]]++;
            u3_cnt[out_unit[i]]++;
        }
    }
    const double flat3_share = double(flat3) / double(interior);
    // line: basement above 1500 m, median slope 32-40 deg (Horn 3x3;
    // slopes.py uses central differences, expect ~1 deg difference, OURS).
    {
        std::vector<double> sl_b, sl_g;
        for (int y = 1; y < ENG_N - 1; ++y) {
            for (int x = 1; x < ENG_N - 1; ++x) {
                size_t i = static_cast<size_t>(y) * ENG_N + x;
                if (out_h[i] <= 1500.0) continue;
                if (out_rock[i] != geology::Basement && out_rock[i] != geology::Granite) continue;
                double gx = 0.0, gy = 0.0;
                horn_grad(ENG_N, inv_8dx, out_zb, out_hd, x, y, gx, gy);
                (out_rock[i] == geology::Basement ? sl_b : sl_g)
                    .push_back(std::atan(std::sqrt(gx * gx + gy * gy)) * RAD2DEG);
            }
        }
        std::cout << std::fixed << std::setprecision(1) << "[Slopes] above 1500 m, median: basement "
                  << percentile(sl_b, 0.5) << " deg (" << sl_b.size() << " cells, line 32-40), granite "
                  << percentile(sl_g, 0.5) << " deg (" << sl_g.size() << " cells)\n";
    }

    // Land below the range's foot. (a) foreland: rock net lowered (R <= 0),
    // the plate carried it down and nothing lifted it. (b) land lower than
    // the foot line: h below the median h of cells where R changes sign.
    size_t fore_n = 0, fore_flat = 0;
    std::vector<double> hinge_h;
    double R_min = 0.0, R_max = 0.0;
    for (int y = 1; y < ENG_N - 1; ++y) {
        for (int x = 1; x < ENG_N - 1; ++x) {
            size_t i = static_cast<size_t>(y) * ENG_N + x;
            R_min = std::min(R_min, R_grid[i]);
            R_max = std::max(R_max, R_grid[i]);
            if (R_grid[i] <= 0.0) { fore_n++; if (flat[i]) fore_flat++; }
            if (x > 1 && y > 1 && x < ENG_N - 2 && y < ENG_N - 2) {
                bool here = R_grid[i] > 0.0;
                bool cross = ((R_grid[i + 1] > 0.0) != here) || ((R_grid[i - 1] > 0.0) != here) ||
                             ((R_grid[i + ENG_N] > 0.0) != here) || ((R_grid[i - ENG_N] > 0.0) != here);
                if (cross) hinge_h.push_back(out_h[i]);
            }
        }
    }
    const double h_foot = hinge_h.empty() ? 0.0 : percentile(hinge_h, 0.50);
    size_t below_n = 0, below_flat = 0;
    for (int y = 1; y < ENG_N - 1; ++y) {
        for (int x = 1; x < ENG_N - 1; ++x) {
            size_t i = static_cast<size_t>(y) * ENG_N + x;
            if (!hinge_h.empty() && out_h[i] < h_foot) { below_n++; if (flat[i]) below_flat++; }
        }
    }
    double w_sum = 0.0, w_fore = 0.0;
    for (int y = 1; y < ENG_N - 1; ++y) {
        for (int x = 1; x < ENG_N - 1; ++x) {
            size_t i = static_cast<size_t>(y) * ENG_N + x;
            w_sum += W100[i];
            if (R_grid[i] <= 0.0) w_fore += W100[i];
        }
    }

    const double h_p50 = percentile(h_vals, 0.50);
    const double h_p90 = percentile(h_vals, 0.90);
    const double h_p99 = percentile(h_vals, 0.99);
    const double h_max = h_vals.empty() ? 0.0 : h_vals.back();

    // B4/B5: skip 5 km (50-cell) square border; exact orient.py sigma=100 m (1 cell) and 500 m (5 cells)
    const OrientStats os100 = compute_orient_stats(ENG_N, DX, out_h, 100.0, 50);
    const OrientStats os500 = compute_orient_stats(ENG_N, DX, out_h, 500.0, 50);

    const double stored = vol_final - vol_init;
    const double mass_err = (total_uplifted > 0.0)
                                ? std::abs(total_uplifted - (total_eroded + stored)) / total_uplifted : 0.0;

    std::cout << "\n=== Final Diagnostics ===\n"
              << std::fixed << std::setprecision(1)
              << "Window relief (mean of max - min):\n"
              << "   1 km ( 10x10 ): " << rel_1  << " m\n"
              << "   3 km ( 30x30 ): " << rel_3  << " m\n"
              << "  10 km (100x100): " << rel_10 << " m\n"
              << "  30 km (300x300): " << rel_30 << " m\n"
              << std::setprecision(2)
              << "Share of land flatter than 3 deg (Horn 3x3, interior): "
              << (100.0 * flat3_share) << " %\n"
              << "Foreland (R <= 0, " << (100.0 * double(fore_n) / double(interior)) << " % of land): flatter than 3 deg "
              << (fore_n ? 100.0 * double(fore_flat) / double(fore_n) : 0.0) << " % (line 60 %)\n"
              << "Below foot line h < " << std::setprecision(0) << h_foot << " m (median h where R changes sign, "
              << std::setprecision(2) << (100.0 * double(below_n) / double(interior)) << " % of land): flatter than 3 deg "
              << (below_n ? 100.0 * double(below_flat) / double(below_n) : 0.0) << " %\n"
              << std::setprecision(1)
              << "Rock uplift since start R: min=" << R_min << " max=" << R_max << " m; plate deflection mean="
              << (w_sum / double(interior)) << " m, mean under foreland="
              << (fore_n ? w_fore / double(fore_n) : 0.0) << " m (time in plate " << flex_s << " s)\n"
              << "Hand-off rate inu: " << u_clipped << " sinking cells held at 0 (engine has no basin fill)\n"
              << "Pits below spill level recorded as fill: " << lake_cells << " cells, "
              << std::scientific << std::setprecision(3) << lake_vol << " m^3\n"
              << std::fixed << std::setprecision(2)
              << "B4/B5 (orient.py, sig=100 m = 1 cell, 5 km margin, cells=" << os100.cells << "): "
              << "B4=" << (100.0 * os100.share_axes) << "% (chance 11.1%), "
              << "B5=" << (100.0 * os100.share_dir8) << "% (chance 22.2%)\n"
              << "B4/B5 (orient.py, sig=500 m = 5 cells, 5 km margin, cells=" << os500.cells << "): "
              << "B4=" << (100.0 * os500.share_axes) << "% (chance 11.1%), "
              << "B5=" << (100.0 * os500.share_dir8) << "% (chance 22.2%)\n"
              << std::scientific << std::setprecision(4)
              << "Mass balance (Voronoi, m^3): init=" << vol_init << " final=" << vol_final
              << " stored=" << stored << " up(net)=" << total_uplifted << " out=" << total_eroded
              << " rel_err=" << mass_err << " (line 1e-6: " << (mass_err <= 1e-6 ? "PASS" : "FAIL") << ")\n"
              << std::fixed << std::setprecision(4)
              << "  last-10% er/up=" << (last10_up > 0.0 ? last10_er / last10_up : 0.0)
              << "  post_horn_trim=" << (100.0 * horn_trim_frac) << "%\n"
              << std::setprecision(1)
              << "Elevation interior (m): mean=" << (h_sum / double(interior))
              << " p50=" << h_p50 << " p90=" << h_p90 << " p99=" << h_p99 << " max=" << h_max
              << " (line 3000-4800: " << ((h_max >= 3000.0 && h_max <= 4800.0) ? "PASS" : "FAIL") << ")"
              << "  share>=2100m=" << std::setprecision(2) << (100.0 * double(above_treeline) / double(interior)) << "%\n"
              << "Rock shares (5-rock):";
    for (int r = 0; r < N_ROCKS; ++r) {
        std::cout << " " << ROCKS[r].name << "=" << (100.0 * double(rk5_cnt[r]) / double(interior)) << "%";
    }
    std::cout << "\nEngine unit shares:   unit0=" << (100.0 * double(u3_cnt[0]) / double(interior))
              << "% unit1=" << (100.0 * double(u3_cnt[1]) / double(interior))
              << "% unit2=" << (100.0 * double(u3_cnt[2]) / double(interior)) << "%\n"
              << std::setprecision(3)
              << "Geology check (solver rock vs geology.h at " << chk_n << " random surface points, R from R_grid): "
              << (100.0 * chk_share) << " % (line 99.5 %: " << (chk_share >= 0.995 ? "PASS" : "FAIL") << ")\n"
              << std::setprecision(1)
              << "Total wall time: " << elapsed_s() << " s (line 2400 s)\n";
    return 0;
}
