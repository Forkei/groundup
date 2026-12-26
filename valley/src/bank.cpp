// Step 13. What the camera sees at the water's edge: a tile of settled gravel, the size of the
// stones on the stream bed, how far they have travelled, and how wet, washed and shaded the bank is.
#include "common.h"
#include "random.h"
#include <map>
#include <set>

double unit(double v) { return clamp(v, 0., 1.); }

// ---- A 40 m tile of gravel that repeats. Stones land one by one against stones already there. ----

struct Grain {
    int i, j;                      // slot in the texture
    double u, v, radius, exposure; // place inside the slot, and the threshold that lets it show
};

struct GravelBed {
    vector<Grain> grains;
    set<pair<int, int>> taken;
    map<pair<int, int>, vector<array<double, 3>>> around; // by square metre

    static double wrap(double a) { return a - 40 * floor(a / 40); }

    bool add(double &x, double &y, double r, double exposure) {
        x = wrap(x);
        y = wrap(y);
        // Coarse stones sit on a 0.625 m grid, fine ones on a 0.25 m grid beside it.
        bool coarse = r > .244;
        double pitch = coarse ? .625 : .25;
        int i = int(x / pitch), j = int(y / pitch);
        pair slot{i + (coarse ? 160 : 0), j};
        if (taken.count(slot)) return false;
        // Stones may overlap by a third, since part of each is buried.
        for (int a = int(x) - 1; a <= int(x) + 1; a++)
            for (int b = int(y) - 1; b <= int(y) + 1; b++)
                for (auto [u, v, s] : around[{(a + 40) % 40, (b + 40) % 40}]) {
                    double dx = abs(x - u), dy = abs(y - v);
                    dx = min(dx, 40 - dx);
                    dy = min(dy, 40 - dy);
                    if (dx * dx + dy * dy < pow(.67 * (r + s), 2)) return false;
                }
        around[{int(x), int(y)}].push_back({x, y, r});
        taken.insert(slot);
        grains.push_back({slot.first, slot.second, x / pitch - i, y / pitch - j, r, exposure});
        return true;
    }
    void clear() {
        grains.clear();
        taken.clear();
        around.clear();
    }
};

void settleGravel() {
    const double turn = 6.283185307179586;
    Twister r(64);
    GravelBed bed;
    // Grow a cluster from one large stone by touching stones it already has.
    auto cluster = [&](double x, double y, double size, double exposure, auto count, auto radius,
                       int trials) {
        if (!bed.add(x, y, size, exposure)) return;
        vector<array<double, 3>> group{{x, y, size}};
        for (int k = 0, m = count(); k < m; k++) {
            double s = radius();
            for (int trial = 0; trial < trials; trial++) {
                auto [px, py, ps] = group[r.below(uint(group.size()))];
                double angle = r.unit() * turn, d = .675 * (ps + s);
                double qx = px + d * cos(angle), qy = py + d * sin(angle);
                if (!bed.add(qx, qy, s, exposure)) continue;
                group.push_back({qx, qy, s});
                break;
            }
        }
    };
    for (int k = 0; k < 1600; k++) {
        double exposure = r.unit(), x = r.unit() * 40, y = r.unit() * 40,
               size = .25 + .36 * pow(r.unit(), 1.6);
        cluster(
            x, y, size, exposure, [&] { return 2 + int(48 * pow(r.unit(), 2)); },
            [&] { return .051 + .44 * pow(r.unit(), 2.15); }, 10);
    }
    // Small stones fill the gaps around large ones, then around the fine ones on the bank.
    auto infill = [&](Twister &r, bool coarse, int count, double lo, double hi) {
        auto before = bed.grains;
        double pitch = coarse ? .625 : .25;
        for (auto &g : before) {
            if (coarse != (g.i >= 160)) continue;
            for (int k = 0; k < count; k++) {
                double s = r.uniform(lo, hi), angle = r.unit() * turn, d = .675 * (g.radius + s);
                double x = (g.i - (coarse ? 160 : 0) + g.u) * pitch + d * cos(angle);
                double y = (g.j + g.v) * pitch + d * sin(angle);
                bed.add(x, y, s, coarse ? g.exposure : -1 - g.exposure); // negative: on banks only
            }
        }
    };
    infill(r, true, 8, .058, .165);
    Twister bankOnly(67);
    infill(bankOnly, false, 10, .052, .144);
    auto fine = bed.grains;
    bed.clear();
    // Larger angular stones for the distance, where the fine ones would vanish.
    for (int k = 0; k < 650; k++) {
        double exposure = r.unit(), x = 40 * r.unit(), y = 40 * r.unit(), size = r.uniform(.35, .594);
        cluster(
            x, y, size, exposure, [&] { return 4 + int(r.below(19)); },
            [&] { return .246 + .218 * pow(r.unit(), 2); }, 18);
    }
    vector<array<float, 4>> texture(256 * 256);
    auto store = [&](const Grain &g, int row) {
        texture[g.i + (g.j + row) * 256] = {float(g.u), float(g.v), float(g.radius), float(g.exposure)};
    };
    for (auto &g : bed.grains) store(g, 64);
    for (auto &g : fine) store(g, 0);
    Output out("gravel.bin");
    out.put(texture);
    out.finish();
    cout << "gravel: " << fine.size() << " stones, " << bed.grains.size() << " more for the distance" << endl;
}

// ---- The stream bed and the bank, on the solved stream. ----

struct Stream {
    vector<WetCell> cells;
    vector<int> index; // full grid, -1 where dry
    int at(int x, int y) const { return unsigned(x) < SIDE && unsigned(y) < SIDE ? index[y * SIDE + x] : -1; }
};

// Coarse stones where the water is fast, sand on the inside of bends and behind fast reaches.
void sortBed(const Stream &stream) {
    auto &cells = stream.cells;
    vector<double> stress;
    for (auto &c : cells) stress.push_back(clamp(pow(hypot(c.east, c.north) / 910., 2), 0., 1.));
    Output out("bedsize.bin");
    for (size_t k = 0; k < cells.size(); k++) {
        auto &c = cells[k];
        double speed = hypot(c.east, c.north), dx = c.east / max(1., speed), dy = c.north / max(1., speed);
        auto near1 = [&](double a, double b) {
            return stream.at(clamp(int(nearbyint(a)), 0, SIDE - 1), clamp(int(nearbyint(b)), 0, SIDE - 1));
        };
        // Where the water stands across the flow: positive to the left of the current.
        auto section = [&](double s, float &mass) {
            float moment = 0;
            mass = 0;
            for (int t = -7; t <= 7; t++) {
                int i = near1(c.x + s * dx - t * dy, c.y + s * dy + t * dx);
                float w = i < 0 ? 0 : cells[i].depth * float(max(.1, 1 - abs(t) / 8.));
                mass += w;
                moment += w * t;
            }
            return moment / (mass + 1);
        };
        float before, here, after;
        float a = section(-5, before), b = section(0, here), e = section(5, after);
        // Curving toward the near bank means the cell lies inside the bend.
        float inside = clamp(-b * (a + e - 2 * b) / 3, 0.f, 1.f) * clamp(min(before, after) / 120, 0.f, 1.f);
        int above = near1(c.x - 2 * dx, c.y - 2 * dy);
        double lee = unit((above < 0 ? 0 : float(stress[above])) * 2. - stress[k] * 2);
        double sand = inside * unit(1 - c.depth / 85.) * (1 - stress[k]);
        double size = (.31 + .69 * stress[k]) * (1 - .86 * sand);
        out.put(uint8_t(nearbyint((size * (1 - lee) + .32 * lee) * 255)));
    }
    out.finish();
}

const int X0 = 1752, Y0 = 396, W = 256; // one metre window around the camera's bank

// Squared distance to the nearest marked cell of the window, and which one it is.
void nearest(const vector<char> &marked, vector<double> &distance, vector<int> &which) {
    vector<int> ids;
    for (int i = 0; i < W * W; i++)
        if (marked[i]) ids.push_back(i);
    require(!ids.empty(), "no stream in the bank window");
    distance.resize(W * W);
    which.resize(W * W);
    for (int i = 0; i < W * W; i++) {
        int best = 1 << 30;
        for (int j : ids) {
            int dx = i % W - j % W, dy = i / W - j / W, d = dx * dx + dy * dy;
            if (d < best) best = d, which[i] = j;
        }
        distance[i] = sqrt(double(best));
    }
}

// Longest connected path upstream of each wet cell. Stones further down have rolled further.
void travelled(const Stream &stream, const vector<Cell> &land) {
    auto &cells = stream.cells;
    const int count = int(cells.size());
    vector<double> stage(count), length(count);
    for (int i = 0; i < count; i++) stage[i] = land[cells[i].y * SIDE + cells[i].x].h + cells[i].depth * .001;
    vector<int> order(count);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return stage[a] > stage[b]; });
    for (int i : order) {
        auto &c = cells[i];
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                int j = dx || dy ? stream.at(c.x + dx, c.y + dy) : -1;
                double step = hypot(dx, dy);
                if (j >= 0 && stage[i] > stage[j] &&
                    c.east * dx + c.north * dy > .5 * step * hypot(c.east, c.north))
                    length[j] = max(length[j], length[i] + step);
            }
    }
    vector<char> wet(W * W);
    for (int i = 0; i < W * W; i++) wet[i] = stream.at(X0 + i % W, Y0 + i / W) >= 0;
    vector<double> distance;
    vector<int> which;
    nearest(wet, distance, which);
    Output out("travel.bin");
    for (int i = 0; i < W * W; i++) {
        int j = stream.at(X0 + which[i] % W, Y0 + which[i] / W);
        out.put(float(length[j] * unit(1 - distance[i] / 8)));
    }
    out.finish();
}

// Water level in the bank, hours under water in the storm, washing by the flood, and shaded moss.
void solveBank(const Stream &stream, const vector<Cell> &land) {
    const int count = W * W;
    vector<double> z(count), soil(count), depth(count), speed(count);
    vector<char> deepEnough(count);
    for (int i = 0; i < count; i++) {
        auto c = land[(Y0 + i / W) * SIDE + X0 + i % W];
        z[i] = c.h;
        soil[i] = .001 * c.soil * c.soil;
        if (int j = stream.at(X0 + i % W, Y0 + i / W); j >= 0) {
            auto &w = stream.cells[j];
            depth[i] = w.depth / 1000.;
            speed[i] = hypot(w.east, w.north) / 1000;
        }
        deepEnough[i] = depth[i] >= .035;
    }
    vector<double> distance;
    vector<int> which;
    nearest(deepEnough, distance, which);
    // Steady Darcy flow that leaks to a deeper reservoir. The stream sets the level, and water that
    // would stand above the ground seeps out.
    vector<double> head(count), next;
    for (int i = 0; i < count; i++) head[i] = depth[i] > 0 ? z[i] + depth[i] : z[i] - 1.6;
    double change = 1;
    int steps = 0;
    for (; change > 1e-7; steps++) {
        require(steps < 1000, "bank water did not settle");
        next = head;
        change = 0;
        for (int y = 1; y < W - 1; y++)
            for (int x = 1; x < W - 1; x++) {
                int i = y * W + x;
                if (depth[i] > 0) continue;
                next[i] = min(
                    z[i], (head[i + W] + head[i - W] + head[i + 1] + head[i - 1] + .16 * (z[i] - 1.6) + .05) /
                              4.16);
                change = max(change, abs(next[i] - head[i]));
            }
        head.swap(next);
    }
    double rate, base;
    ifstream storm("storm.bin", ios::binary), winter("winter.bin", ios::binary);
    storm.read((char *)&rate, 8);
    winter.seekg(14 * (2048ll * 2048 * 4 + 8)); // the flow of day 210
    winter.read((char *)&base, 8);
    require(storm && winter, "storm.bin and winter.bin needed");
    base += .08;
    Output out("bank.bin");
    for (int i = 0; i < count; i++) {
        const int x = i % W, y = i / W, j = which[i];
        auto stage = [&](double ratio) {
            return z[j] + depth[j] * pow(ratio, .6) - .055 * distance[i] - z[i];
        };
        double hours = 0;
        for (double t = .25; t < 18; t += .5)
            hours +=
                .5 * (stage(1 + rate / base * (1 - exp(-.5 * min(t, 3.))) * exp(-.5 * max(0., t - 3))) > 0);
        const double peak = 1 + rate / base * (1 - exp(-1.5));
        const double flood = stage(peak), d = max(depth[i], flood);
        // Manning bed stress over the critical Shields stress for 32 mm gravel.
        const double v =
            max(speed[i], speed[j] * pow(unit(flood / (depth[j] * pow(peak, .6))), .67)) * pow(peak, .4);
        const double stress = .045 * .045 * v * v / cbrt(max(d, .01)) / (.047 * 1.65 * .032);
        double shadow = 0;
        for (int r : {2, 4, 8, 16, 32}) shadow = max(shadow, (z[max(0, y - r) * W + x] - z[i]) / r);
        const int north = min(W - 1, y + 1), south = max(0, y - 1);
        const double shade =
            unit(.2 + shadow * 1.4 + .8 * (z[north * W + x] - z[south * W + x]) / (north - south));
        const double wet = exp(-max(z[i] - head[i], 0.) / .68);
        const double edge = unit((12 - distance[i]) / 6) * unit((z[j] + depth[j] + 2 - z[i]) / 1.4);
        const double wash = unit((flood + .28) / .46) * .75 + .25 * unit(hours / 5);
        const double moss = unit(soil[i] / .18) * shade * wet * (1 - unit(stress)) * (1 - unit(hours / 15));
        for (double a : {edge, wet, unit(stress / 2) * wash, moss}) out.put(uint8_t(nearbyint(a * 255)));
    }
    out.finish();
    cout << "bank water settled after " << steps << " steps, storm " << rate << " m3/s over " << base << endl;
}

int main() try {
    settleGravel();
    Stream stream{readStream("stream.bin"), vector<int>(SIDE * SIDE, -1)};
    for (int i = 0; i < int(stream.cells.size()); i++)
        stream.index[stream.cells[i].y * SIDE + stream.cells[i].x] = i;
    vector<Cell> land(SIDE * SIDE);
    ifstream f;
    openLand(f, "cliffs.bin");
    eachRow(f,
            [&](int y, const vector<Cell> &row) { copy(row.begin(), row.end(), land.begin() + y * SIDE); });
    sortBed(stream);
    travelled(stream, land);
    solveBank(stream, land);
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
