// A square height grid that can drain, erode, collapse and carry one storm.
#pragma once
#include "rock.h"
using Grid = vector<float>;
using Mass = vector<double>;

struct Terrain {
    int n, count, out;
    float d;             // cell size in metres
    Grid z, weak, talus; // surface height, rock weakness, loose rock depth
    vector<int> order, down;

    Terrain(int size)
        : n(size), count(n * n), out(0), d(4096.f / max(1, n)), z(count), weak(count), talus(count),
          down(count) {}

    // Calls fn(neighbour, 1 / distance in cells) for the eight neighbours.
    template <class F> void around(int i, F fn) const {
        int x = i % n, y = i / n;
        for (int b = -1; b <= 1; b++)
            for (int a = -1; a <= 1; a++)
                if ((a || b) && unsigned(x + a) < unsigned(n) && unsigned(y + b) < unsigned(n))
                    fn(i + a + b * n, a * b ? .70710678f : 1.f);
    }

    float sample(const Grid &field, float x, float y) const {
        x = clamp(x / d - .5f, 0.f, float(n - 1));
        y = clamp(y / d - .5f, 0.f, float(n - 1));
        int a = min(int(x), n - 2), b = min(int(y), n - 2), i = b * n + a;
        return lerp(lerp(field[i], field[i + 1], x - a), lerp(field[i + n], field[i + n + 1], x - a), y - b);
    }

    // Average a saved one metre grid onto this one.
    void read(ifstream &file) {
        int r = SIDE / n;
        eachRow(file, [&](int y, const vector<Cell> &row) {
            for (int x = 0; x < SIDE; x++) {
                int i = y / r * n + x / r;
                z[i] += row[x].h / (r * r);
                weak[i] += row[x].weak * 1.3f / 255 / (r * r);
                talus[i] += row[x].rubble * .01f / (r * r);
            }
        });
    }

    // The river leaves through the lowest cell of the southern edge.
    void findOutlet() { out = int(min_element(z.begin(), z.begin() + n) - z.begin()); }

    // Add a height change solved on a coarser grid. Returns the net change and the moved volume.
    pair<double, double> add(const Terrain &coarse, const Grid &change) {
        double net = 0, moved = 0;
        for (int i = 0; i < count; i++) {
            float old = z[i], dh = coarse.sample(change, (i % n + .5f) * d, (i / n + .5f) * d);
            z[i] += dh;
            talus[i] = max(0.f, talus[i] + dh);
            net += z[i] - old;
            moved += abs(dh);
        }
        return {net, moved};
    }

    // Priority flood from the outlet (Barnes et al. 2014). A tiny grade resolves flats.
    void drain() {
        using Item = pair<float, int>;
        priority_queue<Item, vector<Item>, greater<Item>> q;
        vector<char> seen(count);
        seen[out] = 1;
        q.push({z[out], out});
        order.clear();
        order.reserve(count);
        while (!q.empty()) {
            auto [h, i] = q.top();
            q.pop();
            order.push_back(i);
            around(i, [&](int j, float) {
                if (seen[j]) return;
                seen[j] = 1;
                z[j] = max(z[j], h + .0005f * d);
                q.push({z[j], j});
            });
        }
        for (int i : order) {
            float best = 0;
            down[i] = -1;
            around(i, [&](int j, float k) {
                float s = (z[i] - z[j]) * k;
                if (s > best) {
                    best = s;
                    down[i] = j;
                }
            });
            require(i == out || down[i] >= 0, "internal sink");
        }
    }

    // Stream power incision with flow shared over all lower neighbours.
    void incise(int steps) {
        drain();
        Grid area(count), next(count);
        for (int t = 0; t < steps; t++) {
            fill(area.begin(), area.end(), 1.f);
            // The limiter keeps every cell above its steepest receiver, but other
            // links can swap order, so sort again.
            if (t) sort(order.begin(), order.end(), [&](int a, int b) { return z[a] < z[b]; });
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                int i = *it;
                float sum = 0, slope = 0, drop = 0, w[8];
                int ids[8], m = 0;
                around(i, [&](int j, float k) {
                    float dh = z[i] - z[j];
                    if (dh <= 0) return;
                    float s = dh * k / d;
                    if (s > slope) {
                        slope = s;
                        drop = dh;
                    }
                    ids[m] = j;
                    w[m] = s * sqrt(s);
                    sum += w[m++];
                });
                for (int k = 0; k < m; k++) area[ids[k]] += area[i] * (w[k] / sum);
                float catchment = area[i] * d * d;
                float power = min(1.f, slope) * min(18.f, sqrt(area[i])) *
                              clamp((catchment - 2 * d * d) / (9800 + 7 * d * d), 0.f, 1.f);
                if (t) weak[i] = weakness((i % n + .5f) * d, (i / n + .5f) * d, z[i] - talus[i]);
                next[i] = z[i] - min(.48f * drop, .036f * d * weak[i] * power);
                talus[i] = max(0.f, talus[i] - (z[i] - next[i]));
            }
            z.swap(next);
        }
    }

    // Rock fails above a slope set by its strength and piles up as loose talus.
    void collapse() {
        Mass surface(z.begin(), z.end()), loose(talus.begin(), talus.end());
        Grid friction(count), strength(count);
        for (int i = 0; i < count; i++) {
            float x = (i % n + .5f) * d, y = (i / n + .5f) * d;
            float joint = damage(x, y);
            weak[i] = weakness(x, y, z[i] - talus[i]);
            float intact = clamp(1 - .68f * weak[i] - .52f * joint, 0.f, 1.f);
            friction[i] = .60f + .91f * intact;
            strength[i] = .45f + 64 * intact * intact; // cohesion over unit weight, metres
        }
        double broken = 0, travel = 0;
        auto steep = [&]() {
            int total = 0;
            for (int i = 0; i < count; i++) {
                double drop = 0;
                around(i, [&](int j, float k) { drop = max(drop, (surface[i] - surface[j]) * k); });
                total += drop > 1.5 * d;
            }
            return total;
        };
        int before = steep();
        for (int t = 0; t < (n <= 512 ? 24 : n <= 1024 ? 12 : 5); t++) {
            for (int ii = 0; ii < count; ii++) {
                // Alternate directions to reduce sweep bias.
                int i = (t & 1) ? count - 1 - ii : ii, to = i;
                double best = 0;
                around(i, [&](int j, float k) {
                    double length = d / k, drop = surface[i] - surface[j];
                    if (drop <= .68 * length) return;
                    double run = min(loose[i], .44 * (drop - .68 * length));
                    double excess = drop - loose[i] - friction[i] * length - strength[i];
                    double amount = max(run, .38 * max(0., excess));
                    if (amount > best) {
                        best = amount;
                        to = j;
                    }
                });
                if (to == i) continue;
                double carried = min(best, loose[i]);
                broken += best - carried;
                travel += best;
                surface[i] -= best;
                surface[to] += best;
                loose[i] -= carried;
                loose[to] += best;
            }
        }
        double balance = 0, debris = -broken;
        for (int i = 0; i < count; i++) {
            balance += surface[i] - z[i];
            debris += loose[i] - talus[i];
            z[i] = float(surface[i]);
            talus[i] = float(loose[i]);
        }
        int after = steep();
        cout << d << " m: cells steeper than 1.5: " << before << " -> " << after << ", failed m3 "
             << broken * d * d << ", rock residual m3 " << balance * d * d << ", talus residual m3 "
             << debris * d * d << endl;
        require(abs(balance) < 1e-8 * max(1., travel) && abs(debris) < 1e-8 * max(1., broken) &&
                    *min_element(loose.begin(), loose.end()) >= 0,
                "rock budget");
    }

    // Weather the surface into soil, let the soil slip, drain the result and route twelve hours of
    // rain and snowmelt over it as a check. Then save the land.
    void weatherAndSave(const string &path, bool inPlace) {
        Mass soil(count), change(count);
        for (int i = 0; i < count; i++) soil[i] = .06 + .53 * weak[i];
        // On an existing surface the soil is made from the upper layer.
        if (inPlace)
            for (int i = 0; i < count; i++) {
                z[i] -= float(soil[i]);
                talus[i] = max(0.f, talus[i] - float(soil[i]));
            }
        double start = accumulate(soil.begin(), soil.end(), 0.) * d * d;
        for (int t = 0; t < 18; t++) {
            fill(change.begin(), change.end(), 0.);
            for (int i = 0; i < count; i++) {
                double excess = 0;
                int to = i;
                around(i, [&](int j, float k) {
                    double a = z[i] + soil[i] - z[j] - soil[j] - (.71 + .1 * weak[i]) * d / k;
                    if (a > excess) {
                        excess = a;
                        to = j;
                    }
                });
                double move = min(soil[i] * .64, excess * .1);
                change[i] -= move;
                change[to] += move;
            }
            for (int i = 0; i < count; i++) soil[i] += change[i];
        }
        double end = accumulate(soil.begin(), soil.end(), 0.) * d * d;
        cout << setprecision(12) << "soil m3 before " << start << " after " << end << endl;
        require(abs(end - start) < start * 1e-9 && *min_element(soil.begin(), soil.end()) >= 0,
                "soil budget");
        for (int i = 0; i < count; i++) z[i] = float(z[i] + soil[i]);
        Grid raw = z;
        drain();
        double filled = 0;
        for (int i = 0; i < count; i++) filled += (z[i] - raw[i]) * d * d;
        cout << "raised to drain, m3 " << filled << endl;
        checkWater(soil);

        vector<Cell> cells(count);
        for (int i = 0; i < count; i++) {
            bool drains = i == out;
            around(i, [&](int j, float) { drains |= z[j] < z[i]; });
            require(drains && isfinite(z[i]) && talus[i] >= 0 && talus[i] < 655.35f && soil[i] >= 0 &&
                        soil[i] < 65.025 && weak[i] > 0 && weak[i] <= 1.3f,
                    "invalid land cell");
            cells[i] = {z[i], uint16_t(round(talus[i] * 100)), uint8_t(round(sqrt(soil[i] * 1000))),
                        uint8_t(round(weak[i] * 255 / 1.3))};
        }
        saveLand(path, cells, out);
        cout << "saved " << path << ", outlet cell " << out << endl;
    }

    // One-hour quasi-steady routing. Subsurface flow comes out where the slope below cannot carry it.
    void checkWater(const Mass &soil) {
        Mass store(count), ground(count), flow(count), snow(count);
        double input = 0, output = 0, first = 0, last = 0;
        for (int i = 0; i < count; i++) {
            store[i] = .105 * soil[i];
            ground[i] = .028 * weak[i];
            snow[i] = clamp((z[i] - 1860.) * .00025, 0., .09);
            input += store[i] + ground[i] + snow[i];
        }
        for (int h = 0; h <= 12; h++) {
            fill(flow.begin(), flow.end(), 0.);
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                int i = *it, j = down[i];
                double rain = h ? .004 : 0;
                double melt = min(snow[i], max(0., (2200 - z[i]) * .000003));
                snow[i] -= melt;
                input += rain;
                double intake = min({rain + melt, .0035 * weak[i], max(0., .23 * soil[i] - store[i])});
                store[i] += intake;
                double recharge = .15 * max(0., store[i] - .12 * soil[i]);
                store[i] -= recharge;
                ground[i] += recharge;
                double base = ground[i] * .003;
                ground[i] -= base;
                double lateral = j < 0 ? 0 : min(base, .0015 * soil[i]);
                if (j >= 0) ground[j] += lateral;
                flow[i] += rain + melt - intake + base - lateral;
                if (j >= 0)
                    flow[j] += flow[i];
                else
                    output += flow[i];
            }
            last = flow[out];
            if (!h) first = last;
        }
        double retained = 0;
        for (int i = 0; i < count; i++) retained += store[i] + ground[i] + snow[i];
        cout << "water m3 in " << input * d * d << " kept " << retained * d * d << " out " << output * d * d
             << " residual " << (input - retained - output) * d * d << endl;
        require(abs(input - retained - output) < 1e-8 * input && last > first && first > 0, "water budget");
    }
};
