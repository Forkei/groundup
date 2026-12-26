// Steps 6 and 11. A year of snow, one day per step: storms, melt from a one layer energy balance,
// wind drift, slides off steep ground, and meltwater routed downhill.
//   snow june    on land.bin: the June snow cover and the melt that feeds each channel cell
//   snow winter  on cliffs.bin: snow and river flow every 15 days from November to July
#include "common.h"

struct Site {
    float z = 0, grade = 0, sun = 0, exposed = 0, albedo = .5f;
    int down = -1;
};

// Snow in kg/m2 (mm of water) and its cold content in J/m2 below freezing.
struct Pack {
    double ice = 0, cold = 0;
    void give(Pack &dest, double dm) {
        if (dm <= 0) return;
        double dc = cold * (dm / ice);
        ice -= dm;
        cold -= dc;
        dest.ice += dm;
        dest.cold += dc;
    }
};

constexpr int n = SIDE, COUNT = n * n;
constexpr double DAY = 86400;

vector<float> average(const vector<Pack> &snow, int side) {
    int k = n / side;
    vector<float> frame(side * side);
    for (int i = 0; i < COUNT; i++) frame[i / n / k * side + i % n / k] += float(snow[i].ice / (k * k));
    return frame;
}

int main(int argc, char **argv) try {
    string mode = argc == 2 ? argv[1] : "";
    require(mode == "june" || mode == "winter", "usage: snow june | winter");
    const bool winter = mode == "winter";
    vector<Site> a(COUNT);
    vector<Pack> snow(COUNT);
    vector<double> water(COUNT);
    vector<int> order(COUNT);
    ifstream land;
    openLand(land, winter ? "cliffs.bin" : "land.bin");
    eachRow(land, [&](int y, const vector<Cell> &row) {
        for (int x = 0; x < n; x++) a[y * n + x].z = row[x].h;
    });
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int i, int j) { return a[i].z > a[j].z; });
    int sinks = 0;
    for (int i = 0; i < COUNT; i++) {
        int x = i % n, y = i / n;
        auto at = [&](int u, int v) { return clamp(y + v, 0, n - 1) * n + clamp(x + u, 0, n - 1); };
        Site &b = a[i];
        for (int v = -1; v <= 1; v++)
            for (int u = -1; u <= 1; u++) {
                int j = at(u, v);
                float g = (b.z - a[j].z) / (u * v ? 1.414214f : 1.f);
                if (g > b.grade) {
                    b.grade = g;
                    b.down = j;
                }
            }
        sinks += b.down < 0;
        float dx = (a[at(1, 0)].z - a[at(-1, 0)].z) / 2, dy = (a[at(0, 1)].z - a[at(0, -1)].z) / 2;
        b.sun = clamp((1 + .86f * dy) / sqrtf(1 + dx * dx + dy * dy), 0.f, 1.35f);
        b.exposed = clamp(.24f + (b.z - a[at(-32, 0)].z) / 32, 0.f, 1.f);
    }
    require(sinks == 1, "the land must drain to one outlet");

    Output out(winter ? "winter.bin" : "junesnow.bin");
    const int side = 2048;
    if (winter) { // 15 frames: river flow in m3/s, then snow in mm on a 2 m grid. The first is empty.
        out.put(0.);
        out.put(vector<float>(side * side));
    }
    const double factor = .001; // mm on one cell to m3
    double added = 0, released = 0, midwinter = 0, worst = 0;
    for (int day = 1; day <= 210; day++) {
        // From 1 December to the end of June. Storms arrive for two days every week.
        double season = cos((day - 46) * 2 * pi / 365), temp = 1 - 8 * season + 2 * sin(day * .37);
        double storm = day % 7 == 1 || day % 7 == 2;
        double precip = storm * (18 + 6 * sin(day * .53)), input = 0;
        for (int i = 0; i < COUNT; i++) {
            auto &b = a[i];
            auto &s = snow[i];
            double ta = temp - .0065 * (b.z - 2000);
            double fresh = precip * clamp((2 - ta) * .5, 0., 1.);
            input += fresh;
            s.ice += fresh;
            s.cold += 2100 * fresh * max(0., -ta);
            water[i] = 0;
            if (s.ice <= 0) continue;
            double decay = s.cold > 0 ? .024 : .24;
            double rate = decay + fresh / 10;
            double eq = .5 + .3 * (fresh / 10) / rate;
            b.albedo = float(eq + (b.albedo - eq) * exp(-rate));
            // Sunlight, longwave linearised at 273 K, and warmth from the air.
            double sw = (183 - 108 * season) * (1 - .64 * storm) * (.25 + .75 * b.sun);
            double lw = (.76 + .2 * storm) * 5.67e-8 * pow(273.15 + ta, 4);
            double flux = sw * (1 - b.albedo) + lw - 315.65 + 9 * ta;
            double energy = flux * DAY - s.cold;
            s.cold = max(0., -energy) / (1 + DAY * 13.62 / (2100 * s.ice));
            water[i] = min(s.ice, max(0., energy) / 334000);
            s.ice -= water[i];
        }
        // Wind carries loose snow east. The reverse sweep moves each parcel once. In the winter
        // run the reach and the direction change with every storm, which shifts the lee drifts.
        if (storm && winter) {
            int leap = max(1, int(19 + 11 * sin(.41 * day))), cross = int(12 * cos(.35 * day));
            for (int x = n - 1 - leap; x >= 0; x--)
                for (int y = max(0, -cross); y < min(n, n - cross); y++) {
                    int i = x + y * n, j = i + leap + cross * n;
                    double lee = clamp(.35 + (a[i].z - a[j].z) / leap, 0., 1.);
                    snow[i].give(snow[j], min(snow[i].ice, precip) * a[i].exposed * (.38 + .55 * lee));
                }
        } else if (storm) {
            const int leap = 16;
            for (int i = COUNT - 1; i >= 0; i--)
                if (i % n + leap < n)
                    snow[i].give(snow[i + leap], min(snow[i].ice, precip) * a[i].exposed * .65);
        }
        double outflow = 0;
        for (int i : order) {
            auto &b = a[i];
            int j = b.down;
            if (j < 0) {
                outflow += water[i];
                continue;
            }
            water[j] += water[i];
            // Slides stop on shallow slopes and in filled chutes.
            double grade = b.grade + (snow[i].ice - snow[j].ice) / 350;
            if (grade > .62) {
                double hold = clamp(240 * (1.15 - grade), 12., 125.);
                double dm = max(0., snow[i].ice - hold) * min(.97, (grade - .62) * 3);
                snow[i].give(snow[j], min(dm, (grade - .57) * 175));
            }
        }
        // Deep deposits slump sideways where they stand above the snow around them.
        const double retained = winter ? 320 : 850;
        for (int sweep = 0; sweep < 2; sweep++)
            for (int l = 0; l < COUNT; l++) {
                int i = sweep ? COUNT - 1 - l : l;
                if (snow[i].ice < retained) continue;
                int x = i % n, y = i / n, j = i;
                double best = 0;
                for (int v = -1; v <= 1; v++)
                    for (int u = -1; u <= 1; u++) {
                        if (x + u < 0 || x + u >= n || y + v < 0 || y + v >= n) continue;
                        int dest = i + u + v * n;
                        double excess = (a[i].z - a[dest].z - .52 * (u * v ? 1.414214 : 1)) * 350 +
                                        snow[i].ice - snow[dest].ice;
                        if (excess > best) {
                            best = excess;
                            j = dest;
                        }
                    }
                snow[i].give(snow[j], min(snow[i].ice - retained, best * .5));
            }
        double stored = 0;
        for (auto s : snow) {
            if (!(s.ice >= 0 && isfinite(s.ice))) throw runtime_error("invalid snow");
            stored += s.ice;
        }
        added += input;
        released += outflow;
        double residual = (added - released - stored) * factor;
        worst = max(worst, abs(residual));
        require(abs(residual) < .01, "snow budget");
        if (day == 90) midwinter = stored;
        if (day == 210) require(stored < midwinter && stored > 0, "no thaw");
        if (day % 30 == 0)
            cout << "day " << day << " snow m3 " << stored * factor << " river m3/s "
                 << outflow * factor / DAY << endl;
        if (winter && day % 15 == 0) {
            out.put(outflow * factor / DAY);
            out.put(average(snow, side));
        }
    }
    cout << "largest residual m3 " << worst << endl;
    if (!winter) {
        out.put(average(snow, 512));
        // Where at least 0.03 m3/s gathers there is a channel. Save the water that enters each
        // channel cell from the side, so the stream step can route it itself.
        const double scale = factor / DAY;
        auto channel = [&](int i) { return a[i].down < 0 || water[i] * scale >= .03; };
        vector<double> side(water);
        for (int i : order)
            if (channel(i) && a[i].down >= 0) side[a[i].down] -= water[i];
        int nodes = 0;
        for (int i : order) nodes += channel(i);
        Output sources("sources.bin");
        sources.write("MELT", 4);
        sources.put(nodes);
        double total = 0;
        for (int i : order)
            if (channel(i)) {
                require(side[i] * scale >= -1e-10, "negative melt source");
                double q = max(0., side[i]) * scale;
                sources.put(i);
                sources.put(a[i].down);
                sources.put(q);
                total += q;
            }
        sources.finish();
        cout << "channel cells " << nodes << ", June melt m3/s " << total << endl;
    }
    out.finish();
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
