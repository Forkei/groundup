// Step 8. A hundred years of moss, grass, shrubs and trees, one year per step, one square metre per
// cell. Seeds travel by wind and water. Plants compete for light, water and root space.
#include "common.h"

struct Site {
    float light, wet, root, warm, runoff;
    int down;
};
using Mix = array<float, 4>; // cover of moss, grass and shrub, then tree height in metres

constexpr int n = SIDE, COUNT = n * n;

float unit(float x) { return clamp(x, 0.f, 1.f); }

float draw(uint k) {
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    k *= 0x846ca68bu;
    k ^= k >> 16;
    return (k >> 8) / 16777216.f;
}

vector<Site> readSites(vector<float> &base) {
    vector<Site> site(COUNT);
    vector<Cell> land(COUNT);
    ifstream g;
    openLand(g, "land.bin");
    eachRow(g, [&](int y, const vector<Cell> &row) { copy(row.begin(), row.end(), land.begin() + y * n); });
    auto snow = readAll<float>("junesnow.bin"); // 512 x 512
    require(snow.size() == 512 * 512, "June snow grid");
    for (auto w : readStream("stream.bin")) base[w.x + n * w.y] = .001f * w.depth;
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            int i = x + y * n, down = -1;
            auto a = land[i];
            auto at = [&](int u, int v) { return clamp(x + u, 0, n - 1) + n * clamp(y + v, 0, n - 1); };
            float dx = .5f * (land[at(1, 0)].h - land[at(-1, 0)].h);
            float dy = .5f * (land[at(0, 1)].h - land[at(0, -1)].h);
            float slope = hypotf(dx, dy), sun = unit((.77f + .64f * dy) / sqrtf(1 + slope * slope));
            float drop = 0, bank = 0;
            for (int r : {1, 2, 4, 8, 16, 32, 64, 128}) {
                if (y >= r && land[i - r * n].h > a.h + 1.2f * r) sun *= .5f;
                if (r > 8) continue;
                for (int u = -1; u <= 1; u++)
                    for (int v = -1; v <= 1; v++)
                        if (u || v) {
                            int j = at(r * u, r * v);
                            float dz = (a.h - land[j].h) * (u && v ? .7071f : 1);
                            if (r == 1 && dz > drop) {
                                down = j;
                                drop = dz;
                            }
                            bank =
                                max(bank, unit(base[j] * 20) * unit(1 - (a.h - land[j].h - base[j]) * .65f) /
                                              (1 + .18f * r));
                        }
            }
            float soil = .001f * a.soil * a.soil;
            float ice = snow[x / 8 + 512 * (y / 8)];
            float root = unit((soil - .025f) / .38f) * unit((1.22f - slope) * 1.6f) *
                         unit(1 - base[i] * 100) * unit(1 - ice / 550);
            // Buried debris drains rapidly where the fine soil is thin.
            float drain = unit(.005f * a.rubble) * unit(1 - 2 * soil);
            float wet = unit(.32f + .46f * unit(soil * 1.8f) + .52f * bank + .16f * unit(ice / 100) -
                             .23f * sun - .18f * drain - .1f * slope);
            // Repeated scour close to the stream and loose gravel both hold roots poorly.
            root *= unit(1.16f - 2.65f * bank) * unit(1.12f - 1.25f * drain);
            site[i] = {
                .2f + .8f * sun, wet, root, unit((2370 - a.h) / 630), unit(bank + .15f * wet * slope), down};
        }
    return site;
}

int main() try {
    double start = now();
    vector<uint8_t> ages(COUNT), dead(COUNT), decay(COUNT);
    vector<float> base(COUNT), shade(COUNT);
    vector<Site> site = readSites(base);
    vector<Mix> live(COUNT), seed(COUNT);

    double worst = 0;
    for (int year = 1; year <= 100; year++) {
        fill(seed.begin(), seed.end(), Mix{});
        fill(shade.begin(), shade.end(), 0.f);
        double produced = 0, escaped = 0, received = 0;
        for (int i = 0; i < COUNT; i++) {
            auto a = live[i];
            if (a[0] + a[1] + a[2] + a[3] == 0) continue;
            int x = i % n, y = i / n;
            if (a[3] > 1) {
                float radius = .65f + .16f * a[3];
                int r = int(radius);
                for (int v = max(-y, -r); v <= min(n - 1 - y, r); v++)
                    for (int u = max(-x, -r); u <= min(n - 1 - x, r); u++)
                        if (u || v)
                            shade[i + u + n * v] +=
                                unit(1 - (u * u + v * v) / (radius * radius)) * unit(a[3] / 5);
            }
            a[3] = unit((a[3] - 4) / 6); // only grown trees bear seed
            uint key = i + uint(year) * 0x9e3779b9u;
            int u = int(draw(key) * 10) - 3, v = int(draw(key ^ 0xaf534ad1) * 7) - 3;
            int wind = x + u >= 0 && x + u < n && y + v >= 0 && y + v < n ? i + u + n * v : -1;
            int down = site[i].down;
            float w = .3f * site[i].runoff;
            for (int k = 0; k < 4; k++) {
                produced += a[k];
                if (k == 3) {
                    // Each tree's yearly wind share is split across four gusts.
                    if (a[k] > 0)
                        for (uint gust = 0; gust < 4; gust++) {
                            uint g = key + gust * 0x85ebca6bu;
                            int xx = x + int(draw(g) * 10) - 3, yy = y + int(draw(g ^ 0xaf534ad1) * 7) - 3;
                            float packet = .25f * a[k] * (1 - w);
                            if (xx >= 0 && xx < n && yy >= 0 && yy < n)
                                seed[xx + n * yy][k] += packet;
                            else
                                escaped += packet;
                        }
                } else if (wind >= 0)
                    seed[wind][k] += a[k] * (1 - w);
                else
                    escaped += a[k] * (1 - w);
                if (down >= 0)
                    seed[down][k] += a[k] * w;
                else
                    escaped += a[k] * w;
            }
        }
        for (int i = 0; i < COUNT; i++) {
            for (float p : seed[i]) received += p;
            auto s = site[i];
            if (!s.root) continue;
            auto &a = live[i];
            uint key = i + uint(year) * 0x517cc1b7u;
            float light = s.light / (1 + shade[i]), ground = light / (1 + .18f * a[3]);
            float waterFit = unit((s.wet - .18f) * 1.9f);
            float fit = s.root * waterFit * unit((s.warm - .36f) * 2) * light;
            if (dead[i] && ++decay[i] > 35) dead[i] = decay[i] = 0;
            // One candidate stem in each 4 m square, at a random place inside it.
            constexpr int spacing = 4;
            int X = i % n, Y = i / n;
            uint square = X / spacing + SIDE / spacing * (Y / spacing);
            int spot = int(spacing * spacing * draw(square ^ 0xb43d79a1u));
            bool candidate = X % spacing + spacing * (Y % spacing) == spot;
            // Rare seed sources outside the valley, each a tapering plume downwind.
            float plume = 0;
            if (fit > .14f && candidate)
                for (int by = Y / 128 - 1; by <= Y / 128 + 1; by++)
                    for (int bx = X / 128 - 1; bx <= X / 128 + 1; bx++) {
                        uint h = uint(bx) * 0x85ebca6bu ^ uint(by) * 0xc2b2ae35u;
                        if (draw(h + 1) > .55f) continue;
                        float dx = X - 128 * (bx + draw(h + 2)), dy = Y - 128 * (by + draw(h + 3));
                        float t = unit(1 - dx * dx / 2601 - dy * dy / 676);
                        plume += t * t;
                    }
            float supply = .014f * plume + 3.f * seed[i][3];
            if (a[3] > 0) {
                if (draw(key) < .009f + .22f * unit(1 - fit * 7)) {
                    if (a[3] >= 1) {
                        dead[i] = uint8_t(round(a[3] * 255 / 18));
                        decay[i] = 0;
                    }
                    ages[i] = 0;
                    a[3] = 0;
                } else {
                    ages[i]++;
                    a[3] += .58f * fit * (1 - a[3] / 18);
                }
            } else if (candidate && year > 8 && fit > .14f && draw(key) < supply * fit * (1 - .8f * a[2])) {
                ages[i] = 1;
                a[3] = .16f;
            }
            float viable = s.root * (.3f + .7f * s.warm);
            float suit[] = {viable * s.wet * (1 - .65f * ground),
                            viable * ground * waterFit * (1 - .88f * a[2]),
                            s.root * ground * waterFit * unit((s.warm - .15f) * 1.6f)};
            float free = 1;
            for (int k = 0; k < 3; k++) {
                a[k] *= 1 - (.035f + .25f * unit(1 - 4 * suit[k]));
                free -= a[k];
            }
            // All three recruit into the same gaps. Competing claims are scaled together.
            float total = 0;
            Mix demand{};
            for (int k = 0; k < 3; k++) {
                float rain = draw(key + 0x9e3779b9u * (k + 1)) < (k == 2 ? .016f : .08f) ? .08f : 0;
                if (k == 2 && year <= 4) continue;
                demand[k] = suit[k] * (rain + .32f * seed[i][k] + a[k] * (k == 2 ? 1.38f : 1.2f));
                total += demand[k];
            }
            for (int k = 0; k < 3; k++) a[k] += max(0.f, free) * demand[k] / max(1.f, total);
            if (!(a[0] >= 0 && a[1] >= 0 && a[2] >= 0 && a[0] + a[1] + a[2] <= 1.000001f && a[3] >= 0 &&
                  a[3] <= 18))
                throw runtime_error("invalid cover or height");
        }
        worst = max(worst, abs(produced - escaped - received) / max(1., produced));
        require(worst < 1e-6, "seed budget");
        if (year % 10 == 0) {
            double area[3] = {};
            int trees = 0;
            for (auto &a : live) {
                for (int k = 0; k < 3; k++) area[k] += a[k];
                trees += a[3] > 0;
            }
            cout << "year " << year << " m2 of moss " << area[0] << " grass " << area[1] << " shrub "
                 << area[2] << ", trees " << trees << ", " << now() - start << " s" << endl;
        }
    }

    // Ground cover as 4 m means, only where there is any, then one record per stem.
    vector<uint8_t> mask(COUNT / 128), cover;
    auto byte = [&](int i, int k) { return int(lroundf(live[i][k] * (k == 3 ? 255.f / 18 : 255.f))); };
    for (int y = 0; y < n; y += 4)
        for (int x = 0; x < n; x += 4) {
            int sum[3] = {}, j = (y / 4) * (n / 4) + x / 4;
            for (int k = 0; k < 3; k++)
                for (int v = 0; v < 4; v++)
                    for (int u = 0; u < 4; u++) sum[k] += byte((y + v) * n + x + u, k);
            if (max({sum[0], sum[1], sum[2]}) < 8) continue;
            mask[j / 8] |= 1 << (j % 8);
            for (int s : sum) cover.push_back(uint8_t((s + 8) / 16));
        }
    Output out("plants.bin");
    out.write("TREE", 4);
    out.put(mask);
    out.put(cover);
    int standing = 0, fallen = 0;
    for (int i = 0; i < COUNT; i++)
        if (ages[i] || dead[i]) {
            out.put(i);
            for (int v : {byte(i, 3), int(ages[i]), int(dead[i]), int(decay[i])}) out.put(uint8_t(v));
            standing += live[i][3] > 0;
            fallen += dead[i] != 0;
        }
    out.finish();
    cout << "live trees " << standing << ", dead stems " << fallen << endl;
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
