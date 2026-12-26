#include "forest.h"

static float ramp(float x) {
    x = clamp(x, 0.f, 1.f);
    return x * x * (3 - 2 * x);
}

Forest::Forest(const vector<float> &z, const vector<uint> &ground, const vector<uint> &cover,
               const vector<uint> &water)
    : field(SIDE * SIDE) {
    constexpr int L = SIDE;
    Plants plants;
    vector<uint8_t> reach(L * L, 255); // distance to the stream in half metres
    for (int i = 0; i < L * L; i++) {
        if (water[i] & 65535) {
            field[i] = 1u << 24; // no tree here
            reach[i] = 0;
        } else
            field[i] = plants.at(i % L, i / L);
    }
    for (int sign : {1, -1})
        for (int y = sign > 0 ? 1 : L - 2; y > 0 && y < L - 1; y += sign)
            for (int x = sign > 0 ? 1 : L - 2; x > 0 && x < L - 1; x += sign) {
                int i = x + y * L, j = i - sign * L;
                reach[i] = uint8_t(min(
                    {int(reach[i]), reach[i - sign] + 2, reach[j] + 2, reach[j - 1] + 3, reach[j + 1] + 3}));
            }
    // The solved trees stay where the land after the rockfall can still hold them.
    vector<uint> roots;
    auto usable = [&](uint i) {
        return !(field[i] >> 24) && (cover[i] >> 24) < 20 && (ground[i] & 255) > 16;
    };
    for (size_t j = 0; j < plants.cells.size(); j++)
        if (uint i = plants.cells[j]; usable(i)) {
            field[i] |= uint(max(2, int(plants.heights[j]))) << 24;
            roots.push_back(i);
        }
    // Seedlings where soil, warmth, slope and distance to the stream suit them, in uneven stands.
    vector<uint> seeds;
    for (int y = 4; y < L - 4; y++)
        for (int x = 4; x < L - 4; x++) {
            int i = x + y * L;
            if (!usable(i) || z[i] > 1820 || hash2(x + 47, y) > .0f) continue;
            float grade = hypot(z[i + 4] - z[i - 4], z[i + 4 * L] - z[i - 4 * L]) / 8;
            float X = float(x), Y = float(y);
            float soil = ramp(((ground[i] & 255) - 18.f) / 58);
            float warmth = ramp((1740 + 95 * noise(X, Y, 174) - z[i]) / 255);
            float stable = ramp((reach[i] / 2.f - 57 + 20 * noise(X, Y, 93)) / 50);
            float habitat = stable * soil * warmth * (1 - ramp((grade - .43f) / .38f));
            float colony = noise(X, Y, 132) + .62f * noise(X, Y, 41) + .31f * noise(X, Y, 12);
            float stand = ramp(.43f + colony + .43f * ramp(grade / .21f) - .58f * (1 - warmth));
            if (.5f + .5f * hash2(x, y - 911) >= .24f * habitat * (.008f + .992f * stand)) continue;
            float height = (.48f + .52f * stand) * (.35f + .65f * warmth) * (.73f + .27f * soil) *
                           (.71f + .28f * hash2(x - 91, y));
            seeds.push_back(uint(i) | (uint(255 * height) << 24));
        }
    recruit(seeds, roots);
    compete(roots);

    // How well a tree grows in each 4 m square: soil, light, warmth and water.
    constexpr int M = L / 4;
    vector<uint8_t> quality(M * M);
    for (int y = 2; y < L; y += 4)
        for (int x = 2; x < L; x += 4) {
            int i = x + y * L, c = x + min(y, L - 3) * L;
            float soil = (ground[i] & 255) / 255.f;
            float light = clamp(.78f + (z[c + 2 * L] - z[c - 2 * L]) * .12f, .1f, 1.f);
            float warmth = clamp((1900 - z[i]) / 450, .05f, 1.f);
            float moisture = clamp(.22f + .56f * soil + .32f * (1 - reach[i] / 255.f), 0.f, 1.f);
            quality[y / 4 * M + x / 4] = uint8_t(255 * sqrtf(soil * light * warmth * moisture));
        }
    // Poor sites are colonised later. The risk of death depends on the site and on chance.
    for (uint i : roots) {
        float site = quality[i / L / 4 * M + i % L / 4] / 255.f;
        float luck = .5f + .5f * arrival(i), hazard = .5f + .5f * hash2(i % L + 87, i / L + 91);
        int birth = 1 + int((10 + 38 * luck) / (.55f + site));
        int life = 55 + int(1450 * hazard / (1.35f - site));
        trees.push_back({i, birth, birth + life, int(field[i] >> 24), .045f + .063f * site});
    }
    for (int i = 0; i < L * L; i++)
        field[i] = (field[i] & 0xffffff) | uint(quality[i / L / 4 * M + i % L / 4]) << 24;
    cout << "tree sites " << trees.size() << endl;
}

// One seedling per site, in order of arrival, at least three cells from the next stem.
void Forest::recruit(vector<uint> &seeds, vector<uint> &roots) {
    constexpr uint mask = 0xffffff;
    sort(seeds.begin(), seeds.end(), [](uint a, uint b) {
        float t = arrival(a & mask), u = arrival(b & mask);
        return t == u ? a < b : t < u;
    });
    size_t established = roots.size();
    for (uint seed : seeds) {
        uint i = seed & mask;
        bool clear = true;
        for (int dy = -2; dy <= 2 && clear; dy++)
            for (int dx = -2; dx <= 2; dx++)
                if (dx * dx + dy * dy <= 5 && field[i + dy * SIDE + dx] >> 24) {
                    clear = false;
                    break;
                }
        if (!clear) continue;
        field[i] |= seed & ~mask;
        roots.push_back(i);
    }
    sort(roots.begin() + established, roots.end());
}

// Taller neighbours whose crowns overlap a tree hold it back. All heights change together.
void Forest::compete(const vector<uint> &roots) {
    vector<uint8_t> next;
    for (uint i : roots) {
        int x = i % SIDE, y = i / SIDE, h = field[i] >> 24;
        float pressure = 0;
        for (int b = max(0, y - 7); b <= min(SIDE - 1, y + 7); b++)
            for (int a = max(0, x - 7); a <= min(SIDE - 1, x + 7); a++) {
                int j = b * SIDE + a, k = field[j] >> 24;
                if (j == int(i) || k < 2) continue;
                float overlap = float(
                    coveredFraction(crownRadius(h), crownRadius(k), (x - a) * (x - a) + (y - b) * (y - b)));
                if (overlap <= 0) continue;
                // Ties are broken by the vigour of each tree.
                pressure +=
                    overlap * clamp(.5f + (k - h) / 48.f + .5f * (hash2(a, b) - hash2(x, y)), 0.f, 1.f);
            }
        next.push_back(uint8_t(max(2, int(round(h * (1 - .46f * pressure / (1 + pressure)))))));
    }
    for (size_t k = 0; k < roots.size(); k++)
        field[roots[k]] = (field[roots[k]] & 0xffffff) | uint(next[k]) << 24;
}
