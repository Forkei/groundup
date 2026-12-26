// Step 3. The glacier's cut and till are applied to the land, meltwater spreads part of the till
// over the valley floor, and the walls left too steep collapse.
#include "terrain.h"

// Meltwater reworks a fraction of the till into valley fill, reach by reach. Neighbouring
// reaches are pooled where separate fill levels would dam the stream.
void spreadOutwash(Terrain &ice, ifstream &rock) {
    const int n = 512;
    Grid base(ice.count), mobile(ice.count);
    eachRow(rock, [&](int y, const vector<Cell> &row) {
        for (int x = 0; x < SIDE; x++) base[y / 8 * n + x / 8] += row[x].h / 64;
    });
    for (int i = 0; i < ice.count; i++) {
        mobile[i] = max(0.f, ice.z[i]) * .52f * clamp((1780 - base[i]) / 180, 0.f, 1.f);
        ice.z[i] -= mobile[i];
        base[i] += ice.z[i];
    }
    struct Reach {
        int lo, hi;
        double level;
    };
    auto volume = [&](int lo, int hi) {
        return accumulate(mobile.begin() + lo * n, mobile.begin() + hi * n, 0.);
    };
    // The level at which the fill of rows lo..hi holds exactly their loose sediment.
    auto pool = [&](int lo, int hi) {
        double want = volume(lo, hi), low = 0, high = 3500;
        if (want == 0)
            return Reach{lo, hi, *min_element(base.begin() + lo * n, base.begin() + hi * n) - lo * .16};
        for (int k = 0; k < 36; k++) {
            double mid = (low + high) * .5, v = 0;
            for (int y = lo; y < hi; y++)
                for (int x = 0; x < n; x++) v += max(0., mid + y * .16 - base[y * n + x]);
            if (v > want)
                high = mid;
            else
                low = mid;
        }
        return Reach{lo, hi, low};
    };
    vector<Reach> reaches;
    for (int y = 0; y < n; y++) {
        Reach a = pool(y, y + 1);
        while (!reaches.empty() && reaches.back().level > a.level &&
               volume(reaches.back().lo, reaches.back().hi) > 0) {
            a = pool(reaches.back().lo, y + 1);
            reaches.pop_back();
        }
        reaches.push_back(a);
    }
    for (auto a : reaches)
        for (int y = a.lo; y < a.hi; y++)
            for (int x = 0; x < n; x++) {
                int i = y * n + x;
                ice.z[i] += .65f * float(max(0., a.level + y * .16 - base[i])) + .35f * mobile[i];
            }
}

int main() try {
    Terrain ice(512), land(SIDE);
    ice.z = readAll<float>("glacier.bin");
    require(int(ice.z.size()) == ice.count, "glacier grid");
    ifstream rock;
    openLand(rock, "uplift.bin");
    land.read(rock);
    // Mean width of the valley floor, counted up to 20 m above the lowest cell of each row.
    auto width = [&]() {
        double w = 0;
        for (int y = 400; y < 3000; y++) {
            auto row = land.z.begin() + y * SIDE;
            float floor = *min_element(row, row + SIDE);
            w += count_if(row, row + SIDE, [&](float h) { return h < floor + 20; });
        }
        return w / 2600;
    };
    double initial = width(), cut = 0, fill = 0;
    for (float x : ice.z) {
        cut += max(0.f, -x);
        fill += max(0.f, x);
    }
    require(abs(cut - fill) < .005 * cut, "ice budget");
    for (float &x : ice.z)
        if (x > 0) x = float(x * (cut / fill));
    spreadOutwash(ice, rock);
    rock.close();
    double net = land.add(ice, ice.z).first;
    cout << "glacier transfer residual m3 " << net << endl;
    require(abs(net) < .00001 * cut * 64, "glacier resampling");
    land.collapse();
    land.findOutlet();
    cout << "valley floor width m " << initial << " -> " << width() << endl;
    require(width() > initial, "no valley widening");
    land.weatherAndSave("retreat.bin", true);
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
