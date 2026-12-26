// Step 10. Three hours of warm rain at 2 mm/h. Deeper soil takes in more, the rest runs off along
// the steepest path. Writes the reaches the viewer raises and lowers over the storm.
#include "common.h"

struct Reach {
    int cell;
    float flow, dx, dy; // m3/s at the peak of the rain, and the direction downhill
};

int main() try {
    const int n = SIDE, count = n * n;
    vector<float> z(count);
    vector<double> flow(count);
    vector<int> order(count);
    ifstream land;
    const int outlet = openLand(land, "cliffs.bin").outlet;
    double retained = 0;
    eachRow(land, [&](int y, const vector<Cell> &row) {
        for (int x = 0; x < n; x++) {
            auto c = row[x];
            int i = y * n + x;
            z[i] = c.h;
            double intake = .25 + 1.65 * min(1., .001 * c.soil * c.soil); // mm/h
            retained += 3 * intake * .001;
            flow[i] = (2 - intake) / 3600000;
        }
    });
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int i, int j) { return z[i] > z[j]; });
    vector<Reach> reaches;
    for (int i : order) {
        int dst = -1, x = i % n, y = i / n;
        float best = 0;
        for (int v = max(-1, -y); v <= min(1, n - 1 - y); v++)
            for (int u = max(-1, -x); u <= min(1, n - 1 - x); u++) {
                int j = i + v * n + u;
                float grade = (z[i] - z[j]) / (u * v ? 1.414214f : 1.f);
                if (grade > best) {
                    best = grade;
                    dst = j;
                }
            }
        if (dst < 0) {
            require(i == outlet, "unexpected sink");
            continue;
        }
        flow[dst] += flow[i];
        if (flow[i] > .003) {
            float dx = float(dst % n - x), dy = float(dst / n - y), len = sqrtf(dx * dx + dy * dy);
            reaches.push_back({i, float(flow[i]), dx / len, dy / len});
        }
    }
    // Every source drains through the same reservoir with a 2 h time constant and the routing is
    // instant, so one exact response scales the whole map. Check that it conserves water.
    double rate = flow[outlet], storage = 0, exported = 0;
    for (int h = 1; h <= 18; h++) {
        double r = h <= 3 ? rate : 0, old = storage;
        storage = r * 7200 + (old - r * 7200) * exp(-.5);
        exported += old + r * 3600 - storage;
        double residual = count * .002 * min(h, 3) - retained * min(h, 3) / 3 - storage - exported;
        double response = (1 - exp(-.5 * min(h, 3))) * exp(-.5 * max(0, h - 3));
        require(abs(residual) < .001 && abs(storage / 7200 - rate * response) < 1e-9, "storm water budget");
        if (h % 3 == 0) cout << "hour " << h << " runoff m3/s " << storage / 7200 << endl;
    }
    cout << "reaches " << reaches.size() << endl;
    Output f("storm.bin");
    f.put(rate);
    f.put(reaches);
    f.finish();
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
