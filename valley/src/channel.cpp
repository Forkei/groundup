// Step 5. Eighty floods on a 4 m grid let the main river cut its outer banks and build bars inside.
#include "terrain.h"

// Water is routed on a temporary filled surface. Only sediment transfers change the bed.
void floods(Terrain &a) {
    const int n = a.n;
    const double d = a.d;
    Grid start = a.z;
    Mass delta(a.count), change(a.count);
    vector<int> first;
    double exported = 0, removed = 0, placed = 0;
    for (int t = 0; t <= 80; t++) {
        a.findOutlet();
        Grid raw = a.z;
        a.drain();
        vector<int> area(a.count, 1), up(a.count, -1);
        for (auto it = a.order.rbegin(); it != a.order.rend(); ++it) {
            int i = *it, j = a.down[i];
            if (j < 0) continue;
            area[j] += area[i];
            if (up[j] < 0 || area[i] > area[up[j]]) up[j] = i;
        }
        vector<int> path;
        for (int i = a.out; i >= 0 && area[i] * d * d > 500000; i = up[i]) path.push_back(i);
        require(path.size() > 50, "short main river");
        if (t == 0) first = path;
        if (t == 80) {
            int moved = 0;
            for (int i : path) {
                double best = 1e9;
                for (int j : first) best = min(best, hypot(double(i % n - j % n), double(i / n - j / n)) * d);
                moved += best >= 12;
            }
            cout << "main river cells " << path.size() << ", at least 12 m from where they began " << moved
                 << endl;
            break;
        }
        fill(change.begin(), change.end(), 0.);
        double load = 0;
        for (int p = int(path.size()) - 7; p >= 0; p--) {
            int i = path[p], lo = path[max(0, p - 6)], hi = path[p + 6];
            double dx = lo % n - hi % n, dy = lo / n - hi / n, len = hypot(dx, dy);
            if (len < 1) continue;
            dx /= len;
            dy /= len;
            double bend = clamp(((i % n - hi % n) * (-dy) + (i / n - hi / n) * dx) / 3., -1., 1.);
            double slope = (a.z[hi] - a.z[lo]) / (len * d);
            double q = sqrt(area[i] * d * d / 16000000.);
            double capacity = q * (12. + clamp((slope - .003) * 48., 0., 4.));
            // Erosion is deflected toward the outer bank and deposition to the inside.
            bool cut = capacity > load;
            double want = clamp((capacity - load) * .034, -.16, .19), sum = 0, w[49];
            int ids[49], m = 0;
            for (int y = -3; y <= 3; y++)
                for (int x = -3; x <= 3; x++) {
                    if (unsigned(i % n + x) >= unsigned(n) || unsigned(i / n + y) >= unsigned(n)) continue;
                    int j = i + x + n * y;
                    double cross = -dy * x + dx * y - (cut ? 1.05 : -1.6) * bend;
                    double along = dx * x + dy * y;
                    if (raw[j] > a.z[i] + 2.5) continue;
                    ids[m] = j;
                    w[m] = exp(-.65 * cross * cross - 1.1 * along * along);
                    sum += w[m++];
                }
            for (int k = 0; k < m; k++) {
                int j = ids[k];
                double v = min(want * w[k] / sum, max(0., a.talus[j] + delta[j] + change[j]));
                change[j] -= v;
                load += v;
                removed += max(v, 0.);
                placed += max(-v, 0.);
            }
        }
        exported += load;
        for (int i = 0; i < a.count; i++) {
            delta[i] += change[i];
            a.z[i] = float(start[i] + delta[i]);
        }
    }
    double net = 0;
    for (int i = 0; i < a.count; i++) {
        a.z[i] = float(delta[i]);
        net += a.z[i];
    }
    cout << "gravel m3 cut " << removed * d * d << " deposited " << placed * d * d << " carried out "
         << exported * d * d << " residual " << (net + exported) * d * d << endl;
    require(abs(net + exported) < 1e-5 * removed && placed > 0 && exported >= 0, "gravel budget");
}

int main() try {
    ifstream file;
    openLand(file, "fans.bin");
    Terrain coarse(1024), land(SIDE);
    coarse.read(file);
    floods(coarse);
    land.read(file);
    file.close();
    for (float &w : land.weak) w = min(w, 1.3f);
    double expected = accumulate(coarse.z.begin(), coarse.z.end(), 0.) * coarse.d * coarse.d;
    auto [net, moved] = land.add(coarse, coarse.z);
    cout << "resampling residual m3 " << net - expected << endl;
    require(abs(net - expected) < .0005 * moved, "resampling");
    land.findOutlet();
    land.weatherAndSave("land.bin", true);
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
