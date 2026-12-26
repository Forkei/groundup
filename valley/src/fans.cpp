// Step 4. Thirty debris pulses on an 8 m grid. The route is found again after each one, so a
// filled chute spills onto a different part of its fan.
#include "terrain.h"

void pulses(Terrain &a) {
    Grid start = a.z;
    Mass heights(start.begin(), start.end()), sent(a.count), accept(a.count), flux(a.count), area(a.count);
    a.order.resize(a.count);
    iota(a.order.begin(), a.order.end(), 0);
    double released = 0;
    for (int t = 0; t < 30; t++) {
        sort(a.order.begin(), a.order.end(), [&](int i, int j) { return a.z[i] > a.z[j]; });
        fill(flux.begin(), flux.end(), 0.);
        fill(area.begin(), area.end(), 64.);
        for (int i : a.order) {
            double sum = 0, slope = 0, weights[8];
            int dest[8], n = 0;
            a.around(i, [&](int j, float k) {
                double g = (a.z[i] - a.z[j]) * k / 8;
                if (g <= 0) return;
                slope = max(g, slope);
                dest[n] = j;
                weights[n] = g * g * g;
                sum += weights[n++];
            });
            // Fractured steep rock sheds material. Concentrated runoff also
            // picks up earlier sediment above a critical grade.
            double rock = .055 * a.weak[i] * clamp((slope - .55) / .6, 0., 1.);
            double scour = min(max(0., double(a.z[i] - start[i]) + a.talus[i]),
                               .14 * clamp((slope - .16) / .27, 0., 1.) * min(1., area[i] / 14000.));
            double source = rock + scour;
            released += source;
            double load = flux[i] + source;
            double moved = load * clamp(slope / .14, 0., 1.);
            sent[i] = sum ? moved / sum : 0;
            for (int k = 0; k < n; k++) {
                double f = weights[k] / sum;
                flux[dest[k]] += moved * f;
                area[dest[k]] += area[i] * f;
            }
        }
        // Limit storage at a choke point: reject the excess back up the same edges.
        for (auto it = a.order.rbegin(); it != a.order.rend(); ++it) {
            int i = *it;
            double out = 0;
            a.around(i, [&](int j, float k) {
                double g = (a.z[i] - a.z[j]) * k / 8;
                if (g > 0) out += sent[i] * g * g * g * accept[j];
            });
            accept[i] = flux[i] ? min(1., (out + .48) / flux[i]) : 1.;
            heights[i] += flux[i] * accept[i] - out;
        }
        for (int i = 0; i < a.count; i++) a.z[i] = float(heights[i]);
    }
    double net = 0, deposit = 0;
    for (int i = 0; i < a.count; i++) {
        a.z[i] = float(heights[i] - start[i]);
        net += a.z[i];
        deposit += max(0.f, a.z[i]);
    }
    float peak = *max_element(a.z.begin(), a.z.end());
    cout << "offered m3 " << released * 64 << " deposited m3 " << deposit * 64 << " residual m3 " << net * 64
         << " thickest m " << peak << endl;
    require(abs(net) < .0001 * deposit && peak > 1 && peak < 15, "fan budget");
}

int main() try {
    ifstream file;
    openLand(file, "retreat.bin");
    Terrain coarse(512), land(SIDE);
    coarse.read(file);
    pulses(coarse);
    land.read(file);
    file.close();
    for (float &w : land.weak) w = min(w, 1.3f);
    auto [net, moved] = land.add(coarse, coarse.z);
    cout << "resampling residual m3 " << net << endl;
    require(abs(net) < .0001 * moved, "resampling");
    land.findOutlet();
    land.weatherAndSave("fans.bin", true);
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
