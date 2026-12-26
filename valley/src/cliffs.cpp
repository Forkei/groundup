// Step 9. The steep walls lose rock bed by bed and joint by joint. The rock falls and settles into
// aprons below them, and the land is made to drain again.
#include "rock.h"

float ramp(float v) {
    v = clamp(v, 0.f, 1.f);
    return v * v * (3 - 2 * v);
}

// Finite fractures in strike coordinates, one candidate per patch. Both the opening and the
// damage around it vanish at the tips.
float joint(float across, float along, int seed) {
    int k = int(floor(across / 94)), l = int(floor(along / 164));
    float result = 0;
    for (int j = k - 1; j <= k + 1; j++)
        for (int t = l - 1; t <= l + 1; t++) {
            int id = t * 13 + seed;
            float strength = hash2(j, id);
            if (strength < -.35f) continue;
            float s = along - 164 * (t + .5f + .46f * hash2(j, id + 1));
            float taper = ramp(1 - abs(s) / (86 + 51 * hash2(j, id + 2)));
            if (!taper) continue;
            float d = across - 94 * (j + .5f + .48f * hash2(j, id + 3)) + s * .21f * hash2(j, id + 4);
            float width = (16 + 7 * hash2(j, id + 5)) * (.5f + .5f * taper);
            result = max(result, taper * ramp(1 - abs(d) / width) * (.68f + .32f * strength));
        }
    return result;
}

// Spend a fixed amount of weathering on each bed in turn, from the surface down. Returns the depth lost.
float pluck(float x, float y, float h, float work, uint8_t &weak) {
    float u = h + .174f * x - .096f * y + 26 * noise(x, y, 940) + 82 * ramp(.5f + faultA(x, y) / 18) -
              57 * ramp(.5f + faultB(x, y) / 14);
    float a = joint(.92f * x + .39f * y + .09f * h, .92f * y - .39f * x, 17);
    float b = joint(.74f * y - .67f * x - .14f * h, .74f * x + .67f * y, 51);
    float split = max(a, b);
    // Secondary fractures follow strike but end within a bed. Weak layers
    // spall in small fragments, strong slabs mostly along joints.
    float strike = .92f * y - .39f * x;
    float cross = .92f * x + .39f * y + .09f * h;
    float cracks = split * ramp(1 - abs(noise(cross, .26f * strike, 16)) / .32f);
    float packet = noise(u, .24f * strike, 27);
    work *= 1 + .32f * split;
    float cut = 0;
    while (true) {
        // Five beds repeat every 376 m.
        float t = u - 376 * floor(u / 376);
        float base = t >= 302 ? 302.f : t >= 248 ? 248.f : t >= 130 ? 130.f : t >= 41 ? 41.f : 0.f;
        float softness = base == 302   ? .92f
                         : base == 248 ? .29f
                         : base == 130 ? .08f
                         : base == 41  ? 1.f
                                       : .42f;
        float rate = .075f + .93f * softness + .53f * split;
        rate *= 1 + .29f * packet;
        rate += cracks * (.09f + .12f * softness);
        float left = t - base + .001f;
        if (work * rate < left) {
            weak = uint8_t(255 * min(1.f, softness + .36f * split));
            return cut + work * rate;
        }
        work -= left / rate;
        cut += left;
        u -= left;
    }
}

int main() try {
    const int n = SIDE, m = n / 4;
    vector<Cell> land(n * n);
    ifstream f;
    const int outlet = openLand(f, "land.bin").outlet;
    eachRow(f, [&](int y, const vector<Cell> &row) { copy(row.begin(), row.end(), land.begin() + y * n); });
    vector<uint8_t> wet(n * n); // within 3 m of the stream nothing moves
    for (auto w : readStream("stream.bin"))
        for (int v = -3; v <= 3; v++)
            for (int u = -3; u <= 3; u++) {
                int x = w.x + u, y = w.y + v;
                if (x >= 0 && x < n && y >= 0 && y < n) wet[x + n * y] = 1;
            }
    vector<double> bed(m * m), debris(m * m), source(m * m);
    vector<float> loss(n * n);
    double removed = 0;
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            int i = y * n + x, j = y / 4 * m + x / 4;
            auto &c = land[i];
            auto h = [&](int a, int b) { return land[clamp(a, 0, n - 1) + n * clamp(b, 0, n - 1)].h; };
            float grade = hypot(h(x + 19, y) - h(x - 19, y), h(x, y + 19) - h(x, y - 19)) / 38;
            // Rock is released at scarps and fault zones. Gentle ground is left alone.
            float exposure = ramp((grade - .65f) / .67f);
            float X = float(x), Y = float(y);
            float work = wet[i] ? 0 : exposure * (13 + 6 * noise(X, Y, 330) + 9 * damage(X, Y));
            if (work > 0) loss[i] = pluck(X, Y, c.h, work, c.weak);
            removed += loss[i];
            source[j] += loss[i] / 16.;
            bed[j] += (double(c.h) - loss[i]) / 16;
        }
    cout << setprecision(12) << "rock lost from the walls m3 " << removed << endl;
    // A rougher bed traps blocks earlier. The tangent of repose stays between 32 and 36 degrees.
    vector<float> repose(m * m);
    for (int i = 0; i < m * m; i++) {
        float x = 4 * (i % m) + 1.5f, y = 4 * (i / m) + 1.5f;
        repose[i] = .674f + .045f * clamp(1.13f * noise(x, y, 63) + .32f * noise(x, y, 22), -1.f, 1.f);
    }
    vector<int> order(m * m);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int i, int j) { return bed[i] > bed[j]; });
    auto moveDown = [&](int i, bool cascade) {
        if (debris[i] < 1e-7) return;
        int x = i % m, y = i / m, to = i;
        double best = 0;
        for (int v = -1; v <= 1; v++)
            for (int u = -1; u <= 1; u++) {
                if (x + u < 0 || x + u >= m || y + v < 0 || y + v >= m || (!u && !v)) continue;
                int j = i + u + v * m;
                double dh = bed[i] + debris[i] - bed[j] - debris[j];
                double excess = dh - 2 * (repose[i] + repose[j]) * (u * v ? 1.41421356 : 1);
                if (excess > best) {
                    best = excess;
                    to = j;
                }
            }
        double amount = min(debris[i], best * (cascade ? .82 : .5));
        debris[i] -= amount;
        debris[to] += amount;
    };
    // The rock falls in 64 pulses, then the piles spread sideways.
    for (int t = 0; t < 160; t++) {
        if (t < 64) {
            for (int i = 0; i < m * m; i++) debris[i] += source[i] / 64;
            for (int i : order) moveDown(i, true);
        }
        for (int j = 0; j < m * m; j++) moveDown(t % 2 ? j : m * m - 1 - j, false);
    }
    double deposited = 16 * accumulate(debris.begin(), debris.end(), 0.);
    require(removed > 0 && abs(deposited - removed) < 1e-6 * removed, "rock budget");
    auto pile = [&](int x, int y) {
        if (wet[x + n * y]) return 0.;
        double a = clamp((x - 1.5) / 4, 0., m - 1.), b = clamp((y - 1.5) / 4, 0., m - 1.);
        int u = min(int(a), m - 2), v = min(int(b), m - 2), i = u + v * m;
        return lerp(lerp(debris[i], debris[i + 1], a - u), lerp(debris[i + m], debris[i + m + 1], a - u),
                    b - v);
    };
    double total = 0;
    for (int i = 0; i < n * n; i++) total += pile(i % n, i / n);
    vector<uint8_t> apron(n * n); // 255 where the ground is entirely fresh debris
    double carry = 0, net = 0, peak = 0;
    for (int i = 0; i < n * n; i++) {
        if (wet[i]) continue;
        double add = pile(i % n, i / n) * removed / total;
        auto &c = land[i];
        double target = c.h + add - loss[i] + carry;
        float z = float(target);
        carry = target - z;
        net += z - c.h;
        c.h = z;
        if (loss[i] > .4) c.soil = 0, c.rubble = 0;
        if (add > .05) {
            c.rubble = uint16_t(min(65535., c.rubble + round(100 * add)));
            float fresh = ramp(float(add / 2)) * (.72f + .28f * noise(float(i % n), float(i / n), 51));
            c.soil = uint8_t(c.soil * (1 - fresh));
            apron[i] = uint8_t(255 * fresh);
        }
        peak = max(peak, add);
    }
    cout << "deposited m3 " << deposited << " net m3 " << net << " thickest m " << peak << endl;
    require(abs(net) < .01, "saved rock budget");
    // Priority flood again, so every cell still drains to the outlet.
    using Node = pair<float, int>;
    priority_queue<Node, vector<Node>, greater<Node>> q;
    vector<uint8_t> seen(n * n);
    q.emplace(land[outlet].h, outlet);
    seen[outlet] = 1;
    double fill = 0;
    while (!q.empty()) {
        auto [z, i] = q.top();
        q.pop();
        int x = i % n, y = i / n;
        for (int v = -1; v <= 1; v++)
            for (int u = -1; u <= 1; u++) {
                if (x + u < 0 || x + u >= n || y + v < 0 || y + v >= n) continue;
                int j = i + u + v * n;
                if (seen[j]) continue;
                seen[j] = 1;
                auto &h = land[j].h;
                if (h <= z) {
                    float next = nextafterf(z, INFINITY);
                    fill += next - h;
                    h = next;
                }
                q.emplace(h, j);
            }
    }
    cout << "raised to drain, m3 " << fill << endl;
    saveLand("cliffs.bin", land, outlet);
    Output a("apron.bin");
    a.put(apron);
    a.finish();
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
