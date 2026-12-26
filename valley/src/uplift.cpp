// Step 1. A faulted, layered block is uplifted and cut by rivers, from 64 m cells down to 1 m.
#include "terrain.h"

// The starting surface: a valley with a scarp on both sides.
float startHeight(float x, float y) {
    float dx = abs(x - 2020 - 370 * noise(0, y, 950) - 90 * noise(y, 88, 250));
    float wall = dx * .065f + 9 * clamp((dx - 35) / 24, 0.f, 1.f) +
                 max(0.f, dx - 115 - 80 * noise(x, y, 540)) *
                     (.405 + .17 * noise(x, y, 1000) + .088 * noise(y, x, 460));
    float head = max(0.f, y - 2940 + 360 * noise(x, 0, 800)) * .52f;
    // Differential uplift across segmented reverse faults. The scarp is smoothed over a
    // damage zone and the displacement tapers towards the fault tips.
    float offset = dx - 870 - 255 * noise(x, y, 530) - .14f * (y - 2000);
    float ramp = clamp(.5f + offset / 118, 0.f, 1.f);
    wall += ramp * ramp * (3 - 2 * ramp) * clamp(245 + 310 * noise(x, y, 750), 0.f, 390.f);
    return 1250 + .056f * y + sqrt(wall * wall + head * head + 400) - 20;
}

// Double the resolution, with detail that is stronger where the rock is stronger.
void refine(Terrain &land, const Terrain &old) {
    for (int i = 0; i < land.count; i++) {
        float x = (i % land.n + .5f) * land.d, y = (i / land.n + .5f) * land.d;
        float h = old.n ? old.sample(old.z, x, y) : startHeight(x, y);
        if (old.n) land.talus[i] = old.sample(old.talus, x, y);
        land.weak[i] = weakness(x, y, h - land.talus[i]);
        float amp = old.n ? .16f : .56f;
        land.z[i] = h + amp * land.d * (1.38f - land.weak[i] * .72f) * noise(x + 71, y + 11, 2.4f * land.d);
    }
    land.findOutlet();
}

int main() try {
    Terrain land(0);
    for (int n = 64; n <= SIDE; n *= 2) {
        Terrain next(n);
        refine(next, land);
        next.incise(n <= 256 ? 10 : n <= 1024 ? 6 : 3);
        next.collapse();
        land = move(next);
    }
    land.weatherAndSave("uplift.bin", false);
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
