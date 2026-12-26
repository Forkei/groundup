#include "relief.h"

// Coordinates and joint directions are those of pluck() in cliffs.cpp.
FaceCut cutFace(float x, float y, float h, float grade, float weak, float soil, float rubble,
                float prominence) {
    auto ramp = [](float f) {
        f = clamp(f, 0.f, 1.f);
        return f * f * (3 - 2 * f);
    };
    // Include dry shoulders where joints reach the crest. Keep the
    // valley floor, deep soil and mobile deposits out of the relief pass.
    float crest = ramp((h - 1630) / 185) * ramp((grade - .08f) / .32f) * ramp((prominence - 1) / 7);
    float bare = (1 - ramp((soil - .05f) / .72f)) * (1 - ramp((rubble - .12f) / .53f));
    float w = max(crest, ramp((grade - .38f) / .46f)) * bare;
    if (w <= 0) return {};
    float u = h + .174f * x - .096f * y + 26 * noise(x, y, 940) + 82 * ramp(.5f + faultA(x, y) / 18) -
              57 * ramp(.5f + faultB(x, y) / 14);
    float a = .92f * x + .39f * y + .09f * h, b = .74f * y - .67f * x - .14f * h;
    float along = .92f * y - .39f * x;
    // Jittered contacts pinch out along strike. Treads approach the bed plane.
    auto riser = [&](float coord, float spacing, int seed) {
        auto contact = [&](int k) { return spacing * (k + .28f * hash2(k, seed)); };
        int k = int(floor(coord / spacing));
        if (coord < contact(k))
            --k;
        else if (coord >= contact(k + 1))
            ++k;
        float width = contact(k + 1) - contact(k), f = (coord - contact(k)) / width;
        // A bed edge survives only on intact stretches between fractures.
        // Interpolate across contacts to avoid a new seam at the bed boundary.
        auto intact = [&](int layer) { return noise(along + seed * 37.f, layer * 83.f, 48.f); };
        float continuity = ramp(.31f + 1.6f * lerp(intact(k), intact(k + 1), ramp(f)));
        return continuity * width * (ramp((f - .34f) / .32f) - f);
    };
    float fracture = ramp(.43f + .85f * noise(a, b, 62) + .48f * damage(x, y));
    float split = ramp(.5f + 5 * noise(a, .23f * b, 14)) - .5f;
    float cross = ramp(.5f + 5 * noise(b, .32f * a, 9)) - .5f;
    float packet = ramp(.26f + noise(u, .71f * along, 21));
    // Short, discontinuous contacts terminate at the joints.
    float offset = 3 * split + 2 * cross + 2 * noise(a, b, 12);
    float block = .52f * packet * riser(u + offset, 17, 921) + 3.6f * split + 2.3f * cross;
    float spall = .32f * packet * riser(u + offset, 6, 314) + 1.2f * noise(a, b, 4.7f) + .67f * cross;
    float soft = ramp((weak - .25f) / .53f);
    // Intact massive slabs approach zero amplitude, including budget correction.
    w *= max(.84f * crest, lerp(.045f + .955f * fracture, 1.f, soft));
    block += crest * (.34f * riser(u + offset, 26, 34) + 2.5f * cross);
    spall += crest * (.26f * riser(u + offset, 16, 587) + 1.9f * split);
    // Two sets of steep fractures bound panels. A missing panel exposes
    // the next ledge back. Vary persistence along strike and between beds.
    float p = a + 5 * noise(x, y, 48), q = b + 7 * noise(x, y, 61);
    auto joint = [&](float v, float spacing, int seed) {
        int k = int(floor(v / spacing));
        auto line = [&](int j) { return spacing * (j + .29f * hash2(j, seed)); };
        if (v < line(k))
            --k;
        else if (v >= line(k + 1))
            ++k;
        return pair<int, float>{k, min(v - line(k), line(k + 1) - v)};
    };
    auto [j, d] = joint(p, 35, 371);
    auto [k, e] = joint(q, 51, 712);
    // A panel loses its corners along the nearer of two fracture planes.
    float lip = min(1.f, min(d / 5, e / 7));
    float persistence = ramp(.58f + .73f * noise(u, along, 95));
    float offsetBed = u + offset + lip * hash2(j, k) * 8;
    float ledge = riser(offsetBed, 43, 837);
    float detached = ramp(.5f + 2.6f * noise(p, .38f * q, 19));
    // Only persistent contacts make a bench. Alternate which fracture
    // opens along strike, so closed joints don't cut a continuous grid.
    float openA = ramp(.36f + 1.6f * noise(q, u, 64));
    float openB = ramp(.26f + 1.5f * noise(p, u, 82));
    float outcrop = lip * (11 * hash2(j, k) + .48f * ledge * packet) + 5 * (detached - .5f);
    float width = 5 + 5 * soft;
    float slot = max(0.f, max(openA - d / width, openB - e / (1.4f * width)));
    // Wedge failure where an oblique fracture meets the bed. The exposed
    // plane persists over several joint blocks before pinching out.
    float trace = .78f * a + .62f * b + .31f * u + 13 * noise(x, y, 74);
    auto [panel, edge] = joint(trace, 69, 183);
    float wedge = min(1.f, edge / 9) * hash2(panel, 811) * ramp(.68f + noise(b, u, 79));
    outcrop = .69f * outcrop + 3 * split + 2 * cross - (7 + 5 * persistence) * slot + 11 * wedge;
    // Intersect inclined joint planes with the dipping bed. Distance
    // to the nearest open surface limits the thickness left attached.
    float tilt = .26f * noise(a, b, 110);
    auto [ja, da] = joint(a + .21f * u + tilt * 18, 23, 241);
    auto [jb, db] = joint(b - .29f * u + tilt * 12, 32, 517);
    auto [jc, dc] = joint(u + .58f * b + 4 * noise(a, b, 24), 33, 328);
    float limit = min(da * 1.35f + 4 * (1 - openA), min(db + 4 * (1 - openB), dc * .47f + 3 * (1 - packet)));
    float rib = clamp(limit - 5.f, -5.f, 6.f);
    float cleave = ramp(.64f + .65f * noise(a, u, 53) + .22f * soft);
    outcrop = .78f * outcrop + 1.27f * cleave * rib;
    float macro = ramp((grade - .30f) / .40f) * bare * (.73f + .27f * persistence);
    return {w * clamp(lerp(block, spall, soft), -4.f, 4.f) + macro * clamp(outcrop, -12.f, 12.f),
            max(w, macro)};
}

void breakFaces(vector<float> &z, const vector<uint> &ground, const vector<uint> &cover,
                const vector<uint> &water) {
    vector<FaceCut> cut(z.size());
    double area = 0, volume = 0;
    for (int y = 1; y < SIDE - 1; y++) {
        for (int x = 1; x < SIDE - 1; x++) {
            int i = x + y * SIDE;
            if ((cover[i] >> 24) || water[i] || water[i + 1] || water[i - 1] || water[i + SIDE] ||
                water[i - SIDE])
                continue;
            float grade = .5f * hypot(z[i + 1] - z[i - 1], z[i + SIDE] - z[i - SIDE]);
            // Convex shoulders stand above their surroundings on a 48 m span.
            int r = min(24, min(min(x, SIDE - 1 - x), min(y, SIDE - 1 - y)));
            float prominence = z[i] - .25f * (z[i - r] + z[i + r] + z[i - r * SIDE] + z[i + r * SIDE]);
            cut[i] = cutFace(x + .5f, y + .5f, z[i], grade, ((ground[i] >> 8) & 255) / 255.f,
                             (ground[i] & 255) / 255.f, (cover[i] & 255) / 255.f, prominence);
            // Bound each exposed patch by intersecting nearby tangent planes.
            // Beyond a slab's footprint its constraint recedes continuously.
            if (cut[i].weight > 0 && r == 24 && grade > .5f) {
                float a = .92f * x + .39f * y, b = -.39f * x + .92f * y;
                float ceiling = 10;
                for (int u = int(floor(a / 24)) - 1; u <= int(floor(a / 24)) + 1; u++)
                    for (int v = int(floor(b / 18)) - 1; v <= int(floor(b / 18)) + 1; v++) {
                        float da = 24 * (u + .5f + .31f * hash2(u, v)) - a;
                        float db = 18 * (v + .5f + .33f * hash2(v, u + 23)) - b;
                        float reachSlab = sqrt(.65f * da * da + db * db + .33f * da * db);
                        if (reachSlab >= 19) continue;
                        int cx = int(round((.92f * (a + da) - .39f * (b + db)) / .9985f));
                        int cy = int(round((.39f * (a + da) + .92f * (b + db)) / .9985f));
                        if (cx < 7 || cx >= SIDE - 7 || cy < 7 || cy >= SIDE - 7) continue;
                        int c = cx + SIDE * cy;
                        if (cover[c] >> 24) continue;
                        float gx = (z[c + 7] - z[c - 7]) / 14, gy = (z[c + 7 * SIDE] - z[c - 7 * SIDE]) / 14;
                        float plane = z[c] + (x - cx) * gx + (y - cy) * gy + 3 * hash2(u + 13, v);
                        ceiling = min(ceiling, lerp(clamp(plane - z[i], -10.f, 10.f), 10.f,
                                                    clamp((reachSlab - 9) * .1f, 0.f, 1.f)));
                    }
                float mask = clamp((grade - .5f) * 2, 0.f, 1.f) * clamp(1.7f * cut[i].weight, 0.f, 1.f);
                cut[i].amount = lerp(cut[i].amount, min(cut[i].amount, ceiling - .9f), .89f * mask);
            }
            // Bring displacement to zero across the buried contact, including
            // the volume correction. Avoid a one-cell cliff at the fan boundary.
            if (cut[i].weight > 0) {
                // At an existing near-vertical scarp a vertical displacement
                // exaggerates the cliff. Reduce it on both sides of the break.
                float step = max(max(abs(z[i] - z[i - 1]), abs(z[i] - z[i + 1])),
                                 max(abs(z[i] - z[i - SIDE]), abs(z[i] - z[i + SIDE])));
                float fade = clamp((12.f - step) / 8.f, 0.f, 1.f);
                for (int s = 1; s <= min(10, r); s++) {
                    int t = s * SIDE;
                    if ((cover[i - s] | cover[i + s] | cover[i - t] | cover[i + t] | cover[i - t - s] |
                         cover[i + t + s] | cover[i - t + s] | cover[i + t - s]) >>
                        24) {
                        fade *= (s - 1) / 10.f;
                        break;
                    }
                }
                cut[i].amount *= fade;
                cut[i].weight *= fade;
            }
            area += cut[i].weight;
            volume += cut[i].amount;
        }
    }
    // Relax steep discontinuities in the combined surface, not just
    // displacement. Preserve thinly covered rock near deposit margins.
    volume = 0;
    vector<FaceCut> row0(SIDE), row1(SIDE);
    for (int y = 1; y < SIDE - 1; y++) {
        for (int x = 1; x < SIDE - 1; x++) {
            int i = x + y * SIDE;
            row1[x] = cut[i];
            if (!cut[i].weight) continue;
            float sum = 0, weights = 0;
            for (int v = -1; v <= 1; v++)
                for (int u = -1; u <= 1; u++) {
                    auto p = v < 0 ? row0[x + u] : v == 0 && u < 0 ? row1[x - 1] : cut[i + u + v * SIDE];
                    float k = (u ? 1.f : 2.f) * (v ? 1.f : 2.f);
                    sum += k * (z[i + u + v * SIDE] + p.amount);
                    weights += k;
                }
            float delta = sum / weights - z[i] - cut[i].amount;
            float steep = max(abs(z[i + 1] - z[i - 1]), abs(z[i + SIDE] - z[i - SIDE]));
            float relax = clamp((steep - 1.6f) * .38f, 0.f, 1.f) * min(1.f, cut[i].weight * 2);
            cut[i].amount += relax * clamp(delta, -1.7f, 1.7f);
            volume += cut[i].amount;
        }
        row0.swap(row1);
    }
    require(area > 0, "no exposed rock");
    double residual = 0, carry = 0;
    float peak = 0;
    int changed = 0;
    for (size_t i = 0; i < z.size(); i++)
        if (cut[i].weight) {
            float before = z[i];
            double target = before + double(cut[i].amount) - cut[i].weight * volume / area + carry;
            z[i] = float(target);
            carry = target - z[i];
            float dz = z[i] - before;
            if (!isfinite(dz)) throw runtime_error("invalid relief");
            peak = max(peak, abs(dz));
            residual += dz;
            changed += abs(dz) > .1f;
        }
    cout << "relief moved more than 10 cm on " << changed << " m2, most " << peak << " m, net m3 " << residual
         << endl;
    require(abs(residual) < .01 && peak < 20 && changed > 0, "relief out of bounds");
}
