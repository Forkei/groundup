// River and slope stones. The mesh, its shadows, the view through the water and the snow behind
// a stone all use the same positions and shapes.
#include "ground.hlsli"

float3 lithology(float weak, float large, float mid) {
    return float3(.238, .227, .211) * (.78 + .18 * large + .24 * mid + .06 * weak);
}

// Stone size on the bed is stored for wet cells only. Divide by the wet share, so a dry neighbour
// does not count at the waterline.
float riverGrade(float4 g) { return saturate(g.z / max(.001, g.y)); }
float sandFraction(float4 g) {
    return smoothstep(.025, .16, g.y) * (1 - smoothstep(.10, .30, riverGrade(g)));
}

// The packed stones of gravel.bin: centre, radius (z) and how much the bank counts (w). The same
// stones serve the mesh, shadows, refraction and wakes.
Texture2D<float4> Grains : register(t11);
float4 settled(float2 key, bool coarse, bool footprintOnly) {
    int n = coarse ? 64 : 160;
    float cell = coarse ? .625 : .25;
    int2 slot = int2(key) - n * int2(floor(key / n));
    float4 grain = Grains.Load(int3(slot + int2(coarse ? 160 : 0, 0), 0));
    float2 xy = cell * (key + grain.xy);
    if (grain.z == 0) return 0;
    float4 g = Debris.SampleLevel(S, xy / 4096, 0);
    float2 span = float2(6, 0);
    float shore = max(
        max(Debris.SampleLevel(S, (xy + span) / 4096, 0).y, Debris.SampleLevel(S, (xy - span) / 4096, 0).y),
        max(Debris.SampleLevel(S, (xy + span.yx) / 4096, 0).y,
            Debris.SampleLevel(S, (xy - span.yx) / 4096, 0).y));
    float bank = max(g.y, .7 * shore);
    float bare = 1 - smoothstep(.06, .48, Mat.SampleLevel(S, xy / 4096, 0).x);
    float toe = smoothstep(.02, .23, g.w) * (1 - smoothstep(.3, .74, g.w));
    float lag = saturate(g.y + sqrt(shore) * (1 - g.y) + .4 * g.x) * bare;
    float supply = max(lag, .8 * toe);
    if (!coarse) supply = max(supply, saturate(.06 + g.y + .95 * g.x));
    float patch = smoothstep(.23, .63, noise(xy * .38));
    float keep = step(grain.w, supply * (.26 + 1.23 * patch));
    // A gravel lag can persist on soil beside the channel. Keep the
    // same group threshold as the parent across both size classes.
    float margin = smoothstep(.015, .25, bank);
    float retention = margin * smoothstep(.16, .59, patch);
    if (grain.w < 0)
        keep = step(-1 - grain.w, retention) * step(.001, margin);
    else
        keep = max(keep, step(grain.w, retention) * step(.001, margin));
    float d = length(xy - Eye.xy);
    float fade = footprintOnly ? 1 : coarse ? 1 - smoothstep(34, 49, d) : 1 - smoothstep(12, 19, d);
    float2 off = float2(.5, 0);
    float2 grade = float2(bed(xy + off) - bed(xy - off), bed(xy + off.yx) - bed(xy - off.yx));
    // Swift reaches keep the coarse stones. Radii never grow past the packed ones.
    float river = smoothstep(.025, .22, g.y);
    float swift = smoothstep(.33, .85, riverGrade(g));
    float sand = sandFraction(g);
    // Winnowing removes small grains. Sheltered gravel keeps occasional erratics.
    float chance = coarse ? .32 + .68 * swift : 1 - .49 * swift;
    keep *= step(hash2(key + (coarse ? 213 : 734)), lerp(1, chance, river) * (1 - .98 * sand));
    float sort = lerp(.86 + .14 * max(g.x, toe), coarse ? .78 + .22 * swift : .76 + .22 * swift, river);
    bank *= 1 - .76 * smoothstep(.06, .45, g.w);
    return float4(xy, grain.z * keep * fade * sort * (1 - smoothstep(.72, 1.05, length(grade))), bank);
}

float4 barStone(float2 key) { return settled(key, true, false); }

float4 cobble(float2 key) { return settled(key, false, false); }
// Wind shelter behind canopy edges and the same large stones as the mesh.
float leeDepth(float2 xy, float pack) {
    if (pack <= 0) return 0;
    float2 wind = float2(.94, .34);
    float upwind = Cover.SampleLevel(S, (xy - 3 * wind) / 4096, 0).w;
    float local = Cover.SampleLevel(S, xy / 4096, 0).w;
    float shelter = saturate(2 * (upwind - local));
    float mound = 0;
    [branch] if (length(xy - Eye.xy) < 51 && pack < .38) {
        [loop] for (int k = 0; k < 9; k++) {
            float4 rock = barStone(floor(xy / .625) + float2(k % 3, k / 3) - 1);
            if (rock.z < .035) continue;
            float2 r = xy - rock.xy;
            float2 uv = float2(dot(r, wind), dot(r, float2(-wind.y, wind.x))) / rock.z;
            float2 q = (uv - float2(.95, 0)) * float2(.58, 1.05);
            float exposed = 1 - smoothstep(.35, 1.25, pack / rock.z);
            mound = max(mound, min(.32 * rock.z, .6 * pack) * exposed *
                                   (1 - smoothstep(.38, .62, length(r))) * exp2(-2 * dot(q, q)));
        }
    }
    return min(.65, pack * (1 + .24 * shelter) + mound * (1 - smoothstep(.29, .38, pack)));
}

float snowHeight(float2 p) { return leeDepth(p, settledDepth(p, edge(p))); }
Texture2D<float> Travel : register(t12);
// Share of river stone, how easily it splits, and rounding. Each stone joins somewhere
// along the upstream path. No single stone is followed.
float3 stoneProfile(float2 key, float4 stone) {
    float2 uv = (stone.xy - float2(1752, 396)) / 256.;
    float path = Travel.SampleLevel(S, saturate(uv), 0);
    path *= all(uv >= 0) && all(uv <= 1) ? 1 : 0;
    float weak = Mat.SampleLevel(S, stone.xy / 4096, 0).y;
    float split = smoothstep(.35, .76, weak + .44 * (hash2(key + 838) - .5));
    float fraction = hash2(key - 642);
    float metres = path * fraction * fraction;
    float wear = stone.w * (1 - exp(-metres / lerp(930, 440, split)));
    return float3(stone.w, split, wear);
}

float chipFracture(float2 key, float3 shape) {
    float broken = lerp(.64, 1, hash2(key + 307)) * (1 - shape.z);
    return lerp(max(broken, .82), broken, smoothstep(.02, .35, shape.x));
}

float burial(float2 key) {
    // Fraction of vertical semi-axis below bed, shared by mesh, shadow and refraction.
    return (.31 + .62 * hash2(key + 17)) * (.11 + .21 * hash2(key + 102));
}

// Lift of one end. The two ray tests below undo the same shear.
float settledTilt(float2 key) { return (.31 + .62 * hash2(key + 17)) * .43 * (hash2(key - 48) - .5); }
float3 stoneVertex(float2 key, float3 shape, uint ring, uint j) {
    float angle = .523598776 * j + 6.283185 * hash2(key - 18);
    float2 unit = float2(cos(angle), sin(angle));

    // Fractured shoulders wear back more in the channel.
    float broken = chipFracture(key, shape);
    float wear = shape.z;
    float rim = 1 + (.28 - .19 * wear) * (hash2(key + 13 * j) - .5);
    float crown = .32 + .46 * hash2(key + 91);
    // Offset the high point along the individual fracture direction.
    float2 peak = (float2(hash2(key + 507), hash2(key - 365)) - .5) * (.53 - .32 * wear);
    float dz = (.25 - .17 * wear) * (hash2(key - j * 17) - .5);
    float3 a = float3(unit * rim, 0);
    if (ring == 0) a = float3(0, 0, -1);
    if (ring == 1) {
        a.xy *= .92;
        a.z = -.31;
    }
    if (ring == 2) {
        a.z = .14 + dz;
    }
    if (ring == 3) {
        a.xy *= lerp(crown + .15, .79, wear);
        a.z = .55 + dz;
    }
    if (ring == 4) {
        a.xy *= lerp(crown, .46, wear);
        a.z = .73 + .52 * dz;
    }
    if (ring == 4) a.xy += .45 * peak;
    if (ring == 5) a = float3(peak, .77 + .15 * wear);
    // Weak beds split into thin plates. Resistant blocks keep steep
    // joint faces. Wear removes the corners and softens the shoulders.
    float river = smoothstep(.02, .35, shape.x);
    float plate = shape.y * river;
    float joint = hash2(key + 615) - .5;
    float cut = max(dot(a, float3(1, .21 + .65 * joint, .33)) / .64,
                    dot(a, float3(-.32, -1, .16 + .28 * joint)) / .72);
    cut = max(cut, (1 - river) * max(dot(a, float3(.21, -1, .49)) / .66, dot(a, float3(-1, .35, .28)) / .68));
    cut = max(cut, river * dot(a, float3(-1, .55 * joint, .24)) / (.73 + .29 * joint));
    a *= lerp(1, rcp(max(1, cut)), broken);
    a.z *= 1 - plate * (.47 - .16 * wear);
    return a;
}

float3 stoneMaterial(float3 pos, float3 n, float seed, float rockType, out float f, out float fleck) {
    float3 wt = n * n;
    wt *= wt;
    wt /= dot(wt, float3(1, 1, 1));
    float3 u = pos * 32;
    f = dot(wt, float3(field(u.yz), field(u.zx), field(u.xy)));
    u *= 5.3;
    fleck = dot(wt, float3(noise(u.yz), noise(u.zx), noise(u.xy)));
    float3 tint =
        seed < .27 ? float3(.46, .51, .55) : (seed < .69 ? float3(.79, .74, .66) : float3(1.09, 1.08, 1.05));
    return lithology(rockType, seed, f) * tint;
}

// Front-face segment test in the unscaled mesh frame. Return 1 on miss.
float flankHit(float3 origin, float3 segment, float3 a, float3 b, float3 c) {
    float3 ab = b - a, ac = c - a, h = cross(segment, ac);
    float det = dot(ab, h);
    if (det < 1e-8) return 1;
    float3 q = cross(origin - a, ab);
    float u = dot(origin - a, h) / det, v = dot(segment, q) / det, t = dot(ac, q) / det;
    return u >= 0 && v >= 0 && u + v <= 1 && t >= 0 ? min(t, 1) : 1;
}

float traceFlank(float2 key, float3 shape, float3 origin, float3 segment) {
    float hit = 1;
    // The same triangles as makeStones in view.cpp.
    [loop] for (uint j = 0; j < 12; j++) {
        uint k = (j + 1) % 12;
        float3 a = float3(0, 0, -1), b = a;
        [loop] for (uint band = 0; band < 5; band++) {
            float3 c = stoneVertex(key, shape, band + 1, j), d = stoneVertex(key, shape, band + 1, k);
            if (band > 0) hit = min(hit, flankHit(origin, segment, a, b, c));
            if (band < 4) hit = min(hit, flankHit(origin, segment, b, d, c));
            a = c;
            b = d;
        }
    }
    return hit;
}

float stoneLight(float3 delta, float2 key, float radius, float3 shape, float pack) {
    // delta already starts on the raised mesh. Keep contact in shade.
    delta.z -= radius * burial(key);
    float3 scale = float3(1, .39 + .59 * hash2(key + 55), .31 + .62 * hash2(key + 17));
    float angle = 6.283185 * hash2(key + 132);
    float2 axis = float2(cos(angle), sin(angle)), side = float2(-axis.y, axis.x);
    float3 r = float3(dot(Sun.xy, axis), dot(Sun.xy, side), Sun.z);
    delta.xy = float2(dot(delta.xy, axis), dot(delta.xy, side));
    float tilt = settledTilt(key);
    delta.z -= tilt * delta.x;
    r.z -= tilt * r.x;
    r /= scale;
    delta /= scale;
    r = normalize(r);
    // A round proxy projects a dark disk above a buried angular crown.
    // Test the sun ray against the same rings used for refraction.
    float miss = length(delta - r * max(0, dot(delta, r))) / radius;
    float transmission = 1;
    [branch] if (miss < 1.32) {
        float reach = length(delta) / radius + 1.32;
        transmission = step(1, traceFlank(key, shape, -delta / radius, r * reach));
    }
    return transmission;
}
