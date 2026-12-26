#include "stones.hlsli"

// Closed rings with shared positions. Smooth the normals on water-worn grains.
struct Chip {
    float radius : TEXCOORD3;
    float dry : TEXCOORD4;
    nointerpolation float broken : TEXCOORD5;
    float4 pos : SV_Position;
    float3 w : TEXCOORD0;
    float3 normal : TEXCOORD1;
    float3 data : TEXCOORD2;
};

Chip stonesVS(uint id : SV_VertexID, uint inst : SV_InstanceID) {
    if (id >= 144) {
        id -= 144;
        inst += 25600;
    }
    float2 key = floor(Eye.xy / .25) + float2(inst % 160, inst / 160) - 80;
    float4 chip;
    // Intermediate scatter over the thinning apron and its runout.
    if (inst >= 76800) {
        key = floor(Eye.xy / 1.26) + float2(inst % 160, inst / 160 - 480) - 80;
        // Independent, coarse-only contact groups in the unused atlas rows.
        int2 slot = int2(key) - 64 * int2(floor(key / 64));
        float4 clast = Grains.Load(int3(slot + int2(160, 64), 0));
        float2 xy = 1.26 * (key + clast.xy);
        float2 r = float2(3, 0);
        float2 gradient = float2(bed(xy + r) - bed(xy - r), bed(xy + r.yx) - bed(xy - r.yx)) / 6;
        float2 up = gradient / max(.01, length(gradient));
        float fan = Debris.SampleLevel(S, xy / 4096, 0).w;
        float source = max(Debris.SampleLevel(S, (xy + up * 37) / 4096, 0).w,
                           Debris.SampleLevel(S, (xy + up * 76) / 4096, 0).w);
        float toe = smoothstep(.02, .18, max(fan, source)) * (1 - smoothstep(.3, .78, fan));
        float slope = smoothstep(.22, .51, length(gradient)) * (1 - smoothstep(.79, 1.05, length(gradient)));
        float patch = noise(turn(xy) * .133);
        float supply = toe * slope * smoothstep(.23, .66, patch);
        float radius = clast.z * (1.26 / .625);
        radius *= step(clast.w, supply) * (1 - smoothstep(69, 99, length(xy - Eye.xy)));
        chip = float4(xy, edge(xy) > .001 ? 0 : radius, 0);
    } else if (inst >= 51200) {
        key = floor(Eye.xy / 4) + float2(inst % 160, inst / 160 - 320) - 80;
        float2 xy = 4 * (key + float2(hash2(key + 488), hash2(key - 194)));
        float4 mix = Debris.SampleLevel(S, xy / 4096, 0);
        float2 r = float2(9, 0);
        float nearby =
            max(max(Debris.SampleLevel(S, (xy + r) / 4096, 0).w, Debris.SampleLevel(S, (xy - r) / 4096, 0).w),
                max(Debris.SampleLevel(S, (xy + r.yx) / 4096, 0).w,
                    Debris.SampleLevel(S, (xy - r.yx) / 4096, 0).w));
        float runout = saturate(nearby - mix.w);
        float supply =
            (.015 + .14 * mix.x + .34 * mix.w + .66 * runout) * smoothstep(.24, .71, noise(xy * .052));
        float soil = Mat.SampleLevel(S, xy / 4096, 0).x;
        supply += .19 * smoothstep(42, 72, length(xy - Eye.xy)) * (1 - smoothstep(.04, .44, soil)) *
                  smoothstep(.39, .8, noise(turn(xy) * .061));
        float radius = min(1.65, .24 * pow(1.008 - hash2(key - 271), -.64)) * (1 + .54 * runout);
        radius *= step(hash2(key + 32), supply) * (1 - smoothstep(230, 315, length(xy - Eye.xy)));
        chip = float4(xy, edge(xy) > .001 ? 0 : radius, 0);
    } else if (inst >= 25600) {
        key = floor(Eye.xy / .625) + float2(inst % 160, inst / 160 - 160) - 80;
        chip = barStone(key);
    } else
        chip = cobble(key);
    Chip v = (Chip)0;
    if (chip.z == 0) {
        v.pos = float4(2, 2, 2, 1);
        return v;
    }
    uint ring = (id % 72) / 12, j = id % 12;
    float bank = chip.w;
    float dry = (1 - smoothstep(.02, .35, bank)) * (1 - smoothstep(0, .002, edge(chip.xy)));
    v.dry = dry;
    float3 shape = stoneProfile(key, chip);
    v.broken = chipFracture(key, shape);
    float3 a = stoneVertex(key, shape, ring, j);
    if (id >= 72) {
        a = .5 * (a + stoneVertex(key, shape, ring, (j + 1) % 12));
        // Recover the missing arc at the shoulders, leaving both poles fixed.
        if (ring > 0 && ring < 5) a.xy *= 1 + .031 * dry;
    }
    float3 scale = float3(1, .39 + .59 * hash2(key + 55), .31 + .62 * hash2(key + 17));
    float tilt = settledTilt(key);
    tilt = lerp(tilt, clamp(tilt, -.17 * scale.z, .17 * scale.z), dry);
    float orientation = 6.283185 * hash2(key + 132);
    float2 axis = float2(cos(orientation), sin(orientation));
    v.normal = a / scale;
    v.normal.x -= tilt * v.normal.z;
    a *= scale;
    a.z += a.x * tilt;
    a.xy = axis * a.x + float2(-axis.y, axis.x) * a.y;
    v.normal.xy = axis * v.normal.x + float2(-axis.y, axis.x) * v.normal.y;
    float sink = hash2(key + 102);
    a.z -= inst < 51200 ? burial(key) : scale.z * (.18 + .13 * sink);
    if (inst >= 51200 || dry > 0) {
        // Seat the slab on the local slope. Rotate the whole stone so that
        // its long axis cannot cantilever out over a falling surface.
        float2 span = float2(max(.25, chip.z), 0);
        float2 rise = float2(bed(chip.xy + span) - bed(chip.xy - span),
                             bed(chip.xy + span.yx) - bed(chip.xy - span.yx)) /
                      (2 * span.x);
        float3 n = normalize(float3(-rise, 1));
        float3 t = normalize(float3(1, 0, rise.x)), b = cross(n, t);
        float follow = inst >= 51200 ? 1 : dry;
        a = lerp(a, t * a.x + b * a.y + n * a.z, follow);
        v.normal = lerp(v.normal, t * v.normal.x + b * v.normal.y + n * v.normal.z, follow);
    }
    float2 xy = chip.xy;
    v.w = float3(xy, bed(xy)) + a * chip.z;
    v.radius = chip.z;
    v.w.z += gravelRise(xy);
    float3 r = v.w - Eye.xyz;
    float z = dot(r, Forward.xyz);
    v.pos = float4(dot(r, Right.xyz) / (Eye.w * Forward.w), dot(r, Up.xyz) / Eye.w, 1.00001 * z - .12, z);
    v.data = float3(hash2(key + 58), bank, Mat.SampleLevel(S, xy / 4096, 0).y);
    return v;
}

float2 contactVertex(float2 p) { return float2(bed(p) + gravelRise(p), edge(p)); }
float2 contactSurface(float2 p) {
    // Match terrainVS and the strip diagonal (0,1) to (1,0).
    // Fade out before the nearest possible collapsed boundary at 24 m.
    float d = max(abs(p.x - Eye.x), abs(p.y - Eye.y));
    float2 local = contactVertex(p);
    if (d < 23) {
        float2 a = floor(p * 8) * .125, f = frac(p * 8);
        float2 b = contactVertex(a + float2(.125, 0));
        float2 c = contactVertex(a + float2(0, .125));
        bool upper = f.x + f.y > 1;
        float2 corner = contactVertex(a + (upper ? .125 : 0));
        float2 w = upper ? 1 - f.yx : f;
        float2 surface = corner + w.x * (b - corner) + w.y * (c - corner);
        local = lerp(surface, local, smoothstep(19, 23, d));
    }
    return local;
}

float4 stonesPS(Chip v) : SV_Target {
    float3 n = normalize(cross(ddy(v.w), ddx(v.w)));
    if (dot(n, Eye.xyz - v.w) < 0) n = -n;
    n = normalize(lerp(n, normalize(v.normal), (.32 + .54 * v.data.y + .36 * v.dry) * (1 - .68 * v.broken)));
    float f, fleck;
    float3 stone = stoneMaterial(v.w, n, v.data.x, v.data.z, f, fleck);
    float e = edge(v.w.xy);
    float wet = max(.65 * Clock.y, smoothstep(0, .012, e));
    float2 contact = contactSurface(v.w.xy);
    e = contact.y;
    float height = v.w.z - contact.x;
    float above = height - e;
    // 400 kg/m3 settled snow equivalent, capped for unresolved protrusions.
    float pack = leeDepth(v.w.xy, settledDepth(v.w.xy, e));
    // The depth buffer cuts the stone at the actual snow surface.
    // Faster flow sprays higher. Nearby wet gravel damps the foot of the stone.
    float splash = .088 + .085 * saturate(length(velocity(v.w.xy)) * .65);
    float tide = (1 - smoothstep(.012, splash, above + .018 * (f - .5))) * smoothstep(.001, .012, e);
    float2 o = float2(.34, 0);
    float nearby =
        max(max(edge(v.w.xy + o), edge(v.w.xy - o)), max(edge(v.w.xy + o.yx), edge(v.w.xy - o.yx)));
    tide = max(tide, .72 * smoothstep(.001, .026, nearby) * (1 - smoothstep(0, .06, height)));
    wet = max(tide, .65 * Clock.y);
    float soak = max(smoothstep(.001, .012, e) * (1 - smoothstep(.022, .061, above + .012 * (f - .5))),
                     smoothstep(.001, .022, nearby) * (1 - smoothstep(.012, .052, height)));
    stone *= 1 - .55 * soak;
    float base = smoothstep(0, .19, (height - pack) / max(.01, v.radius) + .09 * (f - .5));
    stone *= (.19 + 1.16 * f + .42 * fleck);
    // Dust collects near the foot. Patchy lichen favours exposed upper faces.
    float patina = smoothstep(.57, .71, noise(v.w.xy * 17 + v.w.z * 9) + .32 * (fleck - .5));
    float colony = patina * smoothstep(.25, .85, n.z) * smoothstep(.07, .24, v.radius);
    stone = lerp(stone, float3(.145, .147, .079) * (.6 + .8 * f), .56 * colony * v.dry);
    stone = lerp(stone, float3(.19, .155, .116) * (.65 + .7 * f), .29 * (1 - base) * v.dry);
    stone = lerp(float3(.083, .068, .047), stone, base) * (.74 + .26 * base) * (1 - .76 * wet);
    float cuff = 1 - smoothstep(0, .009 + .23 * pack, height - pack);
    // An exposed crown catches snow even when water washes its foot.
    float caught = settledDepth(v.w.xy, 0) * smoothstep(.012, .065, above);
    float load = saturate(caught / .105);
    float up = n.z + .14 * (f - .5) - .08 * dot(n.xy, float2(.94, .34));
    float cap = smoothstep(.76 - .42 * load, .99 - .30 * load, up) * smoothstep(.006, .069, caught);
    n = normalize(lerp(n, float3(0, 0, 1), .42 * cap));
    float snow = max(cap, cuff * smoothstep(.003, .051, pack));
    stone = lerp(stone, float3(.48, .60, .75) * (.77 + .27 * f), snow);
    stone *= .69 + .31 * base;
    float3 eyeDir = normalize(Eye.xyz - v.w);
    // A thin film follows small pits. Fade the perturbation at distance.
    float3 pits = float3(gravelSlope(v.w.xy * 54 + v.w.z * 31), fleck - .5);
    float3 filmN = normalize(n + .095 * pits * (1 - smoothstep(4, 14, length(Eye.xyz - v.w))));
    float3 reflected = reflect(-eyeDir, filmN);
    float fresnel = .02 + .98 * pow(1 - saturate(dot(filmN, eyeDir)), 5);
    // Near the contact line water fills the pits first. Damp stone above
    // it stays dark after the continuous specular layer breaks up.
    float coat = saturate(tide + .58 * (f - .5)) * smoothstep(.001, .009, e);
    coat = max(coat, Clock.y * smoothstep(-.2, .7, n.z) * (.68 + .3 * f));
    float3 film = lerp(float3(.061, .056, .049), float3(.43, .64, .92), smoothstep(-.14, .36, reflected.z)) *
                  fresnel * coat;
    float gloss = coat * .24 * pow(saturate(dot(reflected, Sun.xyz)), 54);
    float3 lit = lightSurface(v.w, n, stone, 1, gloss * wet * (1 - snow), 0) + film * wet * (1 - snow);
    // Approximate a narrowing meniscus where the film meets open water.
    float rim = (1 - smoothstep(0, .009, above + .003 * (fleck - .5))) * smoothstep(.002, .016, e);
    if (rim > 0) {
        float3 waterN = normalize(lerp(filmN, float3(0, 0, 1), .68 + .31 * rim));
        float F = .0204 + .9796 * pow(1 - saturate(dot(waterN, eyeDir)), 5);
        lit = lerp(lit, lerp(lit * .69, skyLayer(reflect(-eyeDir, waterN), .04), F), rim);
    }
    return float4(display(aerial(lit, v.w, -eyeDir, length(v.w - Eye.xyz))), 1);
}
