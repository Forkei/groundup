// The height field, the water and snow on it, and how it is lit.
#include "air.hlsli"

Texture2D<float> Snow : register(t6);
Texture2D<float> Z : register(t0);
Texture2D<float4> Mat : register(t1);
Texture2D<float4> River : register(t2);
// West of the solved square the land goes on as a sheared, falling copy of its edge.
float2 sourceXY(float2 p) { return p + float2(2, -.29) * max(0, .5 - p.x); }
float bed(float2 p) { return Z.SampleLevel(S, sourceXY(p) / 4096, 0) - .32 * max(0, .5 - p.x); }
// Snow in mm of water. Between bare ground and the first solved frame, cold and shaded ground gets
// its snow first. From day 15 on this is the solved field.
float localSnow(float2 p) {
    float mm = Snow.SampleLevel(S, p / 4096, 0);
    float u = Clock.z - 1;
    [branch] if (u > 0 && u < 1) {
        float2 r = float2(4, 0);
        float3 n = normalize(float3(bed(p - r) - bed(p + r), bed(p - r.yx) - bed(p + r.yx), 8));
        float shade = 1 - smoothstep(.12, .76, dot(n, Sun.xyz));
        float cold = saturate((bed(p) - 1280) / 300);
        float bias = clamp(.65 * cold + .56 * shade + .65 * (noise(p * .62) - .5) - .27, -.8, .85);
        mm *= 1 + bias * (1 - u);
    }
    return mm;
}

// Days of autumn for the plant at this place. Neighbours turn together, single plants vary.
float leafDay(float2 root) { return View.x + 14 * (noise(root * .048) - .5) + 7 * (noise(root * .64) - .5); }
float3 grassTone(float day) { return lerp(1, float3(1.14, .91, 1.16), smoothstep(11, 32, day)); }
float3 shrubTone(float day) { return lerp(1, float3(1.65, .69, .89), smoothstep(23, 44, day)); }
float edge(float2 p) {
    float2 d = River.SampleLevel(S, p / 4096, 0).xy;
    return Flags.z * dot(d, float2(255, 65280)) / 8192;
}

float2 cellVelocity(float2 p) {
    float2 q = River.Load(int3(int2(p), 0)).zw * 255;
    return Flags.w * (q - 256 * step(128, q)) / 32;
}

float2 velocity(float2 p) {
    // Decode signed bytes before filtering across velocity reversals.
    float2 i = floor(p - .5), f = frac(p - .5);
    return lerp(lerp(cellVelocity(i), cellVelocity(i + float2(1, 0)), f.x),
                lerp(cellVelocity(i + float2(0, 1)), cellVelocity(i + 1), f.x), f.y);
}

// Average a short strip of noise along the local current. Blend two
// drifting strips so neither reset is visible as velocity varies.
float currentStrip(float2 p, float2 axis, float t) {
    float sum = 0;
    [loop] for (int j = -5; j <= 5; j++) sum += noise(p * 13 + axis * (j * .86 - t)) * (6 - abs(j));
    return sum / 36;
}

float2 gravelSlope(float2 p) {
    float2 i = floor(p), f = frac(p), s = f * f * (3 - 2 * f);
    float a = hash2(i), b = hash2(i + float2(1, 0)), c = hash2(i + float2(0, 1)), d = hash2(i + 1);
    return 6 * f * (1 - f) * float2(lerp(b - a, d - c, s.y), lerp(c - a, d - b, s.x));
}

float gravelRise(float2 p) {
    float h = 0;
    float dist = length(p - Eye.xy);
    if (dist < 85) {
        float n = noise(p * 3.1);
        h += (1 - smoothstep(35, 85, dist)) * (1 - smoothstep(.0, .04, edge(p))) *
             (.059 * (n - .5) + .016 * (noise(turn(p) * 7) - .5) + .037 * smoothstep(.72, 1, n));
    }
    return h;
}

// Average the distant height samples across the grid axes. Keep the
// footprint fixed in world space at each range, including ring seams.
float filteredBed(float2 xy, float r) {
    float2 x = float2(r, 0), y = x.yx;
    return .25 * bed(xy) + .125 * (bed(xy + x) + bed(xy - x) + bed(xy + y) + bed(xy - y)) +
           .0625 * (bed(xy + x + y) + bed(xy + x - y) + bed(xy - x + y) + bed(xy - x - y));
}

Texture2D<float4> Debris : register(t3);
// Estimate how much of a narrow outcrop is surrounded by rubble.
float fanSpan(float2 xy) {
    float sum = 0;
    [unroll] for (int j = -1; j <= 1; j++)[unroll] for (int i = -1; i <= 1; i++) sum +=
        smoothstep(.002, .09, Debris.SampleLevel(S, (xy + float2(i, j) * 7) / 4096, 0).w) / 9;
    return smoothstep(.31, .77, sum);
}

float rangeFilter(float2 xy) { return smoothstep(365, 870, length(xy - Eye.xy)); }
// Settled depth in metres from the interpolated 2 m water equivalent.
float settledDepth(float2 xy, float waterDepth) {
    float mm = localSnow(xy);
    if (mm <= 0) return 0;
    float2 wind = float2(.94, .34);
    float2 uv = float2(dot(xy, wind), dot(xy, float2(-wind.y, wind.x)));
    // Break long crests where the wind crosses rough ground.
    float bend = noise(xy * .39);
    float drift = .72 + .56 * lerp(noise(uv * float2(.31, .77) + bend), noise(xy * .63 + 17), .47);
    // Limit the mean before redistribution so deep snow keeps some relief.
    float mean = min(.51, mm * .0025);
    // Curvature removes the planar slope. A higher upwind lip traps snow.
    float2 r = float2(.85, 0);
    float z = bed(xy);
    float hollow = .25 * (bed(xy + r) + bed(xy - r) + bed(xy + r.yx) + bed(xy - r.yx)) - z;
    float lip = bed(xy - 1.6 * wind) - z;
    float trap = clamp(6 * hollow + 1.4 * lip, -.48, .75);
    // Keep the water cutoff coherent across the 125 mm triangles.
    // At most a few mm of relief may follow finer wet pockets.
    float rim = .010 + .003 * noise(xy * 1.35 + 13);
    float dry = 1 - smoothstep(.0005, rim, waterDepth);
    float depth = mean * drift * (1 + trap / (1 + mean * 7)) * smoothstep(0, 22, mm);
    return depth * dry - min(depth, .009) * dry * (1 - dry) * noise(xy * 3.1);
}

Texture2D<float4> Cover : register(t4);
// Trace short rays on the same support as the distant rubble mesh.
// Return to the original height field for mountain-scale occlusion.
float horizonBed(float2 xy, float weight, float t) {
    float z = bed(xy);
    [branch] if (weight > 0 && t < 48) z = lerp(z, filteredBed(xy, 5), weight * (1 - smoothstep(24, 48, t)));
    return z;
}

float sunHorizon(float3 p, float weight) {
    float shade = 1, t = 1;
    [loop] for (int i = 0; i < 32; i++) {
        float3 q = p + Sun.xyz * t;
        shade = min(shade, saturate(.5 + 14 * (q.z + .19 - horizonBed(q.xy, weight, t)) / t));
        t = t * 1.25 + .7;
    }
    return shade;
}

float3 lightSurface(float3 p, float3 n, float3 albedo, float visibility, float gloss, float weight) {
    // The distant mesh skips summits. Start the shadow ray at the sampled surface.
    p.z = max(p.z, horizonBed(p.xy, weight, 0));
    float shade = sunHorizon(p, weight), ao = 0;
    [unroll] for (int j = 0; j < 5; j++) {
        float a = 1.5 * exp2(2. * j);
        float2 o = float2(a, 0);
        ao += clamp((.25 * (bed(p.xy + o) + bed(p.xy - o) + bed(p.xy + o.yx) + bed(p.xy - o.yx)) - p.z) / a,
                    -.12, .8);
    }
    float3 diffuse = float3(.187, .286, .455) * (.6 + .4 * n.z) * clamp(.94 - .32 * ao, .23, 1.1);
    float3 direct =
        float3(2.42, 2.13, 1.82) * beam(.001 * p.z) * shade * shadowCloud(p) * saturate(dot(n, Sun.xyz));
    return albedo * diffuse + (albedo * visibility + gloss) * direct;
}

float3 lightTerrain(float3 p, float3 n, float3 albedo, float visibility) {
    return lightSurface(p, n, albedo, visibility, 0, 0);
}
