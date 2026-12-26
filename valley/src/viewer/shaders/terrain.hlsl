// The ground: rock, soil, turf, snow and the river.
#include "stones.hlsli"
#include "soil.hlsli"

Texture2D<float4> Riparian : register(t10);
struct Vertex {
    float4 pos : SV_Position;
    float3 w : TEXCOORD0;
    float2 snowSlope : TEXCOORD1;
    float depth : TEXCOORD2;
};

Vertex terrainVS(uint id : SV_VertexID) {
    float level = float(id >> 22), extra = step(4, level);
    float2 q = float2(id & 2047, (id >> 11) & 2047) - 256 * (1 + extra);
    float2 p =
        clamp(round((Eye.xy - .5) / 16) * 16 + .5 + q * exp2(level - 3 - extra), float2(-767.5, .5), 4095.5);
    float h = bed(p) + edge(p);
    float farWeight = rangeFilter(p);
    if (farWeight > 0) {
        float weight = fanSpan(p);
        h += farWeight * (lerp(filteredBed(p, 1.65), filteredBed(p, 5), weight) - bed(p));
    }
    float depth = snowHeight(p);
    h += gravelRise(p) + depth;

    Vertex v;
    v.depth = depth;
    v.w = float3(p, h);
    // Share a centred drift slope across incident triangles, including lee deposits.
    v.snowSlope = 0;
    [branch] if (length(p - Eye.xy) < 60 && Snow.SampleLevel(S, p / 4096, 0) > 0) {
        float2 stepXY = float2(.125, 0);
        v.snowSlope = 4 * float2(snowHeight(p + stepXY) - snowHeight(p - stepXY),
                                 snowHeight(p + stepXY.yx) - snowHeight(p - stepXY.yx));
    }
    float3 r = v.w - Eye.xyz;
    float z = dot(r, Forward.xyz);
    v.pos = float4(dot(r, Right.xyz) / (Eye.w * Forward.w), dot(r, Up.xyz) / Eye.w, 1.00001 * z - .12, z);
    return v;
}

// The same noise as in rock.h, so the painted beds match the eroded ones.
float lattice(int2 p) {
    uint h = asuint(p.x) * 0x9e3779b9u + asuint(p.y) * 0x85ebca6bu + 163;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (h >> 8) / 8388608. - 1;
}

float strataNoise(float2 p, float scale) {
    float2 q = float2(.8 * p.x + .6 * p.y, .8 * p.y - .6 * p.x) / scale;
    int2 i = int2(floor(q));
    float2 t = frac(q);
    t = t * t * (3 - 2 * t);
    return lerp(lerp(lattice(i), lattice(i + int2(1, 0)), t.x),
                lerp(lattice(i + int2(0, 1)), lattice(i + 1), t.x), t.y);
}

#define GNOISE(x, y, s) strataNoise(float2(x, y), s)
#define GFUNC
#include "../../strata.inc"
float faceField(float3 p, float3 weights) {
    return dot(weights, float3(field(p.yz), field(p.zx), field(p.xy)));
}

float snowCover(float3 p, float up, float textureNoise) {
    if (Clock.z < .5) return 0;
    float2 offset = float2(noise(p.xy * .14), noise(p.yx * .14 + 59)) - .5;
    float mm = localSnow(p.xy + .74 * offset);

    float support = smoothstep(.34, .91, up);
    // Unresolved remnants on steep walls expose rock between patches.
    float farWeight = rangeFilter(p.xy);
    mm *= lerp(1, smoothstep(.46, .86, up), farWeight);
    // Reduce cover on protruding ribs within each 2 m block.
    float2 r = float2(3, 0);
    float ridge = bed(p.xy) - .25 * (bed(p.xy + r) + bed(p.xy - r) + bed(p.xy + r.yx) + bed(p.xy - r.yx));
    float crust = mm * lerp(.008, 1, support) * exp2(clamp(-ridge * 1.6, -4, 2));
    float cover = smoothstep(3, 215, crust + (textureNoise - .5) * 68 * saturate(crust / 40));
    // A melting slope contains exposed ribs and pockets within a pixel.
    // Estimate the occupied fraction over a fixed footprint in world space.
    float thaw = smoothstep(7, 9, Clock.z - 1) * (1 - smoothstep(11, 14, Clock.z - 1));
    thaw *= smoothstep(70, 150, length(p - Eye.xyz));
    [branch] if (thaw > 0 && mm > 0) {
        float2 dx = float2(5, 0);
        float3 slope =
            normalize(float3(bed(p.xy - dx) - bed(p.xy + dx), bed(p.xy - dx.yx) - bed(p.xy + dx.yx), 10));
        float exposure = saturate(dot(slope, Sun.xyz));
        float retention = smoothstep(.39, .94, slope.z) * lerp(.35, 1, support);
        float pockets = noise(p.xy * .085 + 17) + .55 * noise(p.xy * .31) - .775;
        float depth = mm * retention * exp2(1.7 * pockets - clamp(ridge, -1, 2));
        float scale = 95 + 210 * exposure;
        float fraction = depth / (depth + scale);
        // Keep the solved perimeter and leave fully bare cells bare.
        cover = lerp(cover, fraction * smoothstep(0, 35, mm), thaw * .83);
    }
    return cover;
}

// Jittered angular fragments. Return slope in map axes and relative reflectance.
float3 fragments(float2 q) {
    float first = 4, second = 4, id = 0;
    float2 delta = 0;
    [loop] for (int j = -1; j <= 1; j++)[loop] for (int i = -1; i <= 1; i++) {
        float2 cell = floor(q) + float2(i, j);
        float seed = hash2(cell + 17);
        float2 r = q - cell - .5 - .83 * (float2(hash2(cell), hash2(cell + 81)) - .5);
        float2 a = abs(seed > .5 ? turn(r) : r);
        float radius = max(a.x, a.y) + .38 * min(a.x, a.y);
        if (radius < first) {
            second = first;
            first = radius;
            delta = r;
            id = seed;
        } else
            second = min(second, radius);
    }
    float gap = smoothstep(.01, .19, second - first);
    float2 side = id > .5 ? turn(delta) : delta;
    float2 facet = sign(side) * (abs(side.x) > abs(side.y) ? float2(1, .38) : float2(.38, 1));
    if (id > .5) facet = float2(dot(facet, float2(.8, .6)), dot(facet, float2(-.6, .8)));
    return float3(facet * (.18 + .65 * smoothstep(.13, .33, first)), (.52 + .64 * gap) * (.65 + .65 * id));
}

#include "water.hlsli"

float4 terrainPS(Vertex v) : SV_Target {
    float3 p = v.w, ray = normalize(p - Eye.xyz);
    float d = distance(p, Eye.xyz);
    float4 m = Mat.SampleLevel(S, sourceXY(p.xy) / 4096, 0);
    float canopy = m.w;
    m.w = 0;
    float e = edge(p.xy);
    float water = smoothstep(.001, .015, e);
    float wet = max(Clock.y * (.38 + .62 * m.z), max(smoothstep(0, .012, e), Clock.y * m.w));
    float2 fringe = float2(.34, 0);
    float rim = max(max(edge(p.xy + fringe), edge(p.xy - fringe)),
                    max(edge(p.xy + fringe.yx), edge(p.xy - fringe.yx)));
    wet = max(wet, .72 * smoothstep(0, .026, rim));
    float a = clamp(.00051 * d, .55, 2.2);
    float2 o = float2(a, 0);
    float3 base =
        normalize(float3(bed(p.xy - o) - bed(p.xy + o), bed(p.xy - o.yx) - bed(p.xy + o.yx), 2 * a));
    float farWeight = rangeFilter(p.xy);
    if (farWeight > 0) {
        float2 r = float2(2.45, 0);
        float3 broad =
            normalize(float3(filteredBed(p.xy - r, 1.65) - filteredBed(p.xy + r, 1.65),
                             filteredBed(p.xy - r.yx, 1.65) - filteredBed(p.xy + r.yx, 1.65), 2 * r.x));
        // Reduce self-shadowing where the mesh bridges a narrow cleft.
        float bridge = smoothstep(1.5, 6, abs(p.z - bed(p.xy)));
        float exposed = (1 - smoothstep(.04, .33, m.x)) *
                        (1 - smoothstep(.0, .04, Debris.SampleLevel(S, p.xy / 4096, 0).w));
        base = normalize(
            lerp(base, broad, lerp(.65, .19, exposed) * (1 - bridge) * farWeight + bridge * farWeight));
    }
    float3 weights = base * base;
    weights *= weights;
    weights /= dot(weights, 1);
    float large = faceField(p * .037, weights), mid = faceField(p * .65, weights),
          fine = faceField(p * 13, weights);
    float grain = dot(weights, float3(noise(p.yz * 170), noise(p.zx * 170), noise(p.xy * 170)));
    float fold = p.z + .174 * p.x - .096 * p.y + 26 * strataNoise(p.xy, 940) +
                 82 * smoothstep(-9, 9, faultA(p.x, p.y)) - 57 * smoothstep(-7, 7, faultB(p.x, p.y));
    float joint = damage(p.x, p.y);
    // Unequal bed thickness and discontinuous secondary partings.
    float phase = fold * .494 + .36 * noise(float2(fold * .38, 13)) + .18 * (mid - .5) + .07 * (fine - .5);
    float layer = abs(frac(phase) - .5);
    float split = abs(frac(phase * 3.1 + .13 * mid) - .5);
    float weather = faceField(p * 2.7, weights);
    float fracture = abs(frac(.32 * p.x - .21 * p.y + .083 * p.z + large + .16 * mid) - .5);
    float seam = max((1 - smoothstep(.008, .066, layer)) * (.26 + .74 * m.y),
                     (1 - smoothstep(.004, .042, fracture)) * (.18 + .82 * joint));
    seam = max(seam, (1 - smoothstep(.012, .08, split)) * smoothstep(.42, .72, weather) * .66);
    seam *= saturate(.38 + 1.4 * weather) * (1 - smoothstep(60, 520, d));
    float rock = 1 - smoothstep(.06, .32, m.x + .35 * (mid - .5) + .17 * (fine - .5) - .38 * (1 - base.z));
    float3 stone = lithology(m.y, large, mid);
    seam *= .15 + .85 * m.y;
    stone *= lerp(1.01, .96, m.y);
    float2 deposit = Debris.SampleLevel(S, p.xy / 4096, 0).xy;
    rock = max(rock, saturate(.78 * deposit.x + .58 * deposit.y + .9 * (fine - .5)));
    float patina = smoothstep(.42, .74, weather + .18 * (large - .5));
    float lichen = patina * smoothstep(.28, .83, base.z) * smoothstep(.42, .72, mid + .18 * m.z);
    stone *= lerp(float3(.91, .94, .98), float3(1.09, 1, .91), patina) * (1 - .52 * seam);
    stone = lerp(stone, float3(.135, .144, .084), .53 * lichen);
    float3 earth = lerp(float3(.085, .058, .042), float3(.34, .237, .157), saturate(large + .9 * (mid - .5)));
    float3 albedo = lerp(earth, stone, rock) * (.4 + fine * .96 + grain * .23) * (1 - .55 * wet);
    float4 veg = Cover.SampleLevel(S, p.xy / 4096, 0);
    float3 cover = veg.rgb;
    float patch = field(p.xy * .105);
    // Probe rooting depth and seed cover together on dry bars.
    float2 drift = float2(patch, field(turn(p.xy) * .081 + 36)) - .5;
    drift = (drift * 21 + float2(mid - .5, weather - .5) * 4) * smoothstep(.85, .98, base.z) *
            (1 - smoothstep(.001, .012, rim));
    float2 barUV = (p.xy + drift) / 4096;
    float fines = Mat.SampleLevel(S, barUV, 0).x;
    cover = Cover.SampleLevel(S, barUV, 0).rgb;
    // Thin regolith on convex shoulders, fines caught in broken ledges.
    float2 span = float2(5, 0);
    float hollow = clamp(
        .25 * (bed(p.xy + span) + bed(p.xy - span) + bed(p.xy + span.yx) + bed(p.xy - span.yx)) - bed(p.xy),
        -1, 1);
    float shelf = smoothstep(.64, .94, base.z);
    float pocket = shelf * saturate(.38 + joint * .44 + hollow * .54 + patch - .5);
    float soil = saturate(fines + .23 * pocket + .29 * (mid - .5) + .28 * (patch - .5) - .28 * (1 - shelf));
    // Probe for nearby seed sources downhill of isolated shelves.
    float3 local = Cover.SampleLevel(S, (p.xy + base.xy * 13) / 4096, 0).rgb;
    cover = lerp(cover, max(cover, local * float3(.84, .72, .24)), pocket);
    // Fines lodge in low spots between clasts. Limit pioneer patches to
    // slopes within seed reach of the simulated meadow.
    float trap = patch + .56 * (mid - .5) + .28 * hollow + .16 * (joint - .5);
    float3 source = 0;
    [unroll] for (int probe = 0; probe < 4; probe++) {
        float2 dir = probe < 2 ? float2(1, 0) : float2(0, 1);
        source = max(source, Cover.SampleLevel(S, barUV + dir * ((probe % 2 ? 19 : -19) / 4096.), 0).rgb);
    }
    source /= max(1., dot(source, 1));
    float colonize = smoothstep(.32, .59, trap) * smoothstep(.68, .89, base.z);
    // Darken the matrix in sheltered patches of gravel below the turf.
    float infill = smoothstep(.32, .67, trap + .23 * (large - .5)) * smoothstep(.73, .96, base.z) *
                   (1 - water) * (1 - smoothstep(.08, .54, fines));
    albedo = lerp(albedo, earth * (.31 + .35 * fine) * (1 - .55 * wet), .74 * infill);
    cover = lerp(cover, max(cover, source * float3(.82, .83, .08)), colonize);
    soil = max(soil, .22 * colonize);
    // Rubble is buried under half a metre of fines.
    float exposed = deposit.x * deposit.x * saturate(1 - 2 * m.x);
    float loose = saturate(.64 * exposed + .55 * (1 - shelf) + .25 * (1 - soil));
    float chips = smoothstep(.57, .84, weather + .31 * (fine - .5) + .24 * loose);
    float bare = loose * smoothstep(.45, .81, 1 - patch + .43 * (mid - .5) + .21 * loose);
    float scree = saturate(.68 * bare + .68 * chips * (.09 + loose)) * (1 - .65 * infill);
    float areaSpan = sqrt(abs(ddx(p.x) * ddy(p.y) - ddy(p.x) * ddx(p.y)));
    float rootSpan = max(length(ddx(p.xy)), length(ddy(p.xy)));
    float roots = lerp(rootPocket(p.xy), 1, smoothstep(.28, 1.35, rootSpan));
    float stripped = (1 - roots) * saturate(exposed + .65 * (1 - soil) + .36 * (1 - shelf)) * (1 - water);
    float fan = Debris.SampleLevel(S, p.xy / 4096, 0).w;
    // Freshness combines thickness and weathering. Only call a thinning
    // margin a toe if there is more rubble uphill.
    float apronMask = smoothstep(.002, .09, fan) * (1 - water);
    // Subpixel bedrock slivers between adjacent lobes should contribute
    // only their share of a distant footprint. Keep broad contacts sharp.
    float skirt = 0;
    if (farWeight > 0) {
        skirt = farWeight * fanSpan(p.xy) * (1 - water);
        apronMask = max(apronMask, skirt);
        // Match the distant mesh in terrainVS. A raw one-cell
        // scarp can face away from the sun even when its visible triangle
        // faces the sun. Keep resolved fragment normals on top of this slope.
        if (skirt > 0) {
            float2 stepXY = float2(2, 0);
            float3 fanN =
                normalize(float3(filteredBed(p.xy - stepXY, 5) - filteredBed(p.xy + stepXY, 5),
                                 filteredBed(p.xy - stepXY.yx, 5) - filteredBed(p.xy + stepXY.yx, 5), 4));
            base = normalize(lerp(base, fanN, skirt));
        }
    }
    float fanHeight = 0;
    float2 blockNormal = 0;
    float freshEdge = saturate(fan + apronMask * (.31 * (patch - .5) + .19 * (mid - .5)));
    scree = max(max(scree, stripped), smoothstep(.06, .68, freshEdge));
    [branch] if (apronMask > 0) {
        float2 down = base.xy / max(.08, length(base.xy));
        float uphill = Debris.SampleLevel(S, (p.xy - 12 * down) / 4096, 0).w;
        float toe = smoothstep(.08, .51, uphill - fan) * smoothstep(.69, .94, base.z);
        // Cross-slope concavity marks preferential runoff paths.
        float2 across = 4 * float2(-down.y, down.x);
        float trough = .5 * (bed(p.xy + across) + bed(p.xy - across)) - bed(p.xy);
        float rill =
            smoothstep(.035, .38, trough) * (1 - .43 * farWeight) * smoothstep(.08, .39, length(base.xy));
        // Two fixed grain scales prevent texture swimming as the toe weight varies.
        float2 q = turn(p.xy) + .37 * drift;
        float smallBlock = saturate(4 * (noise(q * 2.7) - .38)) - .5;
        float bigBlock = saturate(4 * (noise(turn(q) * .81 + 13) - .38)) - .5;
        smallBlock *= 1 - smoothstep(.075, .38, rootSpan);
        bigBlock *= 1 - smoothstep(.29, 1.22, rootSpan);
        float clast = lerp(smallBlock, bigBlock, .18 + .75 * toe);
        float age = 1 - smoothstep(.26, .86, fan + .26 * (large - .5));
        // The mapped freshness is a proxy for recent rockfall. Probe the
        // cross-section at two widths to keep chutes coherent down the slope.
        float2 lateral = across * 4;
        float valley = .5 * (bed(p.xy + lateral) + bed(p.xy - lateral)) - bed(p.xy);
        float chute = smoothstep(-.4, 1.5, valley + 1.6 * (patch - .5));
        float foot = smoothstep(.04, .31, Debris.SampleLevel(S, (p.xy - 64 * down) / 4096, 0).w - fan);
        float sorting = saturate(toe + .43 * foot + .49 * age + .34 * (large - .5));
        float3 rubble = lithology(m.y, large, mid) * float3(.81, .89, .98);
        rubble *= 1.02 - .19 * age - .32 * chute - .19 * rill;
        // Fixed metre scales, cross-faded by pixel footprint. Vary coverage,
        // never move the stones with the eye. Larger fragments collect below.
        float2 site = turn(p.xy);
        float span = areaSpan;
        float3 relief = 0;

        [loop] for (int k = 0; k < 4; k++) {
            float size = .105 * exp2(1.86 * k);
            float resolved = 1 - smoothstep(.22, 1.13, span / size);
            float occurrence = k == 0 ? 1 : k == 1 ? .86 : k == 2 ? .21 + .64 * sorting : .25 + .24 * sorting;
            float group = noise(site / (size * 2.7) + 37 * k);
            float w = resolved * smoothstep(.46, .78, group + occurrence - .45);
            if (w > .01) {
                float3 chip = fragments(site / size + 17 * k);
                relief = lerp(relief, float3(chip.xy, chip.z - 1), w);
            }
        }
        blockNormal =
            .83 * apronMask * float2(dot(relief.xy, float2(.8, .6)), dot(relief.xy, float2(-.6, .8)));
        rubble *= max(.21, 1 + .94 * relief.z + .28 * clast + .26 * (fine - .5));
        stone = lerp(stone, rubble, apronMask);
        fanHeight = apronMask * (clast * (.042 + .11 * toe) - .13 * rill);
        // Allow existing grass through where fines survive between blocks.
        float rooted = toe * age * roots * smoothstep(.02, .18, soil);
        scree *= 1 - .63 * rooted;
    }
    cover *= 1 - smoothstep(.15, .58, freshEdge);
    cover *= 1 - .62 * stripped;
    float tuft = lerp(noise(p.xy * 19 + turn(p.xy) * 7), .5, smoothstep(.01, .05, rootSpan));
    cover.gb *= lerp(.24, 1., smoothstep(.12, .76, roots + .46 * (tuft - .5)));
    albedo *= 1 - .19 * roots * saturate(cover.g + cover.b);
    soil *= .58 + .42 * roots;
    albedo = lerp(albedo, stone * (.54 + .73 * fine + .23 * grain) * (1 - .55 * wet), scree);
    cover *= smoothstep(.005, .19, soil + .13 * pocket) * (1 - scree) * (.12 + .88 * shelf);
    cover *= (1 - water) * (1 - .83 * smoothstep(.002, .021, rim));
    cover *= smoothstep(.13, .5, trap + .18 * dot(cover, 1));
    // Approximate scour on low benches within reach of a higher stage.
    // Compare actual bed heights, independent of the mesh spacing.
    if (shelf > .1 && water < 1) {
        float bankZ = bed(p.xy), scour = 0;
        [loop] for (int k = 0; k < 16; k++) {
            float angle = .785398 * k + (k >= 8 ? .39 : 0);
            float2 site = p.xy + float2(cos(angle), sin(angle)) * (k < 8 ? 2.3 : 5.8);
            float depth = edge(site);
            if (depth > .004) {
                float above = bankZ - bed(site) - depth;
                float stage = .14 + min(.34, depth * .7) + .26 * (patch - .5) + .1 * (mid - .5);
                float reachWeight = k < 8 ? 1 : .64;
                scour = max(scour, reachWeight * smoothstep(.004, .06, depth) *
                                       (1 - smoothstep(stage - .12, stage + .14, above)));
            }
        }
        scour *= shelf * (1 - water);
        cover *= 1 - scour;
        albedo = lerp(albedo, stone * (.61 + .62 * fine + .36 * mid) * (1 - .55 * wet), scour);
    }
    float meadow =
        smoothstep(20, 44, d) * (1 - smoothstep(320, 530, d)) * shelf * (1 - water) * (1 - apronMask);
    float swale = meadow * smoothstep(.015, .37, hollow + .21 * m.z) * saturate(soil * 3);
    // Damp soil is interrupted by clean gravel and exposed hummocks.
    swale *= smoothstep(.18, .73, trap + .32 * (noise(turn(p.xy) * 1.48) - .5)) * (1 - .8 * deposit.y);
    float track = meadow * bareStrip(p.xy, fines);
    cover *= 1 - .92 * track;

    // The one metre bank map covers a 256 m square. Fade it out before its edge.
    float2 tile = p.xy - float2(1752, 396);
    float4 ground = Riparian.SampleLevel(S, tile / 256, 0);
    float alluvium = shelf * ground.x * smoothstep(0, 8, 128 - max(abs(tile.x - 128), abs(tile.y - 128)));
    cover *= 1 - alluvium;
    float total = dot(cover, 1);
    // Coarse moisture pattern survives minification from the ridge.
    float hollowGreen =
        smoothstep(.28, .78, .42 * soil + .32 * m.z + .39 * field(turn(p.xy) * float2(.013, .031)));
    // Moist pockets retain green basal leaves after exposed grass dries.
    float day = leafDay(p.xy);
    float greenBase = .52 * hollowGreen * smoothstep(.15, .55, soil);
    float3 blade = lerp(grassTone(day - 12 * greenBase), float3(1, 1, 1), greenBase);
    float3 foliage = cover.x * float3(.066, .075, .034) + cover.y * float3(.156, .17, .073) * blade +
                     cover.z * float3(.048, .077, .034) * shrubTone(day);
    foliage *= lerp(float3(1.11, 1.02, .92), float3(.56, .84, .64), hollowGreen);
    float dry = (1 - smoothstep(.12, .65, soil)) * (1 - wet);
    foliage += cover.y * dry * float3(.081, -.022, -.021);
    foliage *=
        lerp(float3(.65, .80, .69), float3(1.38, 1.15, .99), smoothstep(.3, .72, large + .35 * (patch - .5)));
    albedo = lerp(albedo, foliage / max(.001, total) * (.54 + .76 * mid + .32 * fine) * (1 - .29 * wet),
                  saturate(total * 1.35 + .76 * (fine - .5) * saturate(total * 6)));
    float sward = meadow * saturate(total * 2) * (1 - smoothstep(.42, 1.35, rootSpan));
    float hummock = noise(turn(p.xy) * 1.48 + .38 * noise(p.xy * .41));
    albedo *= 1 + sward * (smoothstep(.22, .68, hummock) - .63) * .72;
    albedo *= lerp(1, float3(.48, .71, .64), swale);
    float h = .12 * mid + .017 * fine + .001 * grain + rock * (.057 * weather - .068 * seam) +
              .083 * sward * hummock;
    // Estimate lost skylight inside clefts from opposing slopes at two spans.
    float2 reach = float2(13, 0);
    float bowl = .25 * (bed(p.xy + reach) + bed(p.xy - reach) + bed(p.xy + reach.yx) + bed(p.xy - reach.yx)) -
                 bed(p.xy);
    float cliff = rock * (1 - smoothstep(.58, .93, base.z + .26 * (large - .5))) * (1 - water);
    float shelter = saturate(.31 + .36 * hollow * (1 - farWeight) + .16 * bowl);
    cliff *= 1 - apronMask;
    // Direct light already accounts for slope. Darken recesses only.
    albedo *= 1 - cliff * (.06 + .29 * shelter * shelter);
    // Partings follow dip, cut across by the two joint sets of cliffs.cpp.
    float2 cuts = float2(dot(p, float3(.92, .39, .09)), dot(p, float3(-.67, .74, -.14)));
    // Irregular finite fractures in the two strike coordinates. Noise
    // level sets terminate within bed packets instead of tiling the face.
    float2 warped = cuts + float2(1.1, -.8) * (mid - .5);
    float bedCut = abs(noise(float2(fold * .124, warped.x * .016)) - .48);
    float aCut = abs(noise(float2(warped.x * .108, fold * .027) + 19) - .52);
    float bCut = abs(noise(float2(warped.y * .155, fold * .046) - 31) - .47);
    float packet = noise(float2(fold * .041, warped.y * .032));
    float part = bedCut + .21 * saturate(.49 - packet);
    float crack = min(part, min(aCut + .45 * saturate(.54 - packet), bCut + .5 * saturate(packet - .39)));
    float broken = cliff * (1 - smoothstep(.08, .38, rootSpan)) * (.5 + .5 * joint);
    float lip = smoothstep(.004, .068, crack);
    albedo *= 1 - .69 * broken * (1 - lip);
    h += broken * (.39 * lip + .42 * part);
    float mantle = snowCover(p, base.z, .7 * mid + .3 * fine) * (1 - smoothstep(.001, .012, e));
    float pack = v.depth;
    // Clock.z is one plus the season stage. During ablation use the
    // slope and ridge dependent fractional cover even on gentle ground.
    // Keep the near contact rule where the raised surface resolves stones.
    float spring = smoothstep(7, 9, Clock.z - 1) * (1 - smoothstep(14, 15, Clock.z - 1));
    float depletion = spring * smoothstep(22, 70, d);
    mantle = lerp(mantle, smoothstep(.006, .078, pack + .024 * (fine - .5) * saturate(pack / .018)),
                  smoothstep(.72, .93, base.z) * (1 - depletion));
    // Wind-scoured flutes, damped below the pixel footprint.
    float2 wind = float2(.94, .34);
    float2 driftUV = float2(dot(wind, p.xy), dot(float2(-wind.y, wind.x), p.xy));
    float snowSpan = max(length(ddx(p)), length(ddy(p)));
    float snowDrift = noise(driftUV * float2(.075, .29) + .48 * large) - .5;
    float flute =
        (noise(driftUV * float2(.53, 3.8) + snowDrift * 2) - .5) * (1 - smoothstep(.07, .26, snowSpan));
    // Reduce isolated snow highlights on partly buried ledges in June.
    mantle *= 1 - saturate(Clock.z - 12) * skirt * (1 - smoothstep(.7, .9, base.z));
    // Blend toward weathered fragments on buried ribs, keeping their grain.
    float buried = skirt * (1 - smoothstep(.32, .76, base.z));
    albedo = lerp(albedo, stone * (.65 + .65 * mid), buried);
    float3 iceTint = lerp(float3(.39, .35, .30), float3(.49, .62, .78), smoothstep(.12, .95, mantle));
    float crystal = (noise(p.xy * 93) - .5) * (1 - smoothstep(.004, .016, snowSpan));
    // Saturated pockets darken the margin without lifting whole triangles.
    float slush = smoothstep(.0001, .003 + .006 * noise(p.xy * 6.7 + 13), e);
    mantle *= 1 - .62 * slush * (1 - smoothstep(.006, .062, pack));
    iceTint *= 1 + .17 * crystal - .31 * slush;
    albedo = lerp(albedo, iceTint * (.81 + .22 * large + .34 * snowDrift + .16 * flute), mantle);
    h *= lerp(.24, 1, saturate(m.y + fan + 1 - rock));
    h += .051 * scree + fanHeight;
    // Differentiate relief before blending. A changing coverage fraction
    // should never turn the absolute material height into a bump.
    float2 snowGrain = .096 * gravelSlope(p.xy * 8.2) * (1 - smoothstep(.015, .065, snowSpan)) +
                       .067 * gravelSlope(p.xy * 31) * (1 - smoothstep(.004, .016, snowSpan));
    float3 dx = ddx(p), dy = ddy(p);
    float3 n = normalize(cross(dy, dx));
    if (n.z < 0) n = -n;
    n = normalize(lerp(n, base, .25 + .75 * smoothstep(10, 100, d)));
    float snowWeight = mantle * smoothstep(.72, .93, base.z) * (1 - smoothstep(24, 52, d));
    float3 snowNormal = normalize(base - float3(v.snowSlope * base.z, 0));
    n = normalize(lerp(n, snowNormal, snowWeight));
    float3 u = cross(dy, n), b = cross(n, dx);
    float det = dot(dx, u);
    float3 relief = sign(det) * (u * ddx(h) + b * ddy(h)) / max(1e-8, abs(det));
    relief = lerp(relief, float3(snowGrain, 0), mantle);
    n = normalize(n - relief);
    float visibility = 1;
    // Resolve the local horizon from the displaced height field even where
    // distant triangles span several steps.
    float weight = skirt;
    float localZ = horizonBed(p.xy, weight, 0);
    n = normalize(n + float3(blockNormal, 0) * (1 - mantle));
    // Analytic slope avoids 2x2 derivative blocks on nearby gravel.
    float2 slope = .26 * gravelSlope(p.xy * 12) + .19 * gravelSlope(p.xy * 37) * (1 - smoothstep(5, 15, d));
    n = normalize(lerp(n, normalize(base - float3(slope, 0)),
                       smoothstep(.74, .97, base.z) * (1 - smoothstep(14, 32, d)) * (1 - mantle)));
    float obstruction = 0;
    [unroll] for (int k = 0; k < 4; k++) {
        float t = 1.35 * exp2(float(k));
        float rise = horizonBed(p.xy + t * Sun.xy, weight, t) - localZ - t * Sun.z;
        visibility = min(visibility, 1 - .93 * smoothstep(.02, .22, rise / t));
    }
    float treeVisibility = 1;
    [unroll] for (int t = 0; t < 14; t++) {
        float3 qSun = p + Sun.xyz * (t + .5);
        float tree = 18 * Cover.SampleLevel(S, qSun.xy / 4096, 0).w;
        treeVisibility =
            min(treeVisibility, 1 - .86 * saturate(tree) * smoothstep(.1, 1.4, tree + bed(qSun.xy) - qSun.z));
    }
    // Flood stress separates lag from fines. Raised spots drain first.
    float bankRelief = noise(p.xy * 3.1) - .5 + .39 * (fine - .5);
    float bedMix = alluvium * (1 - smoothstep(.002, .035, pack)) * (1 - smoothstep(.05, .24, e));
    // Capillary fringe around the solved channel. Depressions stay damp higher up.
    float2 wickOffset = float2(.34, 0);
    float nearDepth = max(max(edge(p.xy + wickOffset), edge(p.xy - wickOffset)),
                          max(edge(p.xy + wickOffset.yx), edge(p.xy - wickOffset.yx)));
    float wickBand = smoothstep(.001, .036, nearDepth) * smoothstep(.15, .83, ground.y - .58 * bankRelief);
    float saturation = saturate(.43 * ground.y + .56 * wet + .51 * wickBand - .55 * bankRelief);
    float lagMix = smoothstep(.04, .44, ground.z + .23 * bankRelief + .23 * (fine - .5));
    // Fines collect in quiet lows. Retain coarse lag on exposed shoulders.
    float sandPocket = noise(turn(p.xy) * 5.6) - .5;
    float bareSand = smoothstep(.55, 1.04, ground.y - .69 * bankRelief + .32 * sandPocket) * (1 - lagMix);
    float armour = saturate(.54 + .56 * lagMix + .43 * bankRelief - .68 * bareSand + .44 * sandPocket);
    float matCover =
        smoothstep(.06, .22, ground.w + .13 * bankRelief + .09 * (fine - .5)) * (1 - lagMix) * (1 - water);
    float3 bankMatrix = lerp(float3(.135, .104, .074), float3(.326, .262, .18), bareSand);
    bankMatrix = lerp(bankMatrix, float3(.267, .237, .199), armour);
    bankMatrix = lerp(bankMatrix, float3(.079, .094, .035), matCover);
    float spanBank = max(length(dx), length(dy));
    float gritFade = 1 - smoothstep(.002, .009, spanBank);
    bankMatrix *=
        (1 - .59 * saturation) * (.98 + .58 * bankRelief + .43 * (fine - .5) + .72 * (grain - .5) * gritFade);
    albedo = lerp(albedo, bankMatrix, bedMix);
    float2 micro = .19 * gravelSlope(p.xy * 3.1) + .32 * gravelSlope(p.xy * 17) +
                   .36 * gritFade * gravelSlope(p.xy * 132);
    n = normalize(n - float3(micro, 0) * bedMix * (1 - .65 * bareSand));
    water *= lerp(1, smoothstep(.0001, .008, e - .012 * bankRelief), bedMix);
    // Small grains between mesh cobbles fade with pixel size and burial.
    float clastExposure = (1 - smoothstep(.002, .035, pack)) * shelf * (1 - smoothstep(.07, .32, e)) *
                          saturate(1 - dot(cover, 1) + water);
    // Horizontal travel toward the eye per vertical metre above the actual triangle.
    float3 planeN = normalize(cross(dy, dx));
    if (planeN.z < 0) planeN = -planeN;
    float incidence = -dot(ray, planeN);
    float2 travel = turn(-ray.xy) * min(2.4, planeN.z / max(.08, incidence));
    float grainSpan = max(length(dx), length(dy));
    // Project the same packed bed between the mesh edge and subpixel scale.
    float rangeXY = length(p.xy - Eye.xy);
    float resolvedBar = smoothstep(34, 49, rangeXY) * (1 - smoothstep(105, 175, rangeXY)) * clastExposure *
                        (1 - smoothstep(.25, .68, grainSpan));
    [branch] if (resolvedBar > .005) {
        float2 key = floor(p.xy / .625);
        float4 lagStone = settled(key, true, true);
        float radius = lagStone.z;
        if (radius > .035) {
            float angle = 6.283185 * hash2(key + 132);
            float2 axis = float2(cos(angle), sin(angle)), r = (p.xy - lagStone.xy) / radius;
            float2 uv = float2(dot(r, axis), dot(r, float2(-axis.y, axis.x)) / (.39 + .59 * hash2(key + 55)));
            float blur = clamp(.55 * grainSpan / radius, .12, 1.);
            float shape = 1 - smoothstep(.85 - blur, .85 + blur, length(uv));
            float sunFace = dot(r, Sun.xy);
            albedo *= 1 + resolvedBar * shape * min(1, radius / max(.01, grainSpan)) *
                              clamp(.68 * sunFace - .27, -.78, .44);
        }
    }
    clastExposure = clastExposure * smoothstep(.06, .32, incidence);
    float sandBar = sandFraction(Debris.SampleLevel(S, p.xy / 4096, 0)) * clastExposure;
    albedo =
        lerp(albedo, float3(.27, .211, .144) * (.76 + .28 * noise(p.xy * 93)), .67 * sandBar * (1 - bedMix));
    clastExposure *= 1 - .97 * sandBar * (1 - bedMix);
    float packedBed = bedMix * armour * (1 - .86 * matCover);
    clastExposure = max(clastExposure, packedBed * smoothstep(.05, .23, incidence));
    // Keep both grain populations fixed to the bed as the pixel footprint grows.
    [loop] for (int band = 0; band < 2; band++) {
        float scale = band == 0 ? 1. : .34;
        float gravelWeight = (1 - smoothstep(.004, .019, grainSpan * scale)) * clastExposure;
        if (gravelWeight > .001) {
            float2 site = p.xy * scale;
            float2 g = turn(site) * 31 + .09 * float2(noise(site * 24), noise(site * 27 + 13));
            float sorting = noise(site * 2.7) + .48 * (noise(site * 13) - .5);
            float sorted = smoothstep(.24, .76, band == 0 ? 1 - sorting : sorting);
            gravelWeight *= lerp(.14 + .83 * sorted,
                                 saturate(.19 + .91 * armour + .21 * sorted - .23 * matCover), bedMix);
            float best = 1.45, tint = 0;
            float2 grad = 0;
            float top = -1;
            [unroll] for (int i = 0; i < 9; i++) {
                float2 id = floor(g + .15 * travel) + float2(i % 3, i / 3) - 1;
                float2 off = g - id - float2(hash2(id), hash2(id + 78));
                float radius = .12 + .65 * pow(hash2(id - 19), 1.48) + .17 * packedBed;
                float skew = (hash2(id + 49) - .5) * 1.48, aspect = .82 + 1.12 * hash2(id - 32);
                float2 v = float2(off.x + skew * off.y, aspect * off.y) / radius;
                // Trace an upper ellipsoid of height .55 radii. Solve |v+t*w|^2+t^2=1.
                float2 w = .55 * float2(travel.x + skew * travel.y, aspect * travel.y);
                float A = 1 + dot(w, w), B = dot(v, w);
                float r = dot(v, v) - min(0, B) * min(0, B) / A;
                float t = (-B + sqrt(max(0, B * B + A * (1 - dot(v, v))))) / A;
                float z = radius * t;
                if ((r < 1 && z > top) || (best >= 1 && r < best)) {
                    best = r;
                    top = r < 1 ? z : -1;
                    float2 hit = v + t * w;
                    grad = float2(hit.x, skew * hit.x + aspect * hit.y) * (.55 / max(.24, t));
                    tint = hash2(id + 39);
                }
            }
            float grainMask = gravelWeight * (1 - smoothstep(.55, 1, best));
            float2 worldGrad = float2(dot(grad, turn(float2(1, 0))), dot(grad, turn(float2(0, 1))));
            n = normalize(n + float3(worldGrad, 0) * grainMask * .94);
            // Partial sky occlusion at grain contacts. Filter finer matrix noise first.
            float contact = smoothstep(.48, .97, best) * (1 - smoothstep(.97, 1.45, best));
            float grit = (noise(site * 115) - .5) * (1 - smoothstep(.003, .009, rootSpan * scale));
            albedo *= 1 + gravelWeight * (.52 * grit - .11 - .06 * contact) + grainMask * (.02 + .83 * tint);
        }
    }
    float litterTrap = 0;
    float wake = 0;

    float2 current = velocity(p.xy);
    float currentSpeed = length(current);
    float2 downstream = current / max(.001, currentSpeed);
    if (d < 50 && base.z > .65) {
        [loop] for (uint k = 0; k < 9; k++) {
            float2 key = floor(p.xy / .625) + float2(k % 3, k / 3) - 1;
            float4 block = barStone(key);
            if (block.z <= 0) continue;
            float3 offset = float3(block.xy, bed(block.xy) + gravelRise(block.xy) + e) - p;
            float3 shape = stoneProfile(key, block);
            visibility = min(visibility, lerp(stoneLight(offset, key, block.z, shape, pack), 1,
                                              water * (.18 + .82 * smoothstep(.02, .30, e))));
            // Slack pocket in the lee. Use the nearest wet flow on emerged bars.
            float2 drift = velocity(block.xy);
            // On a dry bar estimate flood direction from the closest flowing ring.
            [loop] for (int ring = 1; ring <= 3 && dot(drift, drift) < .0004; ring++) {
                float2 stepXY = float2(ring, 0);
                drift = velocity(block.xy + stepXY) + velocity(block.xy - stepXY) +
                        velocity(block.xy + stepXY.yx) + velocity(block.xy - stepXY.yx);
            }
            float2 axisLee = drift / max(.001, length(drift));
            float alongLee = -dot(offset.xy, axisLee);
            float sideLee = length(offset.xy + axisLee * alongLee);
            litterTrap =
                max(litterTrap, smoothstep(.01, .08, alongLee) * (1 - smoothstep(.24, .56, alongLee)) *
                                    (1 - smoothstep(.02, .07 + block.z, sideLee)));
            // Use the exposed crown and two spreading shear layers behind it.
            // Stop inside the 3x3 neighbourhood so changing cells can't cut a wake.
            if (e > .005 && currentSpeed > .10) {
                float crown = (.31 + .62 * hash2(key + 17)) * stoneVertex(key, shape, 5, 0).z;
                float clearance = offset.z - e + block.z * (crown - burial(key));
                float x = -dot(offset.xy, downstream);
                float y = abs(dot(offset.xy, float2(-downstream.y, downstream.x)));
                float width = block.z * (.44 + .43 * hash2(key + 55));
                float age = Clock.x * min(3, currentSpeed / max(.11, block.z)) - x * 4 + hash2(key + 87) * 31;
                float pulse = noise(float2(age, hash2(key) * 52));
                float flare = .12 + .26 * hash2(key + 46) + .16 * (pulse - .5);
                float flank = 1 - smoothstep(.006, .026 + .52 * width, abs(y - width - flare * x));
                float tail = smoothstep(-width, .04, x) * (1 - smoothstep(width, 4 * width + .07, x));
                float fade = 1 - smoothstep(.43, .62, length(offset.xy));
                wake = max(wake, flank * tail * fade * smoothstep(.19, .76, pulse) *
                                     smoothstep(-.012, .025, clearance));
            }
        }
    }
    if (d < 20) {
        [loop] for (uint j = 0; j < 9; j++) {
            float2 key = floor(p.xy / .25) + float2(j % 3, j / 3) - 1;
            float4 chip = cobble(key);
            if (chip.z <= 0) continue;
            float3 delta = float3(chip.xy, bed(chip.xy)) - p;
            // Underwater chips should shade the bed, never punch holes in the surface.
            delta.z += e + gravelRise(chip.xy);
            float contact = stoneLight(delta, key, chip.z, stoneProfile(key, chip), pack);
            visibility = min(visibility, lerp(contact, 1, .76 * water));
            if (e > .001 && length(delta.xy) < chip.z) {
                float cap = sqrt(saturate(1 - dot(delta.xy, delta.xy) / (chip.z * chip.z)));
                obstruction = max(obstruction, cap * smoothstep(.25, .95, chip.z / max(.01, e)));
                albedo = lerp(albedo, stone * (.24 + .38 * cap), water * cap);
            }
        }
    }
    // Fallen leaves and needles only in sheltered deposits.
    if (litterTrap > 0 && spanBank < .019) {
        float2 litterUV = turn(p.xy) * 12;
        float2 id = floor(litterUV), q = frac(litterUV) - .5;
        float angle = hash2(id) * 6.283185;
        float2 axis = float2(cos(angle), sin(angle));
        float width = hash2(id + 77) < .48 ? .176 : .033;
        float r = length(float2(dot(q, axis) / .41, dot(q, float2(-axis.y, axis.x)) / width));
        float blur = clamp(spanBank * 6 / width, .06, 2);
        float mask = (1 - smoothstep(1 - blur, 1 + blur, r)) * litterTrap * bedMix * (1 - water) *
                     (1 - smoothstep(.006, .019, spanBank));
        float fold = dot(q, float2(-axis.y, axis.x)) / width;
        float3 husk = lerp(float3(.14, .052, .017), float3(.46, .252, .077), hash2(id + 47));
        albedo = lerp(albedo, husk * (1 - .42 * saturation) * (.86 + .26 * sign(fold)), mask);
    }
    // One height-dependent footprint at every distance. The CPU integrates
    // overlapping crowns after competition. Direct sunlight is handled separately.
    float coverWeight = Clock.w * (1 - water);
    albedo *= 1 - .58 * canopy * coverWeight;
    float3 surfacePoint = p;
    if (farWeight > 0) surfacePoint.z = lerp(p.z, max(localZ + e, p.z - 1.5), farWeight);
    // The height ray and crown footprint estimate the same sun occlusion.
    // Blend estimates across the branch transition, keeping rock shadows intact.
    float distant = coverWeight * smoothstep(220, 450, d);
    // Sweep the crown footprint toward the sun. Sampling just the two
    // endpoints splits the shadow of a narrow tree into separate spots.
    float cast = canopy;
    [branch] if (distant > 0) {
        [unroll] for (int stepSun = 1; stepSun <= 5; stepSun++) {
            float crown = Mat.SampleLevel(S, (p.xy + Sun.xy * stepSun) / 4096, 0).w;
            cast = max(cast, crown);
        }
    }
    visibility = min(visibility, lerp(treeVisibility, 1 - .88 * cast, distant));

    float3 col = lightSurface(surfacePoint, n, albedo, visibility, 0, weight);
    // Blue skylight dominates facets facing away from the sun.
    float sunSide = smoothstep(-.32, .29, dot(n, Sun.xyz) - Sun.z);
    col *= lerp(float3(1, 1, 1), lerp(float3(.48, .62, .86), float3(1.09, 1.01, .92), sunSide), mantle);
    // Preserve mountain shadow across the rubble boundary.
    float3 scatter = float3(.135, .175, .245);
    col = lerp(col, max(col, albedo * scatter), .63 * buried);
    // At range, integrate skylight over the larger bowl. A metre-scale
    // occlusion sample aliases at the contact between steep beds.
    float shelterLight = clamp(.89 - .046 * bowl, .38, 1.05);
    float3 skyFill = albedo * float3(.187, .286, .455) * (.6 + .4 * base.z) * shelterLight;
    col = lerp(col, skyFill, .39 * farWeight * (1 - buried) * (1 - smoothstep(.05, .27, dot(base, Sun.xyz))));
    // Estimate pixel footprint before divergent water shading.
    float2 pixelX = ddx(p.xy), pixelY = ddy(p.xy);
    float footprint = max(length(pixelX), length(pixelY));
    // Integrate wet area separately from depth so a narrow channel stays deep.
    float filterWeight = smoothstep(.55, 1.35, footprint);
    if (filterWeight > 0) {
        float area = 0, volume = 0;
        float scale = min(1, 6 / max(.01, footprint)) / 3;
        [unroll] for (int iy = -1; iy <= 1; iy++)[unroll] for (int ix = -1; ix <= 1; ix++) {
            float h = edge(p.xy + scale * (ix * pixelX + iy * pixelY));
            float fraction = smoothstep(.001, .015, h);
            area += fraction;
            volume += fraction * h;
        }
        water = lerp(water, area / 9, filterWeight);
        e = lerp(e, volume / max(.00001, area), filterWeight);
    }
    float3 bankColor = col;
    // Moisture wicks into exposed gravel within a handspan of the channel.
    float2 wick = float2(.16 + .09 * (fine - .5), 0);
    float damp =
        max(max(edge(p.xy + wick), edge(p.xy - wick)), max(edge(p.xy + wick.yx), edge(p.xy - wick.yx)));
    // Capillary darkening belongs to bare sediment. Raised snow also
    // occludes the water reflection until the pack thins at the edge.
    float covered = mantle * smoothstep(.002, .025, pack);
    water *= 1 - covered;
    bankColor *= 1 - .47 * (1 - covered) * smoothstep(.001, .016, damp) * (1 - smoothstep(18, 45, d));
    if (water > 0)
        col =
            lerp(bankColor,
                 shadeWater(p, ray, d, n, col, visibility, current, e, footprint, wake, obstruction), water);
    float border = min(min(p.x, p.y), min(4096 - p.x, 4096 - p.y));
    col = aerial(col, p, ray, d);
    // Keep the solved crest opaque all the way to its silhouette.
    return float4(display(col), 1);
}
