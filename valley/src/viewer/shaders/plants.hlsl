// Trees, shrubs, grass and dead wood.
#include "ground.hlsli"
#include "soil.hlsli"

StructuredBuffer<uint> Trees : register(t5);

struct Leaf {
    float4 pos : SV_Position;
    float3 w : TEXCOORD0;
    float3 uv : TEXCOORD1;
    float3 tint : TEXCOORD2;
};

float crownRange(float2 root) { return 302 + 55 * hash2(root + 38); }
float2 stemLean(float2 root) { return (float2(hash2(root), hash2(root + 22)) - .5) * .165; }
float3 needleTone(float2 root) {
    float3 green = lerp(float3(.014, .028, .022), float3(.049, .067, .039), hash2(root + 17));
    // Which trees turn yellow is made up: larch-like stands between evergreens.
    float cohort = noise(root * .027 + 19);
    if (hash2(root + 87) > .06 + .81 * smoothstep(.32, .75, cohort)) return green;
    float day = leafDay(root) + 16 * (hash2(root - 63) - .5);
    float3 yellow = lerp(float3(.105, .081, .021), float3(.223, .171, .042), hash2(root + 17));
    yellow *= lerp(float3(.86, 1.04, 1.22), float3(1.05, .86, .92), noise(root * .085 + 51));
    return lerp(green, yellow, smoothstep(32, 54, day));
}

float crownBase(float2 root) { return .085 + .16 * hash2(root + 47); }
float crownTaper(float y) { return pow(saturate(1 - y), .69); }
Leaf treesVS(uint id : SV_VertexID, uint inst : SV_InstanceID, out float4 shape : TEXCOORD3) {
    shape = 0;
    uint i = Trees[inst];
    float2 root = float2(i % 4096, i / 4096) + .5;
    if (distance(Eye.xyz, float3(root, bed(root))) < crownRange(root)) return (Leaf)0;
    // No far crown on fresh scree without soil.
    if (Debris.Load(int3(int2(root), 0)).w > .09 && Mat.Load(int3(int2(root), 0)).x < .12) return (Leaf)0;
    float h = 18 * Cover.Load(int3(int2(root), 0)).w;
    float seed = hash2(root);
    float a = seed * 6.283185 + 1.570796 * (id / 6);
    uint k = id % 6;
    float x = k == 0 || k == 2 || k == 4 ? -1 : 1;
    float y = k == 2 || k >= 4 ? 1 : 0;
    Leaf v;
    v.w = float3(root + x * (.15 + .09 * hash2(root + 3)) * h * float2(cos(a), sin(a)),
                 bed(root) - .08 + y * (h + .08));
    // Match the near trunk even below the root. Interpolate true relative height.
    y = lerp(-.08 / max(.01, h), 1, y);
    v.w.xy += stemLean(root) * y * h;
    shape = float4(crownBase(root), (.013 + .011 * h) / max(.01, h * (.15 + .09 * hash2(root + 3))), cos(a),
                   sin(a));
    v.pos = projectWorld(v.w);
    v.uv = float3(x, y, seed);
    v.tint = needleTone(root);
    return v;
}

float4 leafLight(Leaf v, float3 color, float3 n) {
    float d = distance(v.w, Eye.xyz);
    float3 c = lightTerrain(v.w, n, color, 1);
    return float4(display(aerial(c, v.w, normalize(v.w - Eye.xyz), d)), 1);
}

// Snow on the branches follows the snow on the ground, with less on drooping tips.
float3 frosted(Leaf v, float3 needles, float support) {
    float mm = localSnow(v.w.xy);
    float retained = lerp(smoothstep(3, 60, mm), smoothstep(35, 310, mm), smoothstep(5, 7, Clock.z)) *
                     smoothstep(.26, .9, support);
    return lerp(needles, float3(.65, .74, .84), .87 * retained);
}

float4 treesPS(Leaf v, float4 shape : TEXCOORD3) : SV_Target {
    float x = v.uv.x, y = v.uv.y, s = v.uv.z;
    float r = abs(x);
    float b = y * lerp(12, 21, s) + s * 43 + r * .53;
    float branch = noise(float2(floor(b), s * 79 + sign(x)));
    float needles = noise(v.uv.xy * float2(28, 92) + s * 81);
    float phase = frac(b);
    // Fade unresolved frequencies to their mean before the silhouette test.
    // Keep the larger groups of whorls visible longer than individual sprays.
    float2 span = fwidth(v.uv.xy) * float2(28, 92);
    float rows = fwidth(b);
    needles = lerp(needles, .5, smoothstep(.5, 1.5, max(span.x, span.y)));
    float unresolved = smoothstep(.5, 1.5, rows);
    branch = lerp(branch, .5, unresolved);
    phase = lerp(phase, .5, unresolved);
    // Lower sprays droop below the attachment. Soften over the first few whorls.
    float width = crownTaper(y) * smoothstep(shape.x - .045, shape.x + .045, y);
    width *= .38 + .52 * branch + .32 * (1 - phase) + .5 * (needles - .4);
    float group = noise(float2(floor(b * .55), s * 81));
    group = lerp(group, .5, smoothstep(.5, 1.5, rows * .55));
    width *= .64 + .52 * group + .22 * (branch - .5);
    float trunk =
        shape.y * (y < .39 ? lerp(1.03, .73, saturate((y - .075) / .315)) : lerp(.73, .085, (y - .39) / .61));
    clip(max(trunk, width) - r);
    float3 color = r < trunk && y < shape.x ? float3(.092, .077, .064)
                                            : v.tint * (.36 + .7 * y + .55 * needles + .38 * phase);
    // Project each crossed plane onto the horizontal silhouette of the crown.
    // A reversed plane reverses its local x as well. Panning leaves both fixed.
    float3 toEye = normalize(Eye.xyz - v.w);
    float2 across = float2(toEye.y, -toEye.x);
    across *= rsqrt(max(1e-6, dot(across, across)));
    float lateral = x * dot(shape.zw, across);
    if (r >= trunk || y >= shape.x) color = frosted(v, color, .69 * phase + .54 * needles);
    return leafLight(v, color, normalize(float3(across * lateral + .45 * toEye.xy, .45 + .6 * phase)));
}

Leaf meadowVS(uint id, uint inst) {
    Leaf v = (Leaf)0;
    float2 key = floor(Eye.xy / 2) + float2(inst % 320, inst / 320) - 160;
    float2 root = 2 * (key + float2(hash2(key + 27), hash2(key - 73)));
    float2 delta = root - Eye.xy;
    float d = length(delta);
    if (d < 17 || d > 317 || dot(delta, Forward.xy) < -2 || edge(root) > .001) return v;
    float3 c = Cover.SampleLevel(S, root / 4096, 0).rgb;
    float soil = Mat.SampleLevel(S, root / 4096, 0).x;
    float patch = noise(root * .083) + .46 * (noise(turn(root) * .34) - .5);
    float habitat = smoothstep(.16, .62, patch) * rootPocket(root) * (1 - bareStrip(root, soil)) *
                    (1 - smoothstep(.04, .48, Debris.SampleLevel(S, root / 4096, 0).w));
    float pick = hash2(key + 118);
    if (pick > habitat * saturate(1.7 * c.g + 2.6 * c.b)) return v;
    float size = hash2(key - 41);
    bool bush = hash2(key + 43) < saturate(3 * c.b + .19 * patch);
    float h = (bush ? .35 + .68 * size : .18 + .29 * size) * (.72 + .38 * habitat);
    // Height in pixels on a screen 810 lines high.
    float pixels = h * 810 / (2 * Eye.w * d);
    h *= smoothstep(17, 34, d) * (1 - smoothstep(251, 317, d)) * smoothstep(.65, 2.1, pixels);
    if (h < .03) return v;
    // Eight overlapping sprays share a buried base. Dwarf scrub spreads wider.
    float blade = hash2(key + float2(id / 3, 63));
    float a = 6.28 * size + 2.4 * (id / 3);
    float2 dir = float2(cos(a), sin(a));
    float tip = id % 3 == 2 ? 1 : 0;
    float width = (id % 3 == 0 ? -1 : 1) * (1 - tip) * (bush ? .39 : .24) * (.55 + .55 * blade);
    float2 xy = root + h * (dir * (.17 + tip * (1.15 - blade)) + width * float2(dir.y, -dir.x));
    v.w = float3(xy, bed(root) + h * lerp(-.18, .43 + .65 * blade, tip));
    v.pos = projectWorld(v.w);
    v.tint = bush ? lerp(float3(.053, .081, .033), float3(.125, .129, .048), size)
                  : lerp(float3(.22, .157, .052), float3(.125, .167, .043), habitat);
    v.tint *= .69 + .48 * blade;
    v.tint *= bush ? shrubTone(leafDay(root)) : grassTone(leafDay(root));
    v.uv = float3(dir, tip);
    return v;
}

Leaf herbsVS(uint id : SV_VertexID, uint inst : SV_InstanceID) {
    // Broad clumps far away, single blades close by.
    if (id < 24) return meadowVS(id, inst);
    id -= 24;
    // The extra sixteen leaves share the same cells and roots.
    bool inner = id >= 72;
    uint span = inner ? 96 : 320;
    float2 key = floor(Eye.xy * 5) + float2(inst % span, inst / span) - .5 * span;
    float2 root = (key + float2(hash2(key), hash2(key + 51))) * .2;
    float d = distance(Eye.xy, root);
    Leaf v = (Leaf)0;
    if (d > (inner ? 9 : 31) || edge(root) > .001) return v;
    float3 c = Cover.SampleLevel(S, root / 4096, 0).rgb;
    float soil = Mat.SampleLevel(S, root / 4096, 0).x;
    float pocket = rootPocket(root);
    float seed = hash2(key + 9);
    bool bush = seed < c.b * pocket;
    float habitat = pocket * (1 - bareStrip(root, soil));
    if (!bush && seed >= c.b * pocket + c.g * habitat) return v;
    uint index = id / 9, corner = id % 9;
    float variation = hash2(key - 17);
    float blade = hash2(key + float2(13, index));
    float a = 6.28 * hash2(key + 37) + index * 2.4 + .68 * hash2(key + float2(5, index));
    float2 dir = float2(cos(a), sin(a));
    float dry = saturate(.12 + .43 * (1 - pocket) + .31 * (1 - saturate(soil * 4)) - .19 * c.g);
    float straw = bush ? 0 : step(hash2(key + float2(29, index)), dry);
    float height = (bush ? .24 + .54 * c.b : .115 + .21 * c.g) * (.56 + .58 * variation);
    height *= lerp(.46, 1.04, pocket) * (.65 + .44 * blade);
    float fade = inner ? 1 - smoothstep(5, 9, d) : 1 - smoothstep(18, 31, d);
    height *= fade;
    float tip = corner == 8 ? 1 : (corner < 2 || corner == 3 ? 0 : .54);
    float side = (corner == 0 || corner == 2 || corner == 5 || corner == 6) ? -1 : 1;
    float w =
        side * (bush ? .011 : .0023) * (.55 + .85 * hash2(key + float2(77, index))) * (1 - .73 * tip) * fade;
    // Young central blades rise, older outer leaves arch back to the gravel.
    float outer = 1 - blade;
    float2 foot = root + dir * (.008 + .038 * outer);
    float bend = (.24 + .72 * outer + .38 * straw) * tip * tip;
    float2 p = foot + dir * height * (.13 * tip + bend) + w * float2(dir.y, -dir.x);
    v.w = float3(p, bed(foot) - .017 + height * (tip - .62 * bend));
    v.pos = projectWorld(v.w);
    v.tint =
        bush ? float3(.078, .135, .034) : lerp(float3(.135, .184, .042), float3(.31, .30, .083), variation);
    v.tint = lerp(v.tint, float3(.53, .375, .164), straw) * (.62 + .48 * blade);
    v.tint *= bush ? shrubTone(leafDay(root)) : grassTone(leafDay(root));
    v.uv = float3(dir, tip);
    return v;
}

float4 herbsPS(Leaf v) : SV_Target {
    // Terrain depth testing buries each blade to the actual snow surface.
    return leafLight(v, v.tint * (.28 + 1.04 * v.uv.z), normalize(float3(v.uv.xy, 1.3)));
}

Leaf boughsVS(uint id : SV_VertexID, uint inst : SV_InstanceID) {
    uint i = Trees[inst];
    float2 root = float2(i % 4096, i / 4096) + .5;
    if (distance(root, Eye.xy) > 357) return (Leaf)0;
    float h = 18 * Cover.Load(int3(int2(root), 0)).w;
    Leaf v = (Leaf)0;
    if (h == 0) return v;
    float3 base = float3(root, bed(root));
    if (distance(Eye.xyz, base) >= crownRange(root)) return v;
    uint j = id / 6, k = id % 6;
    float side = k == 0 || k == 2 || k == 4 ? -1 : 1;
    float u = k == 2 || k >= 4 ? 1 : 0;
    float seed = hash2(root);
    if (j < 24) {
        float a = .78539816 * (j % 8 + .5 * side);
        float2 r = float2(cos(a), sin(a));
        uint ring = j / 8 + uint(u);
        float z = ring == 0 ? -.32 : ring == 1 ? .075 * h : ring == 2 ? .39 * h : h;
        float flare = ring == 0   ? 1.55 + .95 * hash2(root + round(r * 5))
                      : ring == 1 ? 1.03
                      : ring == 2 ? .73
                                  : .085;
        float2 lean = stemLean(root);
        v.w = base + float3(r * (.013 + .011 * h) * flare + lean * z, z);
        v.uv = float3(r, -1);
        v.tint = float3(.092, .077, .064);
    } else {
        float pick = hash2(root + j);
        float a = seed * 6.28 + j * 2.39996 + .61 * pick;
        float2 dir = float2(cos(a), sin(a));
        float y = lerp(crownBase(root), .997, (j - 24 + pick) / 144.);
        float radius = h * (.15 + .09 * hash2(root + 3)) * crownTaper(y) * (.6 + .54 * pick);
        radius *= .81 + .47 * hash2(root + floor(a * 1.27) % 8);
        float z = y * h + u * radius * (.7 * y - .45 + .46 * (hash2(root - j) - .5));
        v.w = base + float3(dir * radius * u + stemLean(root) * z, z) +
              radius * side * float3(float2(dir.y, -dir.x) * .26, .32 * (pick - .56));
        // Tilt each spray around its branch and let the heavier outer tips droop.
        float roll = hash2(root - j - 51) - .5;
        v.w.z += radius * (side * (.83 * roll - .32 * (pick - .56)) - .13 * u * (1 - y));
        v.uv = float3(side, u, pick);
        v.tint = needleTone(root) * (.46 + 1.01 * y);
    }
    v.pos = projectWorld(v.w);
    return v;
}

float4 boughsPS(Leaf v) : SV_Target {
    if (v.uv.z < 0) {
        float2 st = float2(atan2(v.uv.y, v.uv.x) * 9, v.w.z * 4);
        float bark = field(st + field(st * .36)) * .78 + .32 * noise(st * float2(5, 2));
        return leafLight(v, v.tint * (.17 + 1.42 * bark * bark + .48 * bark), float3(v.uv.xy, .09));
    }
    float x = abs(v.uv.x), y = v.uv.y;
    float fine = noise(v.uv.xy * 54);
    float twig = noise(float2(y * 24 - x * 4, v.uv.z * 31 + sign(v.uv.x)));
    clip((.14 + twig + .61 * (fine - .5)) * sqrt(saturate(1 - y)) - x + .04);
    float3 n = normalize(cross(ddy(v.w), ddx(v.w)));
    if (n.z < 0) n = -n;
    // Needle clusters receive skylight on both sides of the spray.
    n = normalize(n + float3(0, 0, .62));
    return leafLight(
        v, frosted(v, v.tint * (.21 + .84 * y + .45 * twig + .34 * fine), n.z * .65 + .55 * twig - .22 * y),
        n);
}

StructuredBuffer<uint2> Dead : register(t7);
Leaf deadwoodVS(uint id : SV_VertexID, uint inst : SV_InstanceID) {
    uint2 rec = Dead[inst];
    float2 root = float2(rec.x % 4096, rec.x / 4096) + .5;
    float h = (rec.y & 255) * (18. / 255), age = rec.y >> 8;
    float seed = hash2(root + 8);
    bool fallen = age > 3 + 19 * seed;
    bool logPart = id >= 48;
    Leaf v = (Leaf)0;
    if ((logPart && !fallen) || distance(root, Eye.xy) > 240) return v;
    float angle = 6.283 * hash2(root - 15);
    float2 dir = float2(cos(angle), sin(angle));
    float radius = .011 * h + .012;
    float stump = min(h * .3, .2 + .65 * seed);
    float3 start = float3(root, bed(root) - .18);
    float3 end = start + float3(0, 0, .18 + (fallen ? stump : h * (.36 + .56 * seed)));
    if (logPart) {
        float2 tip = root + dir * (h - stump);
        start.z += .18 + .65 * radius;
        end = float3(tip, bed(tip) + radius * .65);
    }
    float3 axis = normalize(end - start), side = float3(-dir.y, dir.x, 0);
    uint k = id % 6;
    float t = k == 2 || k >= 4 ? 1 : 0;
    float a = .785398 * ((id / 6) % 8 + (k == 0 || k == 2 || k == 4 ? 0 : 1));
    float3 normal = cos(a) * side + sin(a) * cross(axis, side);
    v.w = lerp(start, end, t) + normal * radius * (1 - t * (logPart ? .85 : fallen ? .08 : .55));
    v.uv = normal;
    v.tint = lerp(float3(.105, .083, .061), float3(.21, .194, .164), age / 35.);
    v.pos = projectWorld(v.w);
    return v;
}

float4 deadwoodPS(Leaf v) : SV_Target {
    float moss = smoothstep(.52, .75, field(v.w.xy * 3 + v.w.z)) * saturate(v.uv.z);
    return leafLight(v, lerp(v.tint, float3(.065, .083, .026), moss), normalize(v.uv));
}
