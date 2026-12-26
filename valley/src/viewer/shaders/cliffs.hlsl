// Rock pieces of the west face.
#include "stones.hlsli"

StructuredBuffer<float3> positions : register(t9);
struct Face {
    uint base;
    uint indices;
    float tint;
};
StructuredBuffer<Face> faces : register(t10);
struct Surface {
    float4 pos : SV_Position;
    float3 w : TEXCOORD0;
    float4 n : TEXCOORD1;
};

Surface cliffsVS(uint i : SV_VertexID) {
    Surface v;
    Face f = faces[i / 3];
    uint k = f.indices;
    bool grid = (k >> 31) != 0;
    uint3 id = grid ? uint3(0, k & 1023, (k >> 10) & 1023) : ((k >> uint3(0, 8, 16)) & 255);
    float3 a = positions[f.base + id.x], b = positions[f.base + id.y], c = positions[f.base + id.z];
    float3 n = cross(b - a, c - a);
    float len2 = dot(n, n);
    n = len2 > 0 ? n * rsqrt(len2) : 0;
    v.n = float4((k & 0x01000000) ? -n : n, f.tint);
    v.w = i % 3 == 0 ? a : (i % 3 == 1 ? b : c);
    float3 r = v.w - Eye.xyz;
    float z = dot(r, Forward.xyz);
    v.pos = float4(dot(r, Right.xyz) / (Eye.w * Forward.w), dot(r, Up.xyz) / Eye.w, 1.00001 * z - .12, z);
    return v;
}

Texture2D<float> depthMap : register(t9);
float4 cliffsPS(Surface v) : SV_Target {
    float3 p = v.w, n = v.n.xyz, r = p - Eye.xyz;
    float bias = 1.6;
    float2 uv = (p.yz - (p.x - 2048) * Flags.xy + float2(1400, 1600)) * .55;
    float vis = 0;
    [unroll] for (int j = -1; j <= 1; j++)[unroll] for (int i = -1; i <= 1; i++) vis +=
        step(depthMap.Load(int3(int2(uv) + int2(i, j), 0)), p.x + 1024 + bias) / 9;
    // Filter shadow comparisons continuously on detached faces.
    if (v.n.w < 0) {
        float2 f = frac(uv - .5);
        int2 base = int2(floor(uv - .5));
        vis = 0;
        [unroll] for (int y = 0; y < 2; y++)[unroll] for (int x = 0; x < 2; x++) {
            float w = (x ? f.x : 1 - f.x) * (y ? f.y : 1 - f.y);
            vis += w * step(depthMap.Load(int3(base + int2(x, y), 0)), p.x + 1024 + bias);
        }
    }
    float2 q = float2(p.y + .36 * p.x, p.z + .174 * p.x - .096 * p.y);
    float grain = field(q * 1.1), stain = field(q * float2(.35, .07));
    float3 stone = lithology(.3, stain, grain) * abs(v.n.w) * (.67 + .58 * grain + .38 * stain);

    float deposit = smoothstep(.57, .98, n.z);
    float cover = smoothstep(.50, .73, field(p.xy * .34) + .18 * (grain - .5));
    stone = lerp(stone, lerp(stone * .85, float3(.12, .134, .056), cover), deposit * .8);
    if (v.n.w < 0) {
        float3 w = n * n;
        w = w * w / dot(w * w, float3(1, 1, 1));
        float3 u = p * 3.7;
        float fracture = dot(w, float3(field(turn(u.yz)), field(turn(u.zx)), field(turn(u.xy))));
        float grit, fleck;
        float3 gritColor = stoneMaterial(p, n, .52, .3, grit, fleck);
        float nearWeight = 1 - smoothstep(35, 145, length(r));
        stone = lerp(stone, gritColor, .38 * nearWeight);
        stone *= .63 + .72 * fracture + nearWeight * (.52 * (grit - .5) + .19 * (fleck - .5));
        stone *= .61 + .39 * smoothstep(0, .52, p.z - bed(p.xy));
    }
    // This map was rasterised once. Only direct light and horizon rays track the sun.
    float3 lit = lightTerrain(p, n, stone, .18 + .82 * vis);
    return float4(display(aerial(lit, p, normalize(r), length(r))), 1);
}
