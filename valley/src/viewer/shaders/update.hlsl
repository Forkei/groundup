// Runs when the year, the season or the storm changes.

cbuffer Frame : register(b0) { float4 args; }
Texture2D<float> A : register(t0), B : register(t1);
RWTexture2D<float> snow : register(u0);
[numthreads(16, 16, 1)]
void blendSnow(uint3 id : SV_DispatchThreadID) {
    snow[id.xy] = lerp(A[id.xy], B[id.xy], args.x);
}

struct Reach {
    uint i;
    float input;
    float2 dir;
};
StructuredBuffer<Reach> routes : register(t2);
RWTexture2D<unorm float4> river : register(u1);
[numthreads(128, 1, 1)]
void floodReaches(uint j : SV_DispatchThreadID) {
    if (j >= uint(args.w)) return;
    Reach r = routes[j];
    float q = r.input * args.x;
    uint2 xy = uint2(r.i % 4096, r.i / 4096);
    if (q <= .001) {
        river[xy] = 0;
        return;
    }
    float h = min(.38, pow(q * .225, .6));
    float v = min(3., q / h);
    uint d = uint(round(h * 8192 * smoothstep(.001, .0025, q) / args.y));
    int2 vel = int2(round(32 * r.dir * v / args.z));
    river[xy] = d ? float4(d & 255, d >> 8, vel.x & 255, vel.y & 255) / 255. : 0;
}

// Low 16 bits hold a single stem height. Optical depths add in the
// upper half, bounded by 81 neighbours * 512, independent of order.
StructuredBuffer<uint2> live : register(t3);
StructuredBuffer<float> area : register(t4);
RWStructuredBuffer<uint> shade : register(u2);
[numthreads(128, 1, 1)]
void castShade(uint j : SV_DispatchThreadID) {
    if (j >= uint(args.x)) return;
    uint2 tree = live[j];
    uint h = (tree.y + 128) / 257;
    int2 root = int2(tree.x % 4096, tree.x / 4096);
    [loop] for (int y = -4; y <= 4; y++)[loop] for (int x = -4; x <= 4; x++) {
        int2 p = root + int2(x, y);
        if (any(p < 0) || any(p >= 4096)) continue;
        float a = area[h * 25 + abs(x) * 5 + abs(y)];
        uint tau = uint(round(-32 * log2(max(1. / 65536, 1 - a))));
        uint code = (tau << 16) + ((x == 0 && y == 0) ? tree.y : 0);
        if (code) InterlockedAdd(shade[p.x + p.y * 4096], code);
    }
} Texture2D<float4> potential : register(t5),
                                soil : register(t6);
StructuredBuffer<uint> canopy : register(t7);
RWTexture2D<float4> plants : register(u3);
RWTexture2D<unorm float4> material : register(u4);
[numthreads(16, 16, 1)]
void growPlants(uint3 id : SV_DispatchThreadID) {
    uint2 p = id.xy;
    uint c = canopy[p.x + 4096 * p.y];
    float4 m = soil[p], v = potential[p];
    m.a = 1 - (1 - m.a) * exp2(-float(c >> 16) / 32);
    material[p] = m;
    float q = .15 + .85 * v.a;
    float2 f = 1 - pow(1 - q * float2(.33, .115), max(0, args.x - float2(0, 6)));
    plants[p] = float4(v.rgb * f.xxy, (c & 65535) / 65535.);
}
