#include "common.hlsli"

// Periodic 24 m volume of wind-driven drops. Depth test against the finished scene.
struct Drop {
    float4 pos : SV_Position;
    float3 local : TEXCOORD0;
};

Drop rainVS(uint v : SV_VertexID, uint j : SV_InstanceID) {
    float2 seed = float2(j % 256, j / 256);
    float3 start = 24 * float3(hash2(seed), hash2(seed + 131), hash2(seed + 309));
    float size = hash2(seed + 77);
    bool flakes = View.y > 0;
    float3 velocity = flakes ? float3(.43, .17, -.68 - .83 * size) : float3(1.24, .39, -5.7 - 5 * size);
    float3 startPos = start + velocity * Clock.x;
    if (flakes) startPos.xy += .32 * float2(sin(j + Clock.x * 1.3), cos(j + Clock.x * .97));
    float3 r = 24 * (frac((startPos - Eye.xyz) / 24 + .5) - .5);
    float dist = length(r);
    float2 corner = float2(v == 1 || v == 4 || v == 5, v == 2 || v == 3 || v == 5) * 2 - 1;
    float3 side = normalize(cross(Forward.xyz, velocity));
    float radius = .004 + .009 * size + .00125 * dist;
    float3 offset = flakes ? radius * (Right.xyz * corner.x + Up.xyz * corner.y)
                           : corner.y * velocity * .022 + corner.x * side * (.00068 * dist + .00075 * size);
    float alpha = flakes ? View.y * (.34 + .49 * size) : Clock.y * (.045 + .135 * size);
    Drop o;
    o.pos = projectWorld(Eye.xyz + r + offset);
    o.local = float3(corner, alpha * smoothstep(.9, flakes ? 2 : 4, dist) * (1 - smoothstep(7, 11.8, dist)));
    return o;
}

float4 rainPS(Drop i) : SV_Target {
    float2 fade = saturate(1 - i.local.xy * i.local.xy);
    float shape = View.y > 0 ? saturate(1 - dot(i.local.xy, i.local.xy)) : fade.x * fade.y;
    return float4(.83, .88, .94, i.local.z * shape);
}
