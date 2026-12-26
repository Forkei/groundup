#include "air.hlsli"

struct SkyV {
    float4 p : SV_Position;
    float3 dir : TEXCOORD0;
};

SkyV skyVS(uint id : SV_VertexID) {
    float2 p = float2((id << 1) & 2, id & 2) * 2 - 1;
    SkyV o;
    o.p = float4(p, 1, 1);
    o.dir = Forward.xyz + Eye.w * (p.x * Forward.w * Right.xyz + p.y * Up.xyz);
    return o;
}

float4 skyPS(SkyV i) : SV_Target { return float4(display(skyLayer(normalize(i.dir), 0)), 1); }
