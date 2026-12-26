// Shallow water at one metre. push finds the discharge through each face, balance moves the water.
cbuffer Frame : register(b0) {
    uint cells;
    uint restart; // count the outflow from zero
};
StructuredBuffer<float4> site : register(t0); // bed, inflow, unused, open edge
StructuredBuffer<uint4> link : register(t1);  // east north west south, self at wall
StructuredBuffer<float4> old : register(t2);  // depth, east & north unit discharge, export
RWStructuredBuffer<float2> flux : register(u0);
static const float g = 9.81, dt = .1, mann = .047;
float face(uint i, uint j, float q) {
    if (i == j) return 0;
    float a = old[i].x, b = old[j].x;
    float dz = site[i].x - site[j].x;
    float h = max(a + min(0., dz), b - max(0., dz));
    if (h < .00005) return 0;
    // Bates et al. (2010), local inertia with semi-implicit Manning drag.
    q = (q + dt * g * h * (dz + a - b)) / (1 + dt * g * mann * mann * abs(q) / pow(h, 7. / 3.));
    float limit = .9 * h * sqrt(g * h);
    // Each of four faces can spend at most one quarter of its donor.
    return clamp(q, -min(limit, .249 * b / dt), min(limit, .249 * a / dt));
}

[numthreads(128, 1, 1)]
void push(uint i : SV_DispatchThreadID) {
    if (i >= cells) return;
    uint2 j = link[i].xy;
    flux[i] = float2(face(i, j.x, old[i].y), face(i, j.y, old[i].z));
}

StructuredBuffer<float2> moved : register(t3);
RWStructuredBuffer<float4> result : register(u1);

[numthreads(128, 1, 1)]
void balance(uint i : SV_DispatchThreadID) {
    if (i >= cells) return;
    float4 s = site[i], a = old[i];
    uint2 j = link[i].zw;
    float2 q = moved[i];
    float w = j.x == i ? 0 : moved[j.x].x;
    float south = j.y == i ? 0 : moved[j.y].y;
    float drain = s.w * min(.249 * a.x / dt, a.x * sqrt(g * a.x));
    float h = a.x + dt * ((w - q.x) + (south - q.y) + s.y - drain);
    result[i] = float4(h, q, (restart ? 0 : a.w) + dt * drain);
}
