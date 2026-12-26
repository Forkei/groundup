// Shallow ice flow with basal sliding, abrasion and till. params: cells, cell size, step in years, snow line.
cbuffer Frame : register(b0) {
    float4 params;
    float4 reset;
}
StructuredBuffer<float4> state : register(t0); // ice, bed change, carried rock, net ice source
StructuredBuffer<float> bed : register(t1);
RWStructuredBuffer<float4> result : register(u0);

[numthreads(16, 16, 1)]
void glacier(uint3 p : SV_DispatchThreadID) {
    int n = int(params.x), i = p.x + p.y * n;
    float dx = params.y, dt = params.z;
    float4 a = state[i];
    float s = bed[i] + a.y + a.x;
    float dh = 0, dr = 0, exported = 0;
    float2 velocity = 0;
    [unroll] for (int k = 0; k < 4; k++) {
        int2 d = int2(k == 0 ? 1 : k == 1 ? -1 : 0, k == 2 ? 1 : k == 3 ? -1 : 0);
        int2 q = int2(p.xy) + d;
        if (q.x < 0 || q.x >= n || q.y >= n) continue;
        int j = max(0, q.x + n * q.y);
        float4 b = state[j];
        float drop = s - (bed[j] + b.y + b.x);
        if (q.y < 0) drop = min(a.x, dx * .3);
        float4 donor = drop > 0 ? a : b;
        float h = donor.x;
        // Glen n=3 and cubic basal sliding, face-normal driving stress.
        float t = h * abs(drop) / dx;
        float slide = .003 * t * t * t;
        float speed = slide * (1 + .003 * h);
        float flux = sign(drop) * min(min(.11 * abs(drop), .22 * h), speed * h * dt / dx);
        float rock = flux * donor.z / max(.001, h);
        dh -= flux;
        dr -= rock;
        if (q.y < 0) {
            exported = flux;
            dr += rock;
        } // strand exported debris at edge
        velocity += d * sign(drop) * min(80, slide) * .5;
    }
    float ice = max(0, a.x + dh);
    float balance = max(-ice, dt * clamp((bed[i] + a.y - params.w - 35) * .006, -5, 1.8));
    float cut = dt * .00026 * min(65, length(velocity)) * smoothstep(20, 105, ice);
    float load = max(0, a.z + dr) + cut;
    float deposit = load * saturate(-balance / max(.001, ice));
    if (ice + balance < .01) deposit = load;
    result[i] = float4(ice + balance, a.y + (deposit - cut), load - deposit,
                       (reset.x > 0 ? 0 : a.w) + (balance - exported));
}
