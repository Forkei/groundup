// Where fines and roots hold on the ground. Used by the turf and by the ground colour.

// Shallow soil collects between steps and is stripped from convex lips.
float rootPocket(float2 p) {
    float2 d = float2(.85, 0);
    float4 z = float4(bed(p + d), bed(p - d), bed(p + d.yx), bed(p - d.yx));
    float bowl = dot(z, .25) - bed(p);
    float slope = length(z.xz - z.yw) / 1.7;
    float depth = Mat.SampleLevel(S, p / 4096, 0).x;
    float rough = noise(turn(p) * 1.6) + .45 * (noise(p * 5.7) - .5);
    return smoothstep(.18, .72,
                      rough + .28 * saturate(depth * 2) + .55 * (noise(p * .41) - .5) +
                          clamp(2 * bowl, -.4, .4) - .36 * slope);
}

// Thin soil on convex ground leaves connected strips of exposed gravel.
float bareStrip(float2 p, float soil) {
    float axis = noise(turn(p) * float2(.026, .092) + .23 * noise(p * .19));
    return (1 - smoothstep(.011, .057, abs(axis - .48))) * (1 - smoothstep(.06, .48, soil));
}
