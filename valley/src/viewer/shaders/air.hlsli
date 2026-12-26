// Sky, clouds, haze and the light that reaches the ground.
#include "common.hlsli"

// Optical coefficients per km. Exponential air and aerosol, triangular ozone.
static const float3 Rair = float3(.005802, .013558, .0331);
static const float3 Oair = float3(.000650, .001881, .000085);
float aerosol() { return .023 + .076 * Clock.y; }
float3 extinction(float h) {
    return Rair * exp(-h / 8) + aerosol() * exp(-h / 1.2) + Oair * saturate(1 - abs(h - 25) / 15);
}

float3 beam(float h) {
    float o = 15 - pow(max(h - 10, 0), 2) / 30 + pow(max(h - 25, 0), 2) / 15 - pow(max(h - 40, 0), 2) / 30;
    return exp(-(8 * Rair * exp(-h / 8) + 1.2 * aerosol() * exp(-h / 1.2) + Oair * max(o, 0)) /
               max(.05, Sun.z));
}

float cloud(float2 xy, float floorCover) {
    float2 uv = (xy - float2(12, 3) * Clock.x) * .00072;
    float humidity = field(uv) + .11 * (field(turn(uv) * 5) - .5) + .28 * Clock.y;
    return smoothstep(.56, .75, humidity) * lerp(floorCover, 1, smoothstep(.05, .4, Clock.y));
}

// Follow the same advected humidity field through a layer 600 m deep.
float densityCloud(float2 xy, float z) {
    return max(0, cloud(xy + float2(96, 32) * z, 0) - .78 * abs(z * 2 - 1));
}

float shadowCloud(float3 p) {
    float2 dir = Sun.xy / max(.05, Sun.z);
    float2 q = p.xy + dir * (3250 - p.z);
    float tau = 0;
    [unroll] for (int i = 0; i < 4; i++) {
        float z = (i + .5) * .25;
        tau += densityCloud(q + dir * (600 * z), z);
    }
    return .16 + .84 * exp(-tau / max(.15, Sun.z));
}

float3 scatter(float h, float mu) {
    float3 r = Rair * exp(-h / 8);
    float m = .91 * aerosol() * exp(-h / 1.2);
    float pr = .0596831 * (1 + mu * mu);
    float pm = .0795775 * (1 - .76 * .76) * pow(max(.05, 1 + .76 * .76 - 1.52 * mu), -1.5);
    float3 solar = beam(h);
    // Two hemispheres estimate the isotropic return probability of another scatter.
    float3 up = 8 * r + 1.2 * m;
    float3 down = max(0, 8 * Rair + 1.2 * .91 * aerosol() - up);
    float3 f = 1 - .5 * (exp(-2 * up) + exp(-2 * down));
    return 6.4 * solar * (r * pr + m * pm + (r + m) * .0795775 * f / (1 - f));
}

static const float3 mistLight = float3(.205, .325, .54);
float valleyMist(float h) { return .103 * exp((1.6 - h) / 1.65); }
// Optical depth through an exponential layer along a straight segment.
// dh and range in km. Use the midpoint limit near horizontal.
float mistDepth(float h0, float dh, float rangeKm) {
    float x = dh / 1.65;
    return rangeKm * valleyMist(h0) * (abs(x) < .01 ? 1 - .5 * x + x * x / 6 : (1 - exp(-x)) / x);
}

float3 skyLayer(float3 ray, float spread) {
    float u = max(.001, ray.z), mu = clamp(dot(ray, Sun.xyz), -1, 1);
    float h0 = Eye.z * .001;
    float end = 142 / (sqrt(u * u + 142 / 6371) + u);
    float3 T = 1, L = 0;
    [loop] for (int i = 0; i < 16; i++) {
        float t = end * (i * i + i + .5) / 256, ds = end * (2 * i + 1) / 256;
        float h = h0 + u * t + t * t * (1 - u * u) / 12742;
        float3 k = extinction(h), a = exp(-k * ds);
        L += T * (1 - a) * scatter(h, mu) / max(k, 1e-8);
        T *= a;
    }
    // Diffuse return from the bright lower hemisphere, strongest near the horizon.
    L += float3(.069, .103, .15) * (1 - .68 * u);
    L += T * 250 * smoothstep(.999976, .999991, mu);
    if (ray.z > .02 && h0 < 3.85) {
        float t0 = max(0, (3250 - Eye.z) / u), t1 = (3850 - Eye.z) / u;
        float tr = 1;
        float3 sum = 0;
        float jitter = hash2(floor(ray.xy * 4096));
        [loop] for (int j = 0; j < 20; j++) {
            float3 q = Eye.xyz + ray * lerp(t0, t1, (j + jitter) / 20);
            float z = (q.z - 3250) / 600;
            float rho = densityCloud(q.xy, z);
            if (rho > 0) {
                float a = 1 - exp(-rho * (t1 - t0) / 3000);
                float dz = (1 - z) * .5;
                float2 stepSun = 600 * dz * Sun.xy / max(.05, Sun.z);
                float tau = densityCloud(q.xy + .5 * stepSun, z + .5 * dz) +
                            densityCloud(q.xy + 1.5 * stepSun, z + 1.5 * dz);
                float lit = exp(-tau * dz * 4 / max(.05, Sun.z));
                sum += tr * a * (float3(.28, .35, .47) + float3(1, .97, .91) * (1.55 * lit + .35 * z));
                tr *= 1 - a;
            }
        }
        // Angular spread projected onto the cloud deck grows rapidly at grazing incidence.
        // Approximate unresolved cover by a storm-dependent mean beyond a 180 m patch.
        float footprint = spread * (t0 + t1) * .5 / u;
        float resolved = 1 / (1 + pow(footprint / 180, 2));
        float3 meanLight = lerp(L, float3(.63, .69, .78), .18 + .48 * Clock.y);
        L = lerp(L, lerp(meanLight, sum + tr * L, resolved), smoothstep(.02, .16, u));
    }
    // Distant lower cloud bank outside the modelled valley. Sample the
    // same moving humidity beyond the ridge even below the horizontal.
    float3 dir = ray / max(length(ray.xy), .01);
    float3 bank = 0;
    float trans = 1;
    // Residual moisture beyond the watershed even on a dry morning.
    // Sample in horizontal metres. Downward rays can see the bank from above.
    [loop] for (int j = 0; j < 32; j++) {
        float3 q = Eye.xyz + dir * (5250 + 100 * j);
        float z = (q.z - 1420) / 1280;
        if (z <= 0 || z >= 1) continue;
        float rho = max(0, cloud(q.xy + float2(96, 32) * z, .63) - .78 * abs(z * 2 - 1));
        float a = 1 - exp(-rho * .43);
        float shade = saturate(.17 + .85 * z - .27 * rho);
        bank += trans * a * lerp(float3(.29, .38, .50), float3(1, .93, .84), shade);
        trans *= 1 - a;
    }
    L = lerp(L, bank + trans * L, .83 * (1 - smoothstep(.005, .09, spread)));
    float tauMist = mistDepth(h0, 8.4 * max(-.19, ray.z), 8.4);
    return lerp(mistLight, L, exp(-tauMist));
}

float3 sky(float3 ray) { return skyLayer(ray, 0); }
// In-valley extinction and airlight.
float3 aerial(float3 col, float3 p, float3 ray, float d) {
    float h = .0005 * (Eye.z + p.z);
    float3 k = extinction(h), T = exp(-k * d * .001);
    // Additional valley haze, strongest at low elevation.
    float mist = (.081 + .94 * Clock.y * Clock.y) * exp((1.6 - h) / 1.25);
    // Wind advects dense rain shafts across the line of sight.
    float2 shaft = (Eye.xy + ray.xy * min(110, d * .65) - Clock.x * float2(5, 1.3));
    float curtain = smoothstep(.22, .8, noise(shaft * .036) + .31 * (noise(shaft * .19) - .5));
    mist += Clock.y * (1.9 + 6 * curtain) * exp(-max(0, h - 1.28) * 5);
    float3 V = exp(-mist * d * .001);
    return V * (T * col + (1 - T) * scatter(h, clamp(dot(ray, Sun.xyz), -1, 1)) / k) +
           (1 - V) * lerp(float3(.185, .28, .44), float3(.26, .32, .38), Clock.y);
}
