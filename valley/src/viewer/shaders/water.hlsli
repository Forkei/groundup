// The river: ripples, reflections, the bed seen through the water, silt and foam.
Texture2D<float4> SceneRGB : register(t13);
Texture2DMS<float, 4> SceneZ : register(t14);
// Invert display() before combining the return with transmitted bed light.
float3 sceneLinear(float3 rgb) {
    float3 y = pow((rgb + .055) / 1.055, 2.4);
    float3 a = 2.15 - 2.06 * y, b = .093 - .71 * y;
    return ((sqrt(b * b + .652 * a * y) - b) / (2 * a) + .002) / .61;
}

float3 mirrorScene(float3 start, float3 dir, float limit, float3 fallback) {
    uint w, h;
    SceneRGB.GetDimensions(w, h);
    float3 result = fallback;
    bool done = w == 0 || dir.z < .002;
    float3 origin = start - Eye.xyz;
    float last = 0;
    // Find the first front-to-back crossing, then reject depth discontinuities.
    [loop] for (float t = .09; t < limit && !done; t = t * 1.105 + .055) {
        float lo = last, hi = t;
        [loop] for (int j = 0; j < 7; j++) {
            float dist = j == 0 ? t : .5 * (lo + hi);
            float3 r = origin + dir * dist;
            float z = dot(r, Forward.xyz);
            float2 uv =
                .5 + .5 * float2(dot(r, Right.xyz) / Forward.w, -dot(r, Up.xyz)) / (Eye.w * max(.001, z));
            if (z < .12 || any(uv <= 0) || any(uv >= 1)) {
                done = true;
                break;
            }
            int2 pixel = int2(uv * float2(w, h));
            float depth = .12 / (1.00001 - SceneZ.Load(pixel, 0));
            if (depth > z) {
                lo = dist;
                if (j == 0) break;
            } else {
                hi = dist;
                if (j == 6 && z - depth < .035 + .008 * z && dist * dir.z > .018) {
                    float2 border = min(uv, 1 - uv);
                    float confidence = smoothstep(0, .025, min(border.x, border.y));
                    result = lerp(fallback, sceneLinear(SceneRGB.Load(int3(pixel, 0)).rgb), confidence);
                    done = true;
                }
            }
            if (j == 5) {
                // Recheck the bracket's back end at the final iteration.
                lo = hi;
            }
        }
        last = t;
    }
    return result;
}

// The river over a bed of colour col and normal n. Depth e in metres, current in m/s. wake and
// obstruction come from the stones around p. footprint is the size of a pixel on the water.
float3 shadeWater(float3 p, float3 ray, float d, float3 n, float3 col, float visibility, float2 vel, float e,
                  float footprint, float wake, float obstruction) {
    float speed = length(vel);
    float phase = frac(Clock.x * .65);
    float2 st = (p.xy - vel * phase) * 3;
    float2 rip = float2(field(st), field(turn(st) * 1.6)) - .5;
    st = (p.xy - vel * frac(phase + .5)) * 3;
    rip = lerp(rip, float2(field(st), field(turn(st) * 1.6)) - .5, abs(2 * phase - 1));
    // Cross-fade the fine waves at the same phase wrap as the larger ripples.
    float2 uv0 = (p.xy - vel * phase) * 9, uv1 = st * 3;
    float2 detail = lerp(gravelSlope(uv0), gravelSlope(uv1), abs(2 * phase - 1));
    float rough = saturate(.17 + .52 * speed + .36 * obstruction);
    // At grazing incidence troughs are hidden by crests. Fold slopes
    // reflecting below the mean surface toward the visible side.
    float detailWeight = 1 - smoothstep(.015, .075, footprint);
    float rippleWeight = 1 - smoothstep(.04, .27, footprint);
    float2 axis = vel / max(.001, speed);
    float cycle = frac(Clock.x * .23);
    float drift = 13 * min(.24, .22 * speed) / .23;
    float streak = 0;
    [branch] if (speed > .012 && footprint < .11) {
        float strip = lerp(currentStrip(p.xy, axis, cycle * drift),
                           currentStrip(p.xy, axis, frac(cycle + .5) * drift), abs(2 * cycle - 1));
        streak = smoothstep(.53, .69, strip) * smoothstep(.012, .085, speed) * smoothstep(.012, .07, e) *
                 (1 - smoothstep(.025, .11, footprint));
    }
    // Keep longer waves when short facets fall below a pixel.
    // Rotate the gradient back from the noise lattice into world space.
    float2 wave = lerp(gravelSlope(turn(uv0 * .12)), gravelSlope(turn(uv1 * .12)), abs(2 * phase - 1));
    wave = float2(.8 * wave.x + .6 * wave.y, .8 * wave.y - .6 * wave.x);
    float2 slope = (.68 * rippleWeight * rip + .085 * detailWeight * detail +
                    .145 * wave * (1 - smoothstep(.21, .85, footprint))) *
                   (.055 + .26 * rough);
    slope += .034 * streak * float2(-axis.y, axis.x);
    float froude = speed * rsqrt(9.81 * max(.015, e));
    float activeFlow = smoothstep(.10, .51, speed) * smoothstep(.005, .032, e) * rippleWeight;
    float breaking = activeFlow * smoothstep(.53, 1.24, froude);
    wake *= activeFlow * (1 - smoothstep(26, 48, d));
    // Advect short transverse crests. Keep pools and dry banks still.
    float crest = dot(wave, axis) + .65 * rip.x;
    slope += (.13 * breaking + .24 * wake) * (axis * crest + .5 * rip);
    // Rising discharge strengthens advected standing-wave texture in fast reaches.
    float surge = smoothstep(1.05, 3.2, Flags.z) * smoothstep(.22, 1.65, speed) * smoothstep(.03, .24, e);
    float lip = dot(axis, wave) + .45 * rip.y;
    slope += surge * (.16 * wave + .105 * axis * lip) * (1 - smoothstep(.18, .8, footprint));
    // Dampen wind texture in deep slow pools while retaining shoal wakes.
    // Keep the hydraulic gradient below, but suppress capillary noise
    // where slow subcritical water has no exposed obstruction.
    float agitation =
        max(max(breaking, wake), max(smoothstep(.32, .93, speed), smoothstep(.31, .82, froude)));
    slope *= lerp(.065, 1., saturate(agitation));
    slope += Clock.y * .075 * detailWeight * detail;
    // Independent impacts with an inactive interval between splashes.
    // Max centre offset + radius = .43 cells, leaving space for the rim.
    float2 cell = p.xy * 2.7;
    float2 tile = floor(cell);
    float tick = Clock.x * lerp(1.25, 2.25, hash2(tile + 53)) + hash2(tile);
    float2 eventKey = tile + floor(tick) * float2(13, 31);
    float energy = hash2(eventKey + 97);
    float2 delta = frac(cell) - .5 + .18 * (float2(hash2(eventKey + 7), hash2(eventKey + 23)) - .5);
    float life = saturate(frac(tick) / lerp(.42, .84, energy));
    float band = (length(delta) - life * lerp(.15, .34, energy)) * lerp(39, 26, energy);
    float ring = Clock.y * lerp(.38, 1.14, energy) * smoothstep(0, .14, life) * (1 - life) *
                 exp(-band * band) * (1 - smoothstep(.012, .065, footprint));
    slope += delta / max(.001, length(delta)) * ring * .48;
    // Centre ripples on the gradient of water elevation. Dry samples
    // would tilt the normal up the bank, so exclude them.
    // Fit a plane to wet free-surface samples.
    // Eliminate the intercept by centring both coordinates and heights.
    float level0 = bed(p.xy) + e;
    float weight = 1, levelSum = 0;
    float2 positionSum = 0, crossSum = 0;
    float3 moment = 0;
    [loop] for (int tap = 0; tap < 16; tap++) {
        float theta = (tap % 8) * .7853981634;
        float2 pos = float2(cos(theta), sin(theta)) * (tap < 8 ? .58 : 1.16);
        float depthAt = edge(p.xy + pos);
        float dh = bed(p.xy + pos) + depthAt - level0;
        float wt = smoothstep(.001, .025, depthAt) * (tap < 8 ? 1. : .34);
        weight += wt;
        positionSum += wt * pos;
        levelSum += wt * dh;
        crossSum += wt * pos * dh;
        moment += wt * float3(pos.x * pos.x, pos.x * pos.y, pos.y * pos.y);
    }
    float2 centre = positionSum / weight;
    moment -= float3(centre.x * positionSum.x, centre.x * positionSum.y, centre.y * positionSum.y);
    crossSum -= centre * levelSum;
    // Weak horizontal prior bounds the tilt across narrow threads of water.
    moment.xz += .025;
    float detM = max(.000625, moment.x * moment.z - moment.y * moment.y);
    float2 meanSlope = clamp((moment.y * crossSum.yx - moment.zx * crossSum) / detM, -.25, .25);
    float2 along = ray.xy * rsqrt(max(.0001, dot(ray.xy, ray.xy)));
    float hidden = max(0, dot(slope, along) + .48 * (ray.z + dot(ray.xy, meanSlope)));
    slope += meanSlope - 2 * hidden * along;
    float3 wn = normalize(float3(slope, 1));
    float3 ref = reflect(ray, wn);
    float fresnel = .0204 + .9796 * pow(1 - saturate(dot(-ray, wn)), 5);
    // Approximate broad cloud reflections from unresolved facets.
    float3 reflection = skyLayer(ref, .009 + .067 * rough);
    reflection = lerp(reflection, float3(.21, .32, .49), .46 * rough);
    float3 skyReturn = reflection;
    // Recover the free surface across coarse triangles spanning banks.
    // Keep the near mesh's displaced gravel at the waterline.
    float3 surface = float3(p.xy, lerp(p.z, bed(p.xy) + e, smoothstep(85, 240, d)));
    float hitRange = 0, previous = 0;

    // March against the same bed as the mesh. Shade the first hillside hit.
    [loop] for (float t = .35; t < 2600; t = t * 1.23 + .16) {
        float3 q = surface + ref * t;
        if (any(q.xy < 0) || any(q.xy > 4096)) break;
        float gapZ = q.z - bed(q.xy);
        if (gapZ < -.01 && edge(q.xy) < .002) {
            // Locate the bank between march samples before evaluating its light.
            float lo = previous, hi = t;
            [unroll] for (int bisect = 0; bisect < 5; bisect++) {
                float mid = .5 * (lo + hi);
                float3 probe = surface + ref * mid;
                if (probe.z < bed(probe.xy) - .01 && edge(probe.xy) < .002)
                    hi = mid;
                else
                    lo = mid;
            }
            q = surface + ref * hi;
            q.z = bed(q.xy);
            float2 r = float2(1, 0);
            float3 normal =
                normalize(float3(bed(q.xy - r) - bed(q.xy + r), bed(q.xy - r.yx) - bed(q.xy + r.yx), 2));
            float4 plant = Cover.SampleLevel(S, q.xy / 4096, 0);
            float3 rockTint =
                lerp(float3(.17, .16, .145), float3(.119, .132, .057), saturate(dot(plant.rgb, 1)));
            rockTint = lerp(rockTint, float3(.74, .8, .89), snowCover(q, normal.z, .5));
            hitRange = hi;
            reflection = aerial(lightTerrain(q, normal, rockTint, 1), q, ref, hi);
            // A pixel spanning many ripples sees both the bank and the sky.
            // Estimate the bank horizon above this ray beyond the first hit.
            float unresolved = smoothstep(.04, .85, footprint);
            if (unresolved > 0) {
                float clearance = 0;
                [unroll] for (int h = 0; h < 5; h++) {
                    float range = hi + max(1., hi * .25) * exp2(2. * h);
                    float3 probe = surface + ref * range;
                    if (all(probe.xy >= 0) && all(probe.xy <= 4096))
                        clearance = max(clearance, (bed(probe.xy) - probe.z) / range);
                }
                float spread = .035 + .17 * rough;
                float openSky = .5 * exp(-.5 * clearance * clearance / (spread * spread));
                reflection = lerp(reflection, skyReturn, unresolved * openSky);
            }
            break;
        }
        previous = t;
    }
    // Integrate a small angular footprint in linear light. Symmetric
    // samples avoid steering the image toward either bank. Keep the
    // centre ray's terrain fallback and limit as a local approximation.
    float reachLimit = hitRange > 0 ? min(600., hitRange * 1.12 + .25) : 600.;
    float3 returned = mirrorScene(surface, ref, reachLimit, reflection);
    [branch] if (fresnel > .045 && ref.z > .002) {
        float3 side = normalize(float3(-ref.y, ref.x, 0) + float3(1e-6, 0, 0));
        float3 vertical = cross(ref, side);
        float spreadAngle = .0018 + .006 * agitation + .002 * smoothstep(.02, .18, footprint);
        float3 sum = 0;
        [loop] for (int k = 0; k < 4; k++) {
            float3 offset = (k < 2 ? side : vertical) * ((k % 2 == 0) ? spreadAngle : -spreadAngle);
            sum += mirrorScene(surface, normalize(ref + offset), reachLimit, reflection);
        }
        returned = lerp(returned, .25 * sum, .8 * smoothstep(.045, .16, fresnel));
    }
    reflection = returned;
    // Approximate nearby protruding bar stones by flattened ellipsoids.
    // Fade before the reflected segment can leave the 3x3 neighbourhood.
    float opticalDepth = e;
    if (d < 49 && e < .32) {
        // Follow the transmitted ray only as far as the local bed.
        float3 transmitted = refract(ray, wn, 1 / 1.333);
        float bedPath = e / max(.45, -transmitted.z);
        float nearest = bedPath, coverage = 0;
        float3 flankN = 0, flankData = 0;
        float flankHeight = 0;
        float occlusion = 0;
        // Include the second instance grid used by stonesVS.
        uint count = d < 19.5 ? 18 : 9;
        [loop] for (uint k = 0; k < count; k++) {
            float cell = k < 9 ? .625 : .25;
            float2 key = floor(p.xy / cell) + float2(k % 3, (k % 9) / 3) - 1;
            float4 block;
            [branch] if (k < 9) block = barStone(key);
            else block = cobble(key);
            if (block.z <= 0) continue;
            float3 delta = float3(block.xy, bed(block.xy) + gravelRise(block.xy)) - p;
            delta.z -= block.z * burial(key);
            float3 scale = float3(1, .39 + .59 * hash2(key + 55), .31 + .62 * hash2(key + 17));
            float angle = 6.283185 * hash2(key + 132);
            float2 axis = float2(cos(angle), sin(angle)), side = float2(-axis.y, axis.x);
            // Suppress phantom silhouettes where the actual crown stays submerged.
            float3 shape = stoneProfile(key, block);
            float crownHeight = scale.z * stoneVertex(key, shape, 5, 0).z;
            float exposed = smoothstep(.04, .44, delta.z / block.z + crownHeight);
            if (exposed <= 0) continue;
            float3 r = float3(dot(ref.xy, axis), dot(ref.xy, side), ref.z);
            delta.xy = float2(dot(delta.xy, axis), dot(delta.xy, side));
            float tilt = settledTilt(key);
            delta.z -= tilt * delta.x;
            r.z -= tilt * r.x;
            r /= scale;
            delta /= scale;
            float3 tdir = float3(dot(transmitted.xy, axis), dot(transmitted.xy, side), transmitted.z);
            tdir.z -= tilt * tdir.x;
            tdir /= scale;
            // Reject segments outside a sphere enclosing all six irregular rings.
            float3 closest = delta - tdir * clamp(dot(tdir, delta) / dot(tdir, tdir), 0, nearest);
            [branch] if (dot(closest, closest) < 1.32 * 1.32 * block.z * block.z) {
                float hit = traceFlank(key, shape, -delta / block.z, tdir * nearest / block.z);
                if (hit < 1) {
                    nearest *= hit;
                    float3 normalLocal = (tdir * nearest - delta) / scale;
                    normalLocal.x -= tilt * normalLocal.z;
                    flankN = normalize(float3(axis * normalLocal.x + side * normalLocal.y, normalLocal.z));
                    flankData = float3(hash2(key + 58), block.xy);
                    flankHeight = (bedPath - nearest) * max(.45, -transmitted.z) / block.z;
                    // Lose contrast with distance below the surface and at grazing edges.
                    coverage = smoothstep(0, .012, bedPath - nearest) * exp(-9 * nearest) *
                               smoothstep(0, .36, -dot(flankN, transmitted));
                }
            }
            float travel = dot(r, delta) / dot(r, r);
            float miss = length(delta - r * max(0, travel)) / block.z;
            float mask = (1 - smoothstep(.71, 1.04, miss)) * (1 - smoothstep(.31, .62, travel));
            occlusion = max(occlusion, exposed * mask * smoothstep(0, .035, travel));
        }
        // A wet flank replaces the gravel behind it, beneath the Fresnel layer.
        float body = coverage * (1 - smoothstep(.23, .32, e));
        [branch] if (body > 0) {
            float3 atHit = p + nearest * transmitted;
            float f, fleck;
            float rockType = Mat.SampleLevel(S, flankData.yz / 4096, 0).y;
            float3 flank = stoneMaterial(atHit, flankN, flankData.x, rockType, f, fleck);
            float base = smoothstep(0, .19, flankHeight + .09 * (f - .5));
            flank = lerp(float3(.083, .068, .047), flank * (.19 + 1.16 * f + .42 * fleck), base) *
                    (.74 + .26 * base) * .24;
            col = lerp(col, lightTerrain(atHit, flankN, flank, 1), body);
        }
        opticalDepth = lerp(e, e * nearest / max(.001, bedPath), body);
        reflection = lerp(reflection, float3(.032, .030, .026), occlusion * (1 - smoothstep(.23, .32, e)));
    }
    // Use relative Manning bed stress to separate sheltered fines from washed gravel.
    // Local flow avoids pulling dry bank samples into narrow channels.
    float shear = speed * speed * pow(max(.04, e), -.333333);
    float washed = smoothstep(.025, .55, shear);
    // Shallow margins retain the exposed gravel. Dark fines settle in quiet lows.
    // Quiet pool bottoms collect fines below shallow gravel shelves.
    float depositMask = smoothstep(.13, .255, e) * (1 - washed);
    float bedMix = smoothstep(.055, .185, e);
    float3 bottom = lerp(float3(.157, .143, .119), float3(.029, .025, .019), depositMask);
    // Preserve refracted stone hits, including their contact shading.
    col = lerp(col, lightTerrain(surface, n, bottom, visibility),
               bedMix * .83 * smoothstep(.92, 1, opticalDepth / max(.001, e)));
    // Less suspended material in quiet reaches. Keep stronger red absorption.
    float3 extinctionWater =
        lerp(float3(.83, .35, .25), float3(2.4, 1.06, .87), smoothstep(.18, 1.35, speed));
    float mud = Clock.y * smoothstep(1, 2.1, Flags.z);
    extinctionWater += mud * float3(5, 7, 9);
    float3 through = exp(-extinctionWater * opticalDepth * (1.15 + rsqrt(.44 + .56 * ray.z * ray.z)));
    // Light the scattering layer through the same shadows as the bank.
    // Speed is a proxy for suspended fines.
    float3 scatterTint =
        lerp(float3(.028, .075, .078), float3(.115, .101, .075), smoothstep(.35, 1.8, speed));
    scatterTint = lerp(scatterTint, float3(.34, .17, .061), mud);
    float3 backscatter = lightTerrain(surface, normalize(float3(meanSlope, 1)), scatterTint, 1);
    float3 river = lerp(col * through + backscatter * (1 - through), reflection, fresnel);
    // Current lines already tilt wn. Keep the Fresnel weight for that normal.
    // The submerged gravel mask roughens reflections but cannot inject air.
    // Localize whitewater to exposed wakes and steep, fast crests.
    float bore = breaking * smoothstep(.88, 1.35, froude) * smoothstep(.21, .62, crest);
    float aeration = max(max(.83 * wake, .36 * bore), .69 * surge * smoothstep(.22, .62, lip) * rippleWeight);
    // Crossfade coverage, not noise values, so the patches do not vanish
    // halfway through the phase. Average unresolved flecks at distance.
    float2 foamUV = (p.xy * 9);
    float2 travelUV = vel * (9 / .65);
    float a0 = noise(turn(foamUV - travelUV * phase) * 3);
    float a1 = noise(turn(foamUV - travelUV * frac(phase + .5)) * 3);
    float flecks = lerp(smoothstep(.45, .78, a0), smoothstep(.45, .78, a1), abs(2 * phase - 1));
    float2 eddy = turn(p.xy) * 2.8;
    float streamers = noise(eddy + float2(.37, -.61) * Clock.x + noise(eddy * .36 + Clock.x * .13));
    float froth = lerp(flecks, .32, smoothstep(.012, .045, footprint)) * smoothstep(.14, .66, streamers);
    float3 white = lightTerrain(surface, float3(0, 0, 1), float3(.65, .72, .74), 1);
    river = lerp(river, white, saturate(aeration * froth + .62 * ring));
    river *= lerp(float3(.52, .66, .76), 1, smoothstep(.31, .9, Flags.z));
    // Extra optical path through disturbed, deeper water.
    river = lerp(river, backscatter, .24 * (1 - fresnel) * smoothstep(.04, .23, opticalDepth));
    river += 4 * pow(saturate(dot(ref, Sun.xyz)), 540);
    return river;
}
