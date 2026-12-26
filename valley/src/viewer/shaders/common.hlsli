// Shared by every program of the viewer. One scene unit is one metre: x east, y north, z up.
cbuffer Frame : register(b0) {
    float4 Eye;     // w: tangent of half the vertical field of view
    float4 Forward; // w: width / height
    float4 Right;
    float4 Up;
    float4 Sun;   // direction to the sun
    float4 Clock; // seconds, rain 0..1, one plus the season stage, trees shown
    float4 View;  // days of autumn, falling snow 0..1
    float4 Flags; // sun slopes of the cliff shadow map, scale of river depth, scale of river speed
}

SamplerState S : register(s0);

// "Hash without Sine" by Dave Hoskins, under the MIT licence:
//
// Copyright (c) 2014 David Hoskins.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
// NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
// OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
float hash2(float2 p) {
    float3 p3 = frac(float3(p.xyx) * float3(.1031, .103, .0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float noise(float2 p) {
    float2 i = floor(p), f = frac(p);
    f = f * f * (3 - 2 * f);
    return lerp(lerp(hash2(i), hash2(i + float2(1, 0)), f.x),
                lerp(hash2(i + float2(0, 1)), hash2(i + 1), f.x), f.y);
}

float2 turn(float2 p) { return float2(.8 * p.x - .6 * p.y, .6 * p.x + .8 * p.y); }
float field(float2 p) {
    float n = noise(p) * .5;
    p = turn(p) * 2.12;
    n += noise(p) * .265;
    p = turn(p) * 2.05;
    n += noise(p) * .15;
    p = turn(p) * 2.11;
    return n + .085 * noise(p);
}

float3 display(float3 x) {
    // White-shoulder film curve in linear light, manual conversion for BGRA output.
    x = max(x * .61 - .002, 0.);
    x = (x * (2.15 * x + .093)) / (x * (2.06 * x + .71) + .163);
    return saturate(1.055 * pow(abs(x), .4166667) - .055);
}

float4 projectWorld(float3 w) {
    float3 r = w - Eye.xyz;
    float z = dot(r, Forward.xyz);
    return float4(dot(r, Right.xyz) / (Eye.w * Forward.w), dot(r, Up.xyz) / Eye.w, 1.00001 * z - .12, z);
}
