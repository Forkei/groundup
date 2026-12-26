// Everything the shaders read about the valley, and how it changes with the years, the season and
// the storm.
#pragma once
#include "../gpu.h"
#include "forest.h"
#include "relief.h"

struct Constants { // cbuffer Frame in common.hlsli
    V eye, forward, right, up, sun, clock, view, flags;
};

struct Valley {
    static constexpr int L = SIDE;
    static constexpr auto RGBA = DXGI_FORMAT_R8G8B8A8_UNORM;
    static constexpr auto FLOAT = DXGI_FORMAT_R32_FLOAT;
    static constexpr int SEASONS = 15; // snow frames, one every 15 days from 30 November

    Device &g;
    vector<float> z;
    Field height, ground, cover, plants, flow, snow, gravel, bank, travel; // textures
    Field stems, nearStems, deadStems;                                     // buffers of cells
    vector<uint> standing;                                                 // cell of each live tree
    uint dead = 0;
    double melt = 0, runoff = 0; // river flow in m3/s from snow and from the storm
    float depthScale = 1, speedScale = 1;

    explicit Valley(Device &device);
    void setYear(float year);     // 0 to 100
    void setSeason(float season); // 0 to 15, in frames of 15 days. 15 is November again.
    void setStorm(float hours);   // 0 to 18, the rain lasts three hours

    float heightAt(float x, float y) const;
    Field texture(DXGI_FORMAT format, const void *data, uint size = L, uint stride = 4,
                  bool writable = false);

private:
    struct Reach {
        int cell;
        float flow, dx, dy;
    };
    vector<Tree> trees;
    Field crowns, potential, soil, shade, live, reaches;
    array<Field, 2> snowFrames;
    int loaded[2] = {-1, -1};
    ifstream winter;
    array<double, SEASONS> discharge{};
    double stormRate = 0, base = 0, stormDepth = 1, stormSpeed = 1, seasonDepth = 1, seasonSpeed = 1;
    uint reachCount = 0;
    float year = -1, season = -1, storm = -1, stormSeason = -1;
    ComPtr<ID3D11ComputeShader> blendSnow, floodReaches, castShade, growPlants;

    void loadStorm(const vector<uint> &water);
    void run(ComPtr<ID3D11ComputeShader> &shader, V args, uint x, uint y, Field &out, uint slot,
             initializer_list<Field *> in, uint first);
    template <class T> void send(Field &f, const vector<T> &data);
};
