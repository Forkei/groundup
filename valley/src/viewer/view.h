// Draws the valley from one point of view.
#pragma once
#include "cliffs.h"

V sunlight(float hour); // direction to the sun at a local solar time

struct Camera {
    float x = 0, y = 0, z = 0, yaw = 0, tilt = 0; // metres and radians, yaw from north to east
    void keepAbove(const Valley &s);
};

// What is shown, apart from the camera.
struct Moment {
    float year = 100;  // 0 bare ground, 100 the forest after a century
    float season = 14; // in steps of 15 days from 30 November, 14 is the end of June
    float storm = 0;   // hours since the rain began
    float autumn = 0;  // days of leaf colour
    float flakes = 0;  // falling snow, 0 to 1
    float hour = 9.6f; // local solar time
    float seconds = 0; // drives water, rain and clouds
};

struct View {
    uint width = 0, height = 0;

    View(Valley &valley, HWND window, uint width, uint height);
    void draw(Camera eye, const Moment &m);
    void present() { DX(swap->Present(1, 0)); }
    void save(const wstring &path); // .png or .jpg

private:
    struct Program {
        ComPtr<ID3D11VertexShader> vs;
        ComPtr<ID3D11PixelShader> ps;
        void load(Device &g, const string &name);
        void bind(ID3D11DeviceContext *c);
    };
    struct Tile {
        uint start, count;
        float x, y, side;
    };
    Device &g;
    Valley &s;
    Cliffs cliffs;
    Constants k{};
    Program sky, terrain, stones, trees, boughs, herbs, deadwood, rain;
    vector<Tile> tiles;
    ComPtr<ID3D11Buffer> ground, stone;
    uint coarse = 0, fine = 0; // indices of the two stone meshes
    ComPtr<ID3D11Texture2D> target, depth, samples, seen, seenDepth;
    ComPtr<ID3D11ShaderResourceView> seenView, seenDepthView;
    ComPtr<ID3D11RenderTargetView> colour;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11RasterizerState> raster;
    ComPtr<ID3D11DepthStencilState> solid, readOnly;
    ComPtr<ID3D11BlendState> blend;
    ComPtr<IDXGISwapChain1> swap;

    void makeGround();
    void makeStones();
    void makeTargets(HWND window);
    void drawGround(const Camera &eye);
    void drawPlants(const Camera &eye, float above);
};
