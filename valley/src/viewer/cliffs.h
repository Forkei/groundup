// The rock pieces, kept in video memory as shared corners and packed triangles, and the shadow map
// they cast on each other.
#pragma once
#include "valley.h"

struct Cliffs {
    Cliffs(Valley &valley, V sun);
    void draw(ID3D11DeviceContext *c, bool nearShoulder);

private:
    struct Face {
        uint base, corners; // first corner of the piece, then three offsets and a flip bit
        float tint;
    };
    struct Slice {
        ComPtr<ID3D11ShaderResourceView> view;
        uint triangles;
    };
    // The eastern shoulder is drawn as pieces from afar and as one connected surface from close by.
    Field corners, faces, farShadow, nearShadow;
    vector<Slice> shared, farPart, nearPart;
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
};
