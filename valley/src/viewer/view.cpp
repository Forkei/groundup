#include "view.h"
#include <wincodec.h>

static constexpr float FIELD = .476976f; // tangent of half of 51 degrees

V sunlight(float hour) {
    // 46.7 degrees north with the sun 10 degrees above the equator, all year.
    const float latitude = 46.7f * pi / 180, declination = 10.f * pi / 180, a = (hour - 12) * pi / 12;
    return {-cosf(declination) * sinf(a),
            cosf(latitude) * sinf(declination) - sinf(latitude) * cosf(declination) * cosf(a),
            sinf(latitude) * sinf(declination) + cosf(latitude) * cosf(declination) * cosf(a), 0};
}

void Camera::keepAbove(const Valley &s) {
    tilt = clamp(tilt, -1.56f, 1.51f);
    x = clamp(x, 2.f, 4094.f);
    y = clamp(y, 2.f, 4094.f);
    z = clamp(z, s.heightAt(x, y) + 1.65f, 5000.f);
}

void View::Program::load(Device &g, const string &name) {
    vs = g.shader<ID3D11VertexShader>(name + "VS");
    ps = g.shader<ID3D11PixelShader>(name + "PS");
}
void View::Program::bind(ID3D11DeviceContext *c) {
    c->VSSetShader(vs.Get(), nullptr, 0);
    c->PSSetShader(ps.Get(), nullptr, 0);
}

View::View(Valley &valley, HWND window, uint w, uint h)
    : width(w), height(h), g(valley.g), s(valley), cliffs(valley, sunlight(9.6f)) {
    const V sun = sunlight(9.6f); // the cliffs' own shadow map is made once, for this hour
    k.flags = {sun.y / sun.x, sun.z / sun.x, 1, 1};
    sky.load(g, "sky");
    terrain.load(g, "terrain");
    stones.load(g, "stones");
    trees.load(g, "trees");
    boughs.load(g, "boughs");
    herbs.load(g, "herbs");
    deadwood.load(g, "deadwood");
    rain.load(g, "rain");
    makeGround();
    makeStones();
    makeTargets(window);

    D3D11_RASTERIZER_DESC r{};
    r.FillMode = D3D11_FILL_SOLID;
    r.CullMode = D3D11_CULL_NONE;
    r.DepthClipEnable = r.MultisampleEnable = TRUE;
    DX(g.d->CreateRasterizerState(&r, &raster));
    D3D11_DEPTH_STENCIL_DESC z{};
    z.DepthEnable = TRUE;
    z.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    z.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    DX(g.d->CreateDepthStencilState(&z, &solid));
    z.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    DX(g.d->CreateDepthStencilState(&z, &readOnly));
    D3D11_BLEND_DESC b{};
    auto &t = b.RenderTarget[0];
    t.BlendEnable = TRUE;
    t.SrcBlend = D3D11_BLEND_SRC_ALPHA;
    t.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    t.SrcBlendAlpha = D3D11_BLEND_ONE;
    t.DestBlendAlpha = D3D11_BLEND_ZERO;
    t.BlendOp = t.BlendOpAlpha = D3D11_BLEND_OP_ADD;
    t.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    DX(g.d->CreateBlendState(&b, &blend));
}

static ComPtr<ID3D11Buffer> indexBuffer(Device &g, const vector<uint> &data) {
    ComPtr<ID3D11Buffer> out;
    D3D11_BUFFER_DESC b{};
    b.ByteWidth = uint(data.size() * 4);
    b.Usage = D3D11_USAGE_IMMUTABLE;
    b.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA init{data.data(), 0, 0};
    DX(g.d->CreateBuffer(&b, &init, &out));
    return out;
}

// Eight nested square grids around the eye, from 12.5 cm to 8 m between vertices, in tiles that can
// be left out when they are off screen. Index: 11 bits x, 11 bits y, level. terrainVS places them.
void View::makeGround() {
    vector<uint> strip;
    for (int level = 0; level < 8; level++) {
        const int ring = level < 4 ? 512 : 1024, side = 64;
        const float step = ldexpf(1.f, level - 3 - (level >= 4));
        auto inner = [&](int a) { return a >= ring / 4 && a < 3 * ring / 4; };
        for (int y0 = 0; y0 < ring; y0 += side)
            for (int x0 = 0; x0 < ring; x0 += side) {
                if (level && inner(x0) && inner(y0)) continue;
                const uint start = uint(strip.size());
                for (int j = y0; j < y0 + side; j++) {
                    for (int i = x0; i <= x0 + side; i++)
                        for (int y = j; y <= j + 1; y++) {
                            // Odd vertices on the rim fold onto the coarser grid. Levels 3 and 4
                            // both have one metre between vertices.
                            int X = level != 3 && (y == 0 || y == ring) ? i & ~1 : i;
                            int Y = level != 3 && (i == 0 || i == ring) ? y & ~1 : y;
                            strip.push_back(X + (Y << 11) + (level << 22));
                        }
                    strip.push_back(0xffffffffu);
                }
                tiles.push_back({start, uint(strip.size()) - start, (x0 - ring / 2) * step,
                                 (y0 - ring / 2) * step, side * step});
            }
    }
    ground = indexBuffer(g, strip);
}

// A stone is five bands of quads between two poles, with 12 corners a ring or 24 for the near ones.
void View::makeStones() {
    vector<uint> faces;
    auto mesh = [&](uint corners, auto vertex) {
        for (uint band = 0; band < 5; band++)
            for (uint j = 0; j < corners; j++) {
                uint a = vertex(band, j), b = vertex(band, (j + 1) % corners);
                if (band) faces.insert(faces.end(), {a, b, a + 12});
                if (band < 4) faces.insert(faces.end(), {b, b + 12, a + 12});
            }
    };
    mesh(12,
         [](uint ring, uint j) { return 144 + 12 * ring + j; }); // stonesVS shifts these to the coarse grids
    coarse = uint(faces.size());
    mesh(24, [](uint ring, uint j) { return 12 * ring + j / 2 + 72 * (j % 2); });
    fine = uint(faces.size()) - coarse;
    stone = indexBuffer(g, faces);
}

void View::makeTargets(HWND window) {
    if (window) {
        ComPtr<IDXGIFactory2> factory;
        DX(g.adapter->GetParent(IID_PPV_ARGS(&factory)));
        DXGI_SWAP_CHAIN_DESC1 d{};
        d.Width = width;
        d.Height = height;
        d.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        d.SampleDesc.Count = 1;
        d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        d.BufferCount = 2;
        d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        DX(factory->CreateSwapChainForHwnd(g.d.Get(), window, &d, nullptr, nullptr, &swap));
        DX(factory->MakeWindowAssociation(window, DXGI_MWA_NO_ALT_ENTER));
        DX(swap->GetBuffer(0, IID_PPV_ARGS(&target)));
    }
    D3D11_TEXTURE2D_DESC d{};
    d.Width = width;
    d.Height = height;
    d.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
    d.BindFlags = D3D11_BIND_RENDER_TARGET;
    if (!window) DX(g.d->CreateTexture2D(&d, nullptr, &target));
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    DX(g.d->CreateTexture2D(&d, nullptr, &seen));
    DX(g.d->CreateShaderResourceView(seen.Get(), nullptr, &seenView));
    // Four samples per pixel, which every Direct3D 11 card supports for these formats.
    d.SampleDesc.Count = 4;
    d.BindFlags = D3D11_BIND_RENDER_TARGET;
    DX(g.d->CreateTexture2D(&d, nullptr, &samples));
    DX(g.d->CreateRenderTargetView(samples.Get(), nullptr, &colour));
    d.Format = DXGI_FORMAT_D32_FLOAT;
    d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    DX(g.d->CreateTexture2D(&d, nullptr, &depth));
    DX(g.d->CreateDepthStencilView(depth.Get(), nullptr, &dsv));
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    DX(g.d->CreateTexture2D(&d, nullptr, &seenDepth));
    D3D11_SHADER_RESOURCE_VIEW_DESC view{};
    view.Format = DXGI_FORMAT_R32_FLOAT;
    view.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DMS;
    DX(g.d->CreateShaderResourceView(seenDepth.Get(), &view, &seenDepthView));
}

void View::drawGround(const Camera &eye) {
    auto c = g.c.Get();
    c->IASetIndexBuffer(ground.Get(), DXGI_FORMAT_R32_UINT, 0);
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    terrain.bind(c);
    // The view seen from above. One unit forward moves at least this far across the ground. If the
    // view holds the vertical direction, every tile is kept.
    const float advance = cosf(eye.tilt) - k.eye.w * abs(sinf(eye.tilt)), half = k.eye.w * k.forward.w;
    const float sx = sinf(eye.yaw), sy = cosf(eye.yaw);
    const float ox = nearbyintf((eye.x - .5f) / 16) * 16 + .5f,
                oy = nearbyintf((eye.y - .5f) / 16) * 16 + .5f;
    uint first = 0, end = 0;
    auto flush = [&] {
        if (end > first) c->DrawIndexed(end - first, first, 0);
    };
    for (auto t : tiles) {
        if (advance > 0) { // the same clamp as in terrainVS
            float x0 = clamp(ox + t.x, -767.5f, 4095.5f) - eye.x,
                  x1 = clamp(ox + t.x + t.side, -767.5f, 4095.5f) - eye.x;
            float y0 = clamp(oy + t.y, .5f, 4095.5f) - eye.y,
                  y1 = clamp(oy + t.y + t.side, .5f, 4095.5f) - eye.y;
            auto outside = [&](float a, float b) {
                return max(a * x0, a * x1) + max(b * y0, b * y1) < -.125f;
            };
            if (outside(half * sx + advance * sy, half * sy - advance * sx) ||
                outside(half * sx - advance * sy, half * sy + advance * sx))
                continue;
        }
        if (t.start != end) {
            flush();
            first = t.start;
        }
        end = t.start + t.count;
    }
    flush();
}

void View::drawPlants(const Camera &eye, float above) {
    auto c = g.c.Get();
    if (s.dead) {
        deadwood.bind(c);
        c->DrawInstanced(96, s.dead, 0, 0);
    }
    if (!s.standing.empty()) { // far trees are two crossed planes
        trees.bind(c);
        c->DrawInstanced(12, uint(s.standing.size()), 0, 0);
    }
    vector<uint> close; // near trees have a trunk and 144 boughs
    for (uint i : s.standing) {
        float x = i % SIDE + .5f - eye.x, y = i / SIDE + .5f - eye.y, z = s.z[i] - eye.z;
        if (x * x + y * y + z * z < 358 * 358) close.push_back(i);
    }
    if (!close.empty()) {
        D3D11_BOX box{0, 0, 0, uint(4 * close.size()), 1, 1};
        c->UpdateSubresource(s.nearStems.res.Get(), 0, &box, close.data(), 0, 0);
        c->VSSetShaderResources(5, 1, s.nearStems.srv.GetAddressOf());
        boughs.bind(c);
        c->DrawInstanced(6 * 168, uint(close.size()), 0, 0);
    }
    if (above < 55) {
        herbs.bind(c);
        c->DrawInstanced(24, 320 * 320, 0, 0);  // clumps out to 317 m
        c->DrawInstanced(72, 320 * 320, 24, 0); // eight blades a plant out to 31 m
        c->DrawInstanced(144, 96 * 96, 96, 0);  // sixteen more within 9 m
    }
}

void View::draw(Camera eye, const Moment &m) {
    s.setYear(m.year);
    s.setSeason(m.season);
    s.setStorm(m.storm);
    const float ct = cosf(eye.tilt), st = sinf(eye.tilt), cy = cosf(eye.yaw), sy = sinf(eye.yaw);
    const float raining = float(min(1.f, m.storm) * exp(-.35 * max(0.f, m.storm - 3)));
    k.eye = {eye.x, eye.y, eye.z, FIELD};
    k.forward = {sy * ct, cy * ct, st, float(width) / height};
    k.right = {cy, -sy, 0, 0};
    k.up = {-sy * st, -cy * st, ct, 0};
    k.sun = sunlight(m.hour);
    k.clock = {m.seconds, raining, 1 + m.season, m.year > 0 ? 1.f : 0.f};
    k.view = {m.autumn, m.flakes, 0, 0};
    k.flags.z = s.depthScale;
    k.flags.w = s.speedScale;
    g.bind();
    g.constants(k);
    auto c = g.c.Get();
    const float above = eye.z - s.heightAt(eye.x, eye.y);

    // The river reflects the picture itself. A still is drawn twice, the second time with the first
    // as its reflection. The window reflects the frame before.
    for (int pass = swap ? 1 : 0; pass < 2; pass++) {
        ID3D11ShaderResourceView *reflected[] = {pass ? seenView.Get() : nullptr,
                                                 pass ? seenDepthView.Get() : nullptr};
        c->PSSetShaderResources(13, 2, reflected);
        D3D11_VIEWPORT port{0, 0, float(width), float(height), 0, 1};
        c->RSSetState(raster.Get());
        c->RSSetViewports(1, &port);
        c->OMSetRenderTargets(1, colour.GetAddressOf(), dsv.Get());
        c->OMSetDepthStencilState(solid.Get(), 0);
        c->OMSetBlendState(nullptr, nullptr, 0xffffffff);
        c->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1, 0);
        ID3D11ShaderResourceView *maps[] = {s.height.srv.Get(),
                                            s.ground.srv.Get(),
                                            s.flow.srv.Get(),
                                            s.cover.srv.Get(),
                                            m.year > 0 ? s.plants.srv.Get() : nullptr,
                                            s.stems.srv.Get(),
                                            s.snow.srv.Get(),
                                            s.deadStems.srv.Get()};
        ID3D11ShaderResourceView *banks[] = {s.bank.srv.Get(), s.gravel.srv.Get(), s.travel.srv.Get()};
        c->VSSetShaderResources(0, 8, maps);
        c->PSSetShaderResources(0, 8, maps);
        c->VSSetShaderResources(10, 3, banks);
        c->PSSetShaderResources(10, 3, banks);
        drawGround(eye);
        c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        sky.bind(c); // behind everything, so only open sky is shaded
        c->Draw(3, 0);
        cliffs.draw(c, hypotf(eye.x - 2890, eye.y - 1560) < 620);
        c->VSSetShaderResources(10, 1, banks);
        if (above < 95) {
            stones.bind(c);
            c->IASetIndexBuffer(stone.Get(), DXGI_FORMAT_R32_UINT, 0);
            c->DrawIndexedInstanced(fine, 160 * 160, coarse, 0, 0);
            c->DrawIndexedInstanced(coarse, 3 * 160 * 160, 0, 0, 0);
        }
        if (m.year > 0) drawPlants(eye, above);
        if (raining > 0 || m.flakes > 0) {
            c->OMSetDepthStencilState(readOnly.Get(), 0);
            c->OMSetBlendState(blend.Get(), nullptr, 0xffffffff);
            rain.bind(c);
            c->DrawInstanced(6, 32768, 0, 0);
        }
        ID3D11ShaderResourceView *none[16]{};
        c->VSSetShaderResources(0, 16, none);
        c->PSSetShaderResources(0, 16, none);
        c->OMSetRenderTargets(0, nullptr, nullptr);
        c->ResolveSubresource(target.Get(), 0, samples.Get(), 0, DXGI_FORMAT_B8G8R8A8_UNORM);
        if (!pass || swap) {
            c->CopyResource(seen.Get(), target.Get());
            c->CopyResource(seenDepth.Get(), depth.Get());
        }
    }
    g.sampleMemory();
}

void View::save(const wstring &path) {
    D3D11_TEXTURE2D_DESC d{};
    target->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = d.MiscFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> copy;
    DX(g.d->CreateTexture2D(&d, nullptr, &copy));
    g.c->CopyResource(copy.Get(), target.Get());
    D3D11_MAPPED_SUBRESOURCE map{};
    DX(g.c->Map(copy.Get(), 0, D3D11_MAP_READ, 0, &map));
    vector<BYTE> pixels(3 * width * height);
    for (uint y = 0; y < height; y++)
        for (uint x = 0; x < width; x++)
            memcpy(&pixels[3 * (y * width + x)], (BYTE *)map.pData + y * map.RowPitch + 4 * x, 3);
    g.c->Unmap(copy.Get(), 0);

    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICStream> stream;
    ComPtr<IWICBitmapEncoder> encoder;
    ComPtr<IWICBitmapFrameEncode> frame;
    DX(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)));
    DX(factory->CreateStream(&stream));
    DX(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE));
    DX(factory->CreateEncoder(path.ends_with(L".jpg") ? GUID_ContainerFormatJpeg : GUID_ContainerFormatPng,
                              nullptr, &encoder));
    DX(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache));
    DX(encoder->CreateNewFrame(&frame, nullptr));
    DX(frame->Initialize(nullptr));
    DX(frame->SetSize(width, height));
    WICPixelFormatGUID format = GUID_WICPixelFormat24bppBGR;
    DX(frame->SetPixelFormat(&format));
    require(format == GUID_WICPixelFormat24bppBGR, "cannot write 24 bit pictures");
    DX(frame->WritePixels(height, 3 * width, uint(pixels.size()), pixels.data()));
    DX(frame->Commit());
    DX(encoder->Commit());
}
