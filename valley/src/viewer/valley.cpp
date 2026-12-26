#include "valley.h"

Valley::Valley(Device &device) : g(device), z(L * L) {
    blendSnow = g.shader<ID3D11ComputeShader>("blendSnow");
    floodReaches = g.shader<ID3D11ComputeShader>("floodReaches");
    castShade = g.shader<ID3D11ComputeShader>("castShade");
    growPlants = g.shader<ID3D11ComputeShader>("growPlants");

    // ground: soil depth, rock weakness. debris: rubble, stream margin, stone size, fresh fan.
    vector<uint> rock(L * L), debris(L * L);
    ifstream f;
    openLand(f, "cliffs.bin");
    eachRow(f, [&](int y, const vector<Cell> &row) {
        for (int x = 0; x < L; x++) {
            auto a = row[x];
            int i = y * L + x;
            z[i] = a.h;
            rock[i] = uint(min(1.f, a.soil * a.soil * .001f) * 255 + .5f) | (a.weak << 8);
            debris[i] = uint(min(1.f, sqrtf(a.rubble * .005f)) * 255 + .5f);
        }
    });
    auto fans = readAll<uint8_t>("apron.bin"), stones = readAll<uint8_t>("bedsize.bin");
    auto stream = readStream("stream.bin");
    require(fans.size() == L * L && stones.size() == stream.size(), "grids from different runs");
    vector<uint> water(L * L); // depth in 16 bits, then velocity east and north
    auto velocity = [](int mm) { return uint(clamp(int(round(mm * .032)), -128, 127)) & 255u; };
    for (size_t j = 0; j < stream.size(); j++) {
        auto a = stream[j];
        int i = a.x + a.y * L;
        water[i] = uint(round(a.depth * 8.192)) | velocity(a.east) << 16 | velocity(a.north) << 24;
        uint margin = uint(255 * min(1., sqrt(a.depth / 65.)));
        debris[i] |= margin << 8 | ((stones[j] * margin + 127) / 255) << 16;
    }
    for (int i = 0; i < L * L; i++) debris[i] |= uint(fans[i]) << 24;

    gravel = texture(DXGI_FORMAT_R32G32B32A32_FLOAT, readAll<V>("gravel.bin").data(), 256, 16);
    travel = texture(FLOAT, readAll<float>("travel.bin").data(), 256);
    bank = texture(RGBA, readAll<uint>("bank.bin").data(), 256);
    flow = texture(RGBA, water.data(), L, 4, true);
    snow = texture(FLOAT, nullptr, 2048);
    winter.open("winter.bin", ios::binary);
    for (int j = 0; j < SEASONS; j++) {
        winter.seekg(j * (8 + 2048ll * 2048 * 4));
        winter.read((char *)&discharge[j], 8);
    }
    require(bool(winter), "cannot read winter.bin");
    setSeason(14);
    loadStorm(water);
    breakFaces(z, rock, debris, water);

    Forest forest(z, rock, debris, water);
    trees = move(forest.trees);
    const uint count = uint(trees.size());
    crowns = g.buf(256 * 25, 4, crownTable().data());
    potential = texture(RGBA, forest.field.data());
    soil = texture(RGBA, rock.data());
    shade = g.buf(L * L, 4);
    live = g.buf(count, 8);
    stems = g.buf(count, 4);
    nearStems = g.buf(count, 4);
    deadStems = g.buf(count, 8);
    plants = texture(DXGI_FORMAT_R16G16B16A16_FLOAT, nullptr);
    ground = texture(RGBA, nullptr);
    height = texture(FLOAT, z.data());
    cover = texture(RGBA, debris.data());
    setYear(100);
}

Field Valley::texture(DXGI_FORMAT format, const void *data, uint size, uint stride, bool writable) {
    ComPtr<ID3D11Texture2D> t;
    Field b;
    D3D11_TEXTURE2D_DESC d{};
    d.Width = d.Height = size;
    d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
    d.Format = format;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (!data || writable) d.BindFlags |= D3D11_BIND_UNORDERED_ACCESS;
    D3D11_SUBRESOURCE_DATA init{data, size * stride, 0};
    DX(g.d->CreateTexture2D(&d, data ? &init : nullptr, &t));
    if (!data || writable) DX(g.d->CreateUnorderedAccessView(t.Get(), nullptr, &b.uav));
    b.res = t;
    DX(g.d->CreateShaderResourceView(t.Get(), nullptr, &b.srv));
    return b;
}

void Valley::run(ComPtr<ID3D11ComputeShader> &shader, V args, uint x, uint y, Field &out, uint slot,
                 initializer_list<Field *> in, uint first) {
    g.bind();
    g.constants(args);
    for (auto f : in) g.c->CSSetShaderResources(first++, 1, f->srv.GetAddressOf());
    g.c->CSSetUnorderedAccessViews(slot, 1, out.uav.GetAddressOf(), nullptr);
    g.dispatch(shader.Get(), x, y);
    g.cleanCS();
}

template <class T> void Valley::send(Field &f, const vector<T> &data) {
    if (data.empty()) return;
    D3D11_BOX box{0, 0, 0, uint(sizeof(T) * data.size()), 1, 1};
    g.c->UpdateSubresource(f.res.Get(), 0, &box, data.data(), 0, 0);
}

void Valley::setYear(float t) {
    if (year == t) return;
    vector<array<uint, 2>> fallen, heights;
    standing.clear();
    for (auto &tree : trees) {
        if (t >= tree.death) { // dead wood lies for 36 years
            uint last = uint(tree.limit -
                             (tree.limit - 2) * powf(1 - tree.rate, float(tree.death - tree.birth)) + .5f);
            if (t - tree.death < 36) fallen.push_back({tree.cell, last + 256 * uint(t - tree.death)});
        } else if (float h = tree.height(t); h > 0) {
            standing.push_back(tree.cell);
            heights.push_back({tree.cell, uint(round(h * 257))});
        }
    }
    dead = uint(fallen.size());
    send(live, heights);
    send(stems, standing);
    send(deadStems, fallen);
    UINT zero[4] = {};
    g.c->ClearUnorderedAccessViewUint(shade.uav.Get(), zero);
    const uint count = uint(standing.size());
    if (count)
        run(castShade, V(float(count), 0, 0, 0), (count + 127) / 128, 1, shade, 2, {&live, &crowns}, 3);
    g.c->CSSetUnorderedAccessViews(4, 1, ground.uav.GetAddressOf(), nullptr);
    run(growPlants, V(t, 0, 0, 0), 256, 256, plants, 3, {&potential, &soil, &shade}, 5);
    year = t;
}

// Channels that only run in the storm. The solved stream is scaled instead.
void Valley::loadStorm(const vector<uint> &water) {
    ifstream f("storm.bin", ios::binary);
    f.read((char *)&stormRate, 8);
    vector<Reach> all((filesystem::file_size("storm.bin") - 8) / sizeof(Reach));
    f.read((char *)all.data(), all.size() * sizeof(Reach));
    require(f && stormRate > 0, "cannot read storm.bin");
    erase_if(all, [&](Reach r) { return water[r.cell] != 0; });
    reachCount = uint(all.size());
    reaches = g.buf(reachCount, sizeof(Reach), all.data());
}

void Valley::setStorm(float h) {
    if (storm != h || stormSeason != season) {
        double response = (1 - exp(-.5 * min(h, 3.f))) * exp(-.5 * max(0.f, h - 3));
        runoff = stormRate * response;
        double ratio = 1 + runoff / base;
        // A channel of fixed width with Manning friction: depth grows as Q^0.6, speed as Q^0.4.
        stormDepth = pow(ratio, .6);
        stormSpeed = pow(ratio, .4);
        if (h || storm > 0)
            run(floodReaches,
                V(float(response), float(seasonDepth * stormDepth), float(seasonSpeed * stormSpeed),
                  float(reachCount)),
                (reachCount + 127) / 128, 1, flow, 1, {&reaches}, 2);
        storm = h;
        stormSeason = season;
    }
    depthScale = float(seasonDepth * stormDepth);
    speedScale = float(seasonSpeed * stormSpeed);
}

void Valley::setSeason(float t) {
    if (t == season) return;
    const size_t cells = 2048 * 2048;
    int i = min(SEASONS - 1, int(t));
    float f = t - i;
    for (int j = i; j <= i + 1; j++) {
        int slot = j % 2, frame = j % SEASONS;
        if (loaded[slot] == frame) continue;
        vector<float> data(cells);
        winter.seekg(frame * (8ll + cells * 4) + 8);
        winter.read((char *)data.data(), cells * 4);
        require(bool(winter), "short winter.bin");
        if (!snowFrames[slot].res)
            snowFrames[slot] = texture(FLOAT, data.data(), 2048);
        else
            g.c->UpdateSubresource(snowFrames[slot].res.Get(), 0, nullptr, data.data(), 8192, 0);
        loaded[slot] = frame;
    }
    run(blendSnow, V(f, 0, 0, 0), 128, 128, snow, 0, {&snowFrames[i % 2], &snowFrames[1 - i % 2]}, 0);
    melt = lerp(discharge[i], discharge[(i + 1) % SEASONS], double(f));
    base = melt + .08; // a little ground water keeps the stream alive in winter
    double ratio = base / (discharge[14] + .08);
    seasonDepth = pow(ratio, .6);
    seasonSpeed = pow(ratio, .4);
    season = t;
}

float Valley::heightAt(float x, float y) const {
    x -= .5f;
    y -= .5f;
    int i = int(y) * L + int(x);
    return lerp(lerp(z[i], z[i + 1], x - int(x)), lerp(z[i + L], z[i + L + 1], x - int(x)), y - int(y));
}
