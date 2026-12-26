#include "cliffs.h"

static constexpr int SHADOW = 4096;

Cliffs::Cliffs(Valley &valley, V sun) {
    Device &g = valley.g;
    vs = g.shader<ID3D11VertexShader>("cliffsVS");
    ps = g.shader<ID3D11PixelShader>("cliffsPS");
    vector<XMFLOAT3> points;
    vector<Face> common, farRock, nearRock;
    vector<float> depth(SHADOW * SHADOW);
    // Depth along the sun's direction on a plane facing west. cliffPS uses the same projection.
    auto project = [&](XMFLOAT3 a) {
        return XMFLOAT3((a.y - (a.x - 2048) * sun.y / sun.x + 1400) * .55f,
                        (a.z - (a.x - 2048) * sun.z / sun.x + 1600) * .55f, a.x);
    };
    auto cast = [&](XMFLOAT3 p, XMFLOAT3 q, XMFLOAT3 r) {
        auto a = project(p), b = project(q), c = project(r);
        float u = b.x - a.x, v = b.y - a.y, w = c.x - a.x, t = c.y - a.y, det = u * t - v * w;
        if (abs(det) < 1e-5) return;
        const float last = SHADOW - 1;
        for (int y = max(0, int(min({a.y, b.y, c.y}))); y <= min(last, max({a.y, b.y, c.y})); y++)
            for (int x = max(0, int(min({a.x, b.x, c.x}))); x <= min(last, max({a.x, b.x, c.x})); x++) {
                float dx = x + .5f - a.x, dy = y + .5f - a.y, i = (dx * t - dy * w) / det,
                      j = (dy * u - dx * v) / det;
                if (i < 0 || j < 0 || i + j > 1) continue;
                auto &d = depth[y * SHADOW + x];
                d = max(d, 1024.f + a.z + i * (b.z - a.z) + j * (c.z - a.z));
            }
    };

    ifstream file("blocks.bin", ios::binary);
    require(bool(file), "cannot read blocks.bin");
    uint count;
    while (file.read((char *)&count, 4)) {
        float tint;
        uint8_t size;
        XMFLOAT3 p[96];
        uint8_t id[3 * 192];
        file.read((char *)&tint, 4).read((char *)&size, 1);
        require(file && size >= 4 && size <= 96 && count <= 2u * size - 4, "bad rock piece");
        file.read((char *)p, size * sizeof(*p)).read((char *)id, 3 * count);
        require(bool(file), "short blocks.bin");
        auto middle = XMVectorZero();
        for (int j = 0; j < size; j++) middle += XMLoadFloat3(p + j) / float(size);
        const bool shoulder =
            tint > 0 && hypotf(XMVectorGetX(middle) - 2890, XMVectorGetY(middle) - 1560) < 205;
        const uint base = uint(points.size());
        points.insert(points.end(), p, p + size);
        for (uint k = 0; k < count; k++) {
            uint a = id[3 * k], b = id[3 * k + 1], c = id[3 * k + 2];
            require(max({a, b, c}) < size, "bad rock triangle");
            auto A = XMLoadFloat3(p + a),
                 normal = XMVector3Cross(XMLoadFloat3(p + b) - A, XMLoadFloat3(p + c) - A);
            const bool flip = XMVectorGetX(XMVector3Dot(normal, A - middle)) < 0;
            (shoulder ? farRock : common).push_back({base, a | b << 8 | c << 16 | uint(flip) << 24, tint});
            if (!shoulder) cast(p[a], p[b], p[c]);
        }
    }

    constexpr uint S = 481;
    auto grid = readAll<V>("shoulder.bin");
    require(grid.size() == S * S && !farRock.empty() && !common.empty(), "bad rock files");
    const uint base = uint(points.size());
    for (auto p : grid) points.emplace_back(p.x, p.y, p.z);
    auto triangle = [&](uint a, uint b, uint c) { // the top bit marks ten bit offsets from the first corner
        nearRock.push_back(
            {base + a, 0x80000000u | (b - a) | (c - a) << 10, (grid[a].w + grid[b].w + grid[c].w) / 3});
    };
    for (uint y = 0; y < S - 1; y++)
        for (uint x = 0; x < S - 1; x++) {
            uint i = y * S + x, e = i + 1, n = i + S, ne = n + 1;
            if (abs(grid[i].z - grid[ne].z) < abs(grid[e].z - grid[n].z))
                triangle(i, e, ne), triangle(i, ne, n);
            else
                triangle(i, e, n), triangle(e, ne, n);
        }
    auto castAll = [&](const vector<Face> &part) {
        for (auto f : part) {
            uint k = f.corners;
            bool wide = k >> 31;
            uint a = wide ? 0 : k & 255, b = wide ? k & 1023 : k >> 8 & 255,
                 c = wide ? k >> 10 & 1023 : k >> 16 & 255;
            cast(points[f.base + a], points[f.base + b], points[f.base + c]);
        }
    };
    auto before = depth;
    castAll(nearRock);
    nearShadow = valley.texture(Valley::FLOAT, depth.data(), SHADOW);
    depth.swap(before);
    castAll(farRock);
    farShadow = valley.texture(Valley::FLOAT, depth.data(), SHADOW);

    const uint sizes[] = {uint(common.size()), uint(farRock.size()), uint(nearRock.size())};
    common.insert(common.end(), farRock.begin(), farRock.end());
    common.insert(common.end(), nearRock.begin(), nearRock.end());
    corners = g.buf(uint(points.size()), sizeof(XMFLOAT3), points.data());
    faces = g.buf(uint(common.size()), sizeof(Face), common.data());
    cout << "rock triangles " << common.size() << ", MiB "
         << (points.size() * sizeof(XMFLOAT3) + common.size() * sizeof(Face)) / 1048576 << endl;
    uint start = 0;
    vector<Slice> *parts[] = {&shared, &farPart, &nearPart};
    for (int k = 0; k < 3; k++)
        for (uint left = sizes[k]; left;) {
            uint n = min(left, 4000000u);
            D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
            desc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
            desc.Buffer.FirstElement = start;
            desc.Buffer.NumElements = n;
            Slice slice{nullptr, n};
            DX(g.d->CreateShaderResourceView(faces.res.Get(), &desc, &slice.view));
            parts[k]->push_back(slice);
            start += n;
            left -= n;
        }
}

void Cliffs::draw(ID3D11DeviceContext *c, bool nearShoulder) {
    c->VSSetShader(vs.Get(), nullptr, 0);
    c->PSSetShader(ps.Get(), nullptr, 0);
    c->VSSetShaderResources(9, 1, corners.srv.GetAddressOf());
    c->PSSetShaderResources(9, 1, (nearShoulder ? nearShadow : farShadow).srv.GetAddressOf());
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    for (auto parts : {&shared, nearShoulder ? &nearPart : &farPart})
        for (auto &part : *parts) {
            c->VSSetShaderResources(10, 1, part.view.GetAddressOf());
            c->Draw(3 * part.triangles, 0);
        }
}
