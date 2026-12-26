// Step 7. The June meltwater runs for a day over the 1 m bed near the channels: shallow water with
// local inertia on the graphics card. Writes depth and velocity of every wet square metre.
#include "gpu.h"
constexpr int TILES = 256; // tiles of 16 x 16 cells

struct Corridor {
    vector<int> ids;     // cell on the full grid
    vector<V> site;      // bed height, inflow m3/s, unused, open southern edge
    vector<U> links;     // east, north, west and south neighbours, itself at the edge
    vector<char> margin; // borders a tile that was left out
    double input = 0;

    Corridor() {
        ifstream f("sources.bin", ios::binary);
        char tag[4];
        int count = 0;
        f.read(tag, 4).read((char *)&count, 4);
        require(f && !memcmp(tag, "MELT", 4) && count > 0, "cannot read sources.bin");
        struct Node {
            int cell, to;
            double rate;
        };
        vector<Node> nodes(count);
        f.read((char *)nodes.data(), sizeof(Node) * nodes.size());
        require(bool(f), "short sources.bin");
        // Keep every tile within five tiles of a channel.
        vector<int> tiles(TILES * TILES, -1);
        for (auto v : nodes) {
            int x = v.cell % SIDE / 16, y = v.cell / SIDE / 16;
            for (int b = max(0, y - 5); b <= min(TILES - 1, y + 5); b++)
                for (int a = max(0, x - 5); a <= min(TILES - 1, x + 5); a++) tiles[b * TILES + a] = 0;
        }
        for (int k = 0; k < TILES * TILES; k++)
            if (tiles[k] == 0) {
                tiles[k] = int(ids.size());
                for (int i = 0; i < 256; i++)
                    ids.push_back((k / TILES * 16 + i / 16) * SIDE + k % TILES * 16 + i % 16);
            }
        auto index = [&](int x, int y) {
            if (unsigned(x) >= SIDE || unsigned(y) >= SIDE) return -1;
            int t = tiles[y / 16 * TILES + x / 16];
            return t < 0 ? -1 : t + y % 16 * 16 + x % 16;
        };
        site.resize(ids.size(), V(0, 0, 0, 0));
        margin.resize(ids.size());
        for (auto v : nodes) input += site[index(v.cell % SIDE, v.cell / SIDE)].y = float(v.rate);
        ifstream land;
        openLand(land, "land.bin");
        eachRow(land, [&](int y, const vector<Cell> &row) {
            for (int x = 0; x < SIDE; x++) {
                int i = index(x, y);
                if (i < 0) continue;
                site[i].x = row[x].h;
                site[i].w = float(y == 0);
            }
        });
        for (int i = 0; i < int(ids.size()); i++) {
            int x = ids[i] % SIDE, y = ids[i] / SIDE;
            auto link = [&](int u, int v) {
                int j = index(u, v);
                if (j < 0 && v >= 0 && v < SIDE && u >= 0 && u < SIDE) margin[i] = 1;
                return uint(j < 0 ? i : j);
            };
            uint e = link(x + 1, y), n = link(x, y + 1), w = link(x - 1, y), s = link(x, y - 1);
            links.emplace_back(e, n, w, s);
        }
        cout << ids.size() << " cells, inflow m3/s " << setprecision(10) << input << endl;
    }
};

int main() try {
    double start = now();
    Corridor r;
    Device g;
    g.bind();
    uint n = uint(r.ids.size()), groups = (n + 127) / 128;
    auto terrain = g.buf(n, 16, r.site.data()), links = g.buf(n, 16, r.links.data());
    auto a = g.buf(n), b = g.buf(n), q = g.buf(n, 8);
    UINT zero[4] = {};
    g.c->ClearUnorderedAccessViewUint(a.uav.Get(), zero);
    auto push = g.shader<ID3D11ComputeShader>("push"), balance = g.shader<ID3D11ComputeShader>("balance");
    auto staging = g.readback(16 * n);
    double exported = 0, edge = 0;
    const int end = 86400;
    for (int t = 60; t <= end; t += 60) {
        for (int k = 0; k < 600; k++) { // steps of 0.1 s
            g.constants(array{n, uint(!k)});
            ID3D11ShaderResourceView *inputs[] = {terrain.srv.Get(), links.srv.Get(), a.srv.Get()};
            g.c->CSSetShaderResources(0, 3, inputs);
            g.c->CSSetUnorderedAccessViews(0, 1, q.uav.GetAddressOf(), nullptr);
            g.dispatch(push.Get(), groups);
            ID3D11UnorderedAccessView *none = nullptr;
            g.c->CSSetUnorderedAccessViews(0, 1, &none, nullptr);
            g.c->CSSetShaderResources(3, 1, q.srv.GetAddressOf());
            g.c->CSSetUnorderedAccessViews(1, 1, b.uav.GetAddressOf(), nullptr);
            g.dispatch(balance.Get(), groups);
            g.cleanCS();
            swap(a, b);
        }
        g.c->CopyResource(staging.Get(), a.res.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        DX(g.c->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &map));
        g.sampleMemory();
        auto p = (const V *)map.pData; // depth, unit discharge east and north, outflow
        double stored = 0, out = 0;
        float deepest = 0;
        for (uint i = 0; i < n; i++) {
            auto v = p[i];
            require(isfinite(v.x + v.y + v.z + v.w) && v.x >= 0 && v.w >= 0, "invalid water cell");
            stored += v.x;
            out += v.w;
            deepest = max(deepest, v.x);
            if (r.margin[i]) edge = max(edge, double(v.x));
        }
        exported += out;
        double error = t * r.input - exported - stored;
        if (t % 7200 == 0)
            cout << "hour " << t / 3600 << " stored m3 " << stored << " outflow m3/s " << out / 60
                 << " deepest m " << deepest << " residual m3 " << error << endl;
        require(abs(error) < .002 * t * r.input + .001 && deepest < 4 && edge < .05, "water budget");
        if (t == end) {
            require(stored > 0 && out > 0, "no stream");
            vector<WetCell> cells;
            for (uint i = 0; i < n; i++)
                if (p[i].x >= .001f) {
                    auto j = r.links[i];
                    auto velocity = [&](float sum) {
                        return int16_t(round(clamp(500.f * sum / p[i].x, -32767.f, 32767.f)));
                    };
                    float west = j.z == i ? 0 : p[j.z].y, south = j.w == i ? -p[i].w / 60 : p[j.w].z;
                    cells.push_back({int16_t(r.ids[i] % SIDE), int16_t(r.ids[i] / SIDE),
                                     int16_t(round(1000 * p[i].x)), velocity(p[i].y + west),
                                     velocity(p[i].z + south)});
                }
            Output file("stream.bin");
            file.write("FLOW", 4);
            file.put(uint(cells.size()));
            file.put(cells);
            file.finish();
            cout << "wet cells " << cells.size() << ", " << now() - start << " s, video memory MiB "
                 << g.peak / 1048576. << endl;
        }
        g.c->Unmap(staging.Get(), 0);
    }
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
