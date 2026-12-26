// Step 2. A valley glacier advances for a thousand years and melts away again, on an 8 m grid on
// the graphics card. Writes the height change it leaves behind.
#include "gpu.h"

int main() try {
    const int cell = 8, n = SIDE / cell, m = n * n, chunks = 40;
    const float dt = cell * cell / 25600.f; // years
    vector<float> bed(m);
    ifstream land;
    openLand(land, "uplift.bin");
    eachRow(land, [&](int y, const vector<Cell> &row) {
        for (int x = 0; x < SIDE; x++) bed[y / cell * n + x / cell] += row[x].h / (cell * cell);
    });
    Device g;
    g.bind();
    auto base = g.buf(m, 4, bed.data()), a = g.buf(m), b = g.buf(m);
    UINT zero[4] = {};
    g.c->ClearUnorderedAccessViewUint(a.uav.Get(), zero);
    auto cs = g.shader<ID3D11ComputeShader>("glacier");
    auto staging = g.readback(16 * m);
    double start = now(), peak = 0, source = 0;
    vector<V> data(m);
    for (int block = 0; block < 16 * chunks; block++) {
        int century = block / chunks;
        // The snow line stays low for ten centuries, then climbs above the peaks.
        float snowLine = century < 10 ? 1760.f : 1760.f + (century - 9) * 350;
        for (int k = 0; k < int(round(100 / dt / chunks)); k++) {
            g.constants(array{V(float(n), float(cell), dt, snowLine), V(k == 0, 0, 0, 0)});
            ID3D11ShaderResourceView *inputs[] = {a.srv.Get(), base.srv.Get()};
            g.c->CSSetShaderResources(0, 2, inputs);
            g.c->CSSetUnorderedAccessViews(0, 1, b.uav.GetAddressOf(), nullptr);
            g.dispatch(cs.Get(), n / 16, n / 16);
            g.cleanCS();
            swap(a, b);
        }
        g.c->CopyResource(staging.Get(), a.res.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        DX(g.c->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &map));
        memcpy(data.data(), map.pData, m * 16);
        g.c->Unmap(staging.Get(), 0);
        g.sampleMemory();
        double ice = 0, rock = 0, cut = 0, fill = 0;
        float thick = 0;
        for (auto v : data) {
            require(isfinite(v.x + v.y + v.z + v.w) && v.x >= 0 && v.z >= 0, "invalid ice cell");
            ice += v.x;
            source += v.w;
            rock += v.y + v.z;
            cut += max(0.f, -v.y);
            fill += max(0.f, v.y);
            thick = max(thick, v.x);
        }
        if ((block + 1) % chunks) continue;
        peak = max(peak, ice);
        cout << "year " << (century + 1) * 100 << " mean ice m " << ice / m << " thickest " << thick
             << " cut/fill m " << cut / m << " " << fill / m << " residual m ice " << (ice - source) / m
             << " rock " << rock / m << endl;
        require(abs(ice - source) < .005 * peak && abs(rock) < .005 * cut + .0001 * m, "glacier budget");
        if (century == 15)
            require(peak > 20 * m && ice < .001 * m && cut > .1 * m && fill > .01 * m,
                    "no advance and retreat");
    }
    Output out("glacier.bin");
    for (auto v : data) out.put(v.y);
    out.finish();
    cout << "glacier " << now() - start << " s, video memory MiB " << g.peak / 1048576. << endl;
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
