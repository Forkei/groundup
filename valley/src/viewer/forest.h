// The forest: the solved trees, seedlings that fill suitable ground, crowding, and a birth and
// death year for each stem.
#pragma once
#include "../rock.h"

struct Tree {
    uint cell;
    int birth, death; // years
    int limit;        // height it can reach, 255 = 18 m
    float rate;       // share of the missing height gained per year

    // Height in the same units, at any time in years. Zero before birth and after death.
    float height(float year) const {
        if (year < birth || year >= death) return 0;
        float age = year - birth;
        return (limit - (limit - 2) * powf(1 - rate, age)) * min(1.f, age * 4) * min(1.f, (death - year) * 2);
    }
};

// The same nominal conifer crown for competition and ground shade, in metres.
constexpr double crownRadius(int height) { return 18. * height / 255 * (.15 + .09 * .5); }

// Share of the first disc that the second one covers. d2 is the squared distance.
inline double coveredFraction(double r, double s, double d2) {
    if (d2 >= (r + s) * (r + s)) return 0;
    if (d2 <= (r - s) * (r - s)) return r <= s ? 1 : s * s / (r * r);
    double d = sqrt(d2), x = (d2 + r * r - s * s) / (2 * d), y = d - x;
    auto segment = [](double radius, double offset) {
        double a = acos(clamp(offset / radius, -1., 1.));
        return radius * radius * (a - .5 * sin(2 * a));
    };
    return clamp((segment(r, x) + segment(s, y)) / (acos(-1.) * r * r), 0., 1.);
}

// Share of each 1 m cell near a stem that lies under its crown, for all 256 heights.
inline vector<float> crownTable() {
    vector<float> cell(256 * 25);
    for (int h = 2; h < 256; h++) {
        double r = crownRadius(h);
        for (int x = 0; x <= 4; x++)
            for (int y = 0; y <= x; y++) {
                double sum = 0;
                for (int k = 0; k < 256; k++) {
                    double u = x - .5 + (k + .5) / 256;
                    if (u * u >= r * r) continue;
                    double t = sqrt(r * r - u * u);
                    sum += y == 0 ? clamp(2 * t, 0., 1.) : clamp(t - y + .5, 0., 1.);
                }
                cell[h * 25 + x * 5 + y] = cell[h * 25 + y * 5 + x] = float(sum / 256);
            }
    }
    return cell;
}

inline float arrival(uint cell) { return hash2(int(cell % SIDE) + 3191, int(cell / SIDE) - 7129); }

// What plants.bin holds: ground cover in 4 m squares and one record per stem.
struct Plants {
    static constexpr int M = SIDE / 4;
    vector<array<uint8_t, 3>> cover; // moss, grass, shrub
    vector<uint> cells;
    vector<uint8_t> heights;

    Plants() : cover(M * M) {
        ifstream f("plants.bin", ios::binary);
        char tag[4];
        vector<uint8_t> mask(M * M / 8);
        f.read(tag, 4).read((char *)mask.data(), mask.size());
        require(f && !memcmp(tag, "TREE", 4), "cannot read plants.bin");
        for (int i = 0; i < M * M; i++)
            if (mask[i / 8] & (1 << (i % 8))) f.read((char *)cover[i].data(), 3);
        struct Stem {
            uint cell;
            uint8_t height, age, deadHeight, decay;
        } stem;
        while (f.read((char *)&stem, sizeof stem))
            if (stem.height) {
                cells.push_back(stem.cell);
                heights.push_back(stem.height);
            }
        require(!cells.empty(), "no trees in plants.bin");
    }
    // Smooth cover at 1 m, one byte per kind.
    uint at(int x, int y) const {
        int a = (x + 2) / 4 - 1, b = (y + 2) / 4 - 1, u = (2 * x + 13) % 8, v = (2 * y + 13) % 8;
        uint out = 0;
        for (int c = 0; c < 3; c++) {
            auto value = [&](int i, int j) { return cover[clamp(i, 0, M - 1) + M * clamp(j, 0, M - 1)][c]; };
            auto row = [&](int j) { return (8 - u) * value(a, j) + u * value(a + 1, j); };
            out |= uint(((8 - v) * row(b) + v * row(b + 1) + 32) / 64) << (8 * c);
        }
        return out;
    }
};

struct Forest {
    vector<Tree> trees;
    vector<uint> field; // cover in the low three bytes, then how well trees grow there

    // z: height. ground: soil depth and weakness. cover: fresh debris in the top byte. water: wet cells.
    Forest(const vector<float> &z, const vector<uint> &ground, const vector<uint> &cover,
           const vector<uint> &water);

private:
    void recruit(vector<uint> &seeds, vector<uint> &roots);
    void compete(const vector<uint> &roots);
};
