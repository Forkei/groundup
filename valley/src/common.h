// Shared by every step: checks, timing and the format of the land grid.
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using uint = unsigned int;
constexpr float pi = 3.14159265359f;
constexpr int SIDE = 4096; // cells per side, one metre each

inline void require(bool ok, const string &msg) {
    if (!ok) throw runtime_error(msg);
}

inline double now() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

// One square metre of land. Height includes the rubble and the soil.
struct Cell {
    float h;
    uint16_t rubble; // cm
    uint8_t soil;    // sqrt(mm)
    uint8_t weak;    // rock weakness, 255 = 1.3
};
static_assert(sizeof(Cell) == 8);

struct LandHeader {
    char tag[4];
    int side, outlet;
};

inline LandHeader openLand(ifstream &f, const string &path) {
    LandHeader head{};
    f.open(path, ios::binary);
    f.read((char *)&head, sizeof head);
    require(f && !memcmp(head.tag, "LAND", 4) && head.side == SIDE, "cannot read " + path);
    return head;
}

// Rows from south to north, cells from west to east.
template <class F> void eachRow(ifstream &f, F fn) {
    vector<Cell> row(SIDE);
    f.seekg(sizeof(LandHeader));
    for (int y = 0; y < SIDE; y++) {
        f.read((char *)row.data(), SIDE * sizeof(Cell));
        require(bool(f), "short land grid");
        fn(y, row);
    }
}

// Write next to the target, then rename, so a stopped run leaves no half file.
struct Output : ofstream {
    string path;
    explicit Output(const string &p) : ofstream(p + ".part", ios::binary), path(p) {
        require(bool(*this), "cannot write " + p);
    }
    template <class T> void put(const T &v) { write((const char *)&v, sizeof v); }
    template <class T> void put(const vector<T> &v) { write((const char *)v.data(), v.size() * sizeof(T)); }
    void finish() {
        close();
        require(bool(*this), "cannot write " + path);
        filesystem::rename(path + ".part", path);
    }
};

inline void saveLand(const string &path, const vector<Cell> &cells, int outlet) {
    Output f(path);
    f.put(LandHeader{{'L', 'A', 'N', 'D'}, SIDE, outlet});
    f.put(cells);
    f.finish();
}

template <class T> vector<T> readAll(const string &path) {
    ifstream f(path, ios::binary | ios::ate);
    require(bool(f), "cannot read " + path);
    vector<T> data(size_t(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read((char *)data.data(), data.size() * sizeof(T));
    require(bool(f), "cannot read " + path);
    return data;
}

// The June stream at one metre: position, depth in mm, velocity in mm/s.
struct WetCell {
    int16_t x, y, depth, east, north;
};

inline vector<WetCell> readStream(const string &path) {
    ifstream f(path, ios::binary);
    char tag[4];
    uint count = 0;
    f.read(tag, 4).read((char *)&count, 4);
    require(f && !memcmp(tag, "FLOW", 4) && count > 0 && count <= SIDE * SIDE, "cannot read " + path);
    vector<WetCell> cells(count);
    f.read((char *)cells.data(), count * sizeof(WetCell));
    require(bool(f), "short stream file");
    return cells;
}
