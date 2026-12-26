// Convex hulls and small solid geometry for the rock pieces.
#pragma once
#include "common.h"

struct Vec {
    double x = 0, y = 0, z = 0;
    double &operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
    double operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
inline Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec operator*(Vec a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length(Vec a) { return sqrt(dot(a, a)); }
using Points = vector<Vec>;
using Face = array<int, 3>;

inline Vec mean(const Points &p) {
    Vec c;
    for (auto v : p) c = c + v;
    return c * (1. / p.size());
}

// Volume of a closed surface seen from inside.
inline double volume(const Points &p, const vector<Face> &faces, Vec c) {
    double v = 0;
    for (auto f : faces) v += abs(dot(p[f[0]] - c, cross(p[f[1]] - c, p[f[2]] - c)));
    return v / 6;
}

// Rotate by an angle around an axis that need not have unit length.
inline Points turned(const Points &p, Vec axis, double angle) {
    double len = length(axis);
    if (len < 1e-12) return p;
    axis = axis * (1 / len);
    double c = cos(angle), s = sin(angle);
    Points out;
    for (auto v : p) out.push_back(v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1 - c)));
    return out;
}

// The direction across the thinnest extent of a point cloud, by Jacobi rotations of its covariance.
inline Vec shortAxis(const Points &p) {
    Vec c = mean(p);
    double a[3][3] = {}, e[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (auto v : p)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) a[i][j] += (v[i] - c[i]) * (v[j] - c[j]);
    for (int sweep = 0; sweep < 30; sweep++)
        for (int i = 0; i < 2; i++)
            for (int j = i + 1; j < 3; j++) {
                if (abs(a[i][j]) < 1e-300) continue;
                double theta = .5 * atan2(2 * a[i][j], a[j][j] - a[i][i]), co = cos(theta), si = sin(theta);
                for (int k = 0; k < 3; k++) {
                    double u = a[k][i], v = a[k][j];
                    a[k][i] = co * u - si * v;
                    a[k][j] = si * u + co * v;
                }
                for (int k = 0; k < 3; k++) {
                    double u = a[i][k], v = a[j][k];
                    a[i][k] = co * u - si * v;
                    a[j][k] = si * u + co * v;
                    u = e[k][i], v = e[k][j];
                    e[k][i] = co * u - si * v;
                    e[k][j] = si * u + co * v;
                }
            }
    int s = a[0][0] < a[1][1] ? 0 : 1;
    if (a[2][2] < a[s][s]) s = 2;
    return {e[0][s], e[1][s], e[2][s]};
}

struct Hull {
    vector<Face> faces;   // counter-clockwise from outside
    vector<int> vertices; // corners in use, ascending
    double size = 0;      // volume

    // Incremental hull. Many corners lie on shared planes, so the topology is found on points moved
    // by less than a micrometre. That gives a plain triangulation of every flat face.
    explicit Hull(const Points &input) {
        const int n = int(input.size());
        require(n >= 4, "hull needs four points");
        Points p = input;
        const Vec c = mean(input);
        uint h = 1;
        for (auto &v : p) {
            v = v - c;
            for (int k = 0; k < 3; k++) {
                h = h * 1664525 + 1013904223;
                v[k] += ((h >> 8) / 16777216. - .5) * 1e-6;
            }
        }
        struct Plane {
            Face f;
            Vec n;
            double d;
        };
        vector<Plane> planes;
        // The first four corners: far apart, off the line, off the plane.
        int a = 0, b = 0, q = 0, r = 0;
        double best = -1;
        for (int i = 0; i < n; i++)
            if (p[i].x < p[a].x) a = i;
        for (int i = 0; i < n; i++)
            if (double v = length(p[i] - p[a]); v > best) best = v, b = i;
        best = -1;
        for (int i = 0; i < n; i++)
            if (double v = length(cross(p[i] - p[a], p[b] - p[a])); v > best) best = v, q = i;
        best = -1;
        Vec normal = cross(p[b] - p[a], p[q] - p[a]);
        for (int i = 0; i < n; i++)
            if (double v = abs(dot(p[i] - p[a], normal)); v > best) best = v, r = i;
        auto plane = [&](int i, int j, int k) {
            Vec m = cross(p[j] - p[i], p[k] - p[i]);
            return Plane{{i, j, k}, m, dot(m, p[i])};
        };
        if (dot(p[r] - p[a], normal) > 0) swap(b, q);
        for (auto f : {Face{a, b, q}, Face{a, r, b}, Face{b, r, q}, Face{q, r, a}})
            planes.push_back(plane(f[0], f[1], f[2]));
        vector<pair<int, int>> rim;
        for (int i = 0; i < n; i++) {
            if (i == a || i == b || i == q || i == r) continue;
            rim.clear();
            size_t kept = 0;
            for (auto &f : planes) {
                if (dot(f.n, p[i]) <= f.d) {
                    planes[kept++] = f;
                    continue;
                }
                for (int k = 0; k < 3; k++) {
                    pair<int, int> edge{f.f[k], f.f[(k + 1) % 3]};
                    auto twin = find(rim.begin(), rim.end(), pair{edge.second, edge.first});
                    if (twin == rim.end())
                        rim.push_back(edge);
                    else
                        rim.erase(twin);
                }
            }
            planes.resize(kept);
            for (auto e : rim) planes.push_back(plane(e.first, e.second, i));
        }
        vector<char> used(n);
        for (auto &f : planes) {
            faces.push_back(f.f);
            for (int k : f.f) used[k] = 1;
        }
        for (int i = 0; i < n; i++)
            if (used[i]) vertices.push_back(i);
        require(faces.size() == 2 * vertices.size() - 4, "broken hull");
        size = volume(input, faces, c);
    }
};
