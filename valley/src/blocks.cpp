// Step 12. The steep rock is cut along its beds and joints into separate pieces. Some of them fall,
// break and come to rest on the aprons. Writes every piece as a small closed mesh.
#include "hull.h"
#include "random.h"
#include <deque>
#include <map>

const int n = SIDE;
const Vec origin{2048, 2048, 1970}; // where the bedding coordinate is zero
vector<float> land;
vector<uint8_t> apron;
float ground(int x, int y) { return land[size_t(y) * n + x]; }
double unit(double v) { return clamp(v, 0., 1.); }
double remainder2(double a, double b) { return a - b * floor(a / b); } // never negative

struct Counts {
    int ledges = 0, joined = 0, crushed = 0, replaced = 0, core = 0, blocks = 0, beyond = 0, fallen = 0,
        fragments = 0;
    double before = 0, after = 0;
} counts;

// One record: triangle count, tint, corner count, corners, triangles.
void writePiece(ofstream &out, const Points &p, const vector<Face> &faces, float tint) {
    require(p.size() <= 96, "too many corners");
    uint head = uint(faces.size());
    uint8_t size = uint8_t(p.size());
    out.write((char *)&head, 4).write((char *)&tint, 4).write((char *)&size, 1);
    for (auto v : p) {
        float row[] = {float(v.x), float(v.y), float(v.z)};
        out.write((char *)row, sizeof row);
    }
    for (auto f : faces) out.put(char(f[0])).put(char(f[1])).put(char(f[2]));
}

template <class T> vector<T> blur(const vector<T> &in, int w, int h, double sigma) {
    int r = int(4 * sigma + .5);
    vector<double> k(2 * r + 1);
    double sum = 0;
    for (int i = -r; i <= r; i++) sum += k[i + r] = exp(-.5 * i * i / (sigma * sigma));
    auto mirror = [](int i, int size) { return i < 0 ? -i - 1 : i >= size ? 2 * size - 1 - i : i; };
    vector<T> mid(in.size()), out(in.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double v = 0;
            for (int i = -r; i <= r; i++) v += k[i + r] / sum * in[mirror(y + i, h) * w + x];
            mid[y * w + x] = T(v);
        }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double v = 0;
            for (int i = -r; i <= r; i++) v += k[i + r] / sum * mid[y * w + mirror(x + i, w)];
            out[y * w + x] = T(v);
        }
    return out;
}

template <class T> void gradient(const vector<T> &z, int w, int h, vector<T> &gx, vector<T> &gy) {
    gx.resize(z.size());
    gy.resize(z.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int l = max(0, x - 1), r = min(w - 1, x + 1), b = max(0, y - 1), t = min(h - 1, y + 1);
            gx[y * w + x] = (z[y * w + r] - z[y * w + l]) / T(r - l);
            gy[y * w + x] = (z[t * w + x] - z[b * w + x]) / T(t - b);
        }
}

// Lines where a field crosses a level, by marching squares. Points are (column, row).
// Follows find_contours of scikit-image, see THIRD_PARTY.txt.
using Point = array<double, 2>;
vector<vector<Point>> contours(const vector<double> &z, int w, int h, double level) {
    using Line = deque<Point>;
    map<int, Line> lines;
    map<Point, int> starts, ends;
    int next = 0;
    auto take = [](map<Point, int> &ids, Point p) {
        auto it = ids.find(p);
        if (it == ids.end()) return -1;
        int id = it->second;
        ids.erase(it);
        return id;
    };
    auto segment = [&](Point from, Point to) {
        if (from == to) return;
        int tail = take(starts, to), head = take(ends, from);
        if (tail >= 0 && head >= 0) {
            if (tail == head)
                lines[head].push_back(to); // closed
            else if (tail > head) {
                lines[head].insert(lines[head].end(), lines[tail].begin(), lines[tail].end());
                lines.erase(tail);
                starts[lines[head].front()] = head;
                ends[lines[head].back()] = head;
            } else {
                Point first = lines[head].front();
                lines[tail].insert(lines[tail].begin(), lines[head].begin(), lines[head].end());
                starts.erase(first);
                lines.erase(head);
                starts[lines[tail].front()] = tail;
                ends[lines[tail].back()] = tail;
            }
        } else if (tail >= 0) {
            lines[tail].push_front(from);
            starts[from] = tail;
        } else if (head >= 0) {
            lines[head].push_back(to);
            ends[to] = head;
        } else {
            lines[next] = {from, to};
            starts[from] = ends[to] = next++;
        }
    };
    auto part = [&](double a, double b) { return a == b ? 0 : (level - a) / (b - a); };
    for (int y = 0; y < h - 1; y++)
        for (int x = 0; x < w - 1; x++) {
            double ul = z[y * w + x], ur = z[y * w + x + 1], ll = z[(y + 1) * w + x],
                   lr = z[(y + 1) * w + x + 1];
            int kind = (ul > level) + 2 * (ur > level) + 4 * (ll > level) + 8 * (lr > level);
            if (kind == 0 || kind == 15) continue;
            Point top{x + part(ul, ur), double(y)}, bottom{x + part(ll, lr), y + 1.};
            Point left{double(x), y + part(ul, ll)}, right{x + 1., y + part(ur, lr)};
            switch (kind) {
            case 1:
                segment(top, left);
                break;
            case 2:
                segment(right, top);
                break;
            case 3:
                segment(right, left);
                break;
            case 4:
                segment(left, bottom);
                break;
            case 5:
                segment(top, bottom);
                break;
            case 6:
                segment(right, top), segment(left, bottom);
                break;
            case 7:
                segment(right, bottom);
                break;
            case 8:
                segment(bottom, right);
                break;
            case 9:
                segment(top, left), segment(bottom, right);
                break;
            case 10:
                segment(bottom, top);
                break;
            case 11:
                segment(bottom, left);
                break;
            case 12:
                segment(left, right);
                break;
            case 13:
                segment(top, right);
                break;
            case 14:
                segment(left, top);
                break;
            }
        }
    vector<vector<Point>> out;
    for (auto &[id, line] : lines) out.emplace_back(line.begin(), line.end());
    return out;
}

// Weight of the western spur, where whole beds are drawn as connected ledges.
double spur(double x, double y) {
    return min({(x - 680) / 90, (1390 - x) / 100, (y - 960) / 100, (2070 - y) / 160, 1.});
}

// Distance to the nearest of the joint planes, the inclined borders of a Voronoi pattern.
struct JointNetwork {
    vector<Point> sites;
    JointNetwork() {
        Random r(746);
        for (int i = 0; i < 390; i++) {
            double x = r.uniform(-100, 2000);
            sites.push_back({x, r.uniform(200, 2900)});
        }
    }
    double margin(double x, double y, double z) const {
        x -= .29 * (z - origin.z);
        y += .21 * (z - origin.z);
        double first = 1e30, second = 1e30;
        const Point *a = nullptr, *b = nullptr;
        for (auto &s : sites) {
            double d = (x - s[0]) * (x - s[0]) + (y - s[1]) * (y - s[1]);
            if (d < first) {
                second = first;
                b = a;
                first = d;
                a = &s;
            } else if (d < second) {
                second = d;
                b = &s;
            }
        }
        return (second - first) / (2 * hypot((*a)[0] - (*b)[0], (*a)[1] - (*b)[1]));
    }
};

// Connected ledges on the western spur. Each bed is followed along strike where its midplane meets
// the slope. Neighbouring pieces share their corners until a joint opens between them.
struct Ledges {
    static constexpr int X0 = 650, Y0 = 930, W = 770, H = 1170;
    const JointNetwork &network;
    vector<double> contact;
    vector<float> sx, sy, hollow;
    double lowest, highest;

    Ledges(const JointNetwork &joints) : network(joints), contact(W * H), hollow(W * H) {
        vector<float> surface(W * H);
        for (int i = 0; i < W * H; i++) surface[i] = ground(X0 + i % W, Y0 + i / W);
        auto smooth = blur(surface, W, H, 2), wide = blur(surface, W, H, 23);
        gradient(blur(surface, W, H, 5), W, H, sx, sy);
        for (int i = 0; i < W * H; i++) {
            contact[i] = smooth[i] + .174 * (X0 + i % W - 2048) - .096 * (Y0 + i / W - 2048) - origin.z;
            hollow[i] = wide[i] - surface[i];
        }
        lowest = *min_element(contact.begin(), contact.end());
        highest = *max_element(contact.begin(), contact.end());
    }

    void cut(ofstream &out, double level, double h) {
        if (level <= lowest || level >= highest) return;
        const uint32_t seed = uint32_t(llround((level + 5000) * 1000));
        Random local(seed);
        const double strength = min(1., pow(h / 11, 1.4));
        // Ledge depth varies from bed to bed.
        const double resistance = Random(seed + 1).uniform(.48, 1.08);
        auto height = [&](double x, double y) {
            return origin.z + level - .174 * (x - 2048) + .096 * (y - 2048);
        };
        for (auto &path : contours(contact, W, H, level)) {
            if (path.size() < 3) continue;
            const int last = int(path.size()) - 1;
            vector<double> clearance, along{0};
            for (auto &p : path) {
                p = {p[0] + X0 + .5, p[1] + Y0 + .5};
                clearance.push_back(network.margin(p[0], p[1], height(p[0], p[1])));
            }
            for (int i = 0; i < last; i++)
                along.push_back(along.back() +
                                hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]));
            bool joined = false;
            for (int start = 0; start < last;) {
                auto [x, y] = path[start];
                int at = (int(y) - Y0) * W + int(x) - X0;
                double grade = hypotf(sx[at], sy[at]);
                // Narrow joints cluster on damaged shoulders and persist across beds.
                double damage = unit(1 - (clearance[start] - 5) / 17);
                double spacing = local.uniform(.64, 1.36) * (.65 + .9 * h) * (1.55 - 1.42 * damage);
                double reach = along[start] + clamp(spacing, .3, 15.);
                int stop = min(last, int(lower_bound(along.begin(), along.end(), reach) - along.begin()));
                Point A = path[start], B = path[stop];
                double edges[] = {clearance[start], clearance[stop]};
                bool core = *min_element(clearance.begin() + start, clearance.begin() + stop + 1) < 5;
                start = stop;
                double width = hypot(B[0] - A[0], B[1] - A[1]);
                if (grade < .92 || spur(x, y) <= 0 || width < .25 || apron[int(y) * n + int(x)]) continue;
                if (core) {
                    counts.crushed++;
                    continue;
                }
                struct End {
                    Point point;
                    double nx, ny, advance, batter;
                } ends[2];
                for (int e = 0; e < 2; e++) {
                    auto [X, Y] = e ? B : A;
                    int i = (int(Y) - Y0) * W + int(X) - X0;
                    double g = max(.5f, hypotf(sx[i], sy[i]));
                    // Drainage lines are set back across successive beds.
                    double exposure = unit(spur(X, Y) * min(1., (g - .78) * 1.6)) * unit(1 - hollow[i] / 12);
                    double advance =
                        (.65 + 6.6 * strength * resistance) * exposure * min(1., (edges[e] - 5) / 11);
                    ends[e] = {{X, Y}, -sx[i] / g, -sy[i] / g, advance, h * ((1 - strength) / g + .055) * .5};
                }
                if (max(ends[0].advance, ends[1].advance) < .22) continue;
                // Thin pieces split along a second joint in the crushed zones.
                const int parts = damage > .84 && width < 2 ? 2 : 1;
                for (int part = 0; part < parts; part++) {
                    bool intact = damage < .39 + .29 * strength;
                    double gap = pow(damage, 3) * local.uniform(0, .085) * !intact;
                    double offset = local.uniform(-1, 1) * damage * damage * !intact;
                    Points p;
                    for (int c = 0; c < 8; c++) {
                        int side = c & 4 ? 1 : -1, back = c & 2 ? 1 : -1, top = c & 1 ? 1 : -1;
                        double u = (part + (.5 + .5 * side * (1 - gap))) / parts, X = 0, Y = 0;
                        for (int e = 0; e < 2; e++) {
                            auto &f = ends[e];
                            double depth = (back < 0 ? -5 - h * .25 : f.advance + offset) - top * f.batter;
                            X += (f.point[0] + f.nx * depth) * (e ? u : 1 - u);
                            Y += (f.point[1] + f.ny * depth) * (e ? u : 1 - u);
                        }
                        p.push_back({X, Y, height(X, Y) + top * (h * .5 + .025)});
                    }
                    double bevel[24];
                    for (double &b : bevel) b = local.uniform(.018, .085 + damage * .24);
                    if (intact)
                        counts.joined += joined;
                    else {
                        Points cut;
                        for (int c = 0; c < 8; c++)
                            for (int k = 0; k < 3; k++)
                                cut.push_back(p[c] + (p[c ^ (4 >> k)] - p[c]) * bevel[3 * c + k]);
                        p = cut;
                    }
                    joined = intact;
                    double tint = .76 + .19 * strength + local.uniform(-.045, .045) * damage * !intact;
                    writePiece(out, p, Hull(p).faces, float(tint));
                    counts.ledges++;
                }
            }
        }
    }
};

// Move a piece onto the ground so that a given fraction of it is buried. Returns its new centre.
Vec embed(const Points &p, Vec centre, double fraction) {
    double low = 1e30, high = -1e30;
    for (auto v : p) {
        double X = clamp(v.x + centre.x - .5, 0., 4094.99999), Y = clamp(v.y + centre.y - .5, 0., 4094.99999);
        int i = int(X), j = int(Y);
        double a = X - i, d = Y - j;
        double z = (1 - d) * ((1 - a) * ground(i, j) + a * ground(i + 1, j)) +
                   d * ((1 - a) * ground(i, j + 1) + a * ground(i + 1, j + 1));
        double gap = v.z + centre.z - z;
        low = min(low, gap);
        high = max(high, gap);
    }
    centre.z -= low + fraction * (high - low);
    return centre;
}

// Lay a piece flat on the local slope.
Points layFlat(Points p, int x, int y) {
    Vec c = mean(p);
    double reach = 0;
    for (auto &v : p) {
        v = v - c;
        reach = max(reach, length(v));
    }
    int span = max(1, int(lround(reach * .65)));
    int l = max(0, x - span), r = min(n - 1, x + span), b = max(0, y - span), t = min(n - 1, y + span);
    Vec up{(ground(l, y) - ground(r, y)) / double(r - l), (ground(x, b) - ground(x, t)) / double(t - b), 1};
    up = up * (1 / length(up));
    Vec thin = shortAxis(p);
    if (dot(thin, up) < 0) thin = thin * -1;
    Vec axis = cross(thin, up);
    return turned(p, axis, atan2(length(axis), dot(thin, up)));
}

// Break a piece in two across its long axis, up to three times. Energy is lost at each impact.
vector<Points> breakUp(const Points &p, Random &r, bool second, int depth = 0) {
    Hull h(p);
    bool split = second ? depth < 2 && h.size > r.uniform(7, 17) * (1 + .35 * depth)
                        : depth < 3 && h.size > r.uniform(12, 36) * (1 + .45 * depth);
    if (split) {
        Vec c;
        for (int i : h.vertices) c = c + p[i] * (1. / h.vertices.size());
        double xx = 0, xy = 0, yy = 0;
        for (int i : h.vertices) {
            double x = p[i].x - c.x, y = p[i].y - c.y;
            xx += x * x, xy += x * y, yy += y * y;
        }
        double angle = .5 * atan2(2 * xy, xx - yy) + r.uniform(-.42, .42);
        Vec axis{cos(angle), sin(angle), second ? r.uniform(-.58, .58) : 0};
        axis = axis * (1 / length(axis));
        double lo = 1e30, hi = -1e30, near0 = 1e30;
        for (auto v : p) lo = min(lo, dot(v, axis)), hi = max(hi, dot(v, axis));
        double cut = lo + r.uniform(.30, .70) * (hi - lo);
        vector<double> dist;
        for (auto v : p) {
            dist.push_back(dot(v, axis) - cut);
            near0 = min(near0, abs(dist.back()));
        }
        if (near0 > .002) {
            Points seam;
            for (auto f : h.faces)
                for (int k = 0; k < 3; k++) {
                    int i = f[k], j = f[(k + 1) % 3];
                    if (i < j && dist[i] * dist[j] < 0)
                        seam.push_back(p[i] + (p[j] - p[i]) * (dist[i] / (dist[i] - dist[j])));
                }
            vector<Points> parts;
            for (int sign : {-1, 1}) {
                Points half;
                for (size_t i = 0; i < p.size(); i++)
                    if (sign * dist[i] > 0) half.push_back(p[i]);
                half.insert(half.end(), seam.begin(), seam.end());
                auto group = breakUp(half, r, second, depth + 1);
                // Open the joint only as far as the turned corners need.
                double clearance = 1e30;
                for (auto &q : group)
                    for (auto v : q) clearance = min(clearance, sign * (dot(v, axis) - cut));
                for (auto &q : group) {
                    for (auto &v : q) v = v + axis * (sign * max(0., .045 - clearance));
                    parts.push_back(q);
                }
            }
            return parts;
        }
    }
    if (!depth) return {p};
    Points q;
    for (int i : h.vertices) q.push_back(p[i]);
    Vec c = mean(q), turn;
    for (int k = 0; k < 3; k++) turn[k] = r.uniform(-.34, .34);
    for (auto &v : q) v = v - c;
    q = turned(q, turn, length(turn));
    for (auto &v : q) v = v + c;
    return {q};
}

// Wear the corners more than the faces, then restore the volume.
Points wearCorners(const Points &p, Random &r) {
    Hull h(p);
    Points corners, out;
    for (int i : h.vertices) corners.push_back(p[i]);
    const Vec c = mean(corners);
    vector<array<double, 3>> inset(h.faces.size()), shrink(h.faces.size());
    for (auto &row : inset)
        for (double &v : row) v = r.uniform(.16, .48);
    for (auto &row : shrink)
        for (double &v : row) v = r.uniform(.977, 1.);
    for (auto v : corners) out.push_back((v - c) * r.uniform(.81, .96));
    for (size_t f = 0; f < h.faces.size(); f++) {
        Vec m = (p[h.faces[f][0]] + p[h.faces[f][1]] + p[h.faces[f][2]]) * (1. / 3) - c;
        for (int k = 0; k < 3; k++) {
            Vec v = p[h.faces[f][k]] - c;
            out.push_back((v + (m - v) * inset[f][k]) * shrink[f][k]);
        }
    }
    Hull shell(out);
    if (shell.vertices.size() > 96) {
        // Keep the corners that carry the largest faces, within the limit of one record.
        vector<double> rank(out.size());
        for (auto f : shell.faces) {
            double area = length(cross(out[f[1]] - out[f[0]], out[f[2]] - out[f[0]]));
            for (int k : f) rank[k] += area;
        }
        vector<int> ids(out.size());
        iota(ids.begin(), ids.end(), 0);
        sort(ids.begin(), ids.end(), [&](int a, int b) { return rank[a] > rank[b]; });
        Points best;
        for (int i = 0; i < 96; i++) best.push_back(out[ids[i]]);
        out = best;
        shell = Hull(out);
    }
    Points result;
    double scale = cbrt(h.size / shell.size);
    for (int i : shell.vertices) result.push_back(c + out[i] * scale);
    return result;
}

struct Piece {
    Points p;
    vector<Face> faces;
};

// Recess the middle of the larger faces, as if a flake had come off.
Piece spall(const Points &p, Random &r) {
    Hull h(p);
    const Vec c = mean(p);
    vector<double> area, width;
    vector<int> ids;
    for (auto f : h.faces) {
        Vec a = p[f[0]], b = p[f[1]], d = p[f[2]];
        area.push_back(length(cross(b - a, d - a)));
        // The shortest altitude limits the depth, which avoids needle faces.
        width.push_back(area.back() / max({length(b - a), length(d - b), length(a - d)}));
        if (width.back() > .29) ids.push_back(int(area.size()) - 1);
    }
    sort(ids.begin(), ids.end(), [&](int a, int b) { return area[a] < area[b]; });
    size_t room = p.size() < 96 ? min<size_t>(18, 96 - p.size()) : 0;
    if (ids.size() > room) ids.erase(ids.begin(), ids.end() - room);
    Piece out{p, {}};
    if (ids.empty()) return {p, h.faces};
    vector<char> recessed(h.faces.size());
    vector<Vec> weights;
    for (size_t k = 0; k < ids.size(); k++) {
        double a = r.uniform(.22, .54), b = r.uniform(.22, .54), d = r.uniform(.22, .54);
        weights.push_back({a, b, d});
    }
    for (size_t k = 0; k < ids.size(); k++) {
        auto f = h.faces[ids[k]];
        auto w = weights[k];
        Vec m = ((p[f[0]] - c) * w.x + (p[f[1]] - c) * w.y + (p[f[2]] - c) * w.z) * (1 / (w.x + w.y + w.z));
        double depth = width[ids[k]] * r.uniform(.055, .18);
        recessed[ids[k]] = 1;
        int tip = int(out.p.size());
        out.p.push_back(c + m * (1 - min(.19, depth / length(m))));
        for (int e = 0; e < 3; e++) out.faces.push_back({f[e], f[(e + 1) % 3], tip});
    }
    for (size_t f = 0; f < h.faces.size(); f++)
        if (!recessed[f]) out.faces.push_back(h.faces[f]);
    double scale = cbrt(h.size / volume(out.p, out.faces, c));
    for (auto &v : out.p) v = c + (v - c) * scale;
    return out;
}

// Turn a broad face near the centre of mass down onto the bed, so few pieces balance on an edge.
Points rest(const Points &p, Vec at) {
    const Vec c = mean(p);
    int x = clamp(int(at.x + c.x), 2, 4093), y = clamp(int(at.y + c.y), 2, 4093);
    Vec up{ground(x - 2, y) - ground(x + 2, y), ground(x, y - 2) - ground(x, y + 2), 4};
    up = up * (1 / length(up));
    Vec down;
    double best = -1;
    for (auto f : Hull(p).faces) {
        Vec m = cross(p[f[1]] - p[f[0]], p[f[2]] - p[f[0]]);
        double area = length(m);
        if (area < 1e-9) continue;
        m = m * (1 / area);
        double score = area * (1 - .45 * dot(m, up)) / (abs(dot(m, p[f[0]] - c)) + .1);
        if (score > best) best = score, down = m * -1;
    }
    Points q;
    for (auto v : p) q.push_back(v - c);
    Vec axis = cross(down, up);
    q = turned(q, axis, atan2(length(axis), dot(down, up)));
    for (auto &v : q) v = v + c;
    return q;
}

struct Cutter {
    ofstream &out;
    JointNetwork network;
    Ledges ledges{network};
    Random rng{42}, fracture{56}, wear{58}, scars{59}, breakage{66};
    map<pair<int, int>, vector<array<double, 3>>> landed; // fallen pieces by 64 m square

    explicit Cutter(ofstream &f) : out(f) {}

    // Spacing of one set of joints: centres and widths.
    void cuts(double step, vector<double> &centre, vector<double> &width) {
        double at = -4250, previous = 0;
        centre.clear();
        width.clear();
        for (int i = 0, m = int(nearbyint(8500 / step)); i < m; i++) {
            at += rng.uniform(.48, 1.52) * step;
            if (i) {
                centre.push_back((at + previous) / 2);
                width.push_back(at - previous);
            }
            previous = at;
        }
    }
    Vec jointPlane(double a, double b, double c) {
        int side = rng.sign();
        double angle = atan2(b, a) + side * rng.uniform(10, 25) * 3.141592653589793 / 180;
        return {cos(angle), sin(angle), c + rng.uniform(-.17, .17)};
    }

    void place(const Piece &piece, Vec at) {
        Points p;
        for (auto v : piece.p) p.push_back(v + at);
        writePiece(out, p, piece.faces, -.91f); // a negative tint marks fallen rock
        counts.after += volume(p, piece.faces, mean(p));
        counts.fragments++;
    }

    // Let a loose piece fall to (x, y), break and settle.
    void drop(Points p, int x, int y) {
        counts.before += Hull(p).size;
        counts.fallen++;
        double q[4]; // a random rotation as a quaternion
        for (double &v : q) v = rng.normal();
        Vec axis{q[0], q[1], q[2]};
        p = turned(p, axis, 2 * atan2(length(axis), q[3]));
        p = layFlat(p, x, y);
        Vec at = embed(p, {x + .5, y + .5, ground(x, y)}, .48);
        auto parts = breakUp(p, fracture, false);
        for (auto &part : parts) {
            double buried = parts.size() > 1 ? fracture.uniform(.43, .69) : .48;
            Piece piece = spall(wearCorners(part, wear), scars);
            // Blocks below the eastern shoulder, close to the camera, break once more.
            if (hypot(at.x - 2890, at.y - 1560) < 360 && Hull(part).size > 10) {
                for (auto &child : breakUp(part, breakage, true)) {
                    Piece small = spall(wearCorners(rest(child, at), breakage), breakage);
                    place(small, embed(small.p, at, breakage.uniform(.54, .74)));
                }
            } else
                place(piece, embed(piece.p, at, buried));
        }
    }

    struct Tile {
        int x, y;
        float low, high;        // heights with a margin
        double bedLow, bedHigh; // range of the bedding coordinate
    };

    void bed(const vector<Tile> &tiles, double level, double h) {
        ledges.cut(out, level, h);
        const bool hard = h >= 7;
        // Rows of B: two sets of joints and the bedding plane. M turns joint coordinates into metres.
        Vec B[3] = {jointPlane(.92, .39, .09), jointPlane(-.67, .74, -.14), {.174, -.096, 1}};
        double det = dot(B[0], cross(B[1], B[2]));
        Vec M[3] = {cross(B[1], B[2]) * (1 / det), cross(B[2], B[0]) * (1 / det),
                    cross(B[0], B[1]) * (1 / det)};
        auto metres = [&](double u, double v, double w) { return M[0] * u + M[1] * v + M[2] * w; };
        vector<double> u, du, v, dv;
        cuts(2 + .47 * h, u, du);
        cuts(2 + .71 * h, v, dv);
        for (auto &t : tiles) {
            if (level < t.bedLow || level > t.bedHigh) continue;
            double lo[2] = {1e30, 1e30}, hi[2] = {-1e30, -1e30};
            for (int c = 0; c < 8; c++) {
                Vec q = Vec{double(t.x + (c & 1) * 128), double(t.y + (c >> 1 & 1) * 128),
                            c & 4 ? t.high : t.low} -
                        origin;
                for (int k = 0; k < 2; k++)
                    lo[k] = min(lo[k], dot(q, B[k])), hi[k] = max(hi[k], dot(q, B[k]));
            }
            auto range = [](const vector<double> &a, double from, double to) {
                return pair{int(lower_bound(a.begin(), a.end(), from) - a.begin()),
                            int(lower_bound(a.begin(), a.end(), to) - a.begin())};
            };
            auto [i0, i1] = range(u, lo[0], hi[0]);
            auto [j0, j1] = range(v, lo[1], hi[1]);
            for (int j = j0; j < j1; j++)
                for (int i = i0; i < i1; i++) {
                    Vec p = origin + metres(u[i], v[j], level);
                    int X = int(floor(p.x)), Y = int(floor(p.y));
                    if (X < max(t.x, 8) || X >= min(t.x + 128, 4088) || Y < max(t.y, 8) ||
                        Y >= min(t.y + 128, 4088))
                        continue;
                    if (apron[Y * n + X]) continue;
                    float gx = (ground(X - 6, Y) - ground(X + 6, Y)) / 12;
                    float gy = (ground(X, Y - 6) - ground(X, Y + 6)) / 12;
                    float g = hypotf(gx, gy), w = clamp((g - .85f) / 1.25f, 0.f, 1.f);
                    double d = (ground(X, Y) - p.z) / max(g, 1.f); // depth below the surface
                    if (d > -(hard ? 6.f : 3.f) * w - 1.5f && d < 5 && w > .02f)
                        block(p, metres, Vec{du[i], dv[j], h} * .5, hard, gx, gy, g, w, d);
                }
        }
    }

    // One block of the grid of joints, trimmed to the face of the slope.
    template <class F>
    void block(Vec p, F &metres, Vec size, bool hard, float gx, float gy, float g, float w, double d) {
        const Vec q = p - origin;
        if (rng.unit() < .32) size.x *= .974, size.y *= .974;
        Points v;
        for (int c = 0; c < 8; c++)
            for (int k = 0; k < 3; k++) {
                Vec a{c & 4 ? 1. : -1., c & 2 ? 1. : -1., c & 1 ? 1. : -1.};
                a[k] *= 1 - rng.uniform(.25, 1.66);
                v.push_back(metres(a.x * size.x, a.y * size.y, a.z * size.z));
            }
        const Vec outward{double(gx) / g, double(gy) / g, 0}, along{-outward.y, outward.x, 0};
        Vec face = outward + along * rng.uniform(-.39, .39);
        face.z = 1 / g + float(rng.uniform(-.45, .09));
        const double limit = d + (hard ? 3.8f : 1.3f) * w + rng.uniform(-1, 1);
        for (auto &a : v) {
            a = a - face * (max(dot(a, face) - limit, 0.) / dot(face, face));
            a.z += sin((a.y + q.y) * .14 + q.z * .026) * .84;
            a = a + outward * (2.8 * w) + (a - outward * dot(a, outward)) * .09;
            a = a - outward * (.89 * max(dot(a, face) - d - 6 * w, 0.));
        }
        double tint = .91 * (hard ? rng.uniform(.96, 1.09) : rng.uniform(.86, .99));
        // Oblique tapered zones where rock has come loose. A piece only falls if there is an apron below.
        double scar = abs(remainder2(.42 * q.x + .91 * q.y - .27 * q.z + 49 * sin(q.x * .019), 187) - 93) +
                      .23 * abs(remainder2(q.z + .3 * q.x, 230) - 115) - 18;
        if (scar < 4) tint = 1.19;
        if (scar < 0 && d < 0) {
            double r = 0;
            for (auto a : v) r = max(r, length(a));
            for (int trial = 0; trial < 25; trial++) {
                double far0 = rng.uniform(35, 320);
                Vec to = p + outward * far0 + along * (26 * rng.normal());
                int x = int(to.x), y = int(to.y);
                if (x < 0 || x >= n || y < 0 || y >= n || !apron[y * n + x] || ground(x, y) >= p.z - 40)
                    continue;
                bool taken = false;
                for (int a = x / 64 - 1; a <= x / 64 + 1; a++)
                    for (int b = y / 64 - 1; b <= y / 64 + 1; b++)
                        for (auto &s : landed[{a, b}]) taken |= hypot(x - s[0], y - s[1]) < .68 * (r + s[2]);
                if (taken) continue;
                landed[{x / 64, y / 64}].push_back({double(x), double(y), r});
                drop(v, x, y);
                counts.blocks++;
                return;
            }
        }
        if (spur(p.x, p.y) > .25) {
            // Here the connected ledges stand in, except in the crushed zones between them.
            if (network.margin(p.x, p.y, p.z) > 7) {
                counts.replaced++;
                return;
            }
            counts.core++;
        }
        for (auto &a : v) a = a + p;
        auto faces = Hull(v).faces;
        writePiece(out, v, faces, float(tint));
        counts.blocks++;
        if (p.x > 768.5) return;
        // The land is mirrored past its western edge, sheared along strike and dropped, for the view only.
        double top = 0;
        for (auto &a : v) {
            double west = a.x - .5;
            a = a + Vec{-2, .29, -.32} * west;
            top = max(top, a.y);
        }
        if (top >= n) return;
        writePiece(out, v, faces, float(tint));
        counts.beyond++;
    }

    void run() {
        vector<Tile> tiles;
        for (int y = 0; y < n; y += 128)
            for (int x = 0; x < n; x += 128) {
                float lo = 1e30f, hi = -1e30f;
                for (int b = y; b < y + 128; b++)
                    for (int a = x; a < x + 128; a++) lo = min(lo, ground(a, b)), hi = max(hi, ground(a, b));
                Tile t{x, y, lo - 128, hi + 128, 1e30, -1e30};
                for (int c = 0; c < 8; c++) {
                    double q = (x + (c & 1) * 128 - origin.x) * .174 -
                               (y + (c >> 1 & 1) * 128 - origin.y) * .096 + (c & 4 ? t.high : t.low) -
                               origin.z;
                    t.bedLow = min(t.bedLow, q);
                    t.bedHigh = max(t.bedHigh, q);
                }
                tiles.push_back(t);
            }
        double base = 1e30, end = -1e30;
        for (auto &t : tiles) base = min(base, t.bedLow), end = max(end, t.bedHigh);
        while (base < end) {
            vector<double> beds{.6, 1.4, 2.7, 4, 5, 7, 9, 10, 12, 13, 14, 15}; // thickness in metres
            rng.shuffle(beds);
            for (double h : beds) {
                double level = base + h / 2;
                base += h;
                bed(tiles, level, h);
            }
        }
    }
};

// One connected surface over the steep shoulder east of the stream, for views from close by:
// hard beds stand out, weak beds and two sets of joints are cut back.
void shoulder() {
    const int X0 = 2650, Y0 = 1320, S = 481;
    vector<double> raw(S * S), dx, dy;
    for (int i = 0; i < S * S; i++) raw[i] = ground(X0 + i % S, Y0 + i / S);
    auto z = blur(raw, S, S, 1.4);
    gradient(z, S, S, dx, dy);
    auto steps = [](uint32_t seed, double lo, double hi, int count, double from) {
        Random r(seed);
        vector<double> v;
        double sum = 0;
        for (int i = 0; i < count; i++) v.push_back((sum += r.uniform(lo, hi)) + from);
        return v;
    };
    const auto contacts = steps(60, 3, 15, 600, -2500);
    vector<double> hardness;
    Random r(61);
    for (size_t i = 0; i < contacts.size(); i++) hardness.push_back(r.uniform(.05, 1));
    // Distance to irregularly spaced planes. Some fade along strike before they cross many beds.
    const vector<double> sets[] = {steps(62, 5, 28, 400, -3000), steps(63, 5, 28, 400, -3000)};
    auto joint = [](const vector<double> &planes, double u, double v) {
        int j = int(lower_bound(planes.begin(), planes.end(), u) - planes.begin());
        require(j > 0 && j < int(planes.size()), "joint outside its set");
        double d = min(u - planes[j - 1], planes[j] - u);
        return max(0., 1 - d / 2.6) * unit(.62 + .52 * sin(v * .063 + j * 4));
    };
    Output out("shoulder.bin");
    for (int i = 0; i < S * S; i++) {
        double x = X0 + i % S + .5, y = Y0 + i / S + .5, slope = hypot(dx[i], dy[i]);
        bool bare = !apron[(Y0 + i / S) * n + X0 + i % S];
        double weight = unit((231 - hypot(x - 2890, y - 1560)) / 36) * unit((slope - .58) / .66) * bare;
        double b = z[i] - 1970 + .174 * (x - 2048) - .096 * (y - 2048);
        int k = int(lower_bound(contacts.begin(), contacts.end(), b) - contacts.begin());
        require(k > 0 && k < int(contacts.size()), "bed outside the stack");
        double f = (b - contacts[k - 1]) / (contacts[k] - contacts[k - 1]);
        double ledge = hardness[k] * min({1., f * 5, (1 - f) * 12});
        double seam = joint(sets[0], x - .29 * z[i], y + .21 * z[i]);
        double cross = joint(sets[1], .48 * x + .88 * y + .17 * z[i], x - y);
        double strength = max(0., 1 - .86 * seam - .57 * cross);
        double relief = (1.6 + 2.8 * ledge + .55 * sin(.22 * x - .12 * y)) * strength;
        double height = raw[i] - 1.6 + weight * (1.6 + relief * min(slope, 2.4) + .48 * (z[i] - raw[i]));
        float row[] = {float(x), float(y), float(height),
                       float(.81 + .17 * hardness[k] - .14 * seam - .08 * cross)};
        out.write((char *)row, sizeof row);
    }
    out.finish();
}

int main() try {
    double start = now();
    land.resize(size_t(n) * n);
    ifstream f;
    openLand(f, "cliffs.bin");
    eachRow(f, [&](int y, const vector<Cell> &row) {
        for (int x = 0; x < n; x++) land[size_t(y) * n + x] = row[x].h;
    });
    apron = readAll<uint8_t>("apron.bin");
    require(apron.size() == land.size(), "apron grid");
    shoulder();
    Output out("blocks.bin");
    Cutter cutter(out);
    cutter.run();
    out.finish();
    auto &c = counts;
    cout << "blocks " << c.blocks << ", ledge pieces " << c.ledges << " (" << c.joined
         << " joined to the one before, " << c.crushed << " left out where the rock is crushed), "
         << c.replaced << " blocks replaced by ledges, " << c.core << " kept between them\nfallen "
         << c.fallen << " in " << c.fragments << " fragments, m3 before " << c.before << " after " << c.after
         << "\nbeyond the western edge " << c.beyond << ", " << now() - start << " s" << endl;
    require(c.fallen > 0 && abs(c.before - c.after) < c.before * .00005, "fallen rock budget");
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
