// The viewer. Run it in the work directory.
//   viewer                          a window
//   viewer still FILE [key=value]   one picture, .png or .jpg
//   viewer film DIR                 the 48 second flight as numbered .jpg files, 24 a second
// Keys for still: view=1..6 or at=x,y,metres above ground,yaw,tilt (degrees), then size=WxH year=
// season= storm= autumn= flakes= hour= seconds= (see Moment in view.h).
#include "view.h"
#include <map>

static Camera place(const Valley &s, float x, float y, float above, float yaw, float tilt) {
    return {x, y, s.heightAt(x, y) + above, yaw * pi / 180, tilt * pi / 180};
}
static Camera preset(const Valley &s, int number) {
    switch (number) {
    case 1:
        return place(s, 1680, 320, 1230, 5, -26); // the whole valley
    case 2:
        return place(s, 3040, 2580, 14, -112, -19); // the peak across the valley
    case 3:
        return place(s, 2300, 1100, 25, 40, 4); // meadow and eastern wall
    case 4:
        return place(s, 1880.5f, 524.5f, 1.65f, 17, -8); // river bank
    case 5:
        return place(s, 1700, 350, 300, 6, -20); // forest from above
    case 6:
        return place(s, 1600, 900, 350, 30, -20); // upper valley
    }
    throw runtime_error("there are six views");
}

// ---- pictures ----

static void still(Valley &valley, int argc, char **argv) {
    uint width = 1920, height = 1080;
    Camera eye = preset(valley, 1);
    Moment m;
    const map<string, float *> numbers{{"year", &m.year},      {"season", &m.season}, {"storm", &m.storm},
                                       {"autumn", &m.autumn},  {"flakes", &m.flakes}, {"hour", &m.hour},
                                       {"seconds", &m.seconds}};
    for (int i = 3; i < argc; i++) {
        string a = argv[i], key = a.substr(0, a.find('=')), value = a.substr(min(a.size(), key.size() + 1));
        float x, y, above, yaw, tilt;
        if (key == "view")
            eye = preset(valley, stoi(value));
        else if (key == "at" && sscanf_s(value.c_str(), "%f,%f,%f,%f,%f", &x, &y, &above, &yaw, &tilt) == 5)
            eye = place(valley, x, y, above, yaw, tilt);
        else if (key == "size" && sscanf_s(value.c_str(), "%ux%u", &width, &height) == 2)
            continue;
        else if (numbers.contains(key))
            *numbers.at(key) = stof(value);
        else
            throw runtime_error("cannot read " + a);
    }
    require(m.year >= 0 && m.year <= 100 && m.season >= 0 && m.season <= 15 && m.storm >= 0,
            "outside the solved range");
    eye.keepAbove(valley);
    View view(valley, nullptr, width, height);
    view.draw(eye, m);
    view.save(filesystem::path(argv[2]).wstring());
    cout << argv[2] << ", eye at " << eye.z << " m, " << valley.standing.size() << " trees, river m3/s "
         << valley.melt + .08 + valley.runoff << ", video memory MiB " << valley.g.peak / 1048576 << endl;
}

static double ease(double t, double start, double end) {
    double u = clamp((t - start) / (end - start), 0., 1.);
    return u * u * (3 - 2 * u);
}

// Winter and thaw in season steps, through these knots: second, step, steps per second.
static double thaw(double t) {
    const double knots[][3] = {{32, 0, .165},  {36.75, .80, .23}, {38.5, 8, 1.05}, {40, 9, .42},
                               {43.5, 10, .4}, {45, 11, 1},       {47, 14, 0}};
    for (int i = 0; i + 1 < int(size(knots)); i++) {
        auto [a, y, m] = knots[i];
        auto [b, z, n] = knots[i + 1];
        if (t > b) continue;
        double u = (t - a) / (b - a);
        return lerp(y, z, ease(u, 0, 1)) + (b - a) * u * (1 - u) * ((1 - u) * m - u * n);
    }
    return 14;
}

// Forest growth from above, down to the river, a storm, autumn, winter, and back up in the thaw.
static void film(Valley &valley, const filesystem::path &folder) {
    filesystem::create_directories(folder);
    View view(valley, nullptr, 1280, 720);
    const double high = valley.heightAt(1680, 320) + 1230, low = valley.heightAt(1880.5f, 524.5f) + 1.65;
    const int frames = 48 * 24;
    for (int n = 0; n < frames; n++) {
        const double t = n / 24.;
        const double u = 1 - ease(t, 5, 19) + ease(t, 32, 48);
        const double rise = expm1(6 * u) / expm1(6), side = expm1(5 * u) / expm1(5);
        const double left = max(0., 5 - t), travel = left >= 1.5 ? left - .75 : left * left / 3;
        Camera eye;
        eye.x = float(lerp(1880.5, 1680., side) + 30 * travel + 22 * (48 - t) * ease(t, 42, 46));
        eye.y = float(lerp(524.5, 320., side));
        eye.z = float(lerp(low, high, rise));
        eye.yaw = float(17 - 12 * u) * pi / 180;
        eye.tilt = float(-8 - 18 * u) * pi / 180;
        eye.keepAbove(valley);
        Moment m;
        const bool winter = t >= 32;
        m.year = float(100 * ease(t, .1, 5));
        m.storm = winter ? 0 : float(3 * ease(t, 20, 23) + 15 * ease(t, 23, 29));
        m.season = float(winter ? thaw(t) : 14 + ease(t, 29, 32)); // June fades into the first winter frame
        m.autumn = float(50 * ease(t, 26.5, 32) * (1 - ease(t, 36, 40)));
        m.flakes = float(ease(t, 32, 32.45) * (1 - ease(t, 36.4, 37.5)));
        m.hour = float(9.45 + .3 * (1 - cos(2 * pi * n / (frames - 1))));
        m.seconds = float(t);
        view.draw(eye, m);
        wchar_t name[16];
        swprintf_s(name, L"%04d.jpg", n);
        view.save((folder / name).wstring());
        if (n % 96 == 0) cout << "second " << n / 24 << " of 48" << endl;
    }
    cout << "video memory MiB " << valley.g.peak / 1048576 << endl;
}

// ---- window ----

struct Controls {
    Camera eye;
    Moment now;
    float year = 100, season = 14, storm = 0, autumn = 0; // where the keys want to go
    int jump = 0;

    void key(WPARAM key) {
        if (key >= '1' && key <= '6') jump = int(key - '0');
        if (key == 'R') storm = storm ? 0.f : 3.f;
        if (key == VK_UP) storm = min(18.f, storm + 1);
        if (key == VK_DOWN) storm = max(0.f, storm - 1);
        if (key == 'T') year = year ? 0.f : 100.f;
        if (key == VK_PRIOR) year = min(100.f, year + 10);
        if (key == VK_NEXT) year = max(0.f, year - 10);
        if (key == 'N') season++;
        if (key == 'F') autumn = autumn ? 0.f : 50.f;
    }
    void advance(float dt) {
        auto approach = [dt](float &x, float goal, float speed) {
            x += clamp(goal - x, -speed * dt, speed * dt);
        };
        approach(now.year, year, 10);
        approach(now.season, season, 1.6f);
        approach(now.storm, storm, 1.5f);
        approach(now.autumn, autumn, 10);
        now.seconds += dt;
        if (now.season >= 15) { // step 15 is 30 November again
            now.season -= 15;
            season -= 15;
        }
    }
    void move(float dt) {
        auto held = [](int key) { return float(GetAsyncKeyState(key) < 0); };
        now.hour = clamp(now.hour + dt * (held(VK_RIGHT) - held(VK_LEFT)), 7.f, 17.8f);
        const float d = dt * (held(VK_SHIFT) ? 240 : held(VK_CONTROL) ? 1.8f : 18);
        const float f = d * (held('W') - held('S')), r = d * (held('D') - held('A'));
        eye.x += cosf(eye.tilt) * sinf(eye.yaw) * f + cosf(eye.yaw) * r;
        eye.y += cosf(eye.tilt) * cosf(eye.yaw) * f - sinf(eye.yaw) * r;
        eye.z += sinf(eye.tilt) * f + d * (held('E') - held('Q'));
    }
    wstring title() const {
        wchar_t s[256];
        swprintf_s(s,
                   L"valley    forest year %d    30 November + %d days    storm hour %d    1-6 views, WASD "
                   L"fly, Q/E down/up, drag to look, "
                   L"R storm, N season, F autumn, T trees, left/right sun",
                   int(year), int(fmod(season, 15.f)) * 15, int(storm));
        return s;
    }
};

static LRESULT CALLBACK onMessage(HWND w, UINT message, WPARAM key, LPARAM p) {
    static POINT last;
    auto controls = (Controls *)GetWindowLongPtrW(w, GWLP_USERDATA);
    if (message == WM_DESTROY) PostQuitMessage(0);
    if (message == WM_KEYDOWN && !(p & (1 << 30)) && controls) {
        if (key == VK_ESCAPE)
            DestroyWindow(w);
        else {
            controls->key(key);
            SetWindowTextW(w, controls->title().c_str());
        }
    }
    if (message == WM_MOUSEMOVE) {
        POINT at{short(LOWORD(p)), short(HIWORD(p))};
        if (controls && (key & MK_LBUTTON)) {
            controls->eye.yaw += (at.x - last.x) * .003f;
            controls->eye.tilt -= (at.y - last.y) * .003f;
        }
        last = at;
    }
    return DefWindowProcW(w, message, key, p);
}

static void window(Valley &valley) {
    WNDCLASSW type{};
    type.lpfnWndProc = onMessage;
    type.hInstance = GetModuleHandleW(nullptr);
    type.hCursor = LoadCursor(nullptr, IDC_ARROW);
    type.lpszClassName = L"valley";
    require(RegisterClassW(&type) != 0, "cannot make a window");
    const DWORD style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    const int width =
        min(1440, min(GetSystemMetrics(SM_CXSCREEN) - 60, (GetSystemMetrics(SM_CYSCREEN) - 120) * 16 / 9));
    RECT r{0, 0, width, width * 9 / 16};
    AdjustWindowRect(&r, style, FALSE);
    Controls controls;
    controls.eye = preset(valley, 1);
    HWND w = CreateWindowW(L"valley", controls.title().c_str(), style, CW_USEDEFAULT, CW_USEDEFAULT,
                           r.right - r.left, r.bottom - r.top, nullptr, nullptr, type.hInstance, nullptr);
    require(w != nullptr, "cannot make a window");
    View view(valley, w, uint(width), uint(width * 9 / 16));
    SetWindowLongPtrW(w, GWLP_USERDATA, LONG_PTR(&controls));
    ShowWindow(w, SW_SHOW);
    for (double last = now();;) {
        MSG message{};
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            if (message.message == WM_QUIT) return;
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if (GetForegroundWindow() != w || IsIconic(w)) { // rest in the background
            Sleep(100);
            last = now();
            continue;
        }
        const double t = now();
        const float dt = min(.05f, float(t - last));
        last = t;
        if (controls.jump) controls.eye = preset(valley, exchange(controls.jump, 0));
        controls.advance(dt);
        controls.move(dt);
        controls.eye.keepAbove(valley);
        view.draw(controls.eye, controls.now);
        view.present();
    }
}

int main(int argc, char **argv) try {
    const string mode = argc > 1 ? argv[1] : "window";
    require(argc == 1 || (mode == "still" && argc >= 3) || (mode == "film" && argc == 3),
            "use: viewer | viewer still FILE [key=value] | viewer film DIR");
    DX(CoInitializeEx(nullptr, COINIT_MULTITHREADED));
    Device device;
    Valley valley(device);
    if (mode == "still")
        still(valley, argc, argv);
    else if (mode == "film")
        film(valley, argv[2]);
    else
        window(valley);
} catch (const exception &e) {
    cerr << "error: " << e.what() << endl;
    return 1;
}
