# groundup

Mountains computed from physical rules, with no noise-generated relief, no scanned elevation data and no photo textures.
The land starts as a flat plain with up to 2 m of random roughness. Rock layers are lifted by a tectonic uplift field. Rivers, debris flows, landslides, soil creep and glaciers wear them down, a thin elastic plate sinks under the weight, and sediment fills the lowlands. The relief in the pictures comes out of that. The trees are crowns grown by a separate model of ours and planted by the computed climate.

| from 100 km up | from 30 km up | from 10 km up |
|---|---|---|
| ![100 km](docs/100km.jpg) | ![30 km](docs/30km.jpg) | ![10 km](docs/10km.jpg) |

The camera looks down about 12° off vertical; the pictures span roughly 64, 19 and 6 km. Late summer, 8:20 solar time at 46° N. A work in progress: see *What is still wrong* below.

## How it works

1. **The land** (`land/join.cpp`, C++17, CPU). 100 × 100 km on an irregular Voronoi mesh at about 100 m spacing, run for 12.72 million years:
   - one 3-D geology (`src/column/geology.h`): folded sedimentary beds, a gneiss basement with bands, shear zones, dikes and fracture corridors, granite stocks; every rock carries its strength, its joint spacing and the steepest face it can hold;
   - stream-power river incision, solved implicitly (Braun & Willett 2013), and debris-flow incision below about 1 km² of drainage, whose slope falls with drainage area (Stock & Dietrich 2003). Without the debris flows the flanks stay as smooth, unbranched slabs;
   - landslides as a slope limit that depends on the rock and on the height of the face (Culmann wedge), solved as an eikonal equation on the mesh (Kimmel & Sethian 1998);
   - soil production and creep (Heimsath et al. 1997, Roering et al. 1999), and sediment routed downstream and deposited;
   - flexure of a 25 km elastic plate under the growing load (Karner & Watts 1983, Turcotte & Schubert 2002), so the foreland subsides and fills.
2. **The engine** (`src/column`, CUDA). It takes that land and runs a further 320,000 years at 100 m on the GPU, with climate, ice ages, glaciers, snow and rivers. Then it picks a site near the tree line and cuts three tiles around it out of the 100 m land: 2 km at 2 m, 10 km at 10 m and 25 km at 25 m. Each tile runs the same erosion solvers again for a shorter time at its own resolution. The rock is read from the same `geology.h` at every resolution; the fine grids also see the thin beds, small faults and bands that the 100 m grid averages over.
3. **The drawing** (`src/column/aerial.cuh`, `src/column/render.cu`). Rock colour comes from the formation and its weathering. On anything gentler than a face, the ground is covered by rubble from above, so beds only show on cliffs. Snow, soil, grass and forest come from the computed state, lit by the sun, the sky and light bounced off the terrain.

Comments give the published source for most numbers. *OURS* marks a value we chose ourselves, and *from memory* means it was not re-checked against the paper.

## What is still wrong

- Ridges come out too evenly spaced and too parallel.
- Valley floors are too steep. In a 1 m laser scan of the Mount Whitney area (USGS 3DEP), a valley draining 1 km² slopes about 6°; ours slope two to three times that. Part of it is our own debris-fan grade limit (`DF_FAN` in `land/join.cpp`). The rest is, we think, missing glacial carving: the Sierra's floors and bowls were cut by ice, and our ice is still too thin. That is the next piece of work.
- Late-summer snow sometimes stays on open, sunny slopes.
- The lowland around the range is too uniform.

## Build and run

Needs Windows 10 or 11, an NVIDIA GPU, Visual Studio 2022 with the C++ workload and the Windows SDK, and the CUDA toolkit (12.8 or later for RTX 50-series cards). Developed on an RTX 5070 Ti; the engine stayed under 1.5 GB of GPU memory.

Open an "x64 Native Tools Command Prompt for VS 2022", go to the repository, and run:

```
build.cmd
run.cmd
```

If `nvcc` rejects `-arch=native`, set your card's architecture first, for example `set WS_ARCH=sm_89`.

`run.cmd` first grows the land with 12 threads (23 minutes here) into `work\`, then runs the engine (under 3 minutes here), which writes pictures from camera heights of 100 km down to 1 m into `out\` (`100000m.png`, `30000m.png`, `10000m.png`, ...). To grow the land again after changing `land\join.cpp`, delete `work\` first.

The land is bit-for-bit repeatable. The GPU part is not quite: sums done in parallel come out in a different order from run to run, so 99 % of the 100 m land agrees to within a centimetre, but a few cells (about 0.2 %) drift by more than a metre, and now and then the engine picks a different camera site.

Optional settings: `WS_GAME=name.exe` stops a run while that program is open; `WS_GPU_LIMIT_MB=1500` stops it if GPU memory goes above that.

`data\uplift.bin` is the tectonic uplift rate (1000 × 1000 float32, m/yr). `data\trees.bin` holds the tree crowns grown by our tree-growth model; the file is included and under the same licence, the model that made it is not part of this repository.

## License

MIT
