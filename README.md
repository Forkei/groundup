# groundup

Landscapes computed from the ground up. No scanned elevation data, no photo textures, no game engine.

- [`valley/`](valley): one valley, 4 × 4 km at 1 m, with a river, a forest, a storm, snow and thaw. C++ and HLSL, Direct3D 11.
- the rest of the repository: 100 × 100 km of mountains, seen from the air. C++ and CUDA.

Both are works in progress. What is still wrong is written below, and for the valley also what is a hand-set rule and not computed.

## The valley

[![The valley from bare ground to forest, storm, autumn, snow and thaw](docs/valley/film.gif)](docs/valley/film.mp4)

*Drawn by the viewer in this repository. This is the [48 second film](docs/valley/film.mp4) (1280 × 720, 25 MB) at three times its speed.*

![The forest in autumn, seen from above](docs/valley/autumn.jpg)
*Autumn, forest year 100, from 300 m above the ground.*

| | |
|---|---|
| ![The river bank in June](docs/valley/river.jpg) | ![The same place in the storm](docs/valley/storm.jpg) |
| *The river bank, 1.65 m above the ground* | *The same place at storm hour 3* |
| ![The meadow and the eastern wall in June](docs/valley/meadow.jpg) | ![The upper valley under snow](docs/valley/winter.jpg) |
| *June: rock pieces on the wall, a debris apron below* | *The upper valley, 28 February* |

The land rises from 1,253 to 2,962 m. In year 100 there are 66,662 trees. The rock is 18.8 million triangles in video memory, nearly all in separate pieces: walls, fallen blocks, and a copy of the western wall beyond the square. The river carries 0.65 m³/s of meltwater in June and about 6 m³/s at the height of the storm.

### How it works

Thirteen steps run one after the other. Each solves one thing and writes files for the next. The main transfers of rock, water, snow and seeds keep a budget, and a step stops if it does not close. Three things are outside it: river incision carries its rock out of the map, pits are filled so that water drains, and the first soil is laid on top of the rock. The viewer reads the results.

| step | what it does |
|---|---|
| `uplift` | A layered, faulted starting surface is cut by rivers, from 64 m cells down to 1 m. Stream power incision; every cell is drained by a priority flood (Barnes et al. 2014). Rock fails above a slope set by its strength. |
| `glacier` | A valley glacier advances for 1,000 years and melts away. Shallow ice with Glen's flow law and sliding, abrasion and till. 8 m cells, GPU. |
| `retreat` | The ice's cut and till are applied, meltwater spreads the till, the walls that are now too steep collapse. |
| `fans` | Thirty debris pulses, each routed again over the fan the last one left. |
| `channel` | Eighty floods let the main river cut its outer banks and build bars. |
| `snow june` | 210 days of snowfall, melt from an energy balance, wind drift and slides. Leaves the June snow and the meltwater. |
| `stream` | The meltwater runs for a day over the 1 m bed. Shallow water with local inertia (Bates et al. 2010), 0.1 s steps, GPU. |
| `plants` | A hundred years of moss, grass, shrubs and trees, one year per step. Seeds travel by wind and water; plants compete for light and space, and how wet a square metre is decides what grows there. |
| `cliffs` | The walls lose rock bed by bed and joint by joint. It settles into aprons. |
| `storm` | Three hours of rain at 2 mm/h, runoff on the steepest path, one reservoir with a 2 hour time constant. |
| `snow winter` | The snow year again on the new land, saved every 15 days. |
| `blocks` | Steep rock is cut along its beds and joints into closed meshes. Some pieces are placed on the aprons below, broken and bedded in by rule. |
| `bank` | A tile of packed gravel, stone sizes from the speed of the stream, and ground water in the bank (steady Darcy flow). Manning bed stress against the critical Shields stress marks where the flood washes the bank. |

The rock pieces and the gravel draw from PCG (O'Neill 2014) and the Mersenne Twister (Matsumoto & Nishimura 1998), with normals after Marsaglia & Tsang 2000. Everything else uses hashed noise.

### Hand-set rules, not computed

The mountains below use no noise for their relief. The valley does. Read it as a chain of solvers on a prescribed start, not as geology.

- **The start.** The first surface in `uplift.cpp` is a formula, and the shape of the valley is already in it: floor, low scarps, sides, headwall and fault steps of up to 390 m, from 1,250 to 3,049 m. The finished land differs from that formula by 43 m on average, the added noise included. The first 64 m grid is roughened with noise, and every doubling of resolution adds a little more, most in strong rock.
- **The rock.** Beds, folds, faults and joints are formulas with value noise (`rock.h`, `strata.inc`). In the cliff step five beds repeat every 376 m. The rock pieces have beds and joints of their own.
- **Rates.** Erosion, ice and rockfall constants are chosen for the result. The ages are not calibrated against a real valley.
- **The weather.** A made-up record of 210 days with a storm on two days in every seven. In the pictures the sun's declination is fixed at 10° north all year.
- **The trees.** The plant step grows 5,321 trees. The viewer keeps those that still have ground to stand on after the rockfall, about 4,300, and adds the other 63,000 or so tree sites by a rule on soil, warmth, slope and distance to the stream. Then the crowns compete.
- **The growth you see.** It is not the plant step's century. The viewer takes the final cover and the heights of the trees it keeps from it. The added trees get a height by rule, crowding lowers both, and a rule gives each tree a birth year, a death year and a growth curve. When it draws the ground the viewer also thins the cover or adds to it by rules on fines, scour, rubble and noise.
- **The river.** It is solved once, for June. In other seasons and in the storm its depth and speed are scaled with Manning exponents to the discharge. It does not spread over its banks. The side channels that only run in the storm have a fixed width. Ripples, foam and silt are drawn by rule, and a constant 0.08 m³/s of ground water keeps it alive in winter.
- **The snow you see.** The snow step gives the amounts. Where rock shows through is also a rule on slope, ribs and noise. The drawn depth is capped at about half a metre on average, far less than the step computes in midwinter, and the drifts are shaped by rule.
- **The order.** The stream and the plants run before the last rockfall and do not see it. No step sees the ledges the viewer adds.
- **Places picked by hand.** One western spur gets connected ledges instead of loose blocks. One eastern shoulder has a separate surface for close views, and the blocks below it are broken once more. Both are fixed coordinates in `blocks.cpp`. The detailed river bank is a square of 256 m around view 4.
- **What only the viewer does.** Ledges of up to 17 m on bare rock, with no net volume. The stones on the bank and the slopes. Every fine texture, from noise. Which trees turn yellow, and when. Sky, clouds, haze and rain. The land west of the 4 km square, which is a mirrored, sheared and lowered copy of its western strip.

### What is still wrong

- Close to the walls the rock pieces look like cut blocks. In some gullies the displayed ledges stick out as flat shards.
- Inside the forest the light is flat and dark. All trees are one conifer shape.
- Muddy water in the storm shows flat patches with hard edges where the reflection changes.
- In winter the open water reads as flat grey sheets.
- Away from view 4 the river banks are plainer.
- The rock pieces cast shadows only on each other, made for one hour. They do not turn with the sun.
- Between July and November the seasons are only faded into each other.
- The viewer is not fast. At 1440 × 810 on an RTX 5070 Ti that other programs were also using, the six views took 19 to 39 ms a frame, and 25 to 62 ms in the storm.

## The mountains

Mountains computed from physical rules, with no noise-generated relief, no scanned elevation data and no photo textures.
The land starts as a flat plain with up to 2 m of random roughness. Rock layers are lifted by a tectonic uplift field. Rivers, debris flows, landslides, soil creep and glaciers wear them down, a thin elastic plate sinks under the weight, and sediment fills the lowlands. The relief in the pictures comes out of that. The trees are crowns grown by a separate model of ours and planted by the computed climate.

| from 100 km up | from 30 km up | from 10 km up |
|---|---|---|
| ![100 km](docs/100km.jpg) | ![30 km](docs/30km.jpg) | ![10 km](docs/10km.jpg) |

The camera looks down about 12° off vertical; the pictures span roughly 64, 19 and 6 km. Late summer, 8:20 solar time at 46° N.

### How it works

1. **The land** (`land/join.cpp`, C++17, CPU). 100 × 100 km on an irregular Voronoi mesh at about 100 m spacing, run for 12.72 million years:
   - one 3-D geology (`src/column/geology.h`): folded sedimentary beds, a gneiss basement with bands, shear zones, dikes and fracture corridors, granite stocks; every rock carries its strength, its joint spacing and the steepest face it can hold;
   - stream-power river incision, solved implicitly (Braun & Willett 2013), and debris-flow incision below about 1 km² of drainage, whose slope falls with drainage area (Stock & Dietrich 2003). Without the debris flows the flanks stay as smooth, unbranched slabs;
   - landslides as a slope limit that depends on the rock and on the height of the face (Culmann wedge), solved as an eikonal equation on the mesh (Kimmel & Sethian 1998);
   - soil production and creep (Heimsath et al. 1997, Roering et al. 1999), and sediment routed downstream and deposited;
   - flexure of a 25 km elastic plate under the growing load (Karner & Watts 1983, Turcotte & Schubert 2002), so the foreland subsides and fills.
2. **The engine** (`src/column`, CUDA). It takes that land and runs a further 320,000 years at 100 m on the GPU, with climate, ice ages, glaciers, snow and rivers. Then it picks a site near the tree line and cuts three tiles around it out of the 100 m land: 2 km at 2 m, 10 km at 10 m and 25 km at 25 m. Each tile runs the same erosion solvers again for a shorter time at its own resolution. The rock is read from the same `geology.h` at every resolution; the fine grids also see the thin beds, small faults and bands that the 100 m grid averages over.
3. **The drawing** (`src/column/aerial.cuh`, `src/column/render.cu`). Rock colour comes from the formation and its weathering. On anything gentler than a face, the ground is covered by rubble from above, so beds only show on cliffs. Snow, soil, grass and forest come from the computed state, lit by the sun, the sky and light bounced off the terrain.

Comments give the published source for most numbers. *OURS* marks a value we chose ourselves, and *from memory* means it was not re-checked against the paper.

### What is still wrong

- Ridges come out too evenly spaced and too parallel.
- Valley floors are too steep. In a 1 m laser scan of the Mount Whitney area (USGS 3DEP), a valley draining 1 km² slopes about 6°; ours slope two to three times that. Part of it is our own debris-fan grade limit (`DF_FAN` in `land/join.cpp`). The rest is, we think, missing glacial carving: the Sierra's floors and bowls were cut by ice, and our ice is still too thin. That is the next piece of work.
- Late-summer snow sometimes stays on open, sunny slopes.
- The lowland around the range is too uniform.

## Build and run

Both parts need Windows 10 or 11 and Visual Studio 2022 with the C++ workload and the Windows SDK. Open an "x64 Native Tools Command Prompt for VS 2022" and go to the repository.

### The valley

Needs a Direct3D 11 graphics card. It used up to 1.2 GB of video memory. No CUDA.

```
valley\build.cmd
valley\run.cmd
```

The build took 2 to 4 minutes here; most of that is one shader. The first run computes the land into `valley\work` (about 45 minutes here, on a PC that was also doing other work; up to 1.2 GB of memory and 1.1 GB of disk), then opens the viewer. Finished steps are skipped, so later runs open it at once. After changing a step, delete `valley\work`. Nothing is downloaded and no result is shipped: all of it is computed from the source.

| key | |
|---|---|
| 1 to 6 | views |
| W A S D, Q E | fly, down and up. Shift is fast, Ctrl is slow |
| drag | look |
| R | storm on or off. Up and Down step through its hours |
| N | 15 days forward. It starts at 28 June; from there the next step is 30 November |
| F | autumn on or off |
| T | forest at year 0 or 100. Page Up and Page Down change it by 10 years |
| Left, Right | time of day |
| Esc | quit |

It can also draw to files, without a window. They land in `valley\work`. The last line writes the 48 second film as numbered .jpg files:

```
valley\run.cmd still june.png view=4
valley\run.cmd still storm.jpg view=4 storm=3
valley\run.cmd still snow.jpg view=6 season=6 size=1280x720
valley\run.cmd film frames
```

The top of `valley\src\viewer\main.cpp` lists the settings.

### The mountains

Needs an NVIDIA GPU and the CUDA toolkit (12.8 or later for RTX 50-series cards). Developed on an RTX 5070 Ti; the engine stayed under 1.5 GB of GPU memory.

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

MIT, for the code, the data and the pictures. Small pieces are by others or follow their code:

- the noise hash in `valley/src/viewer/shaders/common.hlsli` is Dave Hoskins' *Hash without Sine* (MIT, its notice is in the file);
- the random numbers in `valley/src/random.h` follow NumPy, PCG, Python and the reference Mersenne Twister, and the contour lines in `valley/src/blocks.cpp` follow scikit-image (BSD, MIT and PSF licences, notices in `valley/THIRD_PARTY.txt`);
- the integer hash constants are from Chris Wellons' *hash-prospector* (public domain), and `src/core/hash.h` uses SplitMix64 by Sebastiano Vigna (public domain);
- the tone curve of the mountains in `src/column/draw.cuh` is Krzysztof Narkowicz's fit of the ACES film curve, and the valley uses a curve of the same form with other constants;
- the sky of the valley uses the air and ozone coefficients of Hillaire 2020.
