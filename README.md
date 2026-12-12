# Sliver

A from-scratch 3D engine in pure Rust that runs entirely on the CPU: an `f32`-stable triangle geometry library, a multithreaded software rasterizer, an offline baker (lightmaps, radiosity, potentially visible sets), a sphere-based first-person physics controller, loaders for Doom `.WAD` maps and Wavefront `.obj` models, Cardboard-style stereo rendering and an Android frontend. No GPU is involved.

## Highlights

- **Branchless sliver detector** (`ChordSliver`): flags triangles whose smallest angle is below a threshold with 0% error in `f32`, where the Law of Cosines fails near 0°.
- **Software rasterizer** at `1024x768`: perspective-correct textured triangles, `1/z` depth buffer, near-plane clipping, mipmapped textures, fog, Doom-style panoramic sky, hierarchical Z occlusion, and horizontal strips rendered in parallel on a persistent thread pool.
- **Offline baker** (`sliver_baker`, zero external dependencies): lightmap atlas, multi-bounce diffuse radiosity, cell-based potentially visible sets (PVS), light graph, Gouraud vertex lighting, mesh subdivision and coplanar simplification.
- **Runtime lighting**: baked lightmaps plus up to 16 dynamic point lights (baked incrementally into the lightmap, 3 ms per frame budget), a flashlight, doors that change the lighting, and a switchable reactive global-illumination mode.
- **Scene formats**: Doom `.WAD` maps, `.obj` + `.mtl` models (optional `.slvmap` sidecar), and the baked `.slvg` container that skips all baking at startup.
- **First-person physics at 120 Hz**: sphere vs. triangles with substeps, surface response, steps, jump windup, sprint.
- **Camera layer**: view-bob, head micro-rotation, step smoothing and interpolation between physics ticks.
- **Stereo (side-by-side) with Cardboard lens warp**, adjustable IPD.
- **Headless engine core**, so the same code runs on desktop and Android.
- **Built-in profiler** with an on-screen HUD.

## Workspace layout

| Crate | Role |
|---|---|
| `crates/sliver_math` | Geometry with no dependencies: `Vec3`, `ChordSliver` (and `CosineSliver` as a benchmark reference), `Aabb`, `Bvh`, `Frustum`, ray and contact queries (`ray_triangle`, `closest_point_on_triangle`, `sphere_triangle`). |
| `crates/sliver_baker` | Offline and shared lighting code with no dependencies: lightmaps, radiosity, PVS, light graph, subdivision, simplification and the binary `.slvg` primitives. |
| `crates/sliver_engine` | The engine library, the desktop binary `sliver_engine` (feature `desktop`, on by default) and the `sliver_bake` tool. |
| `crates/sliver_android` | `cdylib` frontend based on `NativeActivity`. It compiles only for Android targets. |

Modules of `sliver_engine`:

| Module | Contents |
|---|---|
| `engine` | Headless core: `Engine`, `World`, `InputState`, `FrameReport`. The host feeds input and presents `framebuffer()`. |
| `raster` | Camera, framebuffer, projection, binning, Hi-Z, texturing, sky, fog, dynamic point lights, strip-parallel rasterization. |
| `lighting` | Runtime bridge to the baker: lightmaps, light graph, dynamic point lights, flashlight, door-aware lighting and reactive GI. |
| `collision`, `motion` | Generic engine pieces: swept sphere movement with per-plane contact telemetry, and parametric surface response. They know nothing about players. |
| `controller`, `view_bob` | Game-side policy: `Walker` (gravity, jump, steps, sprint) and the camera presentation layer. |
| `entity` | Dynamic entities (doors, moving platforms and props) kept apart from the static baked geometry. |
| `raycast`, `scene` | Ray queries, demo room, test arena, textures and materials, sliver tagging. |
| `wad`, `obj` | Doom map and texture loader; `.obj` + `.mtl` + `.slvmap` loader. |
| `slvg` | `BakedScene` and the scene-level `.slvg` save and load. |
| `stereo` | Side-by-side renderer with a cached inverse barrel-distortion map. |
| `perf` | Zero-allocation rolling frame profiler and HUD. |

## Quick start

Requires Rust 1.88 or newer (edition 2024; the code uses let-chains). Developed with Rust 1.97.

Builds target generic x86_64 by default, so they run on any CPU (verified on an Intel Celeron N3060 netbook). To tune for your own machine, set `RUSTFLAGS` before building: `RUSTFLAGS="-C target-cpu=native" cargo build --release` (PowerShell: `$env:RUSTFLAGS="-C target-cpu=native"`). Do not distribute binaries built that way.

```powershell
# Run the tests
cargo test --workspace

# Built-in demo room
cargo run --release -p sliver_engine

# Doom map (the map name is optional and defaults to the first map)
cargo run --release -p sliver_engine -- path\to\DOOM.WAD E1M1

# External .obj model (a .mtl and an optional .slvmap are read from the same folder)
cargo run --release -p sliver_engine -- path\to\model.obj

# Pre-baked scene
cargo run --release -p sliver_engine -- path\to\scene.slvg

# Options: --2x (double-size window), --sbs (start in stereo),
#          --uncapped (no frame cap), --fps N (cap at N, 0 = uncapped)
cargo run --release -p sliver_engine -- --2x --sbs

# sliver_math microbenchmark with native SIMD instructions
$env:RUSTFLAGS="-C target-cpu=native"; cargo run --release -p sliver_math --example bench; Remove-Item Env:\RUSTFLAGS
```

### Baking a scene

Loading a `.wad` or `.obj` bakes lighting at startup, which can take a while on large maps. `sliver_bake` does it once and writes a `.slvg` file that loads in a fraction of a second:

```powershell
cargo run --release -p sliver_engine --bin sliver_bake -- path\to\DOOM.WAD E1M1 e1m1.slvg
cargo run --release -p sliver_engine --bin sliver_bake -- path\to\model.obj model.slvg
cargo run --release -p sliver_engine --bin sliver_bake -- --demo demo.slvg

# Resample the textures of an existing .slvg to powers of two
cargo run --release -p sliver_engine --bin sliver_bake -- --pow2 model.slvg model_pow2.slvg
```

`.obj` models are converted to power-of-two textures automatically on load. This matters for speed: power-of-two textures get mipmaps and a faster sampling path, while other sizes are sampled at full resolution with extra integer work per pixel. `--pow2` applies the same conversion to a `.slvg` that was baked earlier. `.slvg` files are git-ignored.

## Controls

Desktop:

| Input | Action |
|---|---|
| `W` `A` `S` `D` | Move |
| `Shift` | Sprint |
| `Space` | Jump |
| Mouse drag (left or right button), arrows, `Q` / `E` | Look |
| `R` / `Enter` | Use the nearest door |
| `F` | Flashlight on/off |
| `G` | Drop a test point light (up to 16) |
| `Z` | Fire the selected weapon (hold to repeat; each weapon has its own cooldown) |
| `X` | Cycle weapon: bullet, fireball, missile |
| `C` | Clear dynamic lights |
| `I` | Cycle reactive GI mode: off, pure graph, hybrid |
| `L` | Gouraud vertex lighting on/off |
| `P` | PVS culling on/off |
| `V` | Cycle the frame cap: 60, 120, uncapped |
| `F1` | Sliver debug colors |
| `F2` | Cycle sliver threshold (1°, 5°, 12°, 25°) |
| `F3` | Fog on/off |
| `F4` | Raycast from the screen center (prints the hit) |
| `F5` | Switch between the demo room and the 80 × 80 m test arena |
| `F6` | Slow motion (0.2x physics) |
| `F7` | Textures on/off |
| `F8` | Side-by-side stereo on/off |
| `F10` | Cycle lens warp: flat / Cardboard |
| `[` `]` | Decrease / increase IPD |
| `F9` | Performance HUD |
| `F11` | Toggle 2x window |
| `Esc` | Quit |

Android: left half of the screen is a virtual stick, right half drags to look, the bottom-right corner jumps, and the top strip toggles the performance HUD, lens warp and stereo.

Environment variables:

| Variable | Effect |
|---|---|
| `SLIVER_THREADS` | Number of rasterizer threads (1 to 16). By default the engine uses the available cores, up to 6, and leaves 1 or 2 free on CPUs with 6 or 8 or more threads. |
| `SLIVER_RADIOSITY` | Baking mode for the lightmap: `off` (legacy light graph), `direct`, `only` (indirect light only) or the default combined mode. |
| `SLIVER_RAST_PROF=1` | Print a per-phase rasterizer profile (`[RAST-PROF]`). |

## Rendering

- CPU only, `0x00RRGGBB` framebuffer. Native `1024x768` on desktop; Android renders at up to 480 lines and scales to the window.
- Each frame has two phases. Phase 1 culls against the view frustum (BVH, plus the PVS when a scene has one), projects triangles, rejects off-screen and sub-pixel ones, sorts them front to back and bins them into horizontal strips. Phase 2 rasterizes the strips in parallel on a persistent worker pool.
- A `1/z` depth buffer with 8x8 hierarchical-Z tiles rejects hidden spans early.
- Perspective-correct texture mapping with mipmaps for power-of-two textures, for WAD textures and flats as well as `.obj` materials.
- Lighting combines the baked lightmap with per-vertex Gouraud shading, dynamic point lights (with optional specular), the flashlight, distance fog and the panoramic sky. Doom maps get a 1.2x vertical stretch.
- Sliver debug mode highlights every triangle under the selected minimum angle, using `ChordSliver`.
- Stereo renders each eye at half width and applies an optional Brown–Conrady barrel warp through a precomputed lookup table.

The lighting design rules and the baking pipeline are described in [`docs/LIGHTING.md`](docs/LIGHTING.md).

## Physics and camera

- **Sphere controller (`Walker`)**: radius `0.35 m`, eye height `1.65 m`, fixed `120 Hz` timestep. Walk `5.5 m/s`, sprint `9.5 m/s`, separate acceleration (`18`) and deceleration (`40`), low air control, gravity `10.5`, jump speed `3.5 m/s` after a `50 ms` knee-compression windup.
- **Collision**: movement is split into substeps no longer than half the radius, with iterative push-out from the deepest contact. Each move returns per-plane telemetry (normal, impact speed, tangent velocity, fresh or sustained).
- **Surface response**: Coulomb friction with a pressure threshold and a capped bounce above an impact threshold. Walkable floor is frictionless and never bounces, and step risers never bounce.
- **Steps**: step-up probing perpendicular to blocking risers (diagonal approaches work), step-down snapping, ledge grace time and a static grip so the body does not slide off an edge when standing still. Maximum step height is `0.35 m`.
- **Camera (`ViewBob`)**: stride-driven bob with a longer stride when sprinting, non-harmonic variation, head micro-rotation, step smoothing, step-up stumble, jump windup, landing absorption and acceleration pitch. The renderer interpolates the body and the camera effects between the last two physics ticks.

## `sliver_math` benchmark (`f32`, `-C target-cpu=native`)

Tested across 2,000,000 triangles (best of 7 runs) for throughput and 200,000 triangles per threshold near the boundary for precision:

| Detector | SoA Throughput | Error @ 1.00 deg (±0.01%) | Error @ 0.05 deg (±1.00%) | Error @ 0.01 deg (±5.00%) |
|---|---|---|---|---|
| Law of Cosines (trig-free) | 0.62 ns/tri | 36.806% | 47.538% | 49.954% |
| `ChordSliver` (`sort3`) | 0.61 ns/tri | 0.000% | 0.000% | 0.000% |

Why it works: with sides sorted as `min <= mid <= max` and `d = max - mid`, the Law of Cosines gives `min² - d² = 4·mid·max·sin²(θ/2)` for the smallest angle `θ`. The detector compares `(min - d)(min + d)` against `s0²·mid·max`, where `s0 = 2·sin(θ0/2)` is computed once from the threshold. That avoids the cancellation of `cos θ` near 0°, and needs no `sqrt` or trigonometry per triangle.

## Measurements

Headless engine core (`Engine::step`), release build with LTO, at `1024x768`, on a 2-core cloud VM (so the strip pool runs on 2 threads). These are per-frame CPU times, not including presenting the frame to the window.

| Scene | Median | p90 | p99 |
|---|---|---|---|
| Demo room, mono | 5.0 ms | n/a | 7.3 ms |
| Demo room, stereo | 6.1 ms | n/a | 8.3 ms |
| Sponza atrium (about 68,000 triangles, 12 textures), scripted walk-through | 8.2 ms | 12.9 ms | 15.5 ms |

On the author's desktop the Sponza walk-through holds 60 FPS in almost every view. Numbers vary with the CPU and the scene; use the `F9` HUD, which breaks each frame into physics, lighting, rasterization and presentation time. Dropping a dynamic light costs about 10 ms in the worst frame, and the first one up to about 30 ms, because its lightmap contribution is baked over several frames.

## Android

`sliver_android` wraps the engine in a `NativeActivity`: it blits the framebuffer to the `ANativeWindow`, maps touch input to `InputState`, and supports the same stereo and HUD toggles. It first looks for a pre-baked `<map>.slvg` in the app's external data folder, then for `DOOM.WAD` in the app assets (`crates/sliver_android/assets/`, git-ignored), and loads `E1M1` by default; without either, it falls back to the demo room.

The package metadata targets `aarch64-linux-android` (min SDK 24, target SDK 34). This frontend is experimental and needs the Android SDK and NDK. The development signing configuration expects a local `dev.keystore`, which is git-ignored; do not use its development password for a real release.

## Quality checks

```powershell
cargo test --workspace
cargo clippy --workspace --all-targets
cargo fmt --check
```

`sliver_math`, `sliver_baker` and `sliver_engine` are `#![forbid(unsafe_code)]`. The only `unsafe` code lives in the Android frontend, in a few small FFI blocks.

## Design principles

- Write the math, the baker and the logic in-house. `sliver_math` and `sliver_baker` have no dependencies. `sliver_engine` uses `rayon` (thread pool) and `image` (texture decoding), and only the desktop frontend uses `winit` and `softbuffer` for the window.
- Keep the engine and the game separate: `collision`, `motion` and `raster` are generic, while `controller` and `view_bob` are game-side policy built on top of them.
- Run physics at a fixed timestep and interpolate for rendering.
- Prefer baking offline over computing at runtime, and keep the per-frame work bounded.

## Assets

No game assets are included. To load Doom maps, use a `.WAD` you are allowed to use (for example a freely distributable one such as Freedoom, or one you own). `*.wad`, `*.obj` and `*.slvg` files are git-ignored.
