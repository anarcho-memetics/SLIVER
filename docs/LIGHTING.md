# Lighting & Shadow System — Sliver Engine

## Architecture Principles
- **No external dependencies in the baker:** `sliver_baker` uses `std` only (node graph, `.ini` parser, versioned little-endian binary codec, offline raycasting, and `std::thread` parallelism). `sliver_engine` uses `rayon` for its thread pools.
- **No `unsafe` in core:** `sliver_engine` and `sliver_baker` enforce `#![forbid(unsafe_code)]`.
- **Renderer-agnostic data:** per-vertex baked lighting plus an offline lightmap atlas (see *Current implementation status*).
- **Bounded per-frame work:** the graph propagation uses a fixed-capacity ring buffer for BFS, `u32` generation stamps, and a dirty-node list for selective resets. The optional `Hybrid` GI mode and the dynamic point-light bake do cast rays at runtime, within a per-frame time budget.
- **Target budget on Android ARM64:** ≤ 1 ms total lighting cost per frame, verified with the `F9` HUD.

---

## Current implementation status

This document keeps the original design rules (the sections below). The engine has since grown past that first plan, and the points that changed are:

- **Lightmaps exist.** `sliver_baker::lightmap` bakes a lightmap atlas offline, and the rasterizer samples it per pixel. Per-vertex Gouraud lighting (Rule 7) is still used and can be toggled with `L`.
- **Radiosity.** `sliver_baker::radiosity` solves multi-bounce diffuse radiosity into the atlas. The `SLIVER_RADIOSITY` environment variable selects the mode: `off` (legacy light graph), `direct`, `only` (indirect only) or the default combined mode.
- **Potentially visible sets.** `sliver_baker::pvs` bakes a cell-based PVS that the renderer uses to skip hidden geometry (toggle with `P`).
- **Dynamic point lights.** Up to 16 lights can be dropped at runtime (`G`). Each light's contribution to the lightmap is baked incrementally, within a 3 ms per-frame budget and nearest triangles first, so adding a light does not stall the frame; the light takes effect once its bake finishes. `C` clears them.
- **Reactive GI.** `I` cycles `Off`, `PureGraph` (no runtime raycasts) and `Hybrid` (exact BVH ray hits feeding the same light-graph bounce network).
- **Doors.** Lighting is aware of doors: the graph applies a walking-distance penalty across closed doors, and lightmap contributions that pass through a door are tracked per door.
- **Baked scenes.** The `.slvg` container stores the render and collision geometry, textures, doors, the baked lighting (light graph and lightmap) and the PVS, so startup does no baking. `sliver_bake` produces it.
- **Mesh preparation at bake time.** Rule 7A subdivision, and a coplanar-vertex simplifier for external render geometry (collision geometry is not simplified).
- **Shadows and occlusion.** Entity occlusion on the node graph (Rule 5) lives in `sliver_baker::dynamic`, and the engine emits per-pixel multiplicative shadow decals on up to two receiving planes for dynamic entities. The phased plan at the end of this file is the original roadmap, not a statement of what is missing.

---

## Node Graph Structure
- **Memory layout:** Structure of Arrays (SoA), Compressed Sparse Row (CSR) edges with `u16` indices, and dynamic RGB light quantized to `u16` per channel (8.8 fixed-point).
- **Connectivity:** variable density (denser near lamps, doorways, and corners; sparser in uniform corridors). No edge crosses a wall. Each edge `(i, j)` stores its length `l_ij` and transmission factor `w_ij` in `(0, 1]`.
- **Dual layer per node `i`:**
  - *Static layer (offline-baked, immutable at runtime):* `L_fixed` (RGB), dominant light direction `D_i` and scalar intensity `L_dir_i`, adaptive radius `R_i = 1.15 * max(l_ij)`, and average adjacent surface tint `T_i` (offline bake only).
  - *Transient layer (reset per frame on touched nodes only):* `L_dyn` (RGB) and free transmission `T_free` in `[T_min, 1.0]` (defaults to `1.0`).
- **Execution model:** dynamic propagation runs **once per frame before `BandPool`** (shared across both eyes in SBS; rasterizer worker threads are strictly read-only).

---

## Approved Mathematical Rules

### 1. Distance Attenuation & Graph Propagation
- Graph traversal accumulates edge distance `d = Σ l_ij` and terminates branches at `d >= R`.
- **Static lights and flashlight (shifted inverse-square clamped to 0 at `R`):**
  - `f(d) = 1 / (1 + k * d²)`
  - `atten(d) = (f(d) - f(R)) / (1 - f(R))` for `d < R`, `0` if `d >= R` (`f(R)` precomputed when loading `.ini`).
- **Projectiles (short-range aesthetic lights, no shadows):**
  - `atten(d) = 1 - d / R` for `d < R`, `0` if `d >= R`.

### 2. Surface Incidence, Cone Falloff & Early Pruning
- **Surface incidence (direct light only):** `wall_factor = max(0, dot(N_surface, L_to_light))`.
- **Flashlight cone:** outer and inner angles `θ_outer`, `θ_inner` from `.ini` preconverted to cosines `c_outer`, `c_inner`:
  - `cone_factor = clamp((dot(F, V) - c_outer) / (c_inner - c_outer), 0, 1)`.
- **Early BFS pruning:** wider search cone `c_search < c_outer` (always keeping immediate neighbors of the player's node) plus a hard cap on visited nodes (e.g., `64`) and maximum traversal depth.

### 3. Light Composition (Soft Shoulder) & Offline Bounces
- **3A — Per-channel soft compression (runtime):** let `L = L_fixed + L_dyn`, threshold `u` (e.g., `0.75`), and headroom `m = 1 - u`.
  - If `L <= u`: `L_final = L`.
  - If `L > u`, let `x = L - u`: `L_final = u + m * (x / (x + m))`.
  - Kept per-channel so overlapping sources naturally push highlights toward white.
- **3B — Offline color bounces (2 passes, emitter distribution, no Voronoi):**
  - `emitted^(k-1)_j = E^(k-1)_j ⊙ T_j * r` (global reflectivity `r` in `[0.3, 0.5]`).
  - `E^(k)_i = Σ_{j ∈ neighbors(i)} w_ij * emitted^(k-1)_j / N_j`.
  - `L_fixed_i = E^(0)_i + E^(1)_i + E^(2)_i`.
  - *Acceptance criterion:* total energy `<= 1 + r + r²` across variable-density graphs.

### 4. Continuous Spatial Weights & Visibility
- For a point `P` and nearby nodes `i` (`ε ≈ 0.05`):
  - `p_i = max(0, 1 - d_i² / R_i²) / (d_i² + ε)`, `w_i = p_i / Σ p_j`.
- **Static geometry:** precomputed offline with a **raycast visibility mask** (0% cross-wall leakage) plus an **offline coverage validator** (`Σ p > 0` at every walkable sample, inserting nodes where coverage fails).
- **Dynamic entities:** track an `anchor_node` and evaluate only the anchor plus its direct neighbors (inheriting graph connectivity with no cross-room leakage).
- *Acceptance criterion:* 0% light leakage across walls and weight jump `<= 0.02` per 5 mm displacement.
- **Top-4 truncation (`C^0` continuity):** track top-5 candidates and subtract the 5th raw weight `p_cut` from the kept 4 before normalizing (`p'_k = max(0, p_k - p_cut)`), eliminating discrete rank-swap jumps when 5+ node radii overlap.

### 5. Bidirectional Enemy Occlusion
- Each enemy with `.ini` occlusion factor `b_e` in `[0, 1]` writes into its neighbor nodes using Rule 4 weights `w_i`:
  - `T_free_i *= (1 - w_i * b_e)`.
- **5A — Dynamic propagation throttling:** node `A` receives full incident light (lighting the enemy from the front); propagation to neighbor `B` scales by `w_AB * max(T_min, T_free_A)`.
- **5B — Floor contact shadow:** `B_i = 1 - T_free_i`, `M_contact_i = 1 - α_contact * B_i`. Applied only to vertices flagged offline as upward-facing (floors/steps). Enemies sample unmodulated `L_node` to avoid self-darkening.

### 6. Shadows
- **6A — 2D silhouette projection (dynamic):** `t = (y - y_floor) / (-D_y)`, `S = (x + t*D_x, y_floor, z + t*D_z)`.
  - Omit shadow when `D_y >= 0` (light from below).
  - Clamp slope to `|D_y| >= 0.25` and **renormalize `D`** after clamping.
  - Interpolate `D` with Rule 4 weights to prevent direction snapping between nodes or when the flashlight overrides `L_dir`.
- **6B — Per-channel RGB ambient contrast:**
  - `f_base = clamp((L_total - L_dir) / (L_total + ε), 0, 1)` computed independently for R, G, and B (shadows inherit ambient tint rather than lamp color).
  - `c_dist = max(0, 1 - h / H_max)`, `M_shadow = 1 - c_dist * (1 - f_base)`.
- **6C — Static baking & dynamic LOD:**
  - Static shadows are baked softly into vertex lighting (zero extra triangles at runtime).
  - Dynamic shadows roll out in phases: contact shadow (5B) first; simplified 2–4 triangle 2D silhouettes later if frame budget allows, enabled within `FOV + 15°` with a linear fade between `R_cutoff` and `R_full`, combined via `max(f_base, min(M_contact, M_shadow_dyn))`.

### 7. Rasterizer Integration (Variant 7A)
- **Per-vertex Gouraud RGB** interpolated in `16.16` fixed-point (3 increments per span, zero `f32` in the pixel inner loop).
- **Branchless pixel modulation:** `(texel * light) >> 8` without `min(255, ...)` in the inner loop, guarding quantized light + accumulated span rounding so `light` never exceeds `256` (e.g., capping at `255` or adjusting span endpoints).
- **Offline subdivision:** adaptive splitting where baked light varies by more than `~8/255` across a triangle **combined with a maximum edge length (~2.0–2.5 m)** so the flashlight renders cleanly on long dark walls; each split is validated with `ChordSliver` to reject sliver triangles.

---

## Phased Implementation Plan
1. **Data layer (`sliver_baker`):** SoA+CSR `u16` graph, `DynamicLayer`, minimal `.ini` parser, versioned little-endian binary codec with bit-exact round-trip tests, and Rule 3B energy-conservation tests (deterministic LCG).
2. **Static bake + 7A rasterizer:** direct lighting (Rules 1 & 2), visibility-masked vertex weights, coverage validator, bounces (3B), and `16.16` Gouraud shading in `sliver_engine`.
3. **Dynamic lighting:** flashlight and projectile graph propagation with Rule 3A soft compression + real ARM64 profiling via `F9` HUD.
4. **Enemies:** bidirectional occlusion (5A) and floor contact shadows (5B).
5. **Optional:** adaptive + max-edge subdivision validated with `ChordSliver`, and 2D projected silhouettes (6A/6C) if device frame budget permits.