//! Runtime bridge between `sliver_baker` (LightGraph, static bake, zero-alloc BFS) and `sliver_engine`.

use crate::entity::{EntityDrawSpan, EntityMotion, EntityWorld, SHADOW_MARGIN, shadow_basis};
use crate::raster::{MAX_RASTER_POINT_LIGHTS, PointLightSpec, ShadowDecal};
use crate::raycast;
use crate::scene::{MaterialFlags, NO_TEX, SKY_TEX, Texture, Tri};
use crate::wad::WadLightHint;
use sliver_baker::direct::{
    BakeConfig, BakedVertex, StaticLight, SunLight, VertexInput, bake_graph_static_with_sky,
    quantize_light_u8, soft_compress_rgb,
};
use sliver_baker::dynamic::{BfsConfig, evaluate_vertex_rgb_u8};
use sliver_baker::graph::{DynamicLayer, LightGraph};
use sliver_baker::ini::LightProfile;
use sliver_baker::lightmap::{
    LightmapAtlas, LightmapConfig, LightmapTriInput, bake_lightmap_atlas_radiosity, inset_toward,
    surface_basis,
};
use sliver_baker::radiosity::RadiosityConfig;
use sliver_baker::raycast::{Bvh, Triangle};
use sliver_baker::seeder::{SeedConfig, seed_light_graph};
use sliver_baker::subdivide::{SubdivConfig, SubdivTriangle, SubdivVertex, subdivide_mesh};
use sliver_baker::weights::{DEFAULT_RAY_BIAS, VertexBinding, compute_vertex_binding};
use sliver_math::Vec3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

mod doors;
mod dynamic;
mod geom;
mod graph_env;
mod node_grid;
mod point_bake;
mod point_lights;
mod presets;
mod reactive_gi;
mod scene_prep;
#[cfg(test)]
mod tests;

use doors::*;
use geom::*;
pub use graph_env::*;
use node_grid::*;
use point_bake::*;
pub use point_lights::*;
pub use presets::*;
use reactive_gi::*;
use scene_prep::*;

const SOFT_THRESHOLD: f32 = 0.85;
const CONTACT_ALPHA: f32 = 0.45;
const VIS_UNSEEN: f32 = -1.0;
const VIS_SMOOTH_ALPHA: f32 = 0.60;
/// `LightGraph::dir_{x,y,z}` defaults to `(0, -1, 0)` (light travel direction).
/// Flip to `true` if `sliver_baker::direct` stores vectors pointing toward the light instead.
const GRAPH_DIR_POINTS_TO_LIGHT: bool = false;

/// Maximum wall probe range encoded in `GraphEnv::face_dist` (`255` = open).
pub const ENV_MAX_DIST: f32 = 6.0;
pub const ENV_OPEN_DIST: u8 = 255;

const GI_SMOOTH_ALPHA: f32 = 0.28;
const GI_FLASHLIGHT_GAIN: f32 = 0.42;
const GI_POINT_GAIN: f32 = 0.26;
/// Safe sprint margin (meters) beyond a light's range to wake it before the player can arrive.
const SAFE_RUN_MARGIN: f32 = 5.0;
/// Extra hysteresis band (meters) beyond `SAFE_RUN_MARGIN` before a light goes back to sleep.
const LIGHT_HYSTERESIS_MARGIN: f32 = 3.5;
/// Virtual walking distance penalty (meters) across a closed door edge on `LightGraph`.
const CLOSED_DOOR_GRAPH_PENALTY: f32 = 6.0;
/// Maximum `LightGraph` walking distance precomputed around the player's current node.
const MAX_REACH_GRAPH_DIST: f32 = 28.0;
/// Maximum sleeping lights synchronized and woken per frame to prevent spikes when returning.
const MAX_WAKES_PER_FRAME: usize = 2;
/// Per-frame time budget (ms) for incremental dynamic point-light lightmap baking.
const POINT_BAKE_BUDGET_MS: f64 = if cfg!(test) { 10_000.0 } else { 3.0 };
/// Triangles processed per parallel batch while incrementally baking a dynamic point light.
const POINT_BAKE_CHUNK_TRIS: usize = 256;

const CARDINAL_DIRS: [Vec3; 6] = [
    Vec3::new(1.0, 0.0, 0.0),
    Vec3::new(-1.0, 0.0, 0.0),
    Vec3::new(0.0, 1.0, 0.0),
    Vec3::new(0.0, -1.0, 0.0),
    Vec3::new(0.0, 0.0, 1.0),
    Vec3::new(0.0, 0.0, -1.0),
];

/// Active reactive Global Illumination solver mode (switchable live for benchmarking).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GiMode {
    Off,
    /// Zero runtime BVH raycasts: marches `NodeGrid` + 6-face `GraphEnv` + graph topology.
    PureGraph,
    /// Exact BVH ray hits injected into the same `LightGraph` 2-hop bounce network.
    Hybrid,
}

impl GiMode {
    pub fn next(self) -> Self {
        match self {
            Self::PureGraph => Self::Hybrid,
            Self::Hybrid => Self::Off,
            Self::Off => Self::PureGraph,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::PureGraph => "PURE-GRAPH",
            Self::Hybrid => "HYBRID-BVH",
        }
    }
}

/// Baked lighting state + zero-allocation per-frame dynamic propagation for one scene.
pub struct SceneLighting {
    pub graph: LightGraph,
    pub dyn_layer: DynamicLayer,
    /// Static lightmap atlas (when present, `tri.vlight` stores additive dynamic light only).
    pub lightmap: Option<LightmapAtlas>,
    /// Unmodified static lightmap luxels for exact restoration when point lights change or clear.
    static_luxels: Vec<u32>,
    /// Lazily allocated per-luxel linear RGB accumulation for stationary point lights.
    lm_point_accum: Vec<[f32; 3]>,
    lm_point_dirty: Vec<u32>,
    lm_point_flags: Vec<u8>,
    /// Current per-frame budget (ms) for incremental point-light baking.
    point_bake_budget_ms: f64,
    bvh: Bvh,
    baked_tris: Vec<[BakedVertex; 3]>,
    /// Cached static-only `u8` RGB per triangle vertex.
    static_u8: Vec<[[u8; 3]; 3]>,
    /// Cached `static + stationary point lights` `u8` RGB per triangle vertex.
    point_base_u8: Vec<[[u8; 3]; 3]>,
    /// Accumulated linear RGB contribution of stationary point lights per triangle vertex.
    point_accum: Vec<[[f32; 3]; 3]>,
    point_dirty_tris: Vec<u32>,
    point_flags: Vec<u8>,
    cached_points: Vec<CachedPointLight>,
    pending_bakes: Vec<PendingPointBake>,
    bake_pool: Option<rayon::ThreadPool>,
    active_point_lights: Vec<u16>,
    waking_point_lights: Vec<u16>,
    /// Unique `(pos, normal)` vertex index per triangle corner to deduplicate flashlight raycasts.
    tri_uvert: Vec<[u32; 3]>,
    /// Per-unique-vertex temporal visibility cache (`VIS_UNSEEN` when outside the beam).
    uvert_vis: Vec<f32>,
    uvert_spot: Vec<f32>,
    uvert_stamp: Vec<u32>,
    frame_stamp: u32,
    /// Deduplicated candidate triangle indices touched by the flashlight this frame.
    cand_tris: Vec<u32>,
    scratch_cands: Vec<u32>,
    /// Triangle indices modified by the flashlight on the previous frame.
    dirty_tris: Vec<u32>,
    /// Per-triangle state bits: bit 0 = dirty on previous frame, bit 1 = candidate in current frame.
    dirty_flags: Vec<u8>,
    /// Per-position cache for `sample_graph_probe` (avoids rescanning `LightGraph` for idle doors/props).
    probe_cache: HashMap<[u32; 3], ([f32; 3], Vec3, f32, u32)>,
    probe_epoch: u32,
    dyn_gi_epoch: u32,
    probe_cache_gi_epoch: u32,
    /// Active omnidirectional dynamic lights evaluated alongside the flashlight.
    pub point_lights: Vec<DynamicPointLight>,
    pub flashlight_profile: LightProfile,
    pub bfs_config: BfsConfig,
    pub player_anchor: u16,
    pub flashlight_on: bool,
    pub last_visited_nodes: usize,
    /// Reactive GI mode (`PureGraph` by default; toggleable live against `Hybrid` and `Off`).
    pub gi_mode: GiMode,
    gi: ReactiveGiState,
    door_epoch: u32,
    static_synced: bool,
}

impl SceneLighting {
    /// Subdivides `raw_tris` for Variant 7A Gouraud resolution, seeds a `LightGraph`,
    /// runs the parallel static bake, and returns `(render_tris, SceneLighting)`.
    pub fn bake(
        raw_tris: &[Tri],
        textures: &[Texture],
        lights: &[StaticLight],
        priority_seeds: &[[f32; 3]],
        ambient_floor: f32,
        max_edge_len: f32,
        is_wad: bool,
    ) -> (Vec<Tri>, Self) {
        let mut render_tris = subdivide_world_tris(raw_tris, max_edge_len, 4);
        let bvh = build_bvh_from_tris(&render_tris);

        let mut seed_verts = Vec::with_capacity(render_tris.len() * 3);
        for tri in &render_tris {
            let n = tri.normal();
            let nv = [n.x, n.y, n.z];
            for p in [tri.p0, tri.p1, tri.p2] {
                seed_verts.push(VertexInput {
                    pos: [p.x, p.y, p.z],
                    normal: nv,
                });
            }
        }

        let seed_cfg = SeedConfig {
            min_spacing: if is_wad { 2.6 } else { 2.2 },
            max_edge_dist: if is_wad { 5.2 } else { 4.8 },
            max_patch_passes: 2,
            ..SeedConfig::default()
        };
        let mut graph = seed_light_graph(&bvh, &seed_verts, priority_seeds, seed_cfg);
        let tints = estimate_node_tints(&graph, &render_tris, textures);

        let sky_bvh = build_sky_bvh_from_tris(&render_tris);
        let bake_cfg = BakeConfig {
            sun: sky_bvh.as_ref().map(|_| SunLight::default_outdoor()),
            ..BakeConfig::default()
        };
        let indirect = bake_graph_static_with_sky(
            &mut graph,
            &bvh,
            sky_bvh.as_ref(),
            lights,
            &tints,
            bake_cfg,
        );

        const EMISSIVE_RADIOSITY_GAIN: f32 = 3.0;
        let sky_emit = bake_cfg.sun.map_or([0.0; 3], |sun| {
            let s = sun.sky_intensity * 1.8;
            [
                sun.sky_color[0] * s,
                sun.sky_color[1] * s,
                sun.sky_color[2] * s,
            ]
        });
        let tri_albedo = compute_tri_albedos(&render_tris, textures);
        let mut lm_inputs = Vec::with_capacity(render_tris.len());
        for (tri_idx, tri) in render_tris.iter().enumerate() {
            let n = tri.normal();
            let floor = if is_wad {
                ambient_floor + 0.04 * (tri.light as f32 / 255.0)
            } else {
                ambient_floor
            };
            let emissive = if tri.mat_flags.contains(MaterialFlags::EMISSIVE) {
                let a = tri_albedo[tri_idx];
                [
                    a[0] * EMISSIVE_RADIOSITY_GAIN,
                    a[1] * EMISSIVE_RADIOSITY_GAIN,
                    a[2] * EMISSIVE_RADIOSITY_GAIN,
                ]
            } else if tri.tex_id == SKY_TEX {
                sky_emit
            } else {
                [0.0; 3]
            };
            lm_inputs.push(LightmapTriInput {
                p: [
                    [tri.p0.x, tri.p0.y, tri.p0.z],
                    [tri.p1.x, tri.p1.y, tri.p1.z],
                    [tri.p2.x, tri.p2.y, tri.p2.z],
                ],
                normal: [n.x, n.y, n.z],
                ambient_floor: floor,
                emissive,
                skip: tri.tex_id == SKY_TEX
                    || tri.mat_flags.contains(MaterialFlags::UNLIT)
                    || tri.mat_flags.contains(MaterialFlags::ADDITIVE),
            });
        }
        #[allow(unused_mut)]
        let mut rad_cfg = RadiosityConfig::default();
        #[cfg(not(test))]
        if let Ok(val) = std::env::var("SLIVER_RADIOSITY") {
            use sliver_baker::radiosity::RadiosityMode;
            rad_cfg.mode = match val.trim().to_ascii_lowercase().as_str() {
                "off" | "0" | "legacy" => RadiosityMode::LegacyGraph,
                "direct" => RadiosityMode::DirectOnly,
                "only" | "indirect" => RadiosityMode::IndirectOnly,
                _ => RadiosityMode::Combined,
            };
        }
        #[allow(unused_mut)]
        let mut lm_cfg = LightmapConfig::default();
        // Offline knob: world meters per luxel (e.g. `SLIVER_LUXEL=0.075` for 4x luxel density).
        #[cfg(not(test))]
        if let Some(v) = std::env::var("SLIVER_LUXEL")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
        {
            lm_cfg.luxel_size = v.clamp(0.04, 0.5);
        }
        #[cfg(not(test))]
        let rad_t0 = std::time::Instant::now();
        let (atlas, rad_stats) = bake_lightmap_atlas_radiosity(
            &lm_inputs,
            &tri_albedo,
            &mut graph,
            &indirect,
            &bvh,
            sky_bvh.as_ref(),
            lights,
            bake_cfg,
            lm_cfg,
            rad_cfg,
        );
        #[cfg(not(test))]
        eprintln!(
            "[BAKE] radiosity ({:?}): {} patches ({} emitters), {} links, {} bounces | ind avg=({:.2},{:.2},{:.2}) max=({:.2},{:.2},{:.2}) in {:.2}s",
            rad_cfg.mode,
            rad_stats.num_patches,
            rad_stats.num_emitters,
            rad_stats.num_links,
            rad_stats.bounces_run,
            rad_stats.avg_indirect[0],
            rad_stats.avg_indirect[1],
            rad_stats.avg_indirect[2],
            rad_stats.max_indirect[0],
            rad_stats.max_indirect[1],
            rad_stats.max_indirect[2],
            rad_t0.elapsed().as_secs_f32(),
        );
        #[cfg(test)]
        let _ = rad_stats;

        let (tri_uvert, uvert_count) = build_unique_vertex_map(&render_tris);
        let dyn_layer = DynamicLayer::new(graph.num_nodes());
        let mut baked_tris = Vec::with_capacity(render_tris.len());
        let mut static_u8 = Vec::with_capacity(render_tris.len());

        for (tri_idx, tri) in render_tris.iter_mut().enumerate() {
            let upward = tri.normal().y >= 0.7;
            let bv = BakedVertex {
                static_rgb: [0.0; 3],
                binding: VertexBinding::EMPTY,
                upward_facing: upward,
            };
            tri.lm_uv = atlas.tri_uvs[tri_idx];
            tri.vlight = [[0, 0, 0]; 3];
            baked_tris.push([bv; 3]);
            static_u8.push([[0, 0, 0]; 3]);
        }
        populate_vertex_bindings(
            &graph,
            &bvh,
            &render_tris,
            &tri_uvert,
            uvert_count,
            &mut baked_tris,
        );

        let world_bvh = raycast::build_scene_bvh(&render_tris);
        let env = build_graph_env(&graph, &render_tris, &world_bvh, &tri_albedo);
        let gi = ReactiveGiState::new(&graph, env, &baked_tris, tri_albedo);

        let dirty_flags = vec![0u8; render_tris.len()];
        let point_base_u8 = static_u8.clone();
        let point_accum = vec![[[0.0f32; 3]; 3]; render_tris.len()];
        let point_flags = vec![0u8; render_tris.len()];
        let static_luxels = atlas.luxels.clone();
        let state = Self {
            graph,
            dyn_layer,
            lightmap: Some(atlas),
            dyn_gi_epoch: 0,
            probe_cache_gi_epoch: 0,
            active_point_lights: Vec::with_capacity(16),
            waking_point_lights: Vec::with_capacity(16),
            static_luxels,
            lm_point_accum: Vec::new(),
            lm_point_dirty: Vec::new(),
            lm_point_flags: Vec::new(),
            point_bake_budget_ms: POINT_BAKE_BUDGET_MS,
            bvh,
            baked_tris,
            static_u8,
            point_base_u8,
            point_accum,
            point_dirty_tris: Vec::with_capacity(2048),
            point_flags,
            probe_cache: HashMap::with_capacity(64),
            probe_epoch: 0,
            cached_points: Vec::new(),
            tri_uvert,
            uvert_vis: vec![VIS_UNSEEN; uvert_count],
            uvert_spot: vec![0.0; uvert_count],
            uvert_stamp: vec![0; uvert_count],
            frame_stamp: 0,
            cand_tris: Vec::with_capacity(2048),
            scratch_cands: Vec::with_capacity(2048),
            dirty_tris: Vec::with_capacity(2048),
            dirty_flags,
            point_lights: Vec::new(),
            flashlight_profile: default_flashlight_profile(),
            bfs_config: BfsConfig::default(),
            player_anchor: 0,
            flashlight_on: true,
            last_visited_nodes: 0,
            gi_mode: GiMode::Hybrid,
            gi,
            door_epoch: 0,
            static_synced: true,
            pending_bakes: Vec::new(),
            bake_pool: build_bake_pool(),
        };
        (render_tris, state)
    }
}

impl SceneLighting {
    /// Read-only access to baked per-triangle vertex payloads for `.slvg` export.
    pub fn baked_tris(&self) -> &[[BakedVertex; 3]] {
        &self.baked_tris
    }
}

impl SceneLighting {
    /// Read-only access to the 6-face node environment table for `.slvg` export.
    pub fn graph_env(&self) -> &GraphEnv {
        &self.gi.env
    }
}

impl SceneLighting {
    /// Returns `(mode_label, total_nodes, active_gi_nodes, updated_gi_tris)`.
    pub fn gi_stats(&self) -> (&'static str, usize, usize, usize) {
        (
            self.gi_mode.label(),
            self.graph.num_nodes(),
            self.gi.last_active_nodes,
            self.gi.last_dirty_tris,
        )
    }
}

impl SceneLighting {
    /// Restores a baked `SceneLighting` loaded from `.slvg` without running `bake()`.
    /// Recomputes `static_u8`, updates `render_tris[i].vlight`, and rebuilds the raycast BVH.
    pub fn from_baked(
        render_tris: &mut [Tri],
        textures: &[Texture],
        graph: LightGraph,
        mut baked_tris: Vec<[BakedVertex; 3]>,
        lightmap: Option<LightmapAtlas>,
        env: Option<GraphEnv>,
    ) -> Result<Self, &'static str> {
        graph.validate()?;
        if baked_tris.len() != render_tris.len() {
            return Err("baked_tris length does not match render_tris");
        }
        if let Some(lm) = lightmap.as_ref()
            && lm.tri_uvs.len() != render_tris.len()
        {
            return Err("lightmap tri_uvs length does not match render_tris");
        }
        let bvh = build_bvh_from_tris(render_tris);
        let (tri_uvert, uvert_count) = build_unique_vertex_map(render_tris);
        let dyn_layer = DynamicLayer::new(graph.num_nodes());
        let mut static_u8 = Vec::with_capacity(render_tris.len());

        if let Some(lm) = lightmap.as_ref() {
            for (tri, &uvs) in render_tris.iter_mut().zip(&lm.tri_uvs) {
                tri.lm_uv = uvs;
                tri.vlight = [[0, 0, 0]; 3];
                static_u8.push([[0, 0, 0]; 3]);
            }
            let has_bindings = baked_tris
                .iter()
                .any(|t| t.iter().any(|bv| !bv.binding.is_empty()));
            if !has_bindings && graph.num_nodes() > 0 {
                populate_vertex_bindings(
                    &graph,
                    &bvh,
                    render_tris,
                    &tri_uvert,
                    uvert_count,
                    &mut baked_tris,
                );
            }
        } else {
            for (tri, baked) in render_tris.iter_mut().zip(&baked_tris) {
                let s_rgb = [
                    evaluate_vertex_rgb_u8(&baked[0], &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
                    evaluate_vertex_rgb_u8(&baked[1], &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
                    evaluate_vertex_rgb_u8(&baked[2], &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
                ];
                tri.vlight = s_rgb;
                static_u8.push(s_rgb);
            }
        }

        let world_bvh = raycast::build_scene_bvh(render_tris);
        let tri_albedo = compute_tri_albedos(render_tris, textures);
        let env = match env {
            Some(e) if e.len() == graph.num_nodes() => e,
            _ => build_graph_env(&graph, render_tris, &world_bvh, &tri_albedo),
        };
        let gi = ReactiveGiState::new(&graph, env, &baked_tris, tri_albedo);
        let dirty_flags = vec![0u8; render_tris.len()];
        let point_base_u8 = static_u8.clone();
        let point_accum = vec![[[0.0f32; 3]; 3]; render_tris.len()];
        let point_flags = vec![0u8; render_tris.len()];
        let static_luxels = lightmap
            .as_ref()
            .map(|lm| lm.luxels.clone())
            .unwrap_or_default();
        Ok(Self {
            graph,
            dyn_layer,
            lightmap,
            dyn_gi_epoch: 0,
            probe_cache_gi_epoch: 0,
            active_point_lights: Vec::with_capacity(16),
            waking_point_lights: Vec::with_capacity(16),
            static_luxels,
            lm_point_accum: Vec::new(),
            lm_point_dirty: Vec::new(),
            lm_point_flags: Vec::new(),
            point_bake_budget_ms: POINT_BAKE_BUDGET_MS,
            bvh,
            baked_tris,
            static_u8,
            point_base_u8,
            point_accum,
            point_dirty_tris: Vec::with_capacity(2048),
            point_flags,
            probe_cache: HashMap::with_capacity(64),
            probe_epoch: 0,
            cached_points: Vec::new(),
            tri_uvert,
            uvert_vis: vec![VIS_UNSEEN; uvert_count],
            uvert_spot: vec![0.0; uvert_count],
            uvert_stamp: vec![0; uvert_count],
            frame_stamp: 0,
            cand_tris: Vec::with_capacity(2048),
            scratch_cands: Vec::with_capacity(2048),
            dirty_tris: Vec::with_capacity(2048),
            dirty_flags,
            point_lights: Vec::new(),
            flashlight_profile: default_flashlight_profile(),
            bfs_config: BfsConfig::default(),
            player_anchor: 0,
            flashlight_on: true,
            last_visited_nodes: 0,
            gi_mode: GiMode::Hybrid,
            gi,
            door_epoch: 0,
            static_synced: true,
            pending_bakes: Vec::new(),
            bake_pool: build_bake_pool(),
        })
    }
}

impl SceneLighting {
    /// Runs once per frame BEFORE strip rasterization / SBS dispatch (zero heap allocations on steady frames).
    pub fn update_frame(
        &mut self,
        render_tris: &mut [Tri],
        world_bvh: &sliver_math::Bvh,
        cam_pos: Vec3,
        cam_fwd: Vec3,
    ) -> usize {
        if self.graph.num_nodes() == 0 || render_tris.len() != self.baked_tris.len() {
            self.last_visited_nodes = 0;
            return 0;
        }

        self.probe_epoch = self.probe_epoch.wrapping_add(1);
        self.gi.update_reach_map(&self.graph, cam_pos);
        self.sync_point_lights(render_tris, world_bvh, cam_pos, cam_fwd);

        // Lightmapped scenes evaluate the flashlight analytically per 16 px span in `raster.rs`.
        // `tri.vlight` carries reactive Global Illumination bounce on top of the static lightmap.
        if self.lightmap.is_some() {
            let active_gi = self.update_reactive_gi(render_tris, world_bvh, cam_pos, cam_fwd);
            self.last_visited_nodes = active_gi + self.active_point_lights.len();
            return self.last_visited_nodes;
        }

        if !self.flashlight_on || self.lightmap.is_some() {
            let active_pts = self.point_lights.len();
            self.last_visited_nodes = active_pts;
            if !self.static_synced {
                for &idx in &self.dirty_tris {
                    let i = idx as usize;
                    render_tris[i].vlight = self.point_base_u8[i];
                    for &uv in &self.tri_uvert[i] {
                        self.uvert_vis[uv as usize] = VIS_UNSEEN;
                    }
                    self.dirty_flags[i] = 0;
                }
                self.dirty_tris.clear();
                self.static_synced = true;
            }
            return active_pts;
        }

        let prof = self.flashlight_profile.clone();
        self.static_synced = false;
        self.frame_stamp = self.frame_stamp.wrapping_add(1);
        if self.frame_stamp == 0 {
            self.uvert_stamp.fill(0);
            self.frame_stamp = 1;
        }
        let stamp = self.frame_stamp;

        let range_sq = prof.range * prof.range;
        let inv_range_span = 1.0 / (1.0 - prof.f_range).max(1e-4);
        let cam_orig = [cam_pos.x, cam_pos.y, cam_pos.z];
        let max_tri_r2 = (prof.range + 3.0) * (prof.range + 3.0);

        // Precompute up to 3 collision-safe flashlight lens origins for soft shadow penumbras.
        let mut lens_origins = [cam_orig; 3];
        let mut lens_count = 1usize;
        let raw_right = cam_fwd.cross(Vec3::new(0.0, 1.0, 0.0));
        let r_len = raw_right.len();
        let cam_right = if r_len > 1e-4 {
            raw_right * (1.0 / r_len)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        for sign in [-0.10f32, 0.10f32] {
            let p = cam_pos + cam_right * sign;
            let cand = [p.x, p.y, p.z];
            if self.bvh.has_line_of_sight(cam_orig, cand) {
                lens_origins[lens_count] = cand;
                lens_count += 1;
            }
        }

        self.cand_tris.clear();
        world_bvh.query_sphere(cam_pos, prof.range + 2.5, &mut self.scratch_cands);
        for &idx in &self.scratch_cands {
            let i = idx as usize;
            if (self.dirty_flags[i] & 2) == 0 {
                self.dirty_flags[i] |= 2;
                self.cand_tris.push(idx);
            }
        }

        // Restore triangles that were lit last frame and have now left the query sphere.
        for &idx in &self.dirty_tris {
            let i = idx as usize;
            if (self.dirty_flags[i] & 2) == 0 {
                render_tris[i].vlight = self.point_base_u8[i];
                for &uv in &self.tri_uvert[i] {
                    self.uvert_vis[uv as usize] = VIS_UNSEEN;
                }
                self.dirty_flags[i] = 0;
            }
        }
        self.dirty_tris.clear();

        // Evaluate continuous spotlight on triangles within the query sphere, deduplicated by unique vertex.
        for &idx_u32 in &self.cand_tris {
            let tri_idx = idx_u32 as usize;
            let was_dirty = (self.dirty_flags[tri_idx] & 1) != 0;
            self.dirty_flags[tri_idx] = 0;

            let tri = &mut render_tris[tri_idx];
            if tri.tex_id == SKY_TEX {
                continue;
            }
            let baked = &self.baked_tris[tri_idx];
            let base_rgb = self.point_base_u8[tri_idx];

            let tri_centroid = (tri.p0 + tri.p1 + tri.p2) * (1.0 / 3.0);
            let n = tri.normal();
            // Skip triangles facing away from the camera (with SBS eye-offset slack).
            if n.dot(cam_pos - tri.p0) <= -0.15 {
                if was_dirty {
                    tri.vlight = base_rgb;
                }
                continue;
            }
            let cx = tri_centroid.x - cam_pos.x;
            let cy = tri_centroid.y - cam_pos.y;
            let cz = tri_centroid.z - cam_pos.z;
            let c_d2 = cx * cx + cy * cy + cz * cz;
            let c_fwd = cx * cam_fwd.x + cy * cam_fwd.y + cz * cam_fwd.z;

            let mut can_spot =
                c_d2 <= max_tri_r2 && c_fwd > -3.0 && -(n.x * cx + n.y * cy + n.z * cz) > 0.0;
            if can_spot && c_d2 > 16.0 {
                let qx = cx + cam_fwd.x * 1.5;
                let qy = cy + cam_fwd.y * 1.5;
                let qz = cz + cam_fwd.z * 1.5;
                let q_dot = qx * cam_fwd.x + qy * cam_fwd.y + qz * cam_fwd.z;
                let q_len2 = qx * qx + qy * qy + qz * qz;
                // Wide ~72 deg cone rejection only beyond 5m so near corners never clip.
                if q_dot <= 0.0 || q_dot * q_dot < 0.09 * q_len2 {
                    can_spot = false;
                }
            }

            if !can_spot {
                if was_dirty {
                    tri.vlight = base_rgb;
                }
                continue;
            }

            let mut any_in_beam = false;
            let verts_pos = [tri.p0, tri.p1, tri.p2];
            let uverts = self.tri_uvert[tri_idx];
            let pt_acc = self.point_accum[tri_idx];

            for k in 0..3 {
                let uv_idx = uverts[k] as usize;
                let spot = if self.uvert_stamp[uv_idx] == stamp {
                    let s = self.uvert_spot[uv_idx];
                    if s > 0.0 {
                        any_in_beam = true;
                    }
                    s
                } else {
                    let vp = verts_pos[k];
                    let sample_pos = [vp.x + n.x * 0.02, vp.y + n.y * 0.02, vp.z + n.z * 0.02];
                    let mut computed_spot = 0.0f32;
                    let mut in_beam = false;
                    let dx = vp.x - cam_pos.x;
                    let dy = vp.y - cam_pos.y;
                    let dz = vp.z - cam_pos.z;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    let fwd_dist = dx * cam_fwd.x + dy * cam_fwd.y + dz * cam_fwd.z;

                    if d2 > 1e-6 && d2 < range_sq && fwd_dist > -0.25 {
                        let d = d2.sqrt();
                        let inv_d = 1.0 / d;
                        let lx = dx * inv_d;
                        let ly = dy * inv_d;
                        let lz = dz * inv_d;

                        let cdx = dx + cam_fwd.x * 1.5;
                        let cdy = dy + cam_fwd.y * 1.5;
                        let cdz = dz + cam_fwd.z * 1.5;
                        let cd = (cdx * cdx + cdy * cdy + cdz * cdz).sqrt().max(1e-4);
                        let align = (cam_fwd.x * cdx + cam_fwd.y * cdy + cam_fwd.z * cdz) / cd;

                        if align > prof.cos_outer {
                            let denom = (prof.cos_inner - prof.cos_outer).max(1e-4);
                            let t = ((align - prof.cos_outer) / denom).clamp(0.0, 1.0);
                            let cone = t * t * (3.0 - 2.0 * t);
                            let raw_atten = 1.0 / (1.0 + prof.falloff_k * d2);
                            let atten =
                                ((raw_atten - prof.f_range) * inv_range_span).clamp(0.0, 1.0);
                            let ndl = -(n.x * lx + n.y * ly + n.z * lz);
                            if ndl > 0.0 {
                                let facing = ndl.min(1.0).sqrt();
                                let front_fade = ((fwd_dist + 0.25) / 0.5).clamp(0.0, 1.0);
                                let raw_spot = prof.intensity * atten * cone * facing * front_fade;
                                if raw_spot > 0.002 {
                                    in_beam = true;
                                    any_in_beam = true;
                                    let mut hits = 0u32;
                                    for &orig in &lens_origins[..lens_count] {
                                        let tx = sample_pos[0] - orig[0];
                                        let ty = sample_pos[1] - orig[1];
                                        let tz = sample_pos[2] - orig[2];
                                        let td2 = tx * tx + ty * ty + tz * tz;
                                        if td2 <= 1e-4 {
                                            hits += 1;
                                        } else {
                                            let td = td2.sqrt();
                                            let inv_td = 1.0 / td;
                                            let rdir = [tx * inv_td, ty * inv_td, tz * inv_td];
                                            let t_max = (td - 0.01).max(1e-4);
                                            if !self.bvh.any_hit(orig, rdir, 1e-4, t_max) {
                                                hits += 1;
                                            }
                                        }
                                    }
                                    let target_vis = hits as f32 / lens_count as f32;
                                    let prev = self.uvert_vis[uv_idx];
                                    let vis = if prev < 0.0 {
                                        target_vis
                                    } else {
                                        let next = prev + (target_vis - prev) * VIS_SMOOTH_ALPHA;
                                        if (target_vis - next).abs() < 0.01 {
                                            target_vis
                                        } else {
                                            next
                                        }
                                    };
                                    self.uvert_vis[uv_idx] = vis;
                                    computed_spot = raw_spot * vis;
                                }
                            }
                        }
                    }
                    if !in_beam && self.uvert_vis[uv_idx] >= 0.0 {
                        self.uvert_vis[uv_idx] = VIS_UNSEEN;
                    }
                    self.uvert_spot[uv_idx] = computed_spot;
                    self.uvert_stamp[uv_idx] = stamp;
                    computed_spot
                };

                if spot > 0.0 {
                    if self.lightmap.is_some() {
                        let raw = [
                            pt_acc[k][0] + prof.color[0] * spot,
                            pt_acc[k][1] + prof.color[1] * spot,
                            pt_acc[k][2] + prof.color[2] * spot,
                        ];
                        let comp = soft_compress_rgb(raw, SOFT_THRESHOLD);
                        tri.vlight[k] = [
                            quantize_light_u8(comp[0]),
                            quantize_light_u8(comp[1]),
                            quantize_light_u8(comp[2]),
                        ];
                    } else {
                        let mut eval_bv = baked[k];
                        eval_bv.static_rgb[0] += pt_acc[k][0] + prof.color[0] * spot;
                        eval_bv.static_rgb[1] += pt_acc[k][1] + prof.color[1] * spot;
                        eval_bv.static_rgb[2] += pt_acc[k][2] + prof.color[2] * spot;
                        tri.vlight[k] = evaluate_vertex_rgb_u8(
                            &eval_bv,
                            &self.dyn_layer,
                            SOFT_THRESHOLD,
                            CONTACT_ALPHA,
                        );
                    }
                } else {
                    tri.vlight[k] = base_rgb[k];
                }
            }

            if any_in_beam {
                self.dirty_flags[tri_idx] = 1;
                self.dirty_tris.push(idx_u32);
            }
        }

        let visited = self.dirty_tris.len() + self.point_lights.len();
        self.last_visited_nodes = visited;
        visited
    }
}
