//! Runtime bridge between `sliver_baker` (LightGraph, static bake, zero-alloc BFS) and `sliver_engine`.

use crate::entity::{EntityWorld, SHADOW_MARGIN, shadow_basis};
use crate::raster::ShadowDecal;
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
    LightmapAtlas, LightmapConfig, LightmapTriInput, bake_lightmap_atlas, inset_toward,
    resolve_chart_sample_pos, surface_basis,
};
use sliver_baker::raycast::{Bvh, Triangle};
use sliver_baker::seeder::{SeedConfig, seed_light_graph};
use sliver_baker::subdivide::{SubdivConfig, SubdivTriangle, SubdivVertex, subdivide_mesh};
use sliver_baker::weights::{DEFAULT_RAY_BIAS, VertexBinding, compute_vertex_binding};
use sliver_math::Vec3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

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

/// Compact 6-face geometric/albedo environment summary per `LightGraph` node (24 bytes/node).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphEnv {
    /// Average wall albedo in `+X, -X, +Y, -Y, +Z, -Z` cones.
    pub face_albedo: Vec<[[u8; 3]; 6]>,
    /// Quantized nearest wall distance (`0..=254` -> `0..=ENV_MAX_DIST`, `255` = open).
    pub face_dist: Vec<[u8; 6]>,
}

impl GraphEnv {
    pub fn empty(num_nodes: usize) -> Self {
        Self {
            face_albedo: vec![[[115, 115, 115]; 6]; num_nodes],
            face_dist: vec![[ENV_OPEN_DIST; 6]; num_nodes],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.face_albedo.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.face_albedo.is_empty()
    }

    #[inline]
    pub fn face_dist_m(&self, node: usize, face: usize) -> f32 {
        let d = self.face_dist[node][face];
        if d == ENV_OPEN_DIST {
            ENV_MAX_DIST
        } else {
            f32::from(d) * (ENV_MAX_DIST / 254.0)
        }
    }

    #[inline]
    pub fn face_albedo_f32(&self, node: usize, face: usize) -> [f32; 3] {
        let c = self.face_albedo[node][face];
        [
            f32::from(c[0]) * (1.0 / 255.0),
            f32::from(c[1]) * (1.0 / 255.0),
            f32::from(c[2]) * (1.0 / 255.0),
        ]
    }

    /// Precomputes average wall tint per node for 2nd-hop color bleeding.
    fn compute_avg_albedos(&self) -> Vec<[f32; 3]> {
        let n = self.len();
        let mut out = vec![[0.45f32; 3]; n];
        for (i, dst) in out.iter_mut().enumerate() {
            let mut sum = [0.0f32; 3];
            let mut count = 0.0f32;
            for f in 0..6 {
                if self.face_dist[i][f] < ENV_OPEN_DIST {
                    let c = self.face_albedo_f32(i, f);
                    sum[0] += c[0];
                    sum[1] += c[1];
                    sum[2] += c[2];
                    count += 1.0;
                }
            }
            if count > 0.0 {
                let inv = 1.0 / count;
                *dst = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            }
        }
        out
    }
}

/// Uniform 3D CSR spatial grid for O(1) `LightGraph` node lookups regardless of graph density.
struct NodeGrid {
    min: Vec3,
    inv_cell: f32,
    nx: usize,
    ny: usize,
    nz: usize,
    cell_offsets: Vec<u32>,
    cell_nodes: Vec<u16>,
}

impl NodeGrid {
    fn build(graph: &LightGraph) -> Self {
        let n = graph.num_nodes();
        if n == 0 {
            return Self {
                min: Vec3::ZERO,
                inv_cell: 0.5,
                nx: 1,
                ny: 1,
                nz: 1,
                cell_offsets: vec![0, 0],
                cell_nodes: Vec::new(),
            };
        }

        let (mut min_x, mut min_y, mut min_z) = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let (mut max_x, mut max_y, mut max_z) =
            (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for i in 0..n {
            min_x = min_x.min(graph.pos_x[i]);
            min_y = min_y.min(graph.pos_y[i]);
            min_z = min_z.min(graph.pos_z[i]);
            max_x = max_x.max(graph.pos_x[i]);
            max_y = max_y.max(graph.pos_y[i]);
            max_z = max_z.max(graph.pos_z[i]);
        }
        let min = Vec3::new(min_x - 0.1, min_y - 0.1, min_z - 0.1);
        let span_x = (max_x - min_x + 0.2).max(1.0);
        let span_y = (max_y - min_y + 0.2).max(1.0);
        let span_z = (max_z - min_z + 0.2).max(1.0);

        let mut cell_size = 2.0f32;
        let (nx, ny, nz) = loop {
            let gx = ((span_x / cell_size).ceil() as usize).max(1);
            let gy = ((span_y / cell_size).ceil() as usize).max(1);
            let gz = ((span_z / cell_size).ceil() as usize).max(1);
            if gx.saturating_mul(gy).saturating_mul(gz) <= 65_536 {
                break (gx, gy, gz);
            }
            cell_size *= 1.35;
        };
        let inv_cell = 1.0 / cell_size;
        let total_cells = nx * ny * nz;

        let mut counts = vec![0u32; total_cells];
        let cell_of = |px: f32, py: f32, pz: f32| -> usize {
            let cx = (((px - min.x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let cy = (((py - min.y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let cz = (((pz - min.z) * inv_cell).floor() as isize).clamp(0, nz as isize - 1) as usize;
            (cz * ny + cy) * nx + cx
        };

        for i in 0..n {
            counts[cell_of(graph.pos_x[i], graph.pos_y[i], graph.pos_z[i])] += 1;
        }

        let mut cell_offsets = Vec::with_capacity(total_cells + 1);
        let mut acc = 0u32;
        cell_offsets.push(0);
        for &c in &counts {
            acc += c;
            cell_offsets.push(acc);
        }

        let mut write_pos = cell_offsets[..total_cells].to_vec();
        let mut cell_nodes = vec![0u16; n];
        for i in 0..n {
            let c = cell_of(graph.pos_x[i], graph.pos_y[i], graph.pos_z[i]);
            let slot = write_pos[c] as usize;
            cell_nodes[slot] = i as u16;
            write_pos[c] += 1;
        }

        Self {
            min,
            inv_cell,
            nx,
            ny,
            nz,
            cell_offsets,
            cell_nodes,
        }
    }

    #[inline]
    fn for_each_in_radius<F: FnMut(u16, f32)>(
        &self,
        graph: &LightGraph,
        pos: Vec3,
        radius: f32,
        mut f: F,
    ) {
        if self.cell_nodes.is_empty() || radius <= 0.0 {
            return;
        }
        let r2 = radius * radius;
        let x0 = (((pos.x - radius - self.min.x) * self.inv_cell).floor() as isize).max(0);
        let x1 = (((pos.x + radius - self.min.x) * self.inv_cell).floor() as isize)
            .min(self.nx as isize - 1);
        let y0 = (((pos.y - radius - self.min.y) * self.inv_cell).floor() as isize).max(0);
        let y1 = (((pos.y + radius - self.min.y) * self.inv_cell).floor() as isize)
            .min(self.ny as isize - 1);
        let z0 = (((pos.z - radius - self.min.z) * self.inv_cell).floor() as isize).max(0);
        let z1 = (((pos.z + radius - self.min.z) * self.inv_cell).floor() as isize)
            .min(self.nz as isize - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }

        for cz in z0..=z1 {
            let z_base = (cz as usize) * self.ny;
            for cy in y0..=y1 {
                let row_base = (z_base + cy as usize) * self.nx;
                for cx in x0..=x1 {
                    let cell = row_base + cx as usize;
                    let start = self.cell_offsets[cell] as usize;
                    let end = self.cell_offsets[cell + 1] as usize;
                    for &nid in &self.cell_nodes[start..end] {
                        let d2 = node_dist_sq(graph, nid, pos);
                        if d2 <= r2 {
                            f(nid, d2);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn query_nearest(&self, graph: &LightGraph, pos: Vec3, max_radius: f32) -> Option<(u16, f32)> {
        let mut best: Option<(u16, f32)> = None;
        self.for_each_in_radius(graph, pos, max_radius, |nid, d2| {
            if best.is_none_or(|(_, bd2)| d2 < bd2) {
                best = Some((nid, d2));
            }
        });
        best
    }

    /// Nearest node with unobstructed line of sight from `pos` and on the positive side of `normal`.
    #[inline]
    fn query_nearest_visible(
        &self,
        graph: &LightGraph,
        bvh: &Bvh,
        pos: Vec3,
        normal: Option<Vec3>,
        max_radius: f32,
    ) -> Option<(u16, f32)> {
        let mut best: Option<(u16, f32)> = None;
        let orig = [pos.x, pos.y, pos.z];
        self.for_each_in_radius(graph, pos, max_radius, |nid, d2| {
            if best.is_some_and(|(_, bd2)| d2 >= bd2) {
                return;
            }
            let ni = usize::from(nid);
            let np = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            if let Some(n) = normal
                && (np - pos).dot(n) < -0.02
            {
                return;
            }
            if bvh.has_line_of_sight(orig, [np.x, np.y, np.z]) {
                best = Some((nid, d2));
            }
        });
        best
    }
}

/// CSR inverse index mapping each `LightGraph` node to the static triangles bound to it.
struct NodeTriMap {
    offsets: Vec<u32>,
    tris: Vec<u32>,
}

impl NodeTriMap {
    fn build(num_nodes: usize, baked_tris: &[[BakedVertex; 3]]) -> Self {
        if num_nodes == 0 {
            return Self {
                offsets: vec![0],
                tris: Vec::new(),
            };
        }
        let mut counts = vec![0u32; num_nodes];
        let mut unique = [0u16; 12];
        for tri in baked_tris {
            let mut ulen = 0usize;
            for bv in tri {
                for k in 0..bv.binding.len() {
                    let nid = bv.binding.nodes[k];
                    if usize::from(nid) < num_nodes && !unique[..ulen].contains(&nid) {
                        unique[ulen] = nid;
                        ulen += 1;
                    }
                }
            }
            for &nid in &unique[..ulen] {
                counts[usize::from(nid)] += 1;
            }
        }

        let mut offsets = Vec::with_capacity(num_nodes + 1);
        let mut acc = 0u32;
        offsets.push(0);
        for &c in &counts {
            acc += c;
            offsets.push(acc);
        }
        let mut write_pos = offsets[..num_nodes].to_vec();
        let mut tris = vec![0u32; acc as usize];

        for (tri_idx, tri) in baked_tris.iter().enumerate() {
            let mut ulen = 0usize;
            for bv in tri {
                for k in 0..bv.binding.len() {
                    let nid = bv.binding.nodes[k];
                    if usize::from(nid) < num_nodes && !unique[..ulen].contains(&nid) {
                        unique[ulen] = nid;
                        ulen += 1;
                    }
                }
            }
            for &nid in &unique[..ulen] {
                let ni = usize::from(nid);
                tris[write_pos[ni] as usize] = tri_idx as u32;
                write_pos[ni] += 1;
            }
        }

        Self { offsets, tris }
    }

    #[inline]
    fn tris_for_node(&self, node: usize) -> &[u32] {
        let start = self.offsets[node] as usize;
        let end = self.offsets[node + 1] as usize;
        &self.tris[start..end]
    }
}

/// Reusable zero-allocation scratch buffers for reactive GI propagation and temporal smoothing.
struct ReactiveGiState {
    env: GraphEnv,
    node_avg_albedo: Vec<[f32; 3]>,
    node_grid: NodeGrid,
    node_tri_map: NodeTriMap,
    tri_albedo: Vec<[f32; 3]>,

    inject_rgb: Vec<[f32; 3]>,
    inject_stamp: Vec<u32>,
    inject_list: Vec<u16>,

    hop1_rgb: Vec<[f32; 3]>,
    hop1_dir: Vec<[f32; 3]>,
    hop1_stamp: Vec<u32>,
    hop1_list: Vec<u16>,

    target_rgb: Vec<[f32; 3]>,
    target_stamp: Vec<u32>,
    target_list: Vec<u16>,

    smooth_r: Vec<f32>,
    smooth_g: Vec<f32>,
    smooth_b: Vec<f32>,
    work_stamp: Vec<u32>,
    work_nodes: Vec<u16>,
    active_nodes: Vec<u16>,

    tri_flags: Vec<u8>,
    work_tris: Vec<u32>,
    stamp: u32,
    last_active_nodes: usize,
    last_dirty_tris: usize,
}

impl ReactiveGiState {
    fn new(
        graph: &LightGraph,
        env: GraphEnv,
        baked_tris: &[[BakedVertex; 3]],
        tri_albedo: Vec<[f32; 3]>,
    ) -> Self {
        let n = graph.num_nodes();
        let t = baked_tris.len();
        let node_avg_albedo = env.compute_avg_albedos();
        let node_grid = NodeGrid::build(graph);
        let node_tri_map = NodeTriMap::build(n, baked_tris);
        Self {
            env,
            node_avg_albedo,
            node_grid,
            node_tri_map,
            tri_albedo,
            inject_rgb: vec![[0.0; 3]; n],
            inject_stamp: vec![0; n],
            inject_list: Vec::with_capacity(n.min(128)),
            hop1_rgb: vec![[0.0; 3]; n],
            hop1_dir: vec![[0.0; 3]; n],
            hop1_stamp: vec![0; n],
            hop1_list: Vec::with_capacity(n.min(256)),
            target_rgb: vec![[0.0; 3]; n],
            target_stamp: vec![0; n],
            target_list: Vec::with_capacity(n.min(256)),
            smooth_r: vec![0.0; n],
            smooth_g: vec![0.0; n],
            smooth_b: vec![0.0; n],
            work_stamp: vec![0; n],
            work_nodes: Vec::with_capacity(n.min(256)),
            active_nodes: Vec::with_capacity(n.min(256)),
            tri_flags: vec![0; t],
            work_tris: Vec::with_capacity(t.min(1024)),
            stamp: 0,
            last_active_nodes: 0,
            last_dirty_tris: 0,
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.inject_stamp.fill(0);
            self.hop1_stamp.fill(0);
            self.target_stamp.fill(0);
            self.work_stamp.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    #[inline]
    fn add_inject(&mut self, node: u16, rgb: [f32; 3], stamp: u32) {
        let i = usize::from(node);
        if i >= self.inject_rgb.len() {
            return;
        }
        if self.inject_stamp[i] != stamp {
            self.inject_stamp[i] = stamp;
            self.inject_rgb[i] = rgb;
            self.inject_list.push(node);
        } else {
            self.inject_rgb[i][0] += rgb[0];
            self.inject_rgb[i][1] += rgb[1];
            self.inject_rgb[i][2] += rgb[2];
        }
    }

    #[inline]
    fn add_hop1(&mut self, node: u16, rgb: [f32; 3], dir: [f32; 3], stamp: u32) {
        let i = usize::from(node);
        let w = rgb[0].max(rgb[1]).max(rgb[2]);
        if self.hop1_stamp[i] != stamp {
            self.hop1_stamp[i] = stamp;
            self.hop1_rgb[i] = rgb;
            self.hop1_dir[i] = [dir[0] * w, dir[1] * w, dir[2] * w];
            self.hop1_list.push(node);
        } else {
            self.hop1_rgb[i][0] += rgb[0];
            self.hop1_rgb[i][1] += rgb[1];
            self.hop1_rgb[i][2] += rgb[2];
            self.hop1_dir[i][0] += dir[0] * w;
            self.hop1_dir[i][1] += dir[1] * w;
            self.hop1_dir[i][2] += dir[2] * w;
        }
    }

    #[inline]
    fn add_target(&mut self, node: u16, rgb: [f32; 3], stamp: u32) {
        let i = usize::from(node);
        if self.target_stamp[i] != stamp {
            self.target_stamp[i] = stamp;
            self.target_rgb[i] = rgb;
            self.target_list.push(node);
        } else {
            self.target_rgb[i][0] += rgb[0];
            self.target_rgb[i][1] += rgb[1];
            self.target_rgb[i][2] += rgb[2];
        }
    }
}

/// Runtime omnidirectional dynamic light (torches, flares, projectiles, explosions).
#[derive(Debug, Clone, Copy)]
pub struct DynamicPointLight {
    pub pos: Vec3,
    pub color: [f32; 3],
    pub range: f32,
    pub intensity: f32,
}

impl DynamicPointLight {
    pub fn new(pos: Vec3, color: [f32; 3], range: f32, intensity: f32) -> Self {
        Self {
            pos,
            color,
            range,
            intensity,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PointLightSig {
    pos: [u32; 3],
    color: [u32; 3],
    range: u32,
    intensity: u32,
}

impl PointLightSig {
    fn from_light(pl: &DynamicPointLight) -> Self {
        Self {
            pos: [pl.pos.x.to_bits(), pl.pos.y.to_bits(), pl.pos.z.to_bits()],
            color: [
                pl.color[0].to_bits(),
                pl.color[1].to_bits(),
                pl.color[2].to_bits(),
            ],
            range: pl.range.to_bits(),
            intensity: pl.intensity.to_bits(),
        }
    }
}

struct CachedPointLight {
    sig: PointLightSig,
    tri_deltas: Vec<(u32, [[f32; 3]; 3])>,
    lm_deltas: Vec<(u32, [f32; 3])>,
    gi_hybrid_inject: Vec<(u16, [f32; 3])>,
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

        let mut lm_inputs = Vec::with_capacity(render_tris.len());
        for tri in &render_tris {
            let n = tri.normal();
            let floor = if is_wad {
                ambient_floor + 0.10 * (tri.light as f32 / 255.0)
            } else {
                ambient_floor
            };
            lm_inputs.push(LightmapTriInput {
                p: [
                    [tri.p0.x, tri.p0.y, tri.p0.z],
                    [tri.p1.x, tri.p1.y, tri.p1.z],
                    [tri.p2.x, tri.p2.y, tri.p2.z],
                ],
                normal: [n.x, n.y, n.z],
                ambient_floor: floor,
                skip: tri.tex_id == SKY_TEX
                    || tri.mat_flags.contains(MaterialFlags::UNLIT)
                    || tri.mat_flags.contains(MaterialFlags::ADDITIVE),
            });
        }
        let atlas = bake_lightmap_atlas(
            &lm_inputs,
            &graph,
            &indirect,
            &bvh,
            sky_bvh.as_ref(),
            lights,
            bake_cfg,
            LightmapConfig::default(),
        );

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
        let tri_albedo = compute_tri_albedos(&render_tris, textures);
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
            static_luxels,
            lm_point_accum: Vec::new(),
            lm_point_dirty: Vec::new(),
            lm_point_flags: Vec::new(),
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
            gi_mode: GiMode::PureGraph,
            gi,
            static_synced: true,
        };
        (render_tris, state)
    }

    /// Read-only access to baked per-triangle vertex payloads for `.slvg` export.
    pub fn baked_tris(&self) -> &[[BakedVertex; 3]] {
        &self.baked_tris
    }

    /// Read-only access to the 6-face node environment table for `.slvg` export.
    pub fn graph_env(&self) -> &GraphEnv {
        &self.gi.env
    }

    /// Returns `(mode_label, total_nodes, active_gi_nodes, updated_gi_tris)`.
    pub fn gi_stats(&self) -> (&'static str, usize, usize, usize) {
        (
            self.gi_mode.label(),
            self.graph.num_nodes(),
            self.gi.last_active_nodes,
            self.gi.last_dirty_tris,
        )
    }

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
            static_luxels,
            lm_point_accum: Vec::new(),
            lm_point_dirty: Vec::new(),
            lm_point_flags: Vec::new(),
            bvh,
            baked_tris,
            static_u8,
            point_base_u8,
            point_accum,
            point_dirty_tris: Vec::with_capacity(2048),
            point_flags,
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
            probe_cache: HashMap::with_capacity(64),
            probe_epoch: 0,
            point_lights: Vec::new(),
            flashlight_profile: default_flashlight_profile(),
            bfs_config: BfsConfig::default(),
            player_anchor: 0,
            flashlight_on: true,
            last_visited_nodes: 0,
            gi_mode: GiMode::PureGraph,
            gi,
            static_synced: true,
        })
    }

    fn sync_point_lights(&mut self, render_tris: &mut [Tri], world_bvh: &sliver_math::Bvh) {
        let unchanged = self.point_lights.len() == self.cached_points.len()
            && self
                .point_lights
                .iter()
                .zip(&self.cached_points)
                .all(|(pl, c)| PointLightSig::from_light(pl) == c.sig);
        if unchanged {
            return;
        }

        if let Some(lm) = self.lightmap.as_mut() {
            let (lm_w, lm_h) = (lm.width, lm.height);
            let is_append_only = self.point_lights.len() > self.cached_points.len()
                && self
                    .point_lights
                    .iter()
                    .zip(&self.cached_points)
                    .all(|(pl, c)| PointLightSig::from_light(pl) == c.sig);

            if is_append_only {
                if self.lm_point_accum.is_empty() {
                    let len = self.static_luxels.len();
                    self.lm_point_accum.resize(len, [0.0; 3]);
                    self.lm_point_flags.resize(len, 0);
                }
                let start_idx = self.cached_points.len();
                for pl in &self.point_lights[start_idx..] {
                    let sig = PointLightSig::from_light(pl);
                    let lm_deltas = if pl.range > 0.0 && pl.intensity > 1e-4 {
                        world_bvh.query_sphere(pl.pos, pl.range + 0.5, &mut self.scratch_cands);
                        bake_point_light_lm_deltas(
                            pl,
                            render_tris,
                            &self.scratch_cands,
                            &self.bvh,
                            lm_w,
                            lm_h,
                        )
                    } else {
                        Vec::new()
                    };
                    let gi_hybrid_inject = sample_point_light_hybrid_bounce(
                        pl,
                        render_tris,
                        world_bvh,
                        &self.bvh,
                        &self.gi.tri_albedo,
                        &self.graph,
                        &self.gi.node_grid,
                    );
                    for &(idx_u32, rgb) in &lm_deltas {
                        let i = idx_u32 as usize;
                        self.lm_point_accum[i][0] += rgb[0];
                        self.lm_point_accum[i][1] += rgb[1];
                        self.lm_point_accum[i][2] += rgb[2];
                        if self.lm_point_flags[i] == 0 {
                            self.lm_point_flags[i] = 1;
                            self.lm_point_dirty.push(idx_u32);
                        }
                        lm.luxels[i] = add_linear_to_packed_luxel(
                            self.static_luxels[i],
                            self.lm_point_accum[i],
                        );
                    }
                    self.cached_points.push(CachedPointLight {
                        sig,
                        tri_deltas: Vec::new(),
                        lm_deltas,
                        gi_hybrid_inject,
                    });
                }
                return;
            }

            for &idx in &self.lm_point_dirty {
                let i = idx as usize;
                lm.luxels[i] = self.static_luxels[i];
                self.lm_point_accum[i] = [0.0; 3];
                self.lm_point_flags[i] = 0;
            }
            self.lm_point_dirty.clear();

            if !self.point_lights.is_empty() && self.lm_point_accum.is_empty() {
                let len = self.static_luxels.len();
                self.lm_point_accum.resize(len, [0.0; 3]);
                self.lm_point_flags.resize(len, 0);
            }

            let mut old_cached = std::mem::take(&mut self.cached_points);
            let mut new_cached = Vec::with_capacity(self.point_lights.len());

            for pl in &self.point_lights {
                let sig = PointLightSig::from_light(pl);
                if let Some(pos) = old_cached.iter().position(|c| c.sig == sig) {
                    new_cached.push(old_cached.swap_remove(pos));
                    continue;
                }

                let lm_deltas = if pl.range > 0.0 && pl.intensity > 1e-4 {
                    world_bvh.query_sphere(pl.pos, pl.range + 0.5, &mut self.scratch_cands);
                    bake_point_light_lm_deltas(
                        pl,
                        render_tris,
                        &self.scratch_cands,
                        &self.bvh,
                        lm_w,
                        lm_h,
                    )
                } else {
                    Vec::new()
                };
                let gi_hybrid_inject = sample_point_light_hybrid_bounce(
                    pl,
                    render_tris,
                    world_bvh,
                    &self.bvh,
                    &self.gi.tri_albedo,
                    &self.graph,
                    &self.gi.node_grid,
                );
                new_cached.push(CachedPointLight {
                    sig,
                    tri_deltas: Vec::new(),
                    lm_deltas,
                    gi_hybrid_inject,
                });
            }

            for entry in &new_cached {
                for &(idx_u32, rgb) in &entry.lm_deltas {
                    let i = idx_u32 as usize;
                    self.lm_point_accum[i][0] += rgb[0];
                    self.lm_point_accum[i][1] += rgb[1];
                    self.lm_point_accum[i][2] += rgb[2];
                    if self.lm_point_flags[i] == 0 {
                        self.lm_point_flags[i] = 1;
                        self.lm_point_dirty.push(idx_u32);
                    }
                }
            }

            for &idx in &self.lm_point_dirty {
                let i = idx as usize;
                lm.luxels[i] =
                    add_linear_to_packed_luxel(self.static_luxels[i], self.lm_point_accum[i]);
            }

            self.cached_points = new_cached;
            return;
        }

        // Legacy per-vertex path (only when loading an older `.slvg` without `LMAP`).
        for &idx in &self.point_dirty_tris {
            let i = idx as usize;
            self.point_accum[i] = [[0.0; 3]; 3];
            self.point_base_u8[i] = self.static_u8[i];
            render_tris[i].vlight = self.static_u8[i];
            self.point_flags[i] = 0;
        }
        self.point_dirty_tris.clear();

        let mut old_cached = std::mem::take(&mut self.cached_points);
        let mut new_cached = Vec::with_capacity(self.point_lights.len());

        for pl in &self.point_lights {
            let sig = PointLightSig::from_light(pl);
            if let Some(pos) = old_cached.iter().position(|c| c.sig == sig) {
                new_cached.push(old_cached.swap_remove(pos));
                continue;
            }

            let mut deltas = Vec::new();
            if pl.range > 0.0 && pl.intensity > 1e-4 {
                let pl_range_sq = pl.range * pl.range;
                let pl_orig = [pl.pos.x, pl.pos.y, pl.pos.z];
                world_bvh.query_sphere(pl.pos, pl.range + 2.5, &mut self.scratch_cands);
                for &idx_u32 in &self.scratch_cands {
                    let tri_idx = idx_u32 as usize;
                    let tri = &render_tris[tri_idx];
                    if tri.tex_id == SKY_TEX {
                        continue;
                    }
                    let n = tri.normal();
                    if n.dot(pl.pos - tri.p0) <= 0.0 {
                        continue;
                    }
                    let verts = [tri.p0, tri.p1, tri.p2];
                    let centroid = (tri.p0 + tri.p1 + tri.p2) * (1.0 / 3.0);
                    let c_arr = [centroid.x, centroid.y, centroid.z];
                    let mut tri_rgb = [[0.0f32; 3]; 3];
                    let mut any = false;
                    for k in 0..3 {
                        let vp = verts[k];
                        let lx = pl.pos.x - vp.x;
                        let ly = pl.pos.y - vp.y;
                        let lz = pl.pos.z - vp.z;
                        let d2 = lx * lx + ly * ly + lz * lz;
                        if d2 >= pl_range_sq {
                            continue;
                        }
                        let (ndl, d) = if d2 > 1e-8 {
                            let d = d2.sqrt();
                            ((n.x * lx + n.y * ly + n.z * lz) / d, d)
                        } else {
                            (1.0, 0.0)
                        };
                        if ndl <= 0.0 {
                            continue;
                        }
                        let lin = (1.0 - d / pl.range).clamp(0.0, 1.0);
                        let strength = pl.intensity * (lin * lin) * ndl;
                        if strength <= 1e-3 {
                            continue;
                        }
                        let p_in = inset_toward([vp.x, vp.y, vp.z], c_arr, 0.04);
                        let sx = p_in[0] + n.x * 0.02 - pl.pos.x;
                        let sy = p_in[1] + n.y * 0.02 - pl.pos.y;
                        let sz = p_in[2] + n.z * 0.02 - pl.pos.z;
                        let sd2 = sx * sx + sy * sy + sz * sz;
                        let visible = sd2 <= 1e-4 || {
                            let sd = sd2.sqrt();
                            let inv_sd = 1.0 / sd;
                            let rdir = [sx * inv_sd, sy * inv_sd, sz * inv_sd];
                            let t_max = (sd - 0.01).max(1e-4);
                            !self.bvh.any_hit(pl_orig, rdir, 1e-4, t_max)
                        };
                        if visible {
                            tri_rgb[k] = [
                                pl.color[0] * strength,
                                pl.color[1] * strength,
                                pl.color[2] * strength,
                            ];
                            any = true;
                        }
                    }
                    if any {
                        deltas.push((idx_u32, tri_rgb));
                    }
                }
            }
            new_cached.push(CachedPointLight {
                sig,
                tri_deltas: deltas,
                lm_deltas: Vec::new(),
                gi_hybrid_inject: Vec::new(),
            });
        }

        for entry in &new_cached {
            for &(idx_u32, rgb3) in &entry.tri_deltas {
                let i = idx_u32 as usize;
                for (acc, rgb) in self.point_accum[i].iter_mut().zip(&rgb3) {
                    acc[0] += rgb[0];
                    acc[1] += rgb[1];
                    acc[2] += rgb[2];
                }
                if self.point_flags[i] == 0 {
                    self.point_flags[i] = 1;
                    self.point_dirty_tris.push(idx_u32);
                }
            }
        }

        for &idx in &self.point_dirty_tris {
            let i = idx as usize;
            let baked = &self.baked_tris[i];
            let mut base = [[0u8; 3]; 3];
            for k in 0..3 {
                if self.lightmap.is_some() {
                    let comp = soft_compress_rgb(self.point_accum[i][k], SOFT_THRESHOLD);
                    base[k] = [
                        quantize_light_u8(comp[0]),
                        quantize_light_u8(comp[1]),
                        quantize_light_u8(comp[2]),
                    ];
                } else {
                    let mut eval_bv = baked[k];
                    eval_bv.static_rgb[0] += self.point_accum[i][k][0];
                    eval_bv.static_rgb[1] += self.point_accum[i][k][1];
                    eval_bv.static_rgb[2] += self.point_accum[i][k][2];
                    base[k] = evaluate_vertex_rgb_u8(
                        &eval_bv,
                        &self.dyn_layer,
                        SOFT_THRESHOLD,
                        CONTACT_ALPHA,
                    );
                }
            }
            self.point_base_u8[i] = base;
            render_tris[i].vlight = base;
        }

        self.cached_points = new_cached;
    }

    /// Updates reactive Global Illumination (`PureGraph` or `Hybrid`) on lightmapped scenes,
    /// writing colored indirect bounce into `tri.vlight` (sparse) and `dyn_layer` (entities).
    fn update_reactive_gi(
        &mut self,
        render_tris: &mut [Tri],
        world_bvh: &sliver_math::Bvh,
        cam_pos: Vec3,
        cam_fwd: Vec3,
    ) -> usize {
        let n = self.graph.num_nodes();
        if n == 0 {
            return 0;
        }

        if self.gi_mode == GiMode::Off {
            if !self.gi.active_nodes.is_empty() {
                self.dyn_layer.reset_dirty();
                self.gi.work_tris.clear();
                for &nid in &self.gi.active_nodes {
                    let i = usize::from(nid);
                    self.gi.smooth_r[i] = 0.0;
                    self.gi.smooth_g[i] = 0.0;
                    self.gi.smooth_b[i] = 0.0;
                    for &tri_idx in self.gi.node_tri_map.tris_for_node(i) {
                        let ti = tri_idx as usize;
                        if self.gi.tri_flags[ti] == 0 {
                            self.gi.tri_flags[ti] = 1;
                            self.gi.work_tris.push(tri_idx);
                        }
                    }
                }
                for &tri_idx in &self.gi.work_tris {
                    let ti = tri_idx as usize;
                    render_tris[ti].vlight = [[0, 0, 0]; 3];
                    self.gi.tri_flags[ti] = 0;
                }
                self.gi.active_nodes.clear();
                self.gi.work_tris.clear();
            }
            self.gi.last_active_nodes = 0;
            self.gi.last_dirty_tris = 0;
            return 0;
        }

        self.dyn_layer.reset_dirty();
        let stamp = self.gi.next_stamp();
        self.gi.inject_list.clear();
        self.gi.hop1_list.clear();
        self.gi.target_list.clear();
        self.gi.work_nodes.clear();
        self.gi.work_tris.clear();

        // 1) Inject 1st-bounce colored energy (PureGraph: 0 BVH rays | Hybrid: exact BVH hits).
        match self.gi_mode {
            GiMode::PureGraph => {
                if self.flashlight_on {
                    inject_flashlight_pure_graph(
                        &self.graph,
                        &mut self.gi,
                        &self.flashlight_profile,
                        cam_pos,
                        cam_fwd,
                        stamp,
                    );
                }
                for pl in &self.point_lights {
                    inject_point_light_pure_graph(
                        &self.graph,
                        &mut self.dyn_layer,
                        &mut self.gi,
                        pl,
                        stamp,
                    );
                }
            }
            GiMode::Hybrid => {
                if self.flashlight_on {
                    inject_flashlight_hybrid(
                        &self.graph,
                        &mut self.gi,
                        render_tris,
                        world_bvh,
                        &self.bvh,
                        &self.flashlight_profile,
                        cam_pos,
                        cam_fwd,
                        stamp,
                    );
                }
                for cached in &self.cached_points {
                    for &(nid, rgb) in &cached.gi_hybrid_inject {
                        self.gi.add_inject(nid, rgb, stamp);
                    }
                }
            }
            GiMode::Off => unreachable!(),
        }

        // 2) Batched 2-hop propagation over LightGraph CSR (linear in active edges, zero heap allocs).
        let inject_len = self.gi.inject_list.len();
        for idx in 0..inject_len {
            let u = self.gi.inject_list[idx];
            let ui = usize::from(u);
            let e0 = self.gi.inject_rgb[ui];
            self.gi.add_target(u, e0, stamp);

            let range = self.graph.edge_range(u);
            for edge_idx in range {
                let v = self.graph.edge_dst[edge_idx];
                let vi = usize::from(v);
                let len = self.graph.edge_len[edge_idx];
                let ew = self.graph.edge_weight[edge_idx];
                let transfer = (0.48 * ew) / (1.0 + 0.22 * len * len);
                let e1 = [e0[0] * transfer, e0[1] * transfer, e0[2] * transfer];
                if e1[0].max(e1[1]).max(e1[2]) > 0.006 {
                    let inv_len = if len > 1e-4 { 1.0 / len } else { 0.0 };
                    let dir_uv = [
                        (self.graph.pos_x[vi] - self.graph.pos_x[ui]) * inv_len,
                        (self.graph.pos_y[vi] - self.graph.pos_y[ui]) * inv_len,
                        (self.graph.pos_z[vi] - self.graph.pos_z[ui]) * inv_len,
                    ];
                    self.gi.add_hop1(v, e1, dir_uv, stamp);
                }
            }
        }

        let hop1_len = self.gi.hop1_list.len();
        for idx in 0..hop1_len {
            let v = self.gi.hop1_list[idx];
            let vi = usize::from(v);
            let e1 = self.gi.hop1_rgb[vi];
            self.gi.add_target(v, e1, stamp);

            let peak = e1[0].max(e1[1]).max(e1[2]);
            if peak <= 0.018 {
                continue;
            }
            let hd = self.gi.hop1_dir[vi];
            let hd_len = (hd[0] * hd[0] + hd[1] * hd[1] + hd[2] * hd[2]).sqrt();
            let in_dir = if hd_len > 1e-5 {
                let inv = 1.0 / hd_len;
                Some([hd[0] * inv, hd[1] * inv, hd[2] * inv])
            } else {
                None
            };
            let tint = self.gi.node_avg_albedo[vi];
            let range = self.graph.edge_range(v);
            for edge_idx in range {
                let w = self.graph.edge_dst[edge_idx];
                let wi = usize::from(w);
                let len = self.graph.edge_len[edge_idx];
                // Prevent hairpin U-turns around columns while keeping 90 deg corridor bounces.
                if let Some(d_in) = in_dir
                    && len > 1e-4
                {
                    let inv_len = 1.0 / len;
                    let turn = ((self.graph.pos_x[wi] - self.graph.pos_x[vi]) * d_in[0]
                        + (self.graph.pos_y[wi] - self.graph.pos_y[vi]) * d_in[1]
                        + (self.graph.pos_z[wi] - self.graph.pos_z[vi]) * d_in[2])
                        * inv_len;
                    if turn < -0.10 {
                        continue;
                    }
                }
                let ew = self.graph.edge_weight[edge_idx];
                let transfer2 = (0.28 * ew) / (1.0 + 0.32 * len * len);
                let e2 = [
                    e1[0] * tint[0] * transfer2,
                    e1[1] * tint[1] * transfer2,
                    e1[2] * tint[2] * transfer2,
                ];
                if e2[0].max(e2[1]).max(e2[2]) > 0.006 {
                    self.gi.add_target(w, e2, stamp);
                }
            }
        }

        // 3) Temporal smoothing on union(previous active nodes, current target nodes).
        let prev_len = self.gi.active_nodes.len();
        for idx in 0..prev_len {
            let nid = self.gi.active_nodes[idx];
            let i = usize::from(nid);
            if self.gi.work_stamp[i] != stamp {
                self.gi.work_stamp[i] = stamp;
                self.gi.work_nodes.push(nid);
            }
        }
        let targ_len = self.gi.target_list.len();
        for idx in 0..targ_len {
            let nid = self.gi.target_list[idx];
            let i = usize::from(nid);
            if self.gi.work_stamp[i] != stamp {
                self.gi.work_stamp[i] = stamp;
                self.gi.work_nodes.push(nid);
            }
        }

        self.gi.active_nodes.clear();
        for &nid in &self.gi.work_nodes {
            let i = usize::from(nid);
            let tgt = if self.gi.target_stamp[i] == stamp {
                self.gi.target_rgb[i]
            } else {
                [0.0; 3]
            };
            let mut nr = self.gi.smooth_r[i] + (tgt[0] - self.gi.smooth_r[i]) * GI_SMOOTH_ALPHA;
            let mut ng = self.gi.smooth_g[i] + (tgt[1] - self.gi.smooth_g[i]) * GI_SMOOTH_ALPHA;
            let mut nb = self.gi.smooth_b[i] + (tgt[2] - self.gi.smooth_b[i]) * GI_SMOOTH_ALPHA;
            if nr.max(ng).max(nb) < 0.002 && tgt[0].max(tgt[1]).max(tgt[2]) == 0.0 {
                nr = 0.0;
                ng = 0.0;
                nb = 0.0;
            } else {
                self.gi.active_nodes.push(nid);
                self.dyn_layer.add_light_rgb(nid, nr, ng, nb);
            }
            self.gi.smooth_r[i] = nr;
            self.gi.smooth_g[i] = ng;
            self.gi.smooth_b[i] = nb;

            for &tri_idx in self.gi.node_tri_map.tris_for_node(i) {
                let ti = tri_idx as usize;
                if self.gi.tri_flags[ti] == 0 {
                    self.gi.tri_flags[ti] = 1;
                    self.gi.work_tris.push(tri_idx);
                }
            }
        }

        // 4) Sparse normal-weighted Rule-4 projection onto touched world triangles (`tri.vlight`).
        for &tri_idx in &self.gi.work_tris {
            let ti = tri_idx as usize;
            self.gi.tri_flags[ti] = 0;
            let baked = &self.baked_tris[ti];
            let tri = &mut render_tris[ti];
            let n = tri.normal();
            let verts = [tri.p0, tri.p1, tri.p2];
            for (k, bv) in baked.iter().enumerate() {
                let vp = verts[k];
                let mut rgb = [0.0f32; 3];
                for b_idx in 0..bv.binding.len() {
                    let nid = usize::from(bv.binding.nodes[b_idx]);
                    let nr = self.gi.smooth_r[nid];
                    let ng = self.gi.smooth_g[nid];
                    let nb = self.gi.smooth_b[nid];
                    if nr <= 1e-5 && ng <= 1e-5 && nb <= 1e-5 {
                        continue;
                    }
                    let dx = self.graph.pos_x[nid] - vp.x;
                    let dy = self.graph.pos_y[nid] - vp.y;
                    let dz = self.graph.pos_z[nid] - vp.z;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    let hemi = if d2 > 1e-6 {
                        let cos_t = (dx * n.x + dy * n.y + dz * n.z) / d2.sqrt();
                        ((cos_t - 0.04) * (1.0 / 0.96)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    if hemi <= 0.0 {
                        continue;
                    }
                    let w = bv.binding.weights[b_idx] * hemi;
                    rgb[0] += nr * w;
                    rgb[1] += ng * w;
                    rgb[2] += nb * w;
                }
                if rgb[0] <= 1e-4 && rgb[1] <= 1e-4 && rgb[2] <= 1e-4 {
                    tri.vlight[k] = [0, 0, 0];
                } else {
                    let comp = soft_compress_rgb(rgb, SOFT_THRESHOLD);
                    tri.vlight[k] = [
                        quantize_light_u8(comp[0]),
                        quantize_light_u8(comp[1]),
                        quantize_light_u8(comp[2]),
                    ];
                }
            }
        }

        self.gi.last_active_nodes = self.gi.active_nodes.len();
        self.gi.last_dirty_tris = self.gi.work_tris.len();
        self.gi.last_active_nodes
    }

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
        self.sync_point_lights(render_tris, world_bvh);

        // Lightmapped scenes evaluate the flashlight analytically per 16 px span in `raster.rs`.
        // `tri.vlight` carries reactive Global Illumination bounce on top of the static lightmap.
        if self.lightmap.is_some() {
            let active_gi = self.update_reactive_gi(render_tris, world_bvh, cam_pos, cam_fwd);
            self.last_visited_nodes = active_gi + self.point_lights.len();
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

    /// Continuously samples static + dynamic irradiance and unnormalized dominant light vector
    /// from all `LightGraph` nodes within `PROBE_RADIUS` using a C1 smooth cubic falloff
    /// (no discrete Voronoi anchor jumps as entities move along straight paths).
    fn sample_graph_probe(&self, pos: Vec3) -> ([f32; 3], Vec3, f32) {
        const PROBE_RADIUS: f32 = 7.0;
        const INV_PROBE_R: f32 = 1.0 / PROBE_RADIUS;

        let n = self.graph.num_nodes();
        if n == 0 {
            return ([0.35; 3], Vec3::ZERO, 0.0);
        }
        let pos_arr = [pos.x, pos.y + 0.20, pos.z];
        let inv_dyn = 1.0 / sliver_baker::graph::DYN_LIGHT_SCALE;
        let dir_sign = if GRAPH_DIR_POINTS_TO_LIGHT { 1.0 } else { -1.0 };

        let mut vis_rgb = [0.0f32; 3];
        let mut vis_dir = Vec3::ZERO;
        let mut vis_l_dir = 0.0f32;
        let mut vis_w = 0.0f32;

        let mut all_rgb = [0.0f32; 3];
        let mut all_dir = Vec3::ZERO;
        let mut all_l_dir = 0.0f32;
        let mut all_w = 0.0f32;

        self.gi
            .node_grid
            .for_each_in_radius(&self.graph, pos, PROBE_RADIUS, |nid, d2| {
                let i = usize::from(nid);
                let np = [
                    self.graph.pos_x[i],
                    self.graph.pos_y[i],
                    self.graph.pos_z[i],
                ];
                let u = 1.0 - d2.sqrt() * INV_PROBE_R;
                let w = u * u;
                let rgb = [
                    self.graph.l_fixed_r[i] + f32::from(self.dyn_layer.l_dyn_r[i]) * inv_dyn,
                    self.graph.l_fixed_g[i] + f32::from(self.dyn_layer.l_dyn_g[i]) * inv_dyn,
                    self.graph.l_fixed_b[i] + f32::from(self.dyn_layer.l_dyn_b[i]) * inv_dyn,
                ];
                let ld = self.graph.l_dir[i].max(0.0);
                let dvec = Vec3::new(
                    self.graph.dir_x[i] * dir_sign,
                    self.graph.dir_y[i] * dir_sign,
                    self.graph.dir_z[i] * dir_sign,
                ) * (ld * w);

                all_rgb[0] += rgb[0] * w;
                all_rgb[1] += rgb[1] * w;
                all_rgb[2] += rgb[2] * w;
                all_dir = all_dir + dvec;
                all_l_dir += ld * w;
                all_w += w;

                if self.bvh.has_line_of_sight(pos_arr, np) {
                    vis_rgb[0] += rgb[0] * w;
                    vis_rgb[1] += rgb[1] * w;
                    vis_rgb[2] += rgb[2] * w;
                    vis_dir = vis_dir + dvec;
                    vis_l_dir += ld * w;
                    vis_w += w;
                }
            });

        if all_w <= 1e-6 {
            let i = usize::from(find_nearest_node(&self.graph, pos));
            let rgb = [
                self.graph.l_fixed_r[i] + f32::from(self.dyn_layer.l_dyn_r[i]) * inv_dyn,
                self.graph.l_fixed_g[i] + f32::from(self.dyn_layer.l_dyn_g[i]) * inv_dyn,
                self.graph.l_fixed_b[i] + f32::from(self.dyn_layer.l_dyn_b[i]) * inv_dyn,
            ];
            let ld = self.graph.l_dir[i].max(0.0);
            let dvec = Vec3::new(
                self.graph.dir_x[i] * dir_sign,
                self.graph.dir_y[i] * dir_sign,
                self.graph.dir_z[i] * dir_sign,
            ) * ld;
            return (rgb, dvec, ld);
        }

        let (rgb, dir_sum, l_dir_sum, w_sum) = if vis_w > 1e-5 {
            (vis_rgb, vis_dir, vis_l_dir, vis_w)
        } else {
            (all_rgb, all_dir, all_l_dir, all_w)
        };
        let inv_w = 1.0 / w_sum;
        let out_rgb = [rgb[0] * inv_w, rgb[1] * inv_w, rgb[2] * inv_w];
        (out_rgb, dir_sum * inv_w, l_dir_sum * inv_w)
    }

    fn sample_graph_probe_cached(&mut self, pos: Vec3) -> ([f32; 3], Vec3, f32) {
        if self.dyn_layer.dirty_count() > 0 {
            return self.sample_graph_probe(pos);
        }
        let key = [pos.x.to_bits(), pos.y.to_bits(), pos.z.to_bits()];
        if let Some(entry) = self.probe_cache.get_mut(&key) {
            entry.3 = self.probe_epoch;
            return (entry.0, entry.1, entry.2);
        }
        let res = self.sample_graph_probe(pos);
        if self.probe_cache.len() >= 128 {
            let epoch = self.probe_epoch;
            self.probe_cache.retain(|_, v| epoch.wrapping_sub(v.3) <= 4);
            if self.probe_cache.len() >= 256 {
                self.probe_cache.clear();
            }
        }
        self.probe_cache
            .insert(key, (res.0, res.1, res.2, self.probe_epoch));
        res
    }

    /// Resolves the dominant light direction (pointing toward the light, clamped to the upper
    /// hemisphere) and shadow opacity `[0.0, 0.56]` at `center`.
    fn dominant_shadow_light(&mut self, center: Vec3) -> (Vec3, f32) {
        let (graph_rgb, graph_dir_vec, graph_ldir) = self.sample_graph_probe_cached(center);
        let amb_lum = 0.299 * graph_rgb[0] + 0.587 * graph_rgb[1] + 0.114 * graph_rgb[2];
        let mut dir_acc = graph_dir_vec;
        let mut dir_weight = graph_ldir;

        let c_arr = [center.x, center.y, center.z];
        for pl in &self.point_lights {
            if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                continue;
            }
            let d = pl.pos - center;
            let d2 = d.dot(d);
            if d2 <= 1e-5 || d2 >= pl.range * pl.range {
                continue;
            }
            let dist = d2.sqrt();
            let lin = (1.0 - dist / pl.range).clamp(0.0, 1.0);
            let pl_lum = 0.299 * pl.color[0] + 0.587 * pl.color[1] + 0.114 * pl.color[2];
            let w = pl.intensity * (lin * lin) * pl_lum;
            if w > 0.02
                && self
                    .bvh
                    .has_line_of_sight(c_arr, [pl.pos.x, pl.pos.y, pl.pos.z])
            {
                dir_acc = dir_acc + d * (w / dist);
                dir_weight += w;
            }
        }

        let net_len = dir_acc.len();
        if net_len > 0.025 {
            let coherence = (net_len / dir_weight.max(1e-4)).clamp(0.0, 1.0);
            let raw = dir_acc * (1.0 / net_len);
            // Dampen lateral tilt when opposing lights cancel so shadows settle underneath
            // instead of orbiting around the entity.
            let up_bias = (1.0 - coherence) * 0.90;
            let mut blended = Vec3::new(
                raw.x * coherence,
                raw.y.max(0.0) + up_bias,
                raw.z * coherence,
            );
            if blended.y < 0.50 {
                blended.y = 0.50;
            }
            let to_light = blended.normalize();
            let contrast = (net_len / (amb_lum + net_len + 0.30)).clamp(0.18, 0.56);
            (to_light, contrast)
        } else if amb_lum > 0.08 {
            (Vec3::new(0.0, 1.0, 0.0), (amb_lum * 0.42).clamp(0.15, 0.30))
        } else {
            (Vec3::new(0.0, 1.0, 0.0), 0.0)
        }
    }

    /// Casts 5 perpendicular probe rays through each shadow-casting entity along `-to_light`
    /// to detect up to 2 receiving planes, then emits per-pixel multiplicative `ShadowDecal`s
    /// using the mesh's precomputed octahedral shadow mask.
    pub fn collect_entity_shadow_decals(
        &mut self,
        entities: &EntityWorld,
        collision_tris: &[Tri],
        collision_bvh: &sliver_math::Bvh,
        cam_pos: Vec3,
        out: &mut Vec<ShadowDecal>,
    ) {
        const MAX_SHADOW_DIST: f32 = 5.5;
        const MAX_CASTER_CAM_DIST_SQ: f32 = 28.0 * 28.0;
        const MASK_HALF_SCALE: f32 = 16.0 / (16.0 - 2.0 * SHADOW_MARGIN);

        out.clear();

        for e in &entities.entities {
            if !e.visible || !e.casts_shadow {
                continue;
            }
            let Some(mesh) = entities.meshes.get(e.mesh_id) else {
                continue;
            };
            let r = e.world_radius(mesh);
            if r < 0.05 {
                continue;
            }
            let to_cam = e.transform.pos - cam_pos;
            if to_cam.dot(to_cam) > MAX_CASTER_CAM_DIST_SQ {
                continue;
            }

            let (to_light, strength) = self.dominant_shadow_light(e.transform.pos);
            if strength < 0.08 {
                continue;
            }
            let shadow_dir = Vec3::new(-to_light.x, -to_light.y, -to_light.z);
            let local_to_light = e.transform.inv_rotate_dir(to_light).normalize();
            let (local_t, local_b) = shadow_basis(local_to_light);
            let world_t = e.transform.rotate_dir(local_t);
            let world_b = e.transform.rotate_dir(local_b);
            let probe_r = r * 0.55;
            let probes = [
                e.transform.pos,
                e.transform.pos + world_t * probe_r,
                e.transform.pos - world_t * probe_r,
                e.transform.pos + world_b * probe_r,
                e.transform.pos - world_b * probe_r,
            ];

            let mut planes = [(Vec3::ZERO, Vec3::ZERO, f32::INFINITY); 2];
            let mut plane_count = 0usize;
            for orig in probes {
                if let Some((tri_idx, hit)) = raycast::raycast_bvh(
                    collision_bvh,
                    collision_tris,
                    orig,
                    shadow_dir,
                    MAX_SHADOW_DIST,
                ) {
                    let n = collision_tris[tri_idx].normal();
                    if n.dot(to_light) <= 0.28 {
                        continue;
                    }
                    let hp = orig + shadow_dir * hit.t;
                    let mut merged = false;
                    for p in &mut planes[..plane_count] {
                        if p.1.dot(n) > 0.96 && (hp - p.0).dot(p.1).abs() < 0.08 {
                            p.2 = p.2.min(hit.t);
                            merged = true;
                            break;
                        }
                    }
                    if !merged && plane_count < 2 {
                        planes[plane_count] = (hp, n, hit.t);
                        plane_count += 1;
                    }
                }
            }
            if plane_count == 0 {
                continue;
            }

            let mask = mesh.shadow_masks.bake_mask(local_to_light);
            let half = r * MASK_HALF_SCALE;
            let q = [
                e.transform.pos - world_t * half - world_b * half,
                e.transform.pos + world_t * half - world_b * half,
                e.transform.pos + world_t * half + world_b * half,
                e.transform.pos - world_t * half + world_b * half,
            ];

            for &(plane_pt, plane_n, min_t) in &planes[..plane_count] {
                let denom = plane_n.dot(to_light);
                let lifted = plane_pt + plane_n * 0.008;
                let mut corners = [Vec3::ZERO; 4];
                for k in 0..4 {
                    let t = (q[k] - lifted).dot(plane_n) / denom;
                    corners[k] = q[k] + shadow_dir * t;
                }
                let mut uvs = [[0.0, 0.0], [16.0, 0.0], [16.0, 16.0], [0.0, 16.0]];
                if (corners[1] - corners[0])
                    .cross(corners[2] - corners[0])
                    .dot(plane_n)
                    < 0.0
                {
                    corners.swap(1, 3);
                    uvs.swap(1, 3);
                }
                let fade = (1.0 - min_t / (MAX_SHADOW_DIST + 0.5)).clamp(0.0, 1.0);
                let opacity = (strength * fade).clamp(0.0, 0.62);
                if opacity <= 0.02 {
                    continue;
                }
                out.push(ShadowDecal {
                    corners,
                    uvs,
                    normal: plane_n,
                    opacity,
                    back_tol: 0.16,
                    mask,
                });
            }
        }
    }

    /// Shades dynamic geometry (entities, props, doors) using the nearest `LightGraph` node,
    /// active dynamic point lights (`G`) with BVH shadows, and the camera flashlight (`F`).
    pub fn shade_dynamic_tris(
        &mut self,
        tris: &mut [Tri],
        center: Vec3,
        cam_pos: Vec3,
        cam_fwd: Vec3,
    ) {
        if self.graph.num_nodes() == 0 || tris.is_empty() {
            return;
        }
        let (graph_rgb, dir_vec, _) = self.sample_graph_probe_cached(center);
        let dir_str = dir_vec.len();
        let to_light = if dir_str > 1e-3 {
            dir_vec * (1.0 / dir_str)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };

        let fl = &self.flashlight_profile;
        let fl_active = self.flashlight_on && fl.range > 0.0 && fl.intensity > 0.0;
        let fl_range_sq = fl.range * fl.range;
        let fl_inv_range_span = 1.0 / (1.0 - fl.f_range).max(1e-4);
        let fl_inv_cone_span = 1.0 / (fl.cos_inner - fl.cos_outer).max(1e-4);
        let cam_orig = [cam_pos.x, cam_pos.y, cam_pos.z];

        for tri in tris.iter_mut() {
            let n = tri.normal();
            let dir_mod = if dir_str > 1e-3 {
                0.68 + 0.52 * n.dot(to_light).max(0.0)
            } else {
                0.76 + 0.32 * (n.y * 0.5 + 0.5)
            };
            let verts = [tri.p0, tri.p1, tri.p2];
            let c_arr = [
                (tri.p0.x + tri.p1.x + tri.p2.x) * (1.0 / 3.0),
                (tri.p0.y + tri.p1.y + tri.p2.y) * (1.0 / 3.0),
                (tri.p0.z + tri.p1.z + tri.p2.z) * (1.0 / 3.0),
            ];

            for (k, &vp) in verts.iter().enumerate() {
                let mut r = (graph_rgb[0] * dir_mod).max(0.06);
                let mut g = (graph_rgb[1] * dir_mod).max(0.06);
                let mut b = (graph_rgb[2] * dir_mod).max(0.06);
                let p_in = inset_toward([vp.x, vp.y, vp.z], c_arr, 0.04);
                let sample = [
                    p_in[0] + n.x * 0.025,
                    p_in[1] + n.y * 0.025,
                    p_in[2] + n.z * 0.025,
                ];

                for pl in &self.point_lights {
                    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                        continue;
                    }
                    let d = pl.pos - vp;
                    let d2 = d.dot(d);
                    if d2 >= pl.range * pl.range {
                        continue;
                    }
                    let (ndl, dist) = if d2 > 1e-8 {
                        let dist = d2.sqrt();
                        (n.dot(d) / dist, dist)
                    } else {
                        (1.0, 0.0)
                    };
                    if ndl <= 0.0 {
                        continue;
                    }
                    let lin = (1.0 - dist / pl.range).clamp(0.0, 1.0);
                    let strength = pl.intensity * (lin * lin) * ndl;
                    if strength <= 1e-3 {
                        continue;
                    }
                    if self
                        .bvh
                        .has_line_of_sight(sample, [pl.pos.x, pl.pos.y, pl.pos.z])
                    {
                        r += pl.color[0] * strength;
                        g += pl.color[1] * strength;
                        b += pl.color[2] * strength;
                    }
                }

                if fl_active {
                    let d = vp - cam_pos;
                    let d2 = d.dot(d);
                    let fwd_dist = d.dot(cam_fwd);
                    if d2 > 1e-6 && d2 < fl_range_sq && fwd_dist > -0.25 {
                        let dist = d2.sqrt();
                        let ndl = -(n.dot(d) / dist);
                        if ndl > 0.0 {
                            let cd = d + cam_fwd * 1.5;
                            let cd_len = cd.len().max(1e-4);
                            let align = cam_fwd.dot(cd) / cd_len;
                            if align > fl.cos_outer {
                                let t = ((align - fl.cos_outer) * fl_inv_cone_span).clamp(0.0, 1.0);
                                let cone = t * t * (3.0 - 2.0 * t);
                                let raw_atten = 1.0 / (1.0 + fl.falloff_k * d2);
                                let atten =
                                    ((raw_atten - fl.f_range) * fl_inv_range_span).clamp(0.0, 1.0);
                                let facing = ndl.min(1.0).sqrt();
                                let spot = fl.intensity * atten * cone * facing;
                                if spot > 0.002 && self.bvh.has_line_of_sight(cam_orig, sample) {
                                    r += fl.color[0] * spot;
                                    g += fl.color[1] * spot;
                                    b += fl.color[2] * spot;
                                }
                            }
                        }
                    }
                }

                let comp = soft_compress_rgb([r, g, b], SOFT_THRESHOLD);
                tri.vlight[k] = [
                    quantize_light_u8(comp[0]),
                    quantize_light_u8(comp[1]),
                    quantize_light_u8(comp[2]),
                ];
            }
        }
    }
}

fn compute_tri_albedos(tris: &[Tri], textures: &[Texture]) -> Vec<[f32; 3]> {
    let tex_avgs: Vec<[f32; 3]> = textures.iter().map(avg_texture_rgb).collect();
    tris.iter()
        .map(|t| {
            if t.tex_id != NO_TEX && t.tex_id != SKY_TEX && (t.tex_id as usize) < tex_avgs.len() {
                tex_avgs[t.tex_id as usize]
            } else {
                [
                    f32::from(t.color[0]) * (1.0 / 255.0),
                    f32::from(t.color[1]) * (1.0 / 255.0),
                    f32::from(t.color[2]) * (1.0 / 255.0),
                ]
            }
        })
        .collect()
}

/// Populates visibility-masked Rule-4 `VertexBinding`s across `baked_tris` (deduplicated & parallel).
fn populate_vertex_bindings(
    graph: &LightGraph,
    bvh: &Bvh,
    render_tris: &[Tri],
    tri_uvert: &[[u32; 3]],
    uvert_count: usize,
    baked_tris: &mut [[BakedVertex; 3]],
) {
    if graph.num_nodes() == 0 || uvert_count == 0 {
        return;
    }
    let mut uvert_inputs: Vec<Option<([f32; 3], [f32; 3])>> = vec![None; uvert_count];
    for (tri, ids) in render_tris.iter().zip(tri_uvert.iter()) {
        if tri.tex_id == SKY_TEX
            || tri.mat_flags.contains(MaterialFlags::UNLIT)
            || tri.mat_flags.contains(MaterialFlags::ADDITIVE)
        {
            continue;
        }
        let n = tri.normal();
        let nv = [n.x, n.y, n.z];
        for (p, &uid) in [tri.p0, tri.p1, tri.p2].into_iter().zip(ids.iter()) {
            let slot = &mut uvert_inputs[uid as usize];
            if slot.is_none() {
                *slot = Some(([p.x, p.y, p.z], nv));
            }
        }
    }

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8);
    let bindings: Vec<VertexBinding> = if num_threads <= 1 || uvert_count < 64 {
        uvert_inputs
            .iter()
            .map(|entry| match *entry {
                Some((pos, norm)) => compute_vertex_binding(graph, bvh, pos, norm, DEFAULT_RAY_BIAS),
                None => VertexBinding::EMPTY,
            })
            .collect()
    } else {
        let mut out = vec![VertexBinding::EMPTY; uvert_count];
        let chunk_size = uvert_count.div_ceil(num_threads);
        std::thread::scope(|s| {
            let mut in_rem = uvert_inputs.as_slice();
            let mut out_rem = out.as_mut_slice();
            for _ in 0..num_threads {
                if out_rem.is_empty() {
                    break;
                }
                let take = chunk_size.min(out_rem.len());
                let (in_chunk, in_next) = in_rem.split_at(take);
                let (out_chunk, out_next) = out_rem.split_at_mut(take);
                in_rem = in_next;
                out_rem = out_next;
                s.spawn(move || {
                    for (inp, dst) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                        if let Some((pos, norm)) = *inp {
                            *dst = compute_vertex_binding(graph, bvh, pos, norm, DEFAULT_RAY_BIAS);
                        }
                    }
                });
            }
        });
        out
    };

    for ((tri, ids), baked) in render_tris
        .iter()
        .zip(tri_uvert.iter())
        .zip(baked_tris.iter_mut())
    {
        if tri.tex_id == SKY_TEX
            || tri.mat_flags.contains(MaterialFlags::UNLIT)
            || tri.mat_flags.contains(MaterialFlags::ADDITIVE)
        {
            continue;
        }
        for k in 0..3 {
            baked[k].binding = bindings[ids[k] as usize];
        }
    }
}

/// Precomputes the 6-face geometric/albedo environment signature per `LightGraph` node.
pub fn build_graph_env(
    graph: &LightGraph,
    render_tris: &[Tri],
    world_bvh: &sliver_math::Bvh,
    tri_albedo: &[[f32; 3]],
) -> GraphEnv {
    let n = graph.num_nodes();
    let mut env = GraphEnv::empty(n);
    if n == 0 || render_tris.is_empty() {
        return env;
    }

    let tangent_pairs: [(Vec3, Vec3); 6] = [
        (Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
        (Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
        (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
        (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
        (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
        (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
    ];

    for i in 0..n {
        let orig = Vec3::new(graph.pos_x[i], graph.pos_y[i], graph.pos_z[i]);
        for f in 0..6 {
            let axis = CARDINAL_DIRS[f];
            let (t1, t2) = tangent_pairs[f];
            let rays = [
                axis,
                (axis + t1 * 0.36).normalize(),
                (axis - t1 * 0.36).normalize(),
                (axis + t2 * 0.36).normalize(),
                (axis - t2 * 0.36).normalize(),
            ];
            let mut min_t = ENV_MAX_DIST;
            let mut hit_any = false;
            let mut col_sum = [0.0f32; 3];
            let mut w_sum = 0.0f32;

            for ray_dir in rays {
                if let Some((tri_idx, hit)) =
                    raycast::raycast_bvh(world_bvh, render_tris, orig, ray_dir, ENV_MAX_DIST)
                {
                    let tri = &render_tris[tri_idx];
                    if tri.tex_id == SKY_TEX
                        || tri.mat_flags.contains(MaterialFlags::TRANSLUCENT)
                        || tri.mat_flags.contains(MaterialFlags::ADDITIVE)
                    {
                        continue;
                    }
                    hit_any = true;
                    min_t = min_t.min(hit.t);
                    let w = 1.0 / (hit.t + 0.35);
                    let alb = tri_albedo[tri_idx];
                    col_sum[0] += alb[0] * w;
                    col_sum[1] += alb[1] * w;
                    col_sum[2] += alb[2] * w;
                    w_sum += w;
                }
            }

            if hit_any && w_sum > 0.0 {
                let inv = 1.0 / w_sum;
                env.face_albedo[i][f] = [
                    (col_sum[0] * inv * 255.0).round().clamp(0.0, 255.0) as u8,
                    (col_sum[1] * inv * 255.0).round().clamp(0.0, 255.0) as u8,
                    (col_sum[2] * inv * 255.0).round().clamp(0.0, 255.0) as u8,
                ];
                env.face_dist[i][f] =
                    ((min_t / ENV_MAX_DIST) * 254.0).round().clamp(0.0, 254.0) as u8;
            }
        }
    }
    env
}

#[inline]
fn flashlight_bounce_rgb(prof: &LightProfile, dist: f32, albedo: [f32; 3], weight: f32) -> [f32; 3] {
    let inv_span = 1.0 / (1.0 - prof.f_range).max(1e-4);
    let raw = 1.0 / (1.0 + prof.falloff_k * dist * dist);
    let atten = ((raw - prof.f_range) * inv_span).clamp(0.0, 1.0);
    let s = prof.intensity * atten * GI_FLASHLIGHT_GAIN * weight;
    [
        prof.color[0] * albedo[0] * s,
        prof.color[1] * albedo[1] * s,
        prof.color[2] * albedo[2] * s,
    ]
}

#[inline]
fn sample_env_albedo_along(env: &GraphEnv, node: usize, dir: Vec3) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    for (f, &axis) in CARDINAL_DIRS.iter().enumerate() {
        let align = dir.dot(axis);
        if align > 0.12 && env.face_dist[node][f] < ENV_OPEN_DIST {
            let w = align / (env.face_dist_m(node, f) + 0.35);
            let c = env.face_albedo_f32(node, f);
            sum[0] += c[0] * w;
            sum[1] += c[1] * w;
            sum[2] += c[2] * w;
            w_sum += w;
        }
    }
    if w_sum > 1e-5 {
        let inv = 1.0 / w_sum;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    } else {
        [0.45, 0.45, 0.45]
    }
}

/// Pure-graph wall check: returns `true` if `node`'s 6-face distance shows a wall closer than `target`.
#[inline]
fn env_blocks_target(env: &GraphEnv, node: usize, npos: Vec3, target: Vec3) -> bool {
    let delta = target - npos;
    let dist = delta.len();
    if dist <= 0.25 {
        return false;
    }
    let dir = delta * (1.0 / dist);
    for (f, &axis) in CARDINAL_DIRS.iter().enumerate() {
        let align = dir.dot(axis);
        if align > 0.70 && env.face_dist[node][f] < ENV_OPEN_DIST {
            let fd = env.face_dist_m(node, f);
            if fd + 0.15 < dist * align {
                return true;
            }
        }
    }
    false
}

/// Pure-graph flashlight bounce injector (0 BVH raycasts): marches `NodeGrid` using
/// 6-face wall distances and graph topology (`has_edge`) to detect hits.
fn inject_flashlight_pure_graph(
    graph: &LightGraph,
    gi: &mut ReactiveGiState,
    prof: &LightProfile,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    stamp: u32,
) {
    const STEP_M: f32 = 0.65;
    let mut prev_node = gi.node_grid.query_nearest(graph, cam_pos, 3.2).map(|(n, _)| n);
    let mut t = 0.45f32;

    while t <= prof.range {
        let p = cam_pos + cam_fwd * t;
        let Some((nid, _)) = gi.node_grid.query_nearest(graph, p, 2.8) else {
            if let Some(pn) = prev_node {
                let alb = sample_env_albedo_along(&gi.env, usize::from(pn), cam_fwd);
                gi.add_inject(pn, flashlight_bounce_rgb(prof, t, alb, 1.0), stamp);
            }
            break;
        };

        if let Some(pn) = prev_node
            && pn != nid
            && !graph.has_edge(pn, nid)
        {
            let hit_t = (t - STEP_M * 0.5).max(0.4);
            let alb = sample_env_albedo_along(&gi.env, usize::from(pn), cam_fwd);
            gi.add_inject(pn, flashlight_bounce_rgb(prof, hit_t, alb, 1.0), stamp);
            break;
        }

        let ni = usize::from(nid);
        let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
        let mut best_rem = f32::INFINITY;
        for (f, &axis) in CARDINAL_DIRS.iter().enumerate() {
            let dot_f = cam_fwd.dot(axis);
            if dot_f > 0.25 && gi.env.face_dist[ni][f] < ENV_OPEN_DIST {
                let fd = gi.env.face_dist_m(ni, f);
                let wall_along_f = (npos - p).dot(axis) + fd;
                let rem_ray = wall_along_f / dot_f;
                if (-0.9..=STEP_M * 0.85).contains(&rem_ray) {
                    best_rem = best_rem.min(rem_ray.max(0.0));
                }
            }
        }

        if best_rem.is_finite() {
            let hit_t = (t + best_rem).clamp(0.4, prof.range);
            let alb = sample_env_albedo_along(&gi.env, ni, cam_fwd);
            gi.add_inject(nid, flashlight_bounce_rgb(prof, hit_t, alb, 1.0), stamp);
            break;
        }

        prev_node = Some(nid);
        t += STEP_M;
    }
}

/// Pure-graph point-light bounce injector (0 BVH raycasts): tiny stack BFS over `LightGraph`
/// edges reflecting light against nearby 6-face walls.
fn inject_point_light_pure_graph(
    graph: &LightGraph,
    dyn_layer: &mut DynamicLayer,
    gi: &mut ReactiveGiState,
    pl: &DynamicPointLight,
    stamp: u32,
) {
    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
        return;
    }
    let search_r = pl.range.min(4.0);
    let mut best_clear: Option<(u16, f32)> = None;
    let mut best_any: Option<(u16, f32)> = None;
    gi.node_grid.for_each_in_radius(graph, pl.pos, search_r, |nid, d2| {
        if best_any.is_none_or(|(_, bd2)| d2 < bd2) {
            best_any = Some((nid, d2));
        }
        let ni = usize::from(nid);
        let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
        if best_clear.is_none_or(|(_, bd2)| d2 < bd2)
            && !env_blocks_target(&gi.env, ni, npos, pl.pos)
        {
            best_clear = Some((nid, d2));
        }
    });
    let Some((anchor, d2)) = best_clear.or(best_any) else {
        return;
    };
    let init_dist = d2.sqrt();
    if init_dist >= pl.range {
        return;
    }

    const CAP: usize = 24;
    let mut queue = [(0u16, 0.0f32, 0.0f32, 0u8); CAP];
    let (mut head, mut tail) = (0usize, 1usize);
    queue[0] = (anchor, init_dist, 1.0, 0);
    dyn_layer.begin_bfs();
    dyn_layer.try_mark_visited(anchor);

    while head < tail {
        let (nid, dist, trans, depth) = queue[head];
        head += 1;

        let ni = usize::from(nid);
        let lin = (1.0 - dist / pl.range).clamp(0.0, 1.0);
        let direct = pl.intensity * (lin * lin) * trans;
        if direct > 0.01 {
            let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            let delta = npos - pl.pos;
            let dl = delta.len();
            let to_node = if dl > 0.25 {
                delta * (1.0 / dl)
            } else {
                Vec3::ZERO
            };
            let mut bounce = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for (f, &axis) in CARDINAL_DIRS.iter().enumerate() {
                if gi.env.face_dist[ni][f] < ENV_OPEN_DIST {
                    let fd = gi.env.face_dist_m(ni, f);
                    if fd < 2.6 {
                        let prox = 1.0 - fd * (1.0 / 2.6);
                        let align = if dl > 0.25 {
                            to_node.dot(axis).max(0.18)
                        } else {
                            0.65
                        };
                        let w = prox * align;
                        let c = gi.env.face_albedo_f32(ni, f);
                        bounce[0] += c[0] * w;
                        bounce[1] += c[1] * w;
                        bounce[2] += c[2] * w;
                        w_sum += w;
                    }
                }
            }
            if w_sum > 1e-4 {
                let norm = (w_sum.min(1.5) / w_sum) * direct * GI_POINT_GAIN;
                gi.add_inject(
                    nid,
                    [
                        pl.color[0] * bounce[0] * norm,
                        pl.color[1] * bounce[1] * norm,
                        pl.color[2] * bounce[2] * norm,
                    ],
                    stamp,
                );
            }
        }

        if depth >= 2 || tail >= CAP {
            continue;
        }
        for edge_idx in graph.edge_range(nid) {
            if tail >= CAP {
                break;
            }
            let dst = graph.edge_dst[edge_idx];
            let next_dist = dist + graph.edge_len[edge_idx];
            let next_trans = trans * graph.edge_weight[edge_idx];
            if next_dist < pl.range && next_trans > 0.05 && dyn_layer.try_mark_visited(dst) {
                queue[tail] = (dst, next_dist, next_trans, depth + 1);
                tail += 1;
            }
        }
    }
}

/// Hybrid flashlight bounce injector: 5 exact BVH rays feeding the shared `LightGraph` propagator.
#[allow(clippy::too_many_arguments)]
fn inject_flashlight_hybrid(
    graph: &LightGraph,
    gi: &mut ReactiveGiState,
    render_tris: &[Tri],
    world_bvh: &sliver_math::Bvh,
    bvh: &Bvh,
    prof: &LightProfile,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    stamp: u32,
) {
    let raw_r = cam_fwd.cross(Vec3::new(0.0, 1.0, 0.0));
    let right = if raw_r.len() > 1e-4 {
        raw_r.normalize()
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let up = right.cross(cam_fwd).normalize();
    let spread = 0.14f32;
    let rays = [
        (cam_fwd, 0.36f32),
        ((cam_fwd + right * spread).normalize(), 0.16),
        ((cam_fwd - right * spread).normalize(), 0.16),
        ((cam_fwd + up * spread).normalize(), 0.16),
        ((cam_fwd - up * spread).normalize(), 0.16),
    ];

    for (dir, weight) in rays {
        if let Some((tri_idx, hit)) =
            raycast::raycast_bvh(world_bvh, render_tris, cam_pos, dir, prof.range)
        {
            let tri = &render_tris[tri_idx];
            if tri.tex_id == SKY_TEX
                || tri.mat_flags.contains(MaterialFlags::TRANSLUCENT)
                || tri.mat_flags.contains(MaterialFlags::ADDITIVE)
            {
                continue;
            }
            let n = tri.normal();
            let ndl = (-n.dot(dir)).clamp(0.15, 1.0);
            let hit_p = cam_pos + dir * hit.t + n * 0.10;
            if let Some((nid, _)) =
                gi.node_grid.query_nearest_visible(graph, bvh, hit_p, Some(n), 3.2)
            {
                let alb = gi.tri_albedo[tri_idx];
                gi.add_inject(nid, flashlight_bounce_rgb(prof, hit.t, alb, weight * ndl), stamp);
            }
        }
    }
}

/// Precomputes 14 exact BVH wall-bounce injections for a stationary point light in `Hybrid` mode.
#[allow(clippy::too_many_arguments)]
fn sample_point_light_hybrid_bounce(
    pl: &DynamicPointLight,
    render_tris: &[Tri],
    world_bvh: &sliver_math::Bvh,
    bvh: &Bvh,
    tri_albedo: &[[f32; 3]],
    graph: &LightGraph,
    node_grid: &NodeGrid,
) -> Vec<(u16, [f32; 3])> {
    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
        return Vec::new();
    }
    const D: f32 = 0.577_350_26;
    let dirs = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(D, D, D),
        Vec3::new(-D, D, D),
        Vec3::new(D, -D, D),
        Vec3::new(-D, -D, D),
        Vec3::new(D, D, -D),
        Vec3::new(-D, D, -D),
        Vec3::new(D, -D, -D),
        Vec3::new(-D, -D, -D),
    ];
    let mut acc: HashMap<u16, [f32; 3]> = HashMap::new();
    let ray_weight = 1.0 / (dirs.len() as f32 * 0.25);

    for dir in dirs {
        if let Some((tri_idx, hit)) =
            raycast::raycast_bvh(world_bvh, render_tris, pl.pos, dir, pl.range)
        {
            let tri = &render_tris[tri_idx];
            if tri.tex_id == SKY_TEX
                || tri.mat_flags.contains(MaterialFlags::TRANSLUCENT)
                || tri.mat_flags.contains(MaterialFlags::ADDITIVE)
            {
                continue;
            }
            let n = tri.normal();
            let ndl = (-n.dot(dir)).clamp(0.15, 1.0);
            let lin = (1.0 - hit.t / pl.range).clamp(0.0, 1.0);
            let s = pl.intensity * (lin * lin) * ndl * GI_POINT_GAIN * ray_weight;
            if s <= 0.005 {
                continue;
            }
            let hit_p = pl.pos + dir * hit.t + n * 0.10;
            if let Some((nid, _)) =
                node_grid.query_nearest_visible(graph, bvh, hit_p, Some(n), 3.2)
            {
                let alb = tri_albedo[tri_idx];
                let entry = acc.entry(nid).or_insert([0.0; 3]);
                entry[0] += pl.color[0] * alb[0] * s;
                entry[1] += pl.color[1] * alb[1] * s;
                entry[2] += pl.color[2] * alb[2] * s;
            }
        }
    }
    let mut out: Vec<(u16, [f32; 3])> = acc.into_iter().collect();
    out.sort_unstable_by_key(|&(nid, _)| nid);
    out
}

struct TriChart {
    lx0: usize,
    lx1: usize,
    ly0: usize,
    ly1: usize,
    t_axis: [f32; 3],
    b_axis: [f32; 3],
    tri_p: [[f32; 3]; 3],
    tri_uv2d: [[f32; 2]; 3],
    centroid: [f32; 3],
    plane_d: f32,
    u_at_lx0: f32,
    v_at_ly0: f32,
    step_u: f32,
    step_v: f32,
}

fn reconstruct_tri_chart(tri: &Tri, n: Vec3, lm_w: usize, lm_h: usize) -> Option<TriChart> {
    if lm_w == 0 || lm_h == 0 || tri.lm_uv[0][0] < 0.0 {
        return None;
    }
    let nv = [n.x, n.y, n.z];
    let (t_axis, b_axis) = surface_basis(nv);
    let tri_p = [
        [tri.p0.x, tri.p0.y, tri.p0.z],
        [tri.p1.x, tri.p1.y, tri.p1.z],
        [tri.p2.x, tri.p2.y, tri.p2.z],
    ];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let tri_uv2d = [
        [dot(tri_p[0], t_axis), dot(tri_p[0], b_axis)],
        [dot(tri_p[1], t_axis), dot(tri_p[1], b_axis)],
        [dot(tri_p[2], t_axis), dot(tri_p[2], b_axis)],
    ];
    let lm = tri.lm_uv;
    let min_lu = lm[0][0].min(lm[1][0]).min(lm[2][0]);
    let max_lu = lm[0][0].max(lm[1][0]).max(lm[2][0]);
    let min_lv = lm[0][1].min(lm[1][1]).min(lm[2][1]);
    let max_lv = lm[0][1].max(lm[1][1]).max(lm[2][1]);

    let lx0 = ((min_lu - 0.5 + 1e-4).floor() as isize - 1).max(0) as usize;
    let lx1 = (((max_lu - 0.5 - 1e-4).ceil() as usize) + 1).min(lm_w - 1);
    let ly0 = ((min_lv - 0.5 + 1e-4).floor() as isize - 1).max(0) as usize;
    let ly1 = (((max_lv - 0.5 - 1e-4).ceil() as usize) + 1).min(lm_h - 1);
    if lx0 > lx1 || ly0 > ly1 {
        return None;
    }

    let pairs = [(0usize, 1usize), (1, 2), (2, 0)];
    let (a_u, b_u) = pairs
        .into_iter()
        .max_by(|&(i0, j0), &(i1, j1)| {
            (lm[i0][0] - lm[j0][0])
                .abs()
                .total_cmp(&(lm[i1][0] - lm[j1][0]).abs())
        })
        .unwrap();
    let du_lm = lm[a_u][0] - lm[b_u][0];
    let (step_u, u_at_lx0) = if du_lm.abs() > 1e-5 {
        let su = (tri_uv2d[a_u][0] - tri_uv2d[b_u][0]) / du_lm;
        (
            su,
            tri_uv2d[a_u][0] + (lx0 as f32 - (lm[a_u][0] - 0.5)) * su,
        )
    } else {
        (
            0.0,
            (tri_uv2d[0][0] + tri_uv2d[1][0] + tri_uv2d[2][0]) * (1.0 / 3.0),
        )
    };

    let (a_v, b_v) = pairs
        .into_iter()
        .max_by(|&(i0, j0), &(i1, j1)| {
            (lm[i0][1] - lm[j0][1])
                .abs()
                .total_cmp(&(lm[i1][1] - lm[j1][1]).abs())
        })
        .unwrap();
    let dv_lm = lm[a_v][1] - lm[b_v][1];
    let (step_v, v_at_ly0) = if dv_lm.abs() > 1e-5 {
        let sv = (tri_uv2d[a_v][1] - tri_uv2d[b_v][1]) / dv_lm;
        (
            sv,
            tri_uv2d[a_v][1] + (ly0 as f32 - (lm[a_v][1] - 0.5)) * sv,
        )
    } else {
        (
            0.0,
            (tri_uv2d[0][1] + tri_uv2d[1][1] + tri_uv2d[2][1]) * (1.0 / 3.0),
        )
    };

    let centroid = [
        (tri_p[0][0] + tri_p[1][0] + tri_p[2][0]) * (1.0 / 3.0),
        (tri_p[0][1] + tri_p[1][1] + tri_p[2][1]) * (1.0 / 3.0),
        (tri_p[0][2] + tri_p[1][2] + tri_p[2][2]) * (1.0 / 3.0),
    ];
    Some(TriChart {
        lx0,
        lx1,
        ly0,
        ly1,
        t_axis,
        b_axis,
        tri_p,
        tri_uv2d,
        centroid,
        plane_d: dot(tri_p[0], nv),
        u_at_lx0,
        v_at_ly0,
        step_u,
        step_v,
    })
}

fn build_point_light_samples(pos: Vec3, bvh: &Bvh) -> ([[f32; 3]; 5], usize) {
    const R: f32 = 0.22;
    let c = [pos.x, pos.y, pos.z];
    let cands = [
        [c[0] + R, c[1], c[2]],
        [c[0] - R, c[1], c[2]],
        [c[0], c[1], c[2] + R],
        [c[0], c[1], c[2] - R],
    ];
    let mut out = [c; 5];
    let mut count = 1usize;
    for cand in cands {
        if bvh.has_line_of_sight(c, cand) {
            out[count] = cand;
            count += 1;
        }
    }
    (out, count)
}

#[derive(Default)]
struct PointLmScratch {
    /// 0 = skipped/unreachable, 1 = occluded at center, 2 = lit at center.
    vis: Vec<u8>,
    strength: Vec<f32>,
}

/// Returns `(dist_sq_to_tri, min_edge_dist_sq)` in 2D chart space (`dist_sq == 0.0` when inside).
#[inline]
fn tri_uv2d_dist(p: [f32; 2], tri: [[f32; 2]; 3]) -> (f32, f32) {
    let [a, b, c] = tri;
    let v0 = [b[0] - a[0], b[1] - a[1]];
    let v1 = [c[0] - a[0], c[1] - a[1]];
    let v2 = [p[0] - a[0], p[1] - a[1]];
    let denom = v0[0] * v1[1] - v1[0] * v0[1];
    let inside = if denom.abs() > 1e-10 {
        let inv = 1.0 / denom;
        let w1 = (v2[0] * v1[1] - v1[0] * v2[1]) * inv;
        let w2 = (v0[0] * v2[1] - v2[0] * v0[1]) * inv;
        let w0 = 1.0 - w1 - w2;
        w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0
    } else {
        false
    };

    let mut min_edge_d2 = f32::INFINITY;
    for (p0, p1) in [(a, b), (b, c), (c, a)] {
        let ex = p1[0] - p0[0];
        let ey = p1[1] - p0[1];
        let len2 = ex * ex + ey * ey;
        let t = if len2 > 1e-10 {
            (((p[0] - p0[0]) * ex + (p[1] - p0[1]) * ey) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = p[0] - (p0[0] + ex * t);
        let dy = p[1] - (p0[1] + ey * t);
        min_edge_d2 = min_edge_d2.min(dx * dx + dy * dy);
    }
    if inside {
        (0.0, min_edge_d2)
    } else {
        (min_edge_d2, min_edge_d2)
    }
}

fn bake_point_light_lm_deltas(
    pl: &DynamicPointLight,
    render_tris: &[Tri],
    cands: &[u32],
    bvh: &Bvh,
    lm_w: usize,
    lm_h: usize,
) -> Vec<(u32, [f32; 3])> {
    if cands.is_empty() || pl.range <= 0.0 || pl.intensity <= 1e-4 {
        return Vec::new();
    }
    let (samples, sample_count) = build_point_light_samples(pl.pos, bvh);
    let sample_slice = &samples[..sample_count];
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8);
    if num_threads <= 1 || cands.len() < 16 {
        let mut scratch = PointLmScratch::default();
        let mut out = Vec::new();
        for &idx_u32 in cands {
            bake_point_light_lm_tri(
                pl,
                &render_tris[idx_u32 as usize],
                bvh,
                sample_slice,
                lm_w,
                lm_h,
                &mut scratch,
                &mut out,
            );
        }
        return out;
    }

    let next_idx = AtomicUsize::new(0);
    let next_ref = &next_idx;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            handles.push(s.spawn(move || {
                let mut scratch = PointLmScratch::default();
                let mut local_out = Vec::new();
                loop {
                    let start = next_ref.fetch_add(4, Ordering::Relaxed);
                    if start >= cands.len() {
                        break;
                    }
                    let end = (start + 4).min(cands.len());
                    for &idx_u32 in &cands[start..end] {
                        bake_point_light_lm_tri(
                            pl,
                            &render_tris[idx_u32 as usize],
                            bvh,
                            sample_slice,
                            lm_w,
                            lm_h,
                            &mut scratch,
                            &mut local_out,
                        );
                    }
                }
                local_out
            }));
        }
        let mut out = Vec::new();
        for h in handles {
            out.extend(h.join().unwrap());
        }
        out
    })
}

#[allow(clippy::too_many_arguments)]
fn bake_point_light_lm_tri(
    pl: &DynamicPointLight,
    tri: &Tri,
    bvh: &Bvh,
    samples: &[[f32; 3]],
    lm_w: usize,
    lm_h: usize,
    scratch: &mut PointLmScratch,
    lm_deltas: &mut Vec<(u32, [f32; 3])>,
) {
    const RGSS_OFFSETS: [(f32, f32); 4] = [
        (-0.375, -0.125),
        (0.125, -0.375),
        (0.375, 0.125),
        (-0.125, 0.375),
    ];
    if tri.tex_id == SKY_TEX || tri.lm_uv[0][0] < 0.0 {
        return;
    }
    let n = tri.normal();
    let plane_dist = n.dot(pl.pos - tri.p0);
    if plane_dist <= 0.0 || plane_dist >= pl.range {
        return;
    }
    let Some(chart) = reconstruct_tri_chart(tri, n, lm_w, lm_h) else {
        return;
    };
    let cw = chart.lx1 - chart.lx0 + 1;
    let ch = chart.ly1 - chart.ly0 + 1;
    let total = cw * ch;
    scratch.vis.clear();
    scratch.vis.resize(total, 0);
    scratch.strength.clear();
    scratch.strength.resize(total, 0.0);

    let nv = [n.x, n.y, n.z];
    let pl_range_sq = pl.range * pl.range;
    let max_extrap = chart.step_u.max(chart.step_v).max(0.25) * 1.55;
    let max_extrap_sq = max_extrap * max_extrap;
    let raw_range = pl.range + max_extrap;
    let raw_range_sq = raw_range * raw_range;
    let mut any_lit = false;
    let mut any_blocked = false;

    // Pass 1: 2D triangle-reachability cull + single center LOS ray per active luxel.
    for dy in 0..ch {
        let v = chart.v_at_ly0 + dy as f32 * chart.step_v;
        let row = dy * cw;
        for dx in 0..cw {
            let u = chart.u_at_lx0 + dx as f32 * chart.step_u;
            let (dist_sq, min_edge_d2) = tri_uv2d_dist([u, v], chart.tri_uv2d);
            if dist_sq > max_extrap_sq {
                continue;
            }
            let planar_p = [
                chart.t_axis[0] * u + chart.b_axis[0] * v + nv[0] * chart.plane_d,
                chart.t_axis[1] * u + chart.b_axis[1] * v + nv[1] * chart.plane_d,
                chart.t_axis[2] * u + chart.b_axis[2] * v + nv[2] * chart.plane_d,
            ];
            let rx = pl.pos.x - planar_p[0];
            let ry = pl.pos.y - planar_p[1];
            let rz = pl.pos.z - planar_p[2];
            let r2 = rx * rx + ry * ry + rz * rz;
            if r2 >= raw_range_sq {
                continue;
            }
            let sample_p = if dist_sq == 0.0 && min_edge_d2 >= 0.0036 {
                if r2 >= pl_range_sq {
                    continue;
                }
                planar_p
            } else {
                resolve_chart_sample_pos(
                    chart.tri_p,
                    nv,
                    chart.t_axis,
                    chart.b_axis,
                    chart.tri_uv2d,
                    chart.centroid,
                    chart.plane_d,
                    u,
                    v,
                    max_extrap,
                    bvh,
                )
            };
            let sx = pl.pos.x - sample_p[0];
            let sy = pl.pos.y - sample_p[1];
            let sz = pl.pos.z - sample_p[2];
            let d2 = sx * sx + sy * sy + sz * sz;
            if d2 >= pl_range_sq {
                continue;
            }
            let (ndl, d) = if d2 > 1e-8 {
                let d = d2.sqrt();
                ((nv[0] * sx + nv[1] * sy + nv[2] * sz) / d, d)
            } else {
                (1.0, 0.0)
            };
            if ndl <= 0.0 {
                continue;
            }
            let lin = (1.0 - d / pl.range).clamp(0.0, 1.0);
            let strength = pl.intensity * (lin * lin) * ndl;
            if strength <= 1e-3 {
                continue;
            }
            let ray_orig = [
                sample_p[0] + nv[0] * 0.02,
                sample_p[1] + nv[1] * 0.02,
                sample_p[2] + nv[2] * 0.02,
            ];
            let cell = row + dx;
            scratch.strength[cell] = strength;
            if bvh.has_line_of_sight(ray_orig, samples[0]) {
                scratch.vis[cell] = 2;
                any_lit = true;
            } else {
                scratch.vis[cell] = 1;
                any_blocked = true;
            }
        }
    }

    if !any_lit {
        return;
    }

    let radial = if samples.len() > 1 {
        &samples[1..]
    } else {
        samples
    };
    let has_shadow_edge = any_blocked;

    // Pass 2: emit uniform luxels directly; refine with 2x2 RGSS only on shadow boundaries.
    for dy in 0..ch {
        let v = chart.v_at_ly0 + dy as f32 * chart.step_v;
        let row = dy * cw;
        let lm_row = (chart.ly0 + dy) * lm_w;
        let ny0 = dy.saturating_sub(1);
        let ny1 = (dy + 1).min(ch - 1);

        for dx in 0..cw {
            let cell = row + dx;
            let cv = scratch.vis[cell];
            if cv == 0 {
                continue;
            }
            let strength = scratch.strength[cell];
            let mut is_edge = false;
            if has_shadow_edge && strength >= 0.03 {
                let opp = 3 - cv;
                let nx0 = dx.saturating_sub(1);
                let nx1 = (dx + 1).min(cw - 1);
                'nb: for ny in ny0..=ny1 {
                    let nrow = ny * cw;
                    for nx in nx0..=nx1 {
                        if scratch.vis[nrow + nx] == opp {
                            is_edge = true;
                            break 'nb;
                        }
                    }
                }
            }

            let vis = if !is_edge {
                if cv == 2 { 1.0 } else { 0.0 }
            } else {
                let u = chart.u_at_lx0 + dx as f32 * chart.step_u;
                let mut hits = u32::from(cv == 2);
                for (k, &(ou, ov)) in RGSS_OFFSETS.iter().enumerate() {
                    let su = u + ou * chart.step_u;
                    let sv = v + ov * chart.step_v;
                    let (sd2, s_edge_d2) = tri_uv2d_dist([su, sv], chart.tri_uv2d);
                    let sub_p = if sd2 == 0.0 && s_edge_d2 >= 0.0036 {
                        [
                            chart.t_axis[0] * su + chart.b_axis[0] * sv + nv[0] * chart.plane_d,
                            chart.t_axis[1] * su + chart.b_axis[1] * sv + nv[1] * chart.plane_d,
                            chart.t_axis[2] * su + chart.b_axis[2] * sv + nv[2] * chart.plane_d,
                        ]
                    } else {
                        resolve_chart_sample_pos(
                            chart.tri_p,
                            nv,
                            chart.t_axis,
                            chart.b_axis,
                            chart.tri_uv2d,
                            chart.centroid,
                            chart.plane_d,
                            su,
                            sv,
                            max_extrap,
                            bvh,
                        )
                    };
                    let ray_orig = [
                        sub_p[0] + nv[0] * 0.02,
                        sub_p[1] + nv[1] * 0.02,
                        sub_p[2] + nv[2] * 0.02,
                    ];
                    if bvh.has_line_of_sight(ray_orig, radial[k % radial.len()]) {
                        hits += 1;
                    }
                }
                (hits as f32) * 0.2
            };

            if vis > 0.0 {
                let s = strength * vis;
                lm_deltas.push((
                    (lm_row + chart.lx0 + dx) as u32,
                    [pl.color[0] * s, pl.color[1] * s, pl.color[2] * s],
                ));
            }
        }
    }
}

#[inline]
fn uncompress_channel(u8_val: u32) -> f32 {
    let y = (u8_val as f32) * (1.0 / 255.0);
    if y <= SOFT_THRESHOLD {
        return y;
    }
    let m = 1.0 - SOFT_THRESHOLD;
    let dy = (y - SOFT_THRESHOLD).min(m - 1e-4);
    SOFT_THRESHOLD + m * dy / (m - dy)
}

#[inline]
fn add_linear_to_packed_luxel(base_packed: u32, add_rgb: [f32; 3]) -> u32 {
    let raw = [
        uncompress_channel((base_packed >> 16) & 0xFF) + add_rgb[0],
        uncompress_channel((base_packed >> 8) & 0xFF) + add_rgb[1],
        uncompress_channel(base_packed & 0xFF) + add_rgb[2],
    ];
    let comp = soft_compress_rgb(raw, SOFT_THRESHOLD);
    let r = u32::from(quantize_light_u8(comp[0]));
    let g = u32::from(quantize_light_u8(comp[1]));
    let b = u32::from(quantize_light_u8(comp[2]));
    (r << 16) | (g << 8) | b
}

fn build_unique_vertex_map(render_tris: &[Tri]) -> (Vec<[u32; 3]>, usize) {
    let mut map: HashMap<([i32; 3], [i32; 3]), u32> = HashMap::with_capacity(render_tris.len());
    let mut tri_uvert = Vec::with_capacity(render_tris.len());
    let mut next_id = 0u32;

    for tri in render_tris {
        let n = tri.normal();
        let nk = [
            (n.x * 100.0).round() as i32,
            (n.y * 100.0).round() as i32,
            (n.z * 100.0).round() as i32,
        ];
        let mut ids = [0u32; 3];
        for (k, p) in [tri.p0, tri.p1, tri.p2].into_iter().enumerate() {
            let pk = [
                (p.x * 1000.0).round() as i32,
                (p.y * 1000.0).round() as i32,
                (p.z * 1000.0).round() as i32,
            ];
            let id = *map.entry((pk, nk)).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            ids[k] = id;
        }
        tri_uvert.push(ids);
    }
    (tri_uvert, next_id as usize)
}

fn default_flashlight_profile() -> LightProfile {
    let range = 18.0f32;
    let falloff_k = 0.055f32;
    LightProfile {
        range,
        falloff_k,
        f_range: 1.0 / (1.0 + falloff_k * range * range),
        cos_outer: 42.0f32.to_radians().cos(),
        cos_inner: 10.0f32.to_radians().cos(),
        cos_search: 78.0f32.to_radians().cos(),
        color: [1.0, 0.96, 0.88],
        intensity: 1.85,
    }
}

fn omni_profile(range: f32, falloff_k: f32, color: [f32; 3], intensity: f32) -> LightProfile {
    LightProfile {
        range,
        falloff_k,
        f_range: 1.0 / (1.0 + falloff_k * range * range),
        cos_outer: -1.0,
        cos_inner: -1.0,
        cos_search: -1.0,
        color,
        intensity,
    }
}

fn spot_profile(range: f32, falloff_k: f32, color: [f32; 3], intensity: f32) -> LightProfile {
    LightProfile {
        range,
        falloff_k,
        f_range: 1.0 / (1.0 + falloff_k * range * range),
        cos_outer: 72.0f32.to_radians().cos(),
        cos_inner: 42.0f32.to_radians().cos(),
        cos_search: 82.0f32.to_radians().cos(),
        color,
        intensity,
    }
}

/// Curated colored lights for `demo_room` to verify shadows, color bleed, and Gouraud gradients.
pub fn demo_room_lights() -> (Vec<StaticLight>, Vec<[f32; 3]>) {
    let lights = vec![
        // Warm overhead lamp near central pedestal
        StaticLight {
            pos: [0.0, 4.4, -3.5],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(12.0, 0.18, [1.0, 0.90, 0.74], 0.95),
        },
        // Cool cyan-blue accent over the north platform
        StaticLight {
            pos: [0.0, 3.6, -8.4],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(9.0, 0.25, [0.45, 0.78, 1.0], 0.80),
        },
        // Warm amber light over the east staircase
        StaticLight {
            pos: [4.2, 2.8, 2.0],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(8.0, 0.25, [1.0, 0.62, 0.30], 0.75),
        },
    ];
    let seeds = vec![
        [0.0, 1.1, 4.2],
        [0.0, 1.1, -3.5],
        [-4.5, 1.1, -4.0],
        [4.5, 1.1, -4.0],
        [0.0, 1.8, -8.4],
    ];
    (lights, seeds)
}

/// Curated lights for the 80x80 m `playground` arena.
pub fn playground_lights() -> (Vec<StaticLight>, Vec<[f32; 3]>) {
    let mut lights = Vec::new();
    let mut seeds = vec![[0.0, 1.1, 25.0]];
    for &z in &[-24.0, -8.0, 8.0, 24.0] {
        lights.push(StaticLight {
            pos: [0.0, 5.2, z],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(22.0, 0.06, [0.95, 0.95, 1.0], 0.85),
        });
        seeds.push([0.0, 1.1, z]);
    }
    lights.push(StaticLight {
        pos: [15.0, 4.5, -2.0],
        dir: [0.0, -1.0, 0.0],
        profile: omni_profile(18.0, 0.08, [1.0, 0.86, 0.68], 0.85),
    });
    (lights, seeds)
}

/// Converts read-only WAD light hints into `sliver_baker::direct::StaticLight`s.
pub fn lights_from_wad_hints(
    hints: &[WadLightHint],
    seed_points: &[Vec3],
) -> (Vec<StaticLight>, Vec<[f32; 3]>) {
    let lights = hints
        .iter()
        .map(|h| StaticLight {
            pos: [h.pos.x, h.pos.y, h.pos.z],
            dir: [h.dir.x, h.dir.y, h.dir.z],
            profile: if h.is_spot {
                spot_profile(h.range, 0.22, h.color, h.intensity)
            } else {
                omni_profile(h.range, 0.20, h.color, h.intensity)
            },
        })
        .collect();
    let seeds = seed_points.iter().map(|p| [p.x, p.y, p.z]).collect();
    (lights, seeds)
}

fn subdivide_world_tris(tris: &[Tri], max_edge_len: f32, max_passes: usize) -> Vec<Tri> {
    let max_sq = max_edge_len * max_edge_len;
    let cfg = SubdivConfig {
        max_edge_len,
        max_passes,
    };
    let mut out = Vec::with_capacity(tris.len() * 2);

    for &tri in tris {
        if tri.tex_id == SKY_TEX {
            out.push(tri);
            continue;
        }
        let d01 = (tri.p1 - tri.p0).dot(tri.p1 - tri.p0);
        let d12 = (tri.p2 - tri.p1).dot(tri.p2 - tri.p1);
        let d20 = (tri.p0 - tri.p2).dot(tri.p0 - tri.p2);
        if d01 <= max_sq && d12 <= max_sq && d20 <= max_sq {
            out.push(tri);
            continue;
        }

        let n = tri.normal();
        let nv = [n.x, n.y, n.z];
        let st = SubdivTriangle {
            v: [
                SubdivVertex {
                    pos: [tri.p0.x, tri.p0.y, tri.p0.z],
                    normal: nv,
                    uv: tri.uv0,
                },
                SubdivVertex {
                    pos: [tri.p1.x, tri.p1.y, tri.p1.z],
                    normal: nv,
                    uv: tri.uv1,
                },
                SubdivVertex {
                    pos: [tri.p2.x, tri.p2.y, tri.p2.z],
                    normal: nv,
                    uv: tri.uv2,
                },
            ],
        };
        for sub in subdivide_mesh(std::slice::from_ref(&st), cfg) {
            let mut child = Tri::new_textured(
                Vec3::new(sub.v[0].pos[0], sub.v[0].pos[1], sub.v[0].pos[2]),
                Vec3::new(sub.v[1].pos[0], sub.v[1].pos[1], sub.v[1].pos[2]),
                Vec3::new(sub.v[2].pos[0], sub.v[2].pos[1], sub.v[2].pos[2]),
                sub.v[0].uv,
                sub.v[1].uv,
                sub.v[2].uv,
                tri.color,
                tri.tex_id,
                tri.light,
            );
            child.mat_flags = tri.mat_flags;
            child.opacity = tri.opacity;
            child.scroll_uv = tri.scroll_uv;
            out.push(child);
        }
    }
    out
}

fn build_bvh_from_tris(tris: &[Tri]) -> Bvh {
    let mut bvh_tris = Vec::with_capacity(tris.len());
    for t in tris {
        if t.tex_id == SKY_TEX
            || t.mat_flags.contains(MaterialFlags::TRANSLUCENT)
            || t.mat_flags.contains(MaterialFlags::ADDITIVE)
        {
            continue;
        }
        let area2 = (t.p1 - t.p0).cross(t.p2 - t.p0).len();
        if area2 > 1e-6 {
            bvh_tris.push(Triangle::new(
                [t.p0.x, t.p0.y, t.p0.z],
                [t.p1.x, t.p1.y, t.p1.z],
                [t.p2.x, t.p2.y, t.p2.z],
            ));
        }
    }
    Bvh::build(bvh_tris)
}

fn build_sky_bvh_from_tris(tris: &[Tri]) -> Option<Bvh> {
    let mut sky_tris = Vec::new();
    for t in tris {
        if t.tex_id != SKY_TEX {
            continue;
        }
        let area2 = (t.p1 - t.p0).cross(t.p2 - t.p0).len();
        if area2 > 1e-6 {
            sky_tris.push(Triangle::new(
                [t.p0.x, t.p0.y, t.p0.z],
                [t.p1.x, t.p1.y, t.p1.z],
                [t.p2.x, t.p2.y, t.p2.z],
            ));
        }
    }
    (!sky_tris.is_empty()).then(|| Bvh::build(sky_tris))
}

fn avg_texture_rgb(tex: &Texture) -> [f32; 3] {
    let slice: &[u32] = if let Some(last_mip) = tex.mips.last() {
        &last_mip.pixels
    } else {
        &tex.pixels
    };
    if slice.is_empty() {
        return [0.55, 0.55, 0.55];
    }
    let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
    for &c in slice {
        r += ((c >> 16) & 0xFF) as u64;
        g += ((c >> 8) & 0xFF) as u64;
        b += (c & 0xFF) as u64;
    }
    let inv = 1.0 / (slice.len() as f32 * 255.0);
    [r as f32 * inv, g as f32 * inv, b as f32 * inv]
}

fn estimate_node_tints(graph: &LightGraph, tris: &[Tri], textures: &[Texture]) -> Vec<[f32; 3]> {
    let tex_avgs: Vec<[f32; 3]> = textures.iter().map(avg_texture_rgb).collect();
    let tri_samples: Vec<([f32; 3], [f32; 3])> = tris
        .iter()
        .filter(|t| t.tex_id != SKY_TEX)
        .map(|t| {
            let c = (t.p0 + t.p1 + t.p2) * (1.0 / 3.0);
            let rgb = if t.tex_id != NO_TEX && (t.tex_id as usize) < tex_avgs.len() {
                tex_avgs[t.tex_id as usize]
            } else {
                [
                    t.color[0] as f32 / 255.0,
                    t.color[1] as f32 / 255.0,
                    t.color[2] as f32 / 255.0,
                ]
            };
            ([c.x, c.y, c.z], rgb)
        })
        .collect();

    let n = graph.num_nodes();
    let mut tints = vec![[0.55f32, 0.55, 0.55]; n];
    for (i, tint) in tints.iter_mut().enumerate() {
        let nx = graph.pos_x[i];
        let ny = graph.pos_y[i];
        let nz = graph.pos_z[i];
        let r2 = (graph.radius[i] * graph.radius[i]).max(4.0);

        let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
        let mut count = 0u32;
        for &(pos, rgb) in &tri_samples {
            let dx = pos[0] - nx;
            let dy = pos[1] - ny;
            let dz = pos[2] - nz;
            if dx * dx + dy * dy + dz * dz <= r2 {
                sr += rgb[0];
                sg += rgb[1];
                sb += rgb[2];
                count += 1;
            }
        }
        if count > 0 {
            let inv = 1.0 / (count as f32);
            *tint = [sr * inv, sg * inv, sb * inv];
        }
    }
    tints
}

#[inline]
fn node_dist_sq(graph: &LightGraph, node: u16, p: Vec3) -> f32 {
    let idx = usize::from(node);
    let dx = p.x - graph.pos_x[idx];
    let dy = p.y - graph.pos_y[idx];
    let dz = p.z - graph.pos_z[idx];
    dx * dx + dy * dy + dz * dz
}

fn find_nearest_node(graph: &LightGraph, p: Vec3) -> u16 {
    let mut best = 0u16;
    let mut best_d2 = f32::INFINITY;
    for i in 0..graph.num_nodes() {
        let d2 = node_dist_sq(graph, i as u16, p);
        if d2 < best_d2 {
            best_d2 = d2;
            best = i as u16;
        }
    }
    best
}

#[cfg(test)]
#[inline]
fn has_node_los(graph: &LightGraph, bvh: &Bvh, node: u16, pos: Vec3, d2: f32) -> bool {
    if d2 < 1e-6 {
        return true;
    }
    let idx = usize::from(node);
    let dist = d2.sqrt();
    let inv = 1.0 / dist;
    let orig = [pos.x, pos.y, pos.z];
    let dir = [
        (graph.pos_x[idx] - pos.x) * inv,
        (graph.pos_y[idx] - pos.y) * inv,
        (graph.pos_z[idx] - pos.z) * inv,
    ];
    let t_max = (dist - 0.01).max(1e-4);
    !bvh.any_hit(orig, dir, 1e-4, t_max)
}

/// O(degree) incremental anchor tracking with full-scan fallback on teleport/spawn.
#[cfg(test)]
fn find_visible_anchor_opt(
    graph: &LightGraph,
    bvh: &Bvh,
    pos: Vec3,
    hint: Option<u16>,
) -> Option<u16> {
    let n = graph.num_nodes();
    if n == 0 {
        return None;
    }

    if let Some(start) = hint
        && usize::from(start) < n
    {
        let mut cur = start;
        let cur_d2 = node_dist_sq(graph, cur, pos);
        let mut best_vis = if has_node_los(graph, bvh, cur, pos, cur_d2) {
            Some((cur, cur_d2))
        } else {
            None
        };

        // Greedy hill-climb over CSR neighbors toward the closest visible node.
        for _ in 0..8 {
            let mut improved = None;
            let range = graph.edge_range(cur);
            for &nb in &graph.edge_dst[range] {
                let d2 = node_dist_sq(graph, nb, pos);
                if best_vis.is_some_and(|(_, bd2)| d2 >= bd2) {
                    continue;
                }
                if has_node_los(graph, bvh, nb, pos, d2) {
                    best_vis = Some((nb, d2));
                    improved = Some(nb);
                }
            }
            if let Some(next) = improved {
                cur = next;
            } else {
                break;
            }
        }

        if let Some((node, d2)) = best_vis {
            let accept_r = graph.radius[usize::from(node)].max(3.5);
            if d2 <= accept_r * accept_r {
                return Some(node);
            }
        }
    }

    // Full-scan fallback (first frame, teleport, or occluded local neighborhood).
    let mut best_vis = None;
    let mut best_vis_d2 = f32::INFINITY;

    for i in 0..n {
        let idx = i as u16;
        let d2 = node_dist_sq(graph, idx, pos);
        if d2 >= best_vis_d2 {
            continue;
        }
        if has_node_los(graph, bvh, idx, pos, d2) {
            best_vis = Some(idx);
            best_vis_d2 = d2;
        }
    }
    best_vis
}

#[cfg(test)]
fn find_visible_anchor(graph: &LightGraph, bvh: &Bvh, pos: Vec3, hint: Option<u16>) -> u16 {
    find_visible_anchor_opt(graph, bvh, pos, hint).unwrap_or_else(|| find_nearest_node(graph, pos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::build_demo_room;

    #[test]
    fn demo_room_bakes_and_flashlight_brightens_surface_ahead() {
        let raw = build_demo_room();
        let (lights, seeds) = demo_room_lights();
        let (mut render_tris, mut state) =
            SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);
        let world_bvh = crate::raycast::build_scene_bvh(&render_tris);
        // Exercise the legacy per-vertex flashlight path used when no LMAP chunk is present.
        state.lightmap = None;

        assert!(render_tris.len() > raw.len(), "walls should be subdivided");
        assert!(state.graph.num_nodes() >= 6);

        // Measure total brightness with flashlight OFF vs ON aiming toward the north wall (-Z).
        state.flashlight_on = false;
        state.update_frame(
            &mut render_tris,
            &world_bvh,
            Vec3::new(0.0, 1.5, 3.0),
            Vec3::new(0.0, 0.0, -1.0),
        );
        let sum_off: u64 = render_tris
            .iter()
            .flat_map(|t| t.vlight.iter())
            .map(|rgb| rgb[0] as u64 + rgb[1] as u64 + rgb[2] as u64)
            .sum();

        state.flashlight_on = true;
        let visited = state.update_frame(
            &mut render_tris,
            &world_bvh,
            Vec3::new(0.0, 1.5, 3.0),
            Vec3::new(0.0, 0.0, -1.0),
        );
        let sum_on: u64 = render_tris
            .iter()
            .flat_map(|t| t.vlight.iter())
            .map(|rgb| rgb[0] as u64 + rgb[1] as u64 + rgb[2] as u64)
            .sum();

        assert!(visited > 0);
        assert!(
            sum_on > sum_off,
            "flashlight should brighten vertices: on={sum_on} vs off={sum_off}"
        );

        // Moving far away must cleanly restore all previously lit triangles to static values.
        state.update_frame(
            &mut render_tris,
            &world_bvh,
            Vec3::new(0.0, 1.5, 200.0),
            Vec3::new(0.0, 0.0, -1.0),
        );
        let sum_away: u64 = render_tris
            .iter()
            .flat_map(|t| t.vlight.iter())
            .map(|rgb| rgb[0] as u64 + rgb[1] as u64 + rgb[2] as u64)
            .sum();
        assert_eq!(
            sum_away, sum_off,
            "moving outside query radius must restore exact static lighting"
        );
        assert!(
            state.dirty_tris.is_empty(),
            "dirty triangle list should be empty once outside the room"
        );
    }

    #[test]
    fn incremental_anchor_tracking_matches_full_scan() {
        let raw = build_demo_room();
        let (lights, seeds) = demo_room_lights();
        let (_, state) = SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);

        let path = [
            Vec3::new(0.0, 1.5, 4.0),
            Vec3::new(0.5, 1.5, 2.0),
            Vec3::new(0.0, 1.5, -1.0),
            Vec3::new(-3.0, 1.5, -3.5),
            Vec3::new(3.5, 1.5, -3.5),
            Vec3::new(0.0, 2.0, -8.0),
        ];

        let mut hint = None;
        for pos in path {
            let exact = find_visible_anchor(&state.graph, &state.bvh, pos, None);
            let tracked = find_visible_anchor(&state.graph, &state.bvh, pos, hint);
            assert_eq!(tracked, exact, "anchor mismatch at {pos:?}");
            hint = Some(tracked);
        }
    }

    #[test]
    fn multiple_dynamic_point_lights_accumulate_and_restore_cleanly() {
        let raw = build_demo_room();
        let (lights, seeds) = demo_room_lights();
        let (mut render_tris, mut state) =
            SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);
        let world_bvh = crate::raycast::build_scene_bvh(&render_tris);

        let cam_pos = Vec3::new(0.0, 1.5, 3.0);
        let cam_fwd = Vec3::new(0.0, 0.0, -1.0);
        state.flashlight_on = false;
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);

        let rgb_sums = |st: &SceneLighting| -> [u64; 3] {
            st.lightmap
                .as_ref()
                .unwrap()
                .luxels
                .iter()
                .fold([0u64; 3], |acc, &c| {
                    [
                        acc[0] + u64::from((c >> 16) & 0xFF),
                        acc[1] + u64::from((c >> 8) & 0xFF),
                        acc[2] + u64::from(c & 0xFF),
                    ]
                })
        };
        let base = rgb_sums(&state);

        // Two colored lights on opposite sides of the hall (red-orange and cyan-blue).
        state.point_lights.push(DynamicPointLight::new(
            Vec3::new(-4.0, 1.4, -3.5),
            [1.0, 0.25, 0.1],
            7.0,
            0.9,
        ));
        state.point_lights.push(DynamicPointLight::new(
            Vec3::new(4.0, 1.4, -3.5),
            [0.1, 0.6, 1.0],
            7.0,
            0.9,
        ));

        let visited = state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        let lit = rgb_sums(&state);
        assert!(visited > 0);
        assert!(
            lit[0] > base[0],
            "red channel should rise: {lit:?} vs {base:?}"
        );
        assert!(
            lit[2] > base[2],
            "blue channel should rise: {lit:?} vs {base:?}"
        );

        state.point_lights.clear();
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        assert_eq!(
            rgb_sums(&state),
            base,
            "clearing point lights must restore exact static lighting"
        );
        assert!(state.dirty_tris.is_empty());
    }

    #[test]
    fn entity_shadow_decal_tracks_linear_motion_smoothly_on_floor() {
        use crate::entity::{DynamicMesh, Entity, EntityMotion, EntityWorld, Transform};

        let raw = build_demo_room();
        let (lights, seeds) = demo_room_lights();
        let (_, mut state) = SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);
        let collision_bvh = crate::raycast::build_scene_bvh(&raw);

        // Drop a strong static point light north of the track so the shadow moves along a straight line.
        state.point_lights.push(DynamicPointLight::new(
            Vec3::new(0.0, 3.0, -2.0),
            [1.0, 1.0, 1.0],
            14.0,
            2.5,
        ));

        let mut entities = EntityWorld::new();
        let mesh = entities.add_mesh(DynamicMesh::box_mesh(
            Vec3::new(0.4, 0.4, 0.4),
            [180, 170, 150],
        ));
        entities.spawn(Entity::new(
            mesh,
            Transform::from_pos(Vec3::new(-2.0, 0.4, 0.5)),
            EntityMotion::Static,
            true,
        ));

        let mut decals = Vec::new();
        let mut prev_x = f32::NEG_INFINITY;
        for step in 0..=4 {
            let x = -2.0 + step as f32;
            entities.entities[0].transform.pos.x = x;
            state.collect_entity_shadow_decals(
                &entities,
                &raw,
                &collision_bvh,
                Vec3::new(0.0, 1.6, 4.0),
                &mut decals,
            );
            assert_eq!(decals.len(), 1);
            let center = (decals[0].corners[0] + decals[0].corners[2]) * 0.5;
            assert!(center.y < 0.05 && decals[0].normal.y > 0.99);
            assert!(
                center.x > prev_x,
                "shadow x must advance monotonically: {center:?}"
            );
            assert!(
                (center.z - 0.85).abs() < 0.35,
                "shadow z should stay near linear track: {center:?}"
            );
            prev_x = center.x;
        }
    }

    #[test]
    fn reactive_gi_pure_and_hybrid_bleed_color_and_restore_cleanly() {
        let raw = build_demo_room();
        let (lights, seeds) = demo_room_lights();
        let (mut render_tris, mut state) =
            SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);
        let world_bvh = crate::raycast::build_scene_bvh(&render_tris);
        assert!(
            state
                .gi
                .env
                .face_dist
                .iter()
                .any(|d| d.iter().any(|&v| v < ENV_OPEN_DIST)),
            "GraphEnv should detect surrounding room walls"
        );

        let cam_pos = Vec3::new(0.0, 1.5, 3.0);
        let cam_fwd = Vec3::new(0.0, 0.0, -1.0);
        state.flashlight_on = true;

        // 1) PureGraph mode (0 BVH raycasts) should inject additive bounce into tri.vlight.
        state.gi_mode = GiMode::PureGraph;
        for _ in 0..4 {
            state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        }
        let pure_sum: u64 = render_tris
            .iter()
            .flat_map(|t| t.vlight.iter())
            .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
            .sum();
        assert!(pure_sum > 0, "PureGraph GI should brighten nearby surfaces");

        // 2) Hybrid mode (exact BVH hits -> same LightGraph propagator) should also brighten surfaces.
        state.gi_mode = GiMode::Hybrid;
        for _ in 0..4 {
            state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        }
        let hybrid_sum: u64 = render_tris
            .iter()
            .flat_map(|t| t.vlight.iter())
            .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
            .sum();
        assert!(hybrid_sum > 0, "Hybrid GI should brighten nearby surfaces");

        // 3) Turning GI off must cleanly zero out all additive tri.vlight values.
        state.gi_mode = GiMode::Off;
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        let off_sum: u64 = render_tris
            .iter()
            .flat_map(|t| t.vlight.iter())
            .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
            .sum();
        assert_eq!(off_sum, 0, "GiMode::Off must restore zero additive vlight");
    }
}