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
            let cx =
                (((px - min.x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let cy =
                (((py - min.y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let cz =
                (((pz - min.z) * inv_cell).floor() as isize).clamp(0, nz as isize - 1) as usize;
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

    /// Nearest node with unobstructed line of sight (static BVH + closed doors) and on the positive side of `normal`.
    #[inline]
    fn query_nearest_visible(
        &self,
        graph: &LightGraph,
        bvh: &Bvh,
        valves: &[DoorValve],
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
            if bvh.has_line_of_sight(orig, [np.x, np.y, np.z])
                && !door_valves_block_segment(valves, pos, np)
            {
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

/// Lightweight copyable door AABB passed into parallel luxel shadow passes.
#[derive(Clone, Copy)]
struct DoorOccluder {
    min: Vec3,
    max: Vec3,
}

/// Pre-lit static luxel crossing a single door's sweep volume (1D O(log N) band update).
#[derive(Clone, Copy)]
struct DoorLuxel1D {
    lm_idx: u32,
    base_rgb: [f32; 3],
    hit_h: f32,
    cur_vis: f32,
}

/// Sorted 1D luxel stream for one `(point_light, door_valve)` pair.
struct DoorLuxelStream {
    valve_idx: usize,
    last_open_t: f32,
    luxels: Vec<DoorLuxel1D>,
}

/// Sweep volume passed into static point-light luxel baking to classify single- vs multi-door rays.
#[derive(Clone, Copy)]
struct DoorSweepProbe {
    valve_idx: usize,
    min: Vec3,
    max: Vec3,
    open_dir: Vec3,
}

/// Pre-lit static luxel whose ray from a point light crosses a moving door's sweep volume.
#[derive(Clone, Copy)]
struct DoorLuxel {
    lm_idx: u32,
    pos: Vec3,
    base_rgb: [f32; 3],
    cur_vis: f32,
}

/// Dynamic light valve binding one `EntityMotion::Door` to the `LightGraph` edges crossing its jamb.
struct DoorValve {
    entity_idx: usize,
    local_min: Vec3,
    local_max: Vec3,
    closed_min: Vec3,
    closed_max: Vec3,
    jamb_min: Vec3,
    jamb_max: Vec3,
    seal_pad: Vec3,
    sweep_min: Vec3,
    sweep_max: Vec3,
    cur_min: Vec3,
    cur_max: Vec3,
    open_dir: Vec3,
    open_travel: f32,
    base_min: f32,
    base_max: f32,
    seal_along: f32,
    open_t: f32,
    dirty_gi: bool,
    albedo: [f32; 3],
    edges: Vec<u32>,
    near_nodes: Vec<u16>,
}

/// Reusable zero-allocation scratch buffers for reactive GI propagation and temporal smoothing.
struct ReactiveGiState {
    env: GraphEnv,
    node_avg_albedo: Vec<[f32; 3]>,
    node_grid: NodeGrid,
    node_tri_map: NodeTriMap,
    tri_albedo: Vec<[f32; 3]>,
    door_valves: Vec<DoorValve>,
    edge_valve: Vec<f32>,
    node_near_door: Vec<u8>,
    door_dirty: bool,
    door_lm_dirty: bool,
    active_door_face: Option<(usize, Vec3, Vec3)>,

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
    proj_r: Vec<f32>,
    proj_g: Vec<f32>,
    proj_b: Vec<f32>,
    work_stamp: Vec<u32>,
    work_nodes: Vec<u16>,
    active_nodes: Vec<u16>,

    tri_flags: Vec<u8>,
    work_tris: Vec<u32>,
    stamp: u32,
    last_active_nodes: usize,
    last_dirty_tris: usize,
    converged: bool,
    last_static_hash: u64,
    reach_anchor: u16,
    reach_epoch: u32,
    reach_stamp: Vec<u32>,
    reach_dist: Vec<f32>,
    reach_queue: Vec<(u16, f32)>,
    reach_dirty: bool,
}

impl ReactiveGiState {
    fn new(
        graph: &LightGraph,
        env: GraphEnv,
        baked_tris: &[[BakedVertex; 3]],
        tri_albedo: Vec<[f32; 3]>,
    ) -> Self {
        let n = graph.num_nodes();
        let e = graph.num_edges();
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
            door_valves: Vec::new(),
            edge_valve: vec![1.0; e],
            node_near_door: vec![0; n],
            door_dirty: false,
            door_lm_dirty: false,
            active_door_face: None,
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
            proj_r: vec![0.0; n],
            proj_g: vec![0.0; n],
            proj_b: vec![0.0; n],
            work_stamp: vec![0; n],
            work_nodes: Vec::with_capacity(n.min(256)),
            active_nodes: Vec::with_capacity(n.min(256)),
            tri_flags: vec![0; t],
            work_tris: Vec::with_capacity(t.min(1024)),
            stamp: 0,
            last_active_nodes: 0,
            last_dirty_tris: 0,
            converged: false,
            last_static_hash: u64::MAX,
            reach_anchor: u16::MAX,
            reach_epoch: 0,
            reach_stamp: vec![0; n],
            reach_dist: vec![f32::INFINITY; n],
            reach_queue: Vec::with_capacity(n.min(256)),
            reach_dirty: true,
        }
    }

    /// Recomputes shortest walking distances on `LightGraph` only when the player enters a new node
    /// or a door changes state, penalizing closed doorway edges.
    fn update_reach_map(&mut self, graph: &LightGraph, cam_pos: Vec3) {
        let Some((anchor, _)) = self.node_grid.query_nearest(graph, cam_pos, 6.0) else {
            self.reach_anchor = u16::MAX;
            return;
        };
        if anchor == self.reach_anchor && self.reach_epoch != 0 && !self.reach_dirty {
            return;
        }
        self.reach_dirty = false;
        self.reach_anchor = anchor;
        self.reach_epoch = self.reach_epoch.wrapping_add(1);
        if self.reach_epoch == 0 {
            self.reach_stamp.fill(0);
            self.reach_epoch = 1;
        }
        let epoch = self.reach_epoch;
        let ai = usize::from(anchor);
        self.reach_stamp[ai] = epoch;
        self.reach_dist[ai] = 0.0;
        self.reach_queue.clear();
        self.reach_queue.push((anchor, 0.0));

        let mut head = 0usize;
        while head < self.reach_queue.len() {
            let (u, d) = self.reach_queue[head];
            head += 1;
            let ui = usize::from(u);
            if d > self.reach_dist[ui] + 1e-4 {
                continue;
            }
            for edge_idx in graph.edge_range(u) {
                let v = graph.edge_dst[edge_idx];
                let vi = usize::from(v);
                let door_pen = if self.edge_valve[edge_idx] < 0.05 {
                    CLOSED_DOOR_GRAPH_PENALTY
                } else {
                    0.0
                };
                let nd = d + graph.edge_len[edge_idx] + door_pen;
                if nd > MAX_REACH_GRAPH_DIST {
                    continue;
                }
                if self.reach_stamp[vi] != epoch || nd + 0.05 < self.reach_dist[vi] {
                    self.reach_stamp[vi] = epoch;
                    self.reach_dist[vi] = nd;
                    self.reach_queue.push((v, nd));
                }
            }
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
struct PointLightBaseSig {
    pos: [u32; 3],
    color: [u32; 3],
    range: u32,
    intensity: u32,
}

impl PointLightBaseSig {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum PointLightActivity {
    Sleeping,
    Waking,
    Active,
}

struct CachedPointLight {
    base_sig: PointLightBaseSig,
    anchor_node: Option<u16>,
    activity: PointLightActivity,
    door_epoch: u32,
    door_lm_hash: u64,
    door_gi_hash: u64,
    gi_hybrid_valid: bool,
    baking: bool,
    affected_doors: Vec<usize>,
    tri_deltas: Vec<(u32, [[f32; 3]; 3])>,
    static_lm_deltas: Vec<(u32, [f32; 3])>,
    door_streams: Vec<DoorLuxelStream>,
    door_luxels: Vec<DoorLuxel>,
    gi_hybrid_inject: Vec<(u16, [f32; 3])>,
}

struct PendingPointBake {
    light_idx: usize,
    pl: DynamicPointLight,
    cands: Vec<u32>,
    cursor: usize,
    sweep_boxes: Vec<DoorSweepProbe>,
    samples: [[f32; 3]; 5],
    sample_count: usize,
}

fn build_bake_pool() -> Option<rayon::ThreadPool> {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let workers = avail.saturating_sub(1).clamp(1, 6);
    if avail <= 1 {
        return None;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .thread_name(|i| format!("sliver-light-{i}"))
        .build()
        .ok()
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
            LightmapConfig::default(),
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

    /// Maps every `EntityMotion::Door` in `entities` to the `LightGraph` edges crossing its closed doorway.
    pub fn bind_doors(&mut self, entities: &EntityWorld) {
        self.door_epoch = self.door_epoch.wrapping_add(1);
        self.gi.door_valves.clear();
        self.gi.edge_valve.fill(1.0);
        self.gi.node_near_door.fill(0);
        self.gi.reach_dirty = true;
        let n = self.graph.num_nodes();
        if n == 0 {
            return;
        }

        for (eid, ent) in entities.entities.iter().enumerate() {
            let EntityMotion::Door {
                closed_pos,
                open_pos,
                open_t,
                ..
            } = ent.motion
            else {
                continue;
            };
            let Some(mesh) = entities.meshes.get(ent.mesh_id) else {
                continue;
            };
            if mesh.tris.is_empty() {
                continue;
            }

            let (mut lmin, mut lmax) = (
                Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
                Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
            );
            let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
            for tri in &mesh.tris {
                for p in [tri.p0, tri.p1, tri.p2] {
                    lmin = Vec3::new(lmin.x.min(p.x), lmin.y.min(p.y), lmin.z.min(p.z));
                    lmax = Vec3::new(lmax.x.max(p.x), lmax.y.max(p.y), lmax.z.max(p.z));
                }
                sr += f32::from(tri.color[0]) * (1.0 / 255.0);
                sg += f32::from(tri.color[1]) * (1.0 / 255.0);
                sb += f32::from(tri.color[2]) * (1.0 / 255.0);
            }
            let inv_t = 1.0 / mesh.tris.len() as f32;
            let pad = Vec3::new(0.10, 0.04, 0.10);
            let jamb_min = closed_pos + lmin;
            let jamb_max = closed_pos + lmax;
            let closed_min = jamb_min - pad;
            let closed_max = jamb_max + pad;
            let jamb_size = jamb_max - jamb_min;
            let seal_pad = Vec3::new(
                if jamb_size.x <= jamb_size.y && jamb_size.x <= jamb_size.z {
                    0.0
                } else {
                    0.10
                },
                if jamb_size.y <= jamb_size.x && jamb_size.y <= jamb_size.z {
                    0.0
                } else {
                    0.04
                },
                if jamb_size.z <= jamb_size.x && jamb_size.z <= jamb_size.y {
                    0.0
                } else {
                    0.10
                },
            );
            let open_min = open_pos + lmin;
            let open_max = open_pos + lmax;
            let open_delta = open_pos - closed_pos;
            let open_travel = open_delta.len();
            let open_dir = if open_travel > 1e-4 {
                open_delta * (1.0 / open_travel)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let sweep_min = Vec3::new(
                jamb_min.x.min(open_min.x),
                jamb_min.y.min(open_min.y),
                jamb_min.z.min(open_min.z),
            ) - seal_pad;
            let sweep_max = Vec3::new(
                jamb_max.x.max(open_max.x),
                jamb_max.y.max(open_max.y),
                jamb_max.z.max(open_max.z),
            ) + seal_pad;
            let (base_min, base_max) = aabb_proj_range(jamb_min, jamb_max, open_dir);
            let seal_along = seal_pad.x * open_dir.x.abs()
                + seal_pad.y * open_dir.y.abs()
                + seal_pad.z * open_dir.z.abs();

            let mut edges = Vec::new();
            let mut near_nodes = Vec::new();
            for u in 0..n {
                let pu = Vec3::new(
                    self.graph.pos_x[u],
                    self.graph.pos_y[u],
                    self.graph.pos_z[u],
                );
                let near_r = self.graph.radius[u].max(6.0);
                if point_aabb_dist_sq(pu, closed_min, closed_max) <= near_r * near_r {
                    self.gi.node_near_door[u] = 1;
                    near_nodes.push(u as u16);
                }
                for edge_idx in self.graph.edge_range(u as u16) {
                    let v = usize::from(self.graph.edge_dst[edge_idx]);
                    let pv = Vec3::new(
                        self.graph.pos_x[v],
                        self.graph.pos_y[v],
                        self.graph.pos_z[v],
                    );
                    if segment_intersects_aabb(pu, pv, closed_min, closed_max) {
                        edges.push(edge_idx as u32);
                    }
                }
            }

            let smooth = open_t * open_t * (3.0 - 2.0 * open_t);
            let cur_pos = closed_pos + (open_pos - closed_pos) * smooth;
            for &ei in &edges {
                self.gi.edge_valve[ei as usize] *= smooth;
            }
            self.gi.door_valves.push(DoorValve {
                entity_idx: eid,
                local_min: lmin,
                local_max: lmax,
                closed_min,
                closed_max,
                jamb_min,
                jamb_max,
                seal_pad,
                sweep_min,
                sweep_max,
                cur_min: cur_pos + lmin,
                cur_max: cur_pos + lmax,
                open_dir,
                open_travel,
                base_min,
                base_max,
                seal_along,
                open_t,
                dirty_gi: false,
                albedo: [sr * inv_t, sg * inv_t, sb * inv_t],
                edges,
                near_nodes,
            });
        }
    }

    /// Updates `LightGraph` edge transmission and live door AABBs when any door moves (zero alloc).
    pub fn sync_door_valves(&mut self, entities: &EntityWorld) {
        let mut any_changed = false;
        for valve in &mut self.gi.door_valves {
            let Some(ent) = entities.entities.get(valve.entity_idx) else {
                continue;
            };
            if let EntityMotion::Door {
                closed_pos,
                open_pos,
                open_t,
                ..
            } = ent.motion
                && (open_t - valve.open_t).abs() > 1e-4
            {
                valve.open_t = open_t;
                let smooth = open_t * open_t * (3.0 - 2.0 * open_t);
                let cur_pos = closed_pos + (open_pos - closed_pos) * smooth;
                valve.cur_min = cur_pos + valve.local_min;
                valve.cur_max = cur_pos + valve.local_max;
                valve.dirty_gi = true;
                any_changed = true;
            }
        }
        if !any_changed {
            return;
        }
        self.gi.door_dirty = true;
        self.gi.door_lm_dirty = true;
        self.gi.reach_dirty = true;
        self.dyn_gi_epoch = self.dyn_gi_epoch.wrapping_add(1);
        for valve in &self.gi.door_valves {
            for &ei in &valve.edges {
                self.gi.edge_valve[ei as usize] = 1.0;
            }
        }
        for valve in &self.gi.door_valves {
            let t = valve.open_t;
            let smooth = t * t * (3.0 - 2.0 * t);
            for &ei in &valve.edges {
                self.gi.edge_valve[ei as usize] *= smooth;
            }
        }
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
            dyn_gi_epoch: 0,
            probe_cache_gi_epoch: 0,
            active_point_lights: Vec::with_capacity(16),
            waking_point_lights: Vec::with_capacity(16),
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
            gi_mode: GiMode::Hybrid,
            gi,
            door_epoch: 0,
            static_synced: true,
            pending_bakes: Vec::new(),
            bake_pool: build_bake_pool(),
        })
    }

    /// Camera-direction-independent reachability test using Euclidean sphere + `LightGraph` walking distance.
    #[inline]
    fn light_within_margin(
        &self,
        pl: &DynamicPointLight,
        anchor_node: Option<u16>,
        cam_pos: Vec3,
        margin: f32,
    ) -> bool {
        let max_r = margin + pl.range.max(0.0);
        let dx = pl.pos.x - cam_pos.x;
        let dy = pl.pos.y - cam_pos.y;
        let dz = pl.pos.z - cam_pos.z;
        if dx * dx + dy * dy + dz * dz > max_r * max_r {
            return false;
        }
        if self.gi.reach_anchor != u16::MAX
            && let Some(lnid) = anchor_node
        {
            let li = usize::from(lnid);
            if self.gi.reach_stamp[li] != self.gi.reach_epoch || self.gi.reach_dist[li] > max_r {
                return false;
            }
        }
        true
    }

    /// Updates `Sleeping <-> Waking -> Active` hysteresis state and rebuilds compact active/waking lists.
    fn refresh_point_light_states(&mut self, cam_pos: Vec3) {
        self.active_point_lights.clear();
        self.waking_point_lights.clear();
        let count = self.point_lights.len().min(self.cached_points.len());
        let sleep_margin = SAFE_RUN_MARGIN + LIGHT_HYSTERESIS_MARGIN;
        for idx in 0..count {
            let pl = self.point_lights[idx];
            let anchor = self.cached_points[idx].anchor_node;
            let next_state = match self.cached_points[idx].activity {
                PointLightActivity::Sleeping => {
                    if self.light_within_margin(&pl, anchor, cam_pos, SAFE_RUN_MARGIN) {
                        PointLightActivity::Waking
                    } else {
                        PointLightActivity::Sleeping
                    }
                }
                PointLightActivity::Waking => {
                    if self.light_within_margin(&pl, anchor, cam_pos, sleep_margin) {
                        PointLightActivity::Waking
                    } else {
                        PointLightActivity::Sleeping
                    }
                }
                PointLightActivity::Active => {
                    if self.light_within_margin(&pl, anchor, cam_pos, sleep_margin) {
                        PointLightActivity::Active
                    } else {
                        PointLightActivity::Sleeping
                    }
                }
            };
            self.cached_points[idx].activity = next_state;
            match next_state {
                PointLightActivity::Active => self.active_point_lights.push(idx as u16),
                PointLightActivity::Waking => self.waking_point_lights.push(idx as u16),
                PointLightActivity::Sleeping => {}
            }
        }
        if self.waking_point_lights.len() > 1 {
            let pls = &self.point_lights;
            self.waking_point_lights.sort_unstable_by(|&a, &b| {
                let da = pls[usize::from(a)].pos - cam_pos;
                let db = pls[usize::from(b)].pos - cam_pos;
                da.dot(da).total_cmp(&db.dot(db))
            });
        }
    }

    fn sync_point_lights(
        &mut self,
        render_tris: &mut [Tri],
        world_bvh: &sliver_math::Bvh,
        cam_pos: Vec3,
    ) {
        if let Some((lm_w, lm_h)) = self.lightmap.as_ref().map(|lm| (lm.width, lm.height)) {
            let door_lm_dirty = std::mem::take(&mut self.gi.door_lm_dirty);
            let same_lights = self.point_lights.len() == self.cached_points.len()
                && self
                    .point_lights
                    .iter()
                    .zip(&self.cached_points)
                    .all(|(pl, c)| {
                        c.door_epoch == self.door_epoch
                            && PointLightBaseSig::from_light(pl) == c.base_sig
                    });

            if same_lights {
                if self.point_lights.is_empty() {
                    self.active_point_lights.clear();
                    self.waking_point_lights.clear();
                    self.pending_bakes.clear();
                    return;
                }
                self.refresh_point_light_states(cam_pos);

                // 0) Keep persistent lightmap luxels synced whenever a door moves, even for sleeping
                // lights whose room is still visible from afar (0 cost when no door is moving).
                if door_lm_dirty {
                    for idx in 0..self.cached_points.len() {
                        if self.cached_points[idx].affected_doors.is_empty() {
                            continue;
                        }
                        let new_lm_hash = compute_door_lm_hash(
                            &self.cached_points[idx].affected_doors,
                            &self.gi.door_valves,
                        );
                        if new_lm_hash != self.cached_points[idx].door_lm_hash {
                            let pl_pos = self.point_lights[idx].pos;
                            let lm = self.lightmap.as_mut().unwrap();
                            sync_cached_point_light_doors(
                                pl_pos,
                                &mut self.cached_points[idx],
                                &self.gi.door_valves,
                                &self.static_luxels,
                                &mut self.lm_point_accum,
                                &mut self.lm_point_flags,
                                &mut self.lm_point_dirty,
                                &mut lm.luxels,
                                new_lm_hash,
                            );
                        }
                    }
                }

                // 1) Wake at most `MAX_WAKES_PER_FRAME` sleeping lights (cold cache stays in RAM).
                let wake_count = self.waking_point_lights.len().min(MAX_WAKES_PER_FRAME);
                for &idx_u16 in &self.waking_point_lights[..wake_count] {
                    let idx = usize::from(idx_u16);
                    let pl = self.point_lights[idx];
                    if !self.cached_points[idx].affected_doors.is_empty() {
                        let new_lm_hash = compute_door_lm_hash(
                            &self.cached_points[idx].affected_doors,
                            &self.gi.door_valves,
                        );
                        if new_lm_hash != self.cached_points[idx].door_lm_hash {
                            let lm = self.lightmap.as_mut().unwrap();
                            sync_cached_point_light_doors(
                                pl.pos,
                                &mut self.cached_points[idx],
                                &self.gi.door_valves,
                                &self.static_luxels,
                                &mut self.lm_point_accum,
                                &mut self.lm_point_flags,
                                &mut self.lm_point_dirty,
                                &mut lm.luxels,
                                new_lm_hash,
                            );
                        }
                    }
                    let new_gi_hash = compute_door_gi_hash(
                        &self.cached_points[idx].affected_doors,
                        &self.gi.door_valves,
                    );
                    if self.gi_mode == GiMode::Hybrid
                        && (!self.cached_points[idx].gi_hybrid_valid
                            || new_gi_hash != self.cached_points[idx].door_gi_hash)
                    {
                        self.cached_points[idx].gi_hybrid_inject = sample_point_light_hybrid_bounce(
                            &pl,
                            render_tris,
                            world_bvh,
                            &self.bvh,
                            &self.gi.door_valves,
                            &self.gi.tri_albedo,
                            &self.graph,
                            &self.gi.node_grid,
                        );
                        self.cached_points[idx].door_gi_hash = new_gi_hash;
                        self.cached_points[idx].gi_hybrid_valid = true;
                    }
                    self.cached_points[idx].activity = PointLightActivity::Active;
                    self.active_point_lights.push(idx_u16);
                }

                // 2) Update only active lights (0 iterations when all lights are sleeping).
                const MAX_GI_DOOR_UPDATES_PER_FRAME: usize = 2;
                let mut gi_updates = 0usize;
                for &idx_u16 in &self.active_point_lights {
                    let idx = usize::from(idx_u16);
                    if !self.cached_points[idx].affected_doors.is_empty() {
                        let new_lm_hash = compute_door_lm_hash(
                            &self.cached_points[idx].affected_doors,
                            &self.gi.door_valves,
                        );
                        if new_lm_hash != self.cached_points[idx].door_lm_hash {
                            let pl_pos = self.point_lights[idx].pos;
                            let lm = self.lightmap.as_mut().unwrap();
                            sync_cached_point_light_doors(
                                pl_pos,
                                &mut self.cached_points[idx],
                                &self.gi.door_valves,
                                &self.static_luxels,
                                &mut self.lm_point_accum,
                                &mut self.lm_point_flags,
                                &mut self.lm_point_dirty,
                                &mut lm.luxels,
                                new_lm_hash,
                            );
                        }
                    }
                    let new_gi_hash = compute_door_gi_hash(
                        &self.cached_points[idx].affected_doors,
                        &self.gi.door_valves,
                    );
                    if self.gi_mode == GiMode::Hybrid
                        && (!self.cached_points[idx].gi_hybrid_valid
                            || new_gi_hash != self.cached_points[idx].door_gi_hash)
                        && gi_updates < MAX_GI_DOOR_UPDATES_PER_FRAME
                    {
                        let pl = self.point_lights[idx];
                        self.cached_points[idx].gi_hybrid_inject = sample_point_light_hybrid_bounce(
                            &pl,
                            render_tris,
                            world_bvh,
                            &self.bvh,
                            &self.gi.door_valves,
                            &self.gi.tri_albedo,
                            &self.graph,
                            &self.gi.node_grid,
                        );
                        self.cached_points[idx].door_gi_hash = new_gi_hash;
                        self.cached_points[idx].gi_hybrid_valid = true;
                        gi_updates += 1;
                    }
                }

                if !self.pending_bakes.is_empty() {
                    self.step_pending_point_bakes(render_tris, lm_w, lm_h);
                }
                return;
            }

            let is_append_only = self.point_lights.len() > self.cached_points.len()
                && self
                    .point_lights
                    .iter()
                    .zip(&self.cached_points)
                    .all(|(pl, c)| {
                        c.door_epoch == self.door_epoch
                            && PointLightBaseSig::from_light(pl) == c.base_sig
                    });

            if is_append_only {
                if self.lm_point_accum.is_empty() {
                    let len = self.static_luxels.len();
                    self.lm_point_accum.resize(len, [0.0; 3]);
                    self.lm_point_flags.resize(len, 0);
                }
                let start_idx = self.cached_points.len();
                for idx in start_idx..self.point_lights.len() {
                    let pl = self.point_lights[idx];
                    let base_sig = PointLightBaseSig::from_light(&pl);
                    let (entry, pending) = prepare_point_light_lm_bake(
                        idx,
                        &pl,
                        base_sig,
                        self.door_epoch,
                        render_tris,
                        world_bvh,
                        &self.bvh,
                        &self.gi.door_valves,
                        &self.gi.tri_albedo,
                        &self.graph,
                        &self.gi.node_grid,
                        self.gi_mode == GiMode::Hybrid,
                        &mut self.scratch_cands,
                    );
                    self.cached_points.push(entry);
                    if let Some(job) = pending {
                        self.pending_bakes.push(job);
                    }
                }
                self.step_pending_point_bakes(render_tris, lm_w, lm_h);
                self.refresh_point_light_states(cam_pos);
                return;
            }

            self.pending_bakes.clear();
            {
                let lm = self.lightmap.as_mut().unwrap();
                for &idx in &self.lm_point_dirty {
                    let i = idx as usize;
                    lm.luxels[i] = self.static_luxels[i];
                    self.lm_point_accum[i] = [0.0; 3];
                    self.lm_point_flags[i] = 0;
                }
            }
            self.lm_point_dirty.clear();

            if !self.point_lights.is_empty() && self.lm_point_accum.is_empty() {
                let len = self.static_luxels.len();
                self.lm_point_accum.resize(len, [0.0; 3]);
                self.lm_point_flags.resize(len, 0);
            }

            let mut old_cached = std::mem::take(&mut self.cached_points);
            let mut new_cached = Vec::with_capacity(self.point_lights.len());

            for idx in 0..self.point_lights.len() {
                let pl = self.point_lights[idx];
                let base_sig = PointLightBaseSig::from_light(&pl);
                if let Some(pos) = old_cached.iter().position(|c| {
                    !c.baking && c.door_epoch == self.door_epoch && c.base_sig == base_sig
                }) {
                    let mut reused = old_cached.swap_remove(pos);
                    let new_lm_hash =
                        compute_door_lm_hash(&reused.affected_doors, &self.gi.door_valves);
                    if new_lm_hash != reused.door_lm_hash {
                        for stream in &mut reused.door_streams {
                            if let Some(valve) = self.gi.door_valves.get(stream.valve_idx) {
                                for dl in &mut stream.luxels {
                                    dl.cur_vis = eval_door_luxel_1d(valve, dl.hit_h);
                                }
                                stream.last_open_t = valve.open_t;
                            }
                        }
                        for dl in &mut reused.door_luxels {
                            dl.cur_vis = door_valves_luxel_vis(
                                &reused.affected_doors,
                                &self.gi.door_valves,
                                pl.pos,
                                dl.pos,
                            );
                        }
                        reused.door_lm_hash = new_lm_hash;
                    }
                    let new_gi_hash =
                        compute_door_gi_hash(&reused.affected_doors, &self.gi.door_valves);
                    if self.gi_mode == GiMode::Hybrid
                        && (!reused.gi_hybrid_valid || new_gi_hash != reused.door_gi_hash)
                    {
                        reused.gi_hybrid_inject = sample_point_light_hybrid_bounce(
                            &pl,
                            render_tris,
                            world_bvh,
                            &self.bvh,
                            &self.gi.door_valves,
                            &self.gi.tri_albedo,
                            &self.graph,
                            &self.gi.node_grid,
                        );
                        reused.door_gi_hash = new_gi_hash;
                        reused.gi_hybrid_valid = true;
                    }
                    new_cached.push(reused);
                    continue;
                }

                let (entry, pending) = prepare_point_light_lm_bake(
                    idx,
                    &pl,
                    base_sig,
                    self.door_epoch,
                    render_tris,
                    world_bvh,
                    &self.bvh,
                    &self.gi.door_valves,
                    &self.gi.tri_albedo,
                    &self.graph,
                    &self.gi.node_grid,
                    self.gi_mode == GiMode::Hybrid,
                    &mut self.scratch_cands,
                );
                new_cached.push(entry);
                if let Some(job) = pending {
                    self.pending_bakes.push(job);
                }
            }

            for entry in &new_cached {
                for &(idx_u32, rgb) in &entry.static_lm_deltas {
                    let i = idx_u32 as usize;
                    self.lm_point_accum[i][0] += rgb[0];
                    self.lm_point_accum[i][1] += rgb[1];
                    self.lm_point_accum[i][2] += rgb[2];
                    if self.lm_point_flags[i] == 0 {
                        self.lm_point_flags[i] = 1;
                        self.lm_point_dirty.push(idx_u32);
                    }
                }
                for stream in &entry.door_streams {
                    for dl in &stream.luxels {
                        if dl.cur_vis <= 1e-4 {
                            continue;
                        }
                        let i = dl.lm_idx as usize;
                        self.lm_point_accum[i][0] += dl.base_rgb[0] * dl.cur_vis;
                        self.lm_point_accum[i][1] += dl.base_rgb[1] * dl.cur_vis;
                        self.lm_point_accum[i][2] += dl.base_rgb[2] * dl.cur_vis;
                        if self.lm_point_flags[i] == 0 {
                            self.lm_point_flags[i] = 1;
                            self.lm_point_dirty.push(dl.lm_idx);
                        }
                    }
                }
                for dl in &entry.door_luxels {
                    if dl.cur_vis <= 1e-4 {
                        continue;
                    }
                    let i = dl.lm_idx as usize;
                    self.lm_point_accum[i][0] += dl.base_rgb[0] * dl.cur_vis;
                    self.lm_point_accum[i][1] += dl.base_rgb[1] * dl.cur_vis;
                    self.lm_point_accum[i][2] += dl.base_rgb[2] * dl.cur_vis;
                    if self.lm_point_flags[i] == 0 {
                        self.lm_point_flags[i] = 1;
                        self.lm_point_dirty.push(dl.lm_idx);
                    }
                }
            }

            {
                let lm = self.lightmap.as_mut().unwrap();
                for &idx in &self.lm_point_dirty {
                    let i = idx as usize;
                    lm.luxels[i] =
                        add_linear_to_packed_luxel(self.static_luxels[i], self.lm_point_accum[i]);
                }
            }

            self.cached_points = new_cached;
            if !self.pending_bakes.is_empty() {
                self.step_pending_point_bakes(render_tris, lm_w, lm_h);
            }
            self.refresh_point_light_states(cam_pos);
            return;
        }

        // Legacy per-vertex path (only when loading an older `.slvg` without `LMAP`).

        let unchanged = self.point_lights.len() == self.cached_points.len()
            && self
                .point_lights
                .iter()
                .zip(&self.cached_points)
                .all(|(pl, c)| {
                    c.door_epoch == self.door_epoch
                        && PointLightBaseSig::from_light(pl) == c.base_sig
                        && compute_door_gi_hash(&c.affected_doors, &self.gi.door_valves)
                            == c.door_lm_hash
                });
        if unchanged {
            return;
        }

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
            let base_sig = PointLightBaseSig::from_light(pl);
            if let Some(pos) = old_cached.iter().position(|c| {
                c.door_epoch == self.door_epoch
                    && c.base_sig == base_sig
                    && compute_door_gi_hash(&c.affected_doors, &self.gi.door_valves)
                        == c.door_lm_hash
            }) {
                new_cached.push(old_cached.swap_remove(pos));
                continue;
            }

            let mut affected_doors = Vec::new();
            for (vi, valve) in self.gi.door_valves.iter().enumerate() {
                if door_relevance_for_light(&self.bvh, pl, valve) {
                    affected_doors.push(vi);
                }
            }
            let door_lm_hash = compute_door_gi_hash(&affected_doors, &self.gi.door_valves);
            let nearby_doors =
                collect_affected_door_occluders(&affected_doors, &self.gi.door_valves);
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
                        let target_v = Vec3::new(
                            p_in[0] + n.x * 0.02,
                            p_in[1] + n.y * 0.02,
                            p_in[2] + n.z * 0.02,
                        );
                        let door_blocked = nearby_doors
                            .iter()
                            .any(|d| segment_intersects_aabb(pl.pos, target_v, d.min, d.max));
                        let visible = !door_blocked
                            && (sd2 <= 1e-4 || {
                                let sd = sd2.sqrt();
                                let inv_sd = 1.0 / sd;
                                let rdir = [sx * inv_sd, sy * inv_sd, sz * inv_sd];
                                let t_max = (sd - 0.01).max(1e-4);
                                !self.bvh.any_hit(pl_orig, rdir, 1e-4, t_max)
                            });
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
            let anchor_node = self
                .gi
                .node_grid
                .query_nearest(&self.graph, pl.pos, 4.5)
                .map(|(nid, _)| nid);
            new_cached.push(CachedPointLight {
                base_sig,
                anchor_node,
                activity: PointLightActivity::Active,
                door_epoch: self.door_epoch,
                door_lm_hash,
                door_gi_hash: 0,
                gi_hybrid_valid: false,
                baking: false,
                affected_doors,
                tri_deltas: deltas,
                static_lm_deltas: Vec::new(),
                door_streams: Vec::new(),
                door_luxels: Vec::new(),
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
        self.refresh_point_light_states(cam_pos);
    }

    /// Advances queued dynamic point-light lightmap bakes within `POINT_BAKE_BUDGET_MS`.
    fn step_pending_point_bakes(&mut self, render_tris: &[Tri], lm_w: usize, lm_h: usize) {
        let start = std::time::Instant::now();
        let budget = std::time::Duration::from_secs_f64(POINT_BAKE_BUDGET_MS * 1e-3);

        while !self.pending_bakes.is_empty() {
            let (light_idx, pl, static_batch, single_batch, multi_batch, done) = {
                let job = &mut self.pending_bakes[0];
                let end = (job.cursor + POINT_BAKE_CHUNK_TRIS).min(job.cands.len());
                let slice = &job.cands[job.cursor..end];
                let (s_deltas, d1_deltas, dm_deltas) = bake_point_light_lm_chunk(
                    &job.pl,
                    render_tris,
                    slice,
                    &self.bvh,
                    &job.sweep_boxes,
                    &job.samples[..job.sample_count],
                    lm_w,
                    lm_h,
                    self.bake_pool.as_ref(),
                );
                job.cursor = end;
                (
                    job.light_idx,
                    job.pl,
                    s_deltas,
                    d1_deltas,
                    dm_deltas,
                    job.cursor >= job.cands.len(),
                )
            };

            let lm = self.lightmap.as_mut().unwrap();
            let entry = &mut self.cached_points[light_idx];

            entry.static_lm_deltas.reserve(static_batch.len());
            for (idx_u32, rgb) in static_batch {
                entry.static_lm_deltas.push((idx_u32, rgb));
                let i = idx_u32 as usize;
                self.lm_point_accum[i][0] += rgb[0];
                self.lm_point_accum[i][1] += rgb[1];
                self.lm_point_accum[i][2] += rgb[2];
                if self.lm_point_flags[i] == 0 {
                    self.lm_point_flags[i] = 1;
                    self.lm_point_dirty.push(idx_u32);
                }
                lm.luxels[i] =
                    add_linear_to_packed_luxel(self.static_luxels[i], self.lm_point_accum[i]);
            }

            for (vi, mut dl) in single_batch {
                if let Some(stream) = entry.door_streams.iter_mut().find(|s| s.valve_idx == vi) {
                    let vis = eval_door_luxel_1d(&self.gi.door_valves[vi], dl.hit_h);
                    dl.cur_vis = vis;
                    if vis > 1e-4 {
                        let i = dl.lm_idx as usize;
                        self.lm_point_accum[i][0] += dl.base_rgb[0] * vis;
                        self.lm_point_accum[i][1] += dl.base_rgb[1] * vis;
                        self.lm_point_accum[i][2] += dl.base_rgb[2] * vis;
                        if self.lm_point_flags[i] == 0 {
                            self.lm_point_flags[i] = 1;
                            self.lm_point_dirty.push(dl.lm_idx);
                        }
                        lm.luxels[i] = add_linear_to_packed_luxel(
                            self.static_luxels[i],
                            self.lm_point_accum[i],
                        );
                    }
                    stream.luxels.push(dl);
                }
            }

            entry.door_luxels.reserve(multi_batch.len());
            for mut dl in multi_batch {
                let vis = door_valves_luxel_vis(
                    &entry.affected_doors,
                    &self.gi.door_valves,
                    pl.pos,
                    dl.pos,
                );
                dl.cur_vis = vis;
                if vis > 1e-4 {
                    let i = dl.lm_idx as usize;
                    self.lm_point_accum[i][0] += dl.base_rgb[0] * vis;
                    self.lm_point_accum[i][1] += dl.base_rgb[1] * vis;
                    self.lm_point_accum[i][2] += dl.base_rgb[2] * vis;
                    if self.lm_point_flags[i] == 0 {
                        self.lm_point_flags[i] = 1;
                        self.lm_point_dirty.push(dl.lm_idx);
                    }
                    lm.luxels[i] =
                        add_linear_to_packed_luxel(self.static_luxels[i], self.lm_point_accum[i]);
                }
                entry.door_luxels.push(dl);
            }

            if done {
                entry.door_streams.retain(|s| !s.luxels.is_empty());
                for stream in &mut entry.door_streams {
                    stream
                        .luxels
                        .sort_unstable_by(|a, b| a.hit_h.total_cmp(&b.hit_h));
                    if let Some(valve) = self.gi.door_valves.get(stream.valve_idx) {
                        stream.last_open_t = valve.open_t;
                    }
                }
                entry.baking = false;
                self.pending_bakes.remove(0);
            }

            if start.elapsed() >= budget {
                break;
            }
        }
    }

    fn compute_gi_static_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mode_id = match self.gi_mode {
            GiMode::Off => 0u64,
            GiMode::PureGraph => 1u64,
            GiMode::Hybrid => 2u64,
        };
        h ^= mode_id
            ^ (u64::from(self.door_epoch) << 8)
            ^ ((self.active_point_lights.len() as u64) << 32);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        for &idx_u16 in &self.active_point_lights {
            let idx = usize::from(idx_u16);
            let pl = &self.point_lights[idx];
            let sig = PointLightBaseSig::from_light(pl);
            h ^= u64::from(idx_u16);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            for word in [
                sig.pos[0],
                sig.pos[1],
                sig.pos[2],
                sig.color[0],
                sig.color[1],
                sig.color[2],
                sig.range,
                sig.intensity,
            ] {
                h ^= u64::from(word);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            if let Some(c) = self.cached_points.get(idx) {
                h ^= c.door_gi_hash ^ u64::from(c.gi_hybrid_valid);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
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
                    self.gi.proj_r[i] = 0.0;
                    self.gi.proj_g[i] = 0.0;
                    self.gi.proj_b[i] = 0.0;
                    for &tri_idx in self.gi.node_tri_map.tris_for_node(usize::from(nid)) {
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
                self.dyn_gi_epoch = self.dyn_gi_epoch.wrapping_add(1);
            }
            self.gi.converged = false;
            self.gi.last_static_hash = u64::MAX;
            self.gi.last_active_nodes = 0;
            self.gi.last_dirty_tris = 0;
            return 0;
        }

        let static_hash = if !self.flashlight_on {
            self.compute_gi_static_hash()
        } else {
            u64::MAX
        };
        if !self.flashlight_on
            && !self.gi.door_dirty
            && self.gi.converged
            && static_hash == self.gi.last_static_hash
        {
            self.gi.last_dirty_tris = 0;
            return self.gi.last_active_nodes;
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
                for &idx_u16 in &self.active_point_lights {
                    let pl = &self.point_lights[usize::from(idx_u16)];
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
                for &idx_u16 in &self.active_point_lights {
                    let idx = usize::from(idx_u16);
                    for &(nid, rgb) in &self.cached_points[idx].gi_hybrid_inject {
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
                let ew = self.graph.edge_weight[edge_idx] * self.gi.edge_valve[edge_idx];
                if ew <= 1e-4 {
                    continue;
                }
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
                let ew = self.graph.edge_weight[edge_idx] * self.gi.edge_valve[edge_idx];
                if ew <= 1e-4 {
                    continue;
                }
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

        let mut any_node_changed = false;
        self.gi.active_nodes.clear();
        for &nid in &self.gi.work_nodes {
            let i = usize::from(nid);
            let tgt = if self.gi.target_stamp[i] == stamp {
                self.gi.target_rgb[i]
            } else {
                [0.0; 3]
            };
            let old_r = self.gi.smooth_r[i];
            let old_g = self.gi.smooth_g[i];
            let old_b = self.gi.smooth_b[i];
            let mut nr = old_r + (tgt[0] - old_r) * GI_SMOOTH_ALPHA;
            let mut ng = old_g + (tgt[1] - old_g) * GI_SMOOTH_ALPHA;
            let mut nb = old_b + (tgt[2] - old_b) * GI_SMOOTH_ALPHA;
            let snapped_zero = nr.max(ng).max(nb) < 0.004 && tgt[0].max(tgt[1]).max(tgt[2]) == 0.0;
            if snapped_zero {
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

            let proj_delta = (nr - self.gi.proj_r[i])
                .abs()
                .max((ng - self.gi.proj_g[i]).abs())
                .max((nb - self.gi.proj_b[i]).abs());
            let rem_delta = (tgt[0] - nr)
                .abs()
                .max((tgt[1] - ng).abs())
                .max((tgt[2] - nb).abs());
            if rem_delta > 1.5e-3 || proj_delta > 1.5e-3 {
                any_node_changed = true;
            }
            if proj_delta > 1.5e-3
                || (snapped_zero
                    && self.gi.proj_r[i]
                        .max(self.gi.proj_g[i])
                        .max(self.gi.proj_b[i])
                        > 0.0)
            {
                self.gi.proj_r[i] = nr;
                self.gi.proj_g[i] = ng;
                self.gi.proj_b[i] = nb;
                for &tri_idx in self.gi.node_tri_map.tris_for_node(i) {
                    let ti = tri_idx as usize;
                    if self.gi.tri_flags[ti] == 0 {
                        self.gi.tri_flags[ti] = 1;
                        self.gi.work_tris.push(tri_idx);
                    }
                }
            }
        }

        let had_door_dirty = std::mem::take(&mut self.gi.door_dirty);
        if any_node_changed {
            self.dyn_gi_epoch = self.dyn_gi_epoch.wrapping_add(1);
        }
        self.gi.converged = !self.flashlight_on && !had_door_dirty && !any_node_changed;
        self.gi.last_static_hash = if self.gi.converged {
            static_hash
        } else {
            u64::MAX
        };

        if had_door_dirty {
            for valve in &mut self.gi.door_valves {
                if !valve.dirty_gi {
                    continue;
                }
                valve.dirty_gi = false;
                for &nid_u16 in &valve.near_nodes {
                    let nid = usize::from(nid_u16);
                    if self.gi.smooth_r[nid] <= 1e-5
                        && self.gi.smooth_g[nid] <= 1e-5
                        && self.gi.smooth_b[nid] <= 1e-5
                    {
                        continue;
                    }
                    for &tri_idx in self.gi.node_tri_map.tris_for_node(nid) {
                        let ti = tri_idx as usize;
                        if self.gi.tri_flags[ti] == 0 {
                            self.gi.tri_flags[ti] = 1;
                            self.gi.work_tris.push(tri_idx);
                        }
                    }
                }
            }
        }

        // 4) Sparse normal-weighted Rule-4 projection onto touched world triangles (`tri.vlight`).
        let has_closed_doors = self.gi.door_valves.iter().any(|v| v.open_t < 0.99);
        let has_opening_doors = self
            .gi
            .door_valves
            .iter()
            .any(|v| v.open_t > 1e-3 && v.open_t < 0.99);
        for &tri_idx in &self.gi.work_tris {
            let ti = tri_idx as usize;
            self.gi.tri_flags[ti] = 0;
            let baked = &self.baked_tris[ti];
            let tri = &mut render_tris[ti];
            let n = tri.normal();
            let verts = [tri.p0, tri.p1, tri.p2];
            for (k, bv) in baked.iter().enumerate() {
                let vp = verts[k];
                let vp_sample = vp + n * 0.03;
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
                    let mut hemi = if d2 > 1e-6 {
                        let cos_t = (dx * n.x + dy * n.y + dz * n.z) / d2.sqrt();
                        ((cos_t - 0.04) * (1.0 / 0.96)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    if hemi <= 0.0 {
                        continue;
                    }
                    if n.y < -0.25 {
                        // Techo: caída angular más suave y menor intensidad general que el piso.
                        let vy = (-dy).max(0.0);
                        let up_fade = 1.0 / (1.0 + 0.28 * vy);
                        hemi = hemi * hemi * (0.58 * up_fade);
                    }
                    let mut door_trans = 1.0f32;
                    if has_closed_doors && self.gi.node_near_door[nid] != 0 {
                        let npos = Vec3::new(
                            self.graph.pos_x[nid],
                            self.graph.pos_y[nid],
                            self.graph.pos_z[nid],
                        );
                        door_trans =
                            door_valves_segment_trans(&self.gi.door_valves, npos, vp_sample);
                        if door_trans < 0.45 && has_opening_doors && n.y < -0.25 {
                            let floor_pt = Vec3::new(
                                0.5 * (npos.x + vp.x),
                                npos.y.min(vp.y) - 0.9,
                                0.5 * (npos.z + vp.z),
                            );
                            let floor_trans =
                                door_valves_segment_trans(&self.gi.door_valves, npos, floor_pt);
                            door_trans = door_trans.max(floor_trans * 0.45);
                        }
                        if door_trans <= 1e-4 {
                            continue;
                        }
                    }
                    let w = bv.binding.weights[b_idx] * hemi * door_trans;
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
        self.gi.update_reach_map(&self.graph, cam_pos);
        self.sync_point_lights(render_tris, world_bvh, cam_pos);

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
        let pos_v = Vec3::new(pos.x, pos.y + 0.20, pos.z);
        let pos_arr = [pos_v.x, pos_v.y, pos_v.z];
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
                let dyn_r = f32::from(self.dyn_layer.l_dyn_r[i]) * inv_dyn;
                let dyn_g = f32::from(self.dyn_layer.l_dyn_g[i]) * inv_dyn;
                let dyn_b = f32::from(self.dyn_layer.l_dyn_b[i]) * inv_dyn;
                let door_trans = if dyn_r > 0.0 || dyn_g > 0.0 || dyn_b > 0.0 {
                    let np_v = Vec3::new(np[0], np[1], np[2]);
                    if let Some((d_vi, jamb_c, face_n)) = self.gi.active_door_face {
                        let mut trans = if (np_v - jamb_c).dot(face_n) < -0.02 {
                            smoothstep01(self.gi.door_valves[d_vi].open_t)
                        } else {
                            1.0
                        };
                        if trans > 1e-4 {
                            let seg = np_v - pos_v;
                            let seg_len = seg.len();
                            if seg_len > 1e-4 {
                                let seg_dir = seg * (1.0 / seg_len);
                                for (ovi, ov) in self.gi.door_valves.iter().enumerate() {
                                    if ovi == d_vi || ov.open_t >= 0.995 {
                                        continue;
                                    }
                                    if ray_intersects_aabb(
                                        pos_v, seg_dir, seg_len, ov.cur_min, ov.cur_max,
                                    )
                                    .is_some()
                                    {
                                        trans *= smoothstep01(ov.open_t);
                                        if trans <= 1e-4 {
                                            trans = 0.0;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        trans
                    } else {
                        door_valves_segment_trans(&self.gi.door_valves, pos_v, np_v)
                    }
                } else {
                    1.0
                };
                let rgb = [
                    self.graph.l_fixed_r[i] + dyn_r * door_trans,
                    self.graph.l_fixed_g[i] + dyn_g * door_trans,
                    self.graph.l_fixed_b[i] + dyn_b * door_trans,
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
        if self.probe_cache_gi_epoch != self.dyn_gi_epoch {
            self.probe_cache.clear();
            self.probe_cache_gi_epoch = self.dyn_gi_epoch;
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
    fn dominant_shadow_light(&mut self, center: Vec3, cam_pos: Vec3) -> (Vec3, f32) {
        let (graph_rgb, graph_dir_vec, graph_ldir) = self.sample_graph_probe_cached(center);
        let amb_lum = 0.299 * graph_rgb[0] + 0.587 * graph_rgb[1] + 0.114 * graph_rgb[2];
        let mut dir_acc = graph_dir_vec;
        let mut dir_weight = graph_ldir;

        let c_arr = [center.x, center.y, center.z];
        let use_active = self.cached_points.len() == self.point_lights.len();
        let pl_count = if use_active {
            self.active_point_lights.len()
        } else {
            self.point_lights.len()
        };
        for slot in 0..pl_count {
            let idx = if use_active {
                usize::from(self.active_point_lights[slot])
            } else {
                slot
            };
            let pl = &self.point_lights[idx];
            if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                continue;
            }
            if !use_active && !self.light_within_margin(pl, None, cam_pos, SAFE_RUN_MARGIN) {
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

            let (to_light, strength) = self.dominant_shadow_light(e.transform.pos, cam_pos);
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
    /// Collects point lights touching visible dynamic entities for per-16 px analytical shading in
    /// `raster.rs`, distinguishing each door face so front faces stay lit even when far away
    /// (sleeping lights) while back faces never receive direct light from behind.
    pub fn collect_dynamic_point_lights(
        &self,
        tris: &[Tri],
        spans: &[EntityDrawSpan],
        cam_pos: Vec3,
        out_lights: &mut Vec<PointLightSpec>,
        out_masks: &mut Vec<u32>,
    ) {
        out_lights.clear();
        out_masks.clear();
        if self.lightmap.is_none()
            || self.point_lights.is_empty()
            || spans.is_empty()
            || tris.is_empty()
        {
            return;
        }
        let tri_count = tris.len();
        let has_cache = self.cached_points.len() == self.point_lights.len();
        let mut pl_to_slot = [u8::MAX; MAX_RASTER_POINT_LIGHTS];
        let mut dyn_pl_slots: Vec<u8> = if self.point_lights.len() > MAX_RASTER_POINT_LIGHTS {
            vec![u8::MAX; self.point_lights.len()]
        } else {
            Vec::new()
        };

        let mut assign_slot = |pl_idx: usize,
                               pl: &DynamicPointLight,
                               out_lights: &mut Vec<PointLightSpec>|
         -> Option<u32> {
            let slot_ref = if pl_idx < MAX_RASTER_POINT_LIGHTS {
                &mut pl_to_slot[pl_idx]
            } else {
                &mut dyn_pl_slots[pl_idx]
            };
            if *slot_ref != u8::MAX {
                return Some(u32::from(*slot_ref));
            }
            if out_lights.len() >= MAX_RASTER_POINT_LIGHTS {
                return None;
            }
            let slot = out_lights.len() as u8;
            *slot_ref = slot;
            out_lights.push(PointLightSpec {
                pos: pl.pos,
                color: pl.color,
                range: pl.range,
                intensity: pl.intensity,
            });
            Some(u32::from(slot))
        };

        for span in spans {
            let start = span.start.min(tri_count);
            let end = span.end.min(tri_count);
            if start >= end {
                continue;
            }
            let door_vi = self.gi.door_valves.iter().position(|v| {
                span.center.x >= v.sweep_min.x - 0.05
                    && span.center.x <= v.sweep_max.x + 0.05
                    && span.center.y >= v.sweep_min.y - 0.05
                    && span.center.y <= v.sweep_max.y + 0.05
                    && span.center.z >= v.sweep_min.z - 0.05
                    && span.center.z <= v.sweep_max.z + 0.05
            });

            if let Some(vi) = door_vi {
                let v = &self.gi.door_valves[vi];
                let jamb_center = (v.jamb_min + v.jamb_max) * 0.5;
                let jamb_arr = [jamb_center.x, jamb_center.y, jamb_center.z];

                for (ti, tri) in tris[start..end].iter().enumerate() {
                    let n = tri.normal();
                    if n.dot(cam_pos - tri.p0) <= 0.0 {
                        continue;
                    }
                    let face_sample = if n.y.abs() < 0.5 {
                        let face_dist = (tri.p0 - span.center).dot(n).abs().clamp(0.05, 0.35);
                        let cand = jamb_center + n * (face_dist + 0.06);
                        if self
                            .bvh
                            .has_line_of_sight(jamb_arr, [cand.x, cand.y, cand.z])
                        {
                            cand
                        } else {
                            jamb_center + n * 0.03
                        }
                    } else {
                        let tc_y = (tri.p0.y + tri.p1.y + tri.p2.y) * (1.0 / 3.0);
                        Vec3::new(jamb_center.x, tc_y + n.y * 0.06, jamb_center.z)
                    };
                    let sample_arr = [face_sample.x, face_sample.y, face_sample.z];

                    let mut mask = 0u32;
                    for (pl_idx, pl) in self.point_lights.iter().enumerate() {
                        if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                            continue;
                        }
                        // Strict half-space test per face: back faces never receive front lights.
                        let plane_d = n.dot(pl.pos - tri.p0);
                        if plane_d <= 0.0 || plane_d >= pl.range {
                            continue;
                        }
                        if point_aabb_dist_sq(pl.pos, v.jamb_min, v.jamb_max) >= pl.range * pl.range
                        {
                            continue;
                        }
                        let in_door = if has_cache {
                            self.cached_points[pl_idx].affected_doors.contains(&vi)
                        } else {
                            light_sees_door_jamb(&self.bvh, pl.pos, v)
                        };
                        if !in_door {
                            continue;
                        }
                        if !self
                            .bvh
                            .has_line_of_sight(sample_arr, [pl.pos.x, pl.pos.y, pl.pos.z])
                        {
                            continue;
                        }
                        let to_pl = pl.pos - face_sample;
                        let to_pl_len = to_pl.len();
                        let blocked_by_other_door = to_pl_len > 1e-4 && {
                            let dir = to_pl * (1.0 / to_pl_len);
                            self.gi.door_valves.iter().enumerate().any(|(ovi, ov)| {
                                ovi != vi
                                    && ov.open_t < 0.99
                                    && ray_intersects_aabb(
                                        face_sample,
                                        dir,
                                        to_pl_len,
                                        ov.cur_min,
                                        ov.cur_max,
                                    )
                                    .is_some()
                            })
                        };
                        if blocked_by_other_door {
                            continue;
                        }
                        if let Some(slot) = assign_slot(pl_idx, pl, out_lights) {
                            mask |= 1u32 << slot;
                        }
                    }
                    if mask != 0 {
                        if out_masks.is_empty() {
                            out_masks.resize(tri_count, 0);
                        }
                        out_masks[start + ti] = mask;
                    }
                }
            } else {
                let mut mask = 0u32;
                let c_arr = [span.center.x, span.center.y, span.center.z];
                for (pl_idx, pl) in self.point_lights.iter().enumerate() {
                    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                        continue;
                    }
                    let dc = pl.pos - span.center;
                    let bound_r = pl.range + 4.5;
                    if dc.dot(dc) <= bound_r * bound_r
                        && self
                            .bvh
                            .has_line_of_sight(c_arr, [pl.pos.x, pl.pos.y, pl.pos.z])
                        && !door_valves_block_segment(&self.gi.door_valves, span.center, pl.pos)
                        && let Some(slot) = assign_slot(pl_idx, pl, out_lights)
                    {
                        mask |= 1u32 << slot;
                    }
                }
                if mask != 0 {
                    if out_masks.is_empty() {
                        out_masks.resize(tri_count, 0);
                    }
                    out_masks[start..end].fill(mask);
                }
            }
        }
    }

    pub fn shade_dynamic_tris(
        &mut self,
        tris: &mut [Tri],
        center: Vec3,
        cam_pos: Vec3,
        cam_fwd: Vec3,
    ) {
        let per_vertex_point_lights = self.lightmap.is_none();
        self.shade_dynamic_tris_mode(tris, center, cam_pos, cam_fwd, per_vertex_point_lights);
    }

    /// Variant of `shade_dynamic_tris` allowing callers to delegate point lights to per-span rasterization.
    pub fn shade_dynamic_tris_mode(
        &mut self,
        tris: &mut [Tri],
        center: Vec3,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        per_vertex_point_lights: bool,
    ) {
        if self.graph.num_nodes() == 0 || tris.is_empty() {
            return;
        }
        let (probe_center, door_face) = self
            .gi
            .door_valves
            .iter()
            .enumerate()
            .find(|(_, v)| {
                center.x >= v.sweep_min.x - 0.05
                    && center.x <= v.sweep_max.x + 0.05
                    && center.y >= v.sweep_min.y - 0.05
                    && center.y <= v.sweep_max.y + 0.05
                    && center.z >= v.sweep_min.z - 0.05
                    && center.z <= v.sweep_max.z + 0.05
            })
            .map_or((center, None), |(vi, v)| {
                let jamb_center = (v.jamb_min + v.jamb_max) * 0.5;
                let mut front_n = Vec3::ZERO;
                let mut front_dist = 0.12f32;
                let mut best_area2 = 0.0f32;
                for tri in tris.iter() {
                    let cross = (tri.p1 - tri.p0).cross(tri.p2 - tri.p0);
                    let area2 = cross.dot(cross);
                    if area2 <= best_area2 {
                        continue;
                    }
                    let n = cross * (1.0 / area2.sqrt());
                    if n.y.abs() < 0.35 && n.dot(cam_pos - tri.p0) > 0.0 {
                        best_area2 = area2;
                        front_n = n;
                        front_dist = (tri.p0 - center).dot(n).abs();
                    }
                }
                if best_area2 > 0.0 {
                    let offset = front_dist.clamp(0.05, 0.35) + 0.08;
                    let cand = jamb_center + front_n * offset;
                    let pos = if self.bvh.has_line_of_sight(
                        [jamb_center.x, jamb_center.y, jamb_center.z],
                        [cand.x, cand.y, cand.z],
                    ) {
                        cand
                    } else {
                        jamb_center + front_n * 0.04
                    };
                    (pos, Some((vi, jamb_center, front_n)))
                } else {
                    (jamb_center, None)
                }
            });
        self.gi.active_door_face = door_face;
        let (graph_rgb, dir_vec, _) = self.sample_graph_probe_cached(probe_center);
        self.gi.active_door_face = None;
        let dir_str = dir_vec.len();
        let to_light = if dir_str > 1e-3 {
            dir_vec * (1.0 / dir_str)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };

        let mut active_pls = [0usize; 32];
        let mut active_pl_count = 0usize;
        if per_vertex_point_lights {
            let use_active = self.cached_points.len() == self.point_lights.len();
            let pl_count = if use_active {
                self.active_point_lights.len()
            } else {
                self.point_lights.len()
            };
            for slot in 0..pl_count {
                let idx = if use_active {
                    usize::from(self.active_point_lights[slot])
                } else {
                    slot
                };
                let pl = &self.point_lights[idx];
                if active_pl_count >= active_pls.len() || pl.range <= 0.0 || pl.intensity <= 1e-4 {
                    continue;
                }
                if !use_active && !self.light_within_margin(pl, None, cam_pos, SAFE_RUN_MARGIN) {
                    continue;
                }
                let dc = pl.pos - center;
                let bound_r = pl.range + 4.5;
                if dc.dot(dc) <= bound_r * bound_r {
                    active_pls[active_pl_count] = idx;
                    active_pl_count += 1;
                }
            }
        }

        let fl = &self.flashlight_profile;
        let to_ent = center - cam_pos;
        let fl_bound = fl.range + 4.5;
        // Lightmapped scenes evaluate the flashlight analytically per 16 px span in `raster.rs`
        // (including dynamic doors/entities), avoiding coarse Gouraud stepping on large quads.
        let fl_active = self.lightmap.is_none()
            && self.flashlight_on
            && fl.range > 0.0
            && fl.intensity > 0.0
            && to_ent.dot(to_ent) <= fl_bound * fl_bound;
        if active_pl_count == 0 && !fl_active {
            for tri in tris.iter_mut() {
                let n = tri.normal();
                let dir_mod = if dir_str > 1e-3 {
                    0.68 + 0.52 * n.dot(to_light).max(0.0)
                } else {
                    0.76 + 0.32 * (n.y * 0.5 + 0.5)
                };
                let comp = soft_compress_rgb(
                    [
                        (graph_rgb[0] * dir_mod).max(0.06),
                        (graph_rgb[1] * dir_mod).max(0.06),
                        (graph_rgb[2] * dir_mod).max(0.06),
                    ],
                    SOFT_THRESHOLD,
                );
                let q = [
                    quantize_light_u8(comp[0]),
                    quantize_light_u8(comp[1]),
                    quantize_light_u8(comp[2]),
                ];
                tri.vlight = [q; 3];
            }
            return;
        }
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

                for &pl_idx in &active_pls[..active_pl_count] {
                    let pl = &self.point_lights[pl_idx];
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
                Some((pos, norm)) => {
                    compute_vertex_binding(graph, bvh, pos, norm, DEFAULT_RAY_BIAS)
                }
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
fn flashlight_bounce_rgb(
    prof: &LightProfile,
    dist: f32,
    albedo: [f32; 3],
    weight: f32,
) -> [f32; 3] {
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

/// Squared Euclidean distance from point `p` to AABB `[min, max]` (`0.0` when inside).
#[inline]
fn point_aabb_dist_sq(p: Vec3, min: Vec3, max: Vec3) -> f32 {
    let dx = (min.x - p.x).max(0.0).max(p.x - max.x);
    let dy = (min.y - p.y).max(0.0).max(p.y - max.y);
    let dz = (min.z - p.z).max(0.0).max(p.z - max.z);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Returns `true` if segment `a -> b` enters the interior of `[min, max]` before reaching `b`,
/// blocking vertices inside or behind the door slab while keeping the front jamb face lit.
#[inline]
fn segment_enters_aabb(a: Vec3, b: Vec3, min: Vec3, max: Vec3) -> bool {
    let d = b - a;
    let (mut tmin, mut tmax) = (0.0f32, 1.0f32);
    for (orig, dir, lo, hi) in [
        (a.x, d.x, min.x, max.x),
        (a.y, d.y, min.y, max.y),
        (a.z, d.z, min.z, max.z),
    ] {
        if dir.abs() < 1e-6 {
            if orig < lo || orig > hi {
                return false;
            }
        } else {
            let inv = 1.0 / dir;
            let mut t0 = (lo - orig) * inv;
            let mut t1 = (hi - orig) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
    }
    tmin < 1.0 - 1e-4 && tmax > 1e-4
}

/// Continuous doorway transmission `[0.0, 1.0]` for `node -> vertex` bindings crossing a moving door leaf.
#[inline]
fn door_valves_segment_trans(valves: &[DoorValve], a: Vec3, b: Vec3) -> f32 {
    let mut trans = 1.0f32;
    for v in valves {
        if v.open_t >= 0.99 {
            continue;
        }
        if v.open_t <= 1e-3 {
            if segment_enters_aabb(a, b, v.cur_min, v.cur_max) {
                return 0.0;
            }
            continue;
        }
        let open_gate = smoothstep01(v.open_t / 0.12);
        if let Some(t_mid) = segment_slab_mid(a, b, v.cur_min, v.cur_max) {
            let hit_p = a + (b - a) * t_mid;
            let edge_min = (if v.open_dir.x >= 0.0 {
                v.cur_min.x
            } else {
                v.cur_max.x
            }) * v.open_dir.x
                + (if v.open_dir.y >= 0.0 {
                    v.cur_min.y
                } else {
                    v.cur_max.y
                }) * v.open_dir.y
                + (if v.open_dir.z >= 0.0 {
                    v.cur_min.z
                } else {
                    v.cur_max.z
                }) * v.open_dir.z;
            let depth = (hit_p.dot(v.open_dir) - edge_min).max(0.0);
            let feather = (0.35f32).min(v.open_travel * 0.35).max(0.10);
            trans *= smoothstep01(1.0 - depth / feather) * open_gate;
        } else if open_gate < 1.0 && segment_enters_aabb(a, b, v.jamb_min, v.jamb_max) {
            trans *= open_gate;
        }
        if trans <= 1e-4 {
            return 0.0;
        }
    }
    trans
}

/// Continuous cone-aperture transmission `[0.0, 1.0]` across a moving doorway (`0.0` when closed).
#[inline]
fn door_ray_pass(valve: &DoorValve, hit_p: Vec3, hit_dist: f32, cone_spread: f32) -> f32 {
    if valve.open_t <= 1e-3 {
        return 0.0;
    }
    if valve.open_t >= 0.995 {
        return 1.0;
    }
    let disp = smoothstep01(valve.open_t) * valve.open_travel;
    let lead = valve.base_min + disp;
    let door_top = (valve.base_min + valve.open_travel).min(valve.base_max);
    let hit_h = hit_p.dot(valve.open_dir);
    let cone_r = (hit_dist * cone_spread).clamp(0.32, 1.15);
    let lo = (hit_h - cone_r).max(valve.base_min);
    let hi = (hit_h + cone_r).min(door_top);
    if lo >= hi - 1e-4 {
        return 0.0;
    }
    ((lead.clamp(lo, hi) - lo) / (hi - lo)).clamp(0.0, 1.0)
}

#[inline]
fn door_valves_block_segment(valves: &[DoorValve], a: Vec3, b: Vec3) -> bool {
    valves
        .iter()
        .any(|v| v.open_t < 0.98 && segment_intersects_aabb(a, b, v.cur_min, v.cur_max))
}

/// Checks static BVH line of sight from `pl_pos` to 5 inset points across a door's opening.
fn light_sees_door_jamb(bvh: &Bvh, pl_pos: Vec3, valve: &DoorValve) -> bool {
    let center = (valve.jamb_min + valve.jamb_max) * 0.5;
    let half = (valve.jamb_max - valve.jamb_min) * 0.5;
    let orig = [pl_pos.x, pl_pos.y, pl_pos.z];
    let hy = half.y * 0.55;
    let lat = if half.x >= half.z {
        Vec3::new(half.x * 0.55, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, half.z * 0.55)
    };
    let probes = [
        center,
        center + lat + Vec3::new(0.0, hy, 0.0),
        center - lat + Vec3::new(0.0, hy, 0.0),
        center + lat - Vec3::new(0.0, hy, 0.0),
        center - lat - Vec3::new(0.0, hy, 0.0),
    ];
    probes
        .into_iter()
        .any(|p| bvh.has_line_of_sight(orig, [p.x, p.y, p.z]))
}

/// Returns `true` if `pl` reaches `valve`'s doorway with visible brightness and static LOS.
fn door_relevance_for_light(bvh: &Bvh, pl: &DynamicPointLight, valve: &DoorValve) -> bool {
    const MIN_DOOR_EFF: f32 = 0.015;
    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
        return false;
    }
    let d2 = point_aabb_dist_sq(pl.pos, valve.closed_min, valve.closed_max);
    let max_d = pl.range * 0.94;
    if d2 >= max_d * max_d {
        return false;
    }
    let dist = d2.sqrt();
    let lin = (1.0 - dist / pl.range).clamp(0.0, 1.0);
    let max_c = pl.color[0].max(pl.color[1]).max(pl.color[2]);
    let eff = pl.intensity * (lin * lin) * max_c;
    eff >= MIN_DOOR_EFF && light_sees_door_jamb(bvh, pl.pos, valve)
}

/// Exact per-frame hash of `open_t` for zero-cost `DoorLuxel` streaming updates.
fn compute_door_lm_hash(affected: &[usize], valves: &[DoorValve]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &v_idx in affected {
        let Some(valve) = valves.get(v_idx) else {
            continue;
        };
        let token = ((valve.entity_idx as u64) << 32) | u64::from(valve.open_t.to_bits());
        hash ^= token;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Coarse 10-step hash of `open_t` for throttling point-light `Hybrid` GI bounce resampling.
fn compute_door_gi_hash(affected: &[usize], valves: &[DoorValve]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &v_idx in affected {
        let Some(valve) = valves.get(v_idx) else {
            continue;
        };
        let q = if valve.open_t <= 0.005 {
            0u8
        } else if valve.open_t >= 0.995 {
            10u8
        } else {
            (smoothstep01(valve.open_t) * 10.0).round() as u8
        };
        let token = ((valve.entity_idx as u64) << 8) | u64::from(q);
        hash ^= token;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn collect_affected_door_occluders(affected: &[usize], valves: &[DoorValve]) -> Vec<DoorOccluder> {
    let mut out = Vec::new();
    for &v_idx in affected {
        if let Some(v) = valves.get(v_idx)
            && v.open_t < 0.995
        {
            out.push(DoorOccluder {
                min: v.cur_min,
                max: v.cur_max,
            });
        }
    }
    out
}

/// Slab test returning the segment midpoint `t_mid` inside `[min, max]` if segment `a -> b`
/// enters strictly before `b` and exits strictly after `a`.
#[inline]
fn segment_slab_mid(a: Vec3, b: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let d = b - a;
    let (mut tmin, mut tmax) = (0.0f32, 1.0f32);
    for (orig, dir, lo, hi) in [
        (a.x, d.x, min.x, max.x),
        (a.y, d.y, min.y, max.y),
        (a.z, d.z, min.z, max.z),
    ] {
        if dir.abs() < 1e-6 {
            if orig < lo || orig > hi {
                return None;
            }
        } else {
            let inv = 1.0 / dir;
            let mut t0 = (lo - orig) * inv;
            let mut t1 = (hi - orig) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    (tmin < 1.0 - 1e-4 && tmax > 1e-4).then_some(0.5 * (tmin + tmax))
}

/// Projects AABB `[min, max]` onto unit axis `dir`, returning `(min_proj, max_proj)`.
#[inline]
fn aabb_proj_range(min: Vec3, max: Vec3, dir: Vec3) -> (f32, f32) {
    let pmin = (if dir.x >= 0.0 { min.x } else { max.x }) * dir.x
        + (if dir.y >= 0.0 { min.y } else { max.y }) * dir.y
        + (if dir.z >= 0.0 { min.z } else { max.z }) * dir.z;
    let pmax = (if dir.x >= 0.0 { max.x } else { min.x }) * dir.x
        + (if dir.y >= 0.0 { max.y } else { min.y }) * dir.y
        + (if dir.z >= 0.0 { max.z } else { min.z }) * dir.z;
    (pmin, pmax)
}

/// Exact 1D transmission `[0.0, 1.0]` for a pre-projected `DoorLuxel1D` along `v.open_dir`.
#[inline]
fn eval_door_luxel_1d(v: &DoorValve, hit_h: f32) -> f32 {
    if v.open_t >= 0.995 {
        return 1.0;
    }
    if v.open_t <= 0.005 {
        return if hit_h >= v.base_min - v.seal_along && hit_h <= v.base_max + v.seal_along {
            0.0
        } else {
            1.0
        };
    }
    let disp = smoothstep01(v.open_t) * v.open_travel;
    let lead = v.base_min + disp;
    let trail = v.base_max + disp;
    let open_gate = smoothstep01(v.open_t / 0.08);
    if hit_h >= lead && hit_h <= trail {
        let depth = hit_h - lead;
        let feather = (0.24f32).min(v.open_travel * 0.35).max(0.08);
        smoothstep01(1.0 - depth / feather) * open_gate
    } else if hit_h < lead && hit_h >= v.base_min - v.seal_along {
        open_gate
    } else {
        1.0
    }
}

/// Returns the narrow slice `[lo, hi)` of sorted `luxels` whose 1D visibility can change between
/// `prev_t` and `valve.open_t`.
#[inline]
fn door_stream_active_range(
    luxels: &[DoorLuxel1D],
    valve: &DoorValve,
    prev_t: f32,
) -> (usize, usize) {
    let cur_t = valve.open_t;
    let prev_disp = smoothstep01(prev_t) * valve.open_travel;
    let cur_disp = smoothstep01(cur_t) * valve.open_travel;
    let max_h = luxels.last().map_or(f32::NEG_INFINITY, |l| l.hit_h);
    let min_trail = (valve.base_max + prev_disp).min(valve.base_max + cur_disp);
    if prev_t < 0.995 && cur_t < 0.995 && max_h <= min_trail {
        let feather = (0.24f32).min(valve.open_travel * 0.35).max(0.08);
        let prev_lead = valve.base_min + prev_disp;
        let cur_lead = valve.base_min + cur_disp;
        let h_hi = prev_lead.max(cur_lead) + feather + 1e-3;
        let hi = luxels.partition_point(|l| l.hit_h <= h_hi);
        let lo = if prev_t >= 0.08 && cur_t >= 0.08 {
            let h_lo = prev_lead.min(cur_lead) - 1e-3;
            luxels.partition_point(|l| l.hit_h < h_lo)
        } else {
            0
        };
        (lo, hi)
    } else {
        (0, luxels.len())
    }
}

/// Continuous door transmission `[0.0, 1.0]` for a pre-lit `DoorLuxel`, with soft penumbra
/// along the moving leaf's leading edge and zero leakage when closed.
#[inline]
fn door_valves_luxel_vis(affected: &[usize], valves: &[DoorValve], a: Vec3, b: Vec3) -> f32 {
    let mut vis = 1.0f32;
    for &vi in affected {
        let Some(v) = valves.get(vi) else {
            continue;
        };
        if v.open_t >= 0.995 {
            continue;
        }
        let closed_min = v.jamb_min - v.seal_pad;
        let closed_max = v.jamb_max + v.seal_pad;
        if v.open_t <= 0.005 {
            if segment_slab_mid(a, b, closed_min, closed_max).is_some() {
                return 0.0;
            }
            continue;
        }
        let lat_pad = Vec3::new(
            if v.open_dir.x.abs() < 0.5 {
                v.seal_pad.x
            } else {
                0.0
            },
            if v.open_dir.y.abs() < 0.5 {
                v.seal_pad.y
            } else {
                0.0
            },
            if v.open_dir.z.abs() < 0.5 {
                v.seal_pad.z
            } else {
                0.0
            },
        );
        let cur_min = v.cur_min - lat_pad;
        let cur_max = v.cur_max + lat_pad;
        let open_gate = smoothstep01(v.open_t / 0.08);
        if let Some(t_mid) = segment_slab_mid(a, b, cur_min, cur_max) {
            let hit_p = a + (b - a) * t_mid;
            let edge_min = (if v.open_dir.x >= 0.0 {
                cur_min.x
            } else {
                cur_max.x
            }) * v.open_dir.x
                + (if v.open_dir.y >= 0.0 {
                    cur_min.y
                } else {
                    cur_max.y
                }) * v.open_dir.y
                + (if v.open_dir.z >= 0.0 {
                    cur_min.z
                } else {
                    cur_max.z
                }) * v.open_dir.z;
            let depth = (hit_p.dot(v.open_dir) - edge_min).max(0.0);
            let feather = (0.24f32).min(v.open_travel * 0.35).max(0.08);
            vis *= smoothstep01(1.0 - depth / feather) * open_gate;
        } else if open_gate < 1.0 && segment_slab_mid(a, b, closed_min, closed_max).is_some() {
            vis *= open_gate;
        }
        if vis <= 1e-4 {
            return 0.0;
        }
    }
    vis
}

#[allow(clippy::too_many_arguments)]
fn sync_cached_point_light_doors(
    pl_pos: Vec3,
    c: &mut CachedPointLight,
    valves: &[DoorValve],
    static_luxels: &[u32],
    lm_point_accum: &mut [[f32; 3]],
    lm_point_flags: &mut [u8],
    lm_point_dirty: &mut Vec<u32>,
    lm_luxels: &mut [u32],
    new_lm_hash: u64,
) {
    for stream in &mut c.door_streams {
        let Some(valve) = valves.get(stream.valve_idx) else {
            continue;
        };
        if (valve.open_t - stream.last_open_t).abs() <= 1e-6 {
            continue;
        }
        let (lo, hi) = if c.baking {
            (0, stream.luxels.len())
        } else {
            door_stream_active_range(&stream.luxels, valve, stream.last_open_t)
        };
        for dl in &mut stream.luxels[lo..hi] {
            let new_vis = eval_door_luxel_1d(valve, dl.hit_h);
            let dv = new_vis - dl.cur_vis;
            if dv.abs() > 1e-4 {
                dl.cur_vis = new_vis;
                let i = dl.lm_idx as usize;
                let acc = &mut lm_point_accum[i];
                acc[0] = (acc[0] + dl.base_rgb[0] * dv).max(0.0);
                acc[1] = (acc[1] + dl.base_rgb[1] * dv).max(0.0);
                acc[2] = (acc[2] + dl.base_rgb[2] * dv).max(0.0);
                if acc[0] < 1e-6 {
                    acc[0] = 0.0;
                }
                if acc[1] < 1e-6 {
                    acc[1] = 0.0;
                }
                if acc[2] < 1e-6 {
                    acc[2] = 0.0;
                }
                if lm_point_flags[i] == 0 {
                    lm_point_flags[i] = 1;
                    lm_point_dirty.push(dl.lm_idx);
                }
                lm_luxels[i] = add_linear_to_packed_luxel(static_luxels[i], *acc);
            }
        }
        stream.last_open_t = valve.open_t;
    }

    for dl in &mut c.door_luxels {
        let new_vis = door_valves_luxel_vis(&c.affected_doors, valves, pl_pos, dl.pos);
        let dv = new_vis - dl.cur_vis;
        if dv.abs() > 1e-4 {
            dl.cur_vis = new_vis;
            let i = dl.lm_idx as usize;
            let acc = &mut lm_point_accum[i];
            acc[0] = (acc[0] + dl.base_rgb[0] * dv).max(0.0);
            acc[1] = (acc[1] + dl.base_rgb[1] * dv).max(0.0);
            acc[2] = (acc[2] + dl.base_rgb[2] * dv).max(0.0);
            if acc[0] < 1e-6 {
                acc[0] = 0.0;
            }
            if acc[1] < 1e-6 {
                acc[1] = 0.0;
            }
            if acc[2] < 1e-6 {
                acc[2] = 0.0;
            }
            if lm_point_flags[i] == 0 {
                lm_point_flags[i] = 1;
                lm_point_dirty.push(dl.lm_idx);
            }
            lm_luxels[i] = add_linear_to_packed_luxel(static_luxels[i], *acc);
        }
    }
    c.door_lm_hash = new_lm_hash;
}

#[allow(clippy::too_many_arguments)]
fn prepare_point_light_lm_bake(
    light_idx: usize,
    pl: &DynamicPointLight,
    base_sig: PointLightBaseSig,
    door_epoch: u32,
    render_tris: &[Tri],
    world_bvh: &sliver_math::Bvh,
    bvh: &Bvh,
    valves: &[DoorValve],
    tri_albedo: &[[f32; 3]],
    graph: &LightGraph,
    node_grid: &NodeGrid,
    compute_hybrid_gi: bool,
    scratch_cands: &mut Vec<u32>,
) -> (CachedPointLight, Option<PendingPointBake>) {
    let mut affected_doors = Vec::new();
    let mut sweep_boxes = Vec::new();
    for (vi, valve) in valves.iter().enumerate() {
        if door_relevance_for_light(bvh, pl, valve) {
            affected_doors.push(vi);
            sweep_boxes.push(DoorSweepProbe {
                valve_idx: vi,
                min: valve.sweep_min,
                max: valve.sweep_max,
                open_dir: valve.open_dir,
            });
        }
    }
    let door_lm_hash = compute_door_lm_hash(&affected_doors, valves);
    let door_gi_hash = compute_door_gi_hash(&affected_doors, valves);

    let pending = if pl.range > 0.0 && pl.intensity > 1e-4 {
        world_bvh.query_sphere(pl.pos, pl.range + 0.5, scratch_cands);
        let mut sorted: Vec<(f32, u32)> = Vec::with_capacity(scratch_cands.len());
        for &idx_u32 in scratch_cands.iter() {
            let tri = &render_tris[idx_u32 as usize];
            if tri.tex_id == SKY_TEX || tri.lm_uv[0][0] < 0.0 {
                continue;
            }
            let raw_n = (tri.p1 - tri.p0).cross(tri.p2 - tri.p0);
            if raw_n.dot(pl.pos - tri.p0) <= 0.0 {
                continue;
            }
            let c = (tri.p0 + tri.p1 + tri.p2) * (1.0 / 3.0);
            let d = c - pl.pos;
            sorted.push((d.dot(d), idx_u32));
        }
        sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let cands: Vec<u32> = sorted.into_iter().map(|(_, i)| i).collect();
        if cands.is_empty() {
            None
        } else {
            let (samples, sample_count) = build_point_light_samples(pl.pos, bvh);
            Some(PendingPointBake {
                light_idx,
                pl: *pl,
                cands,
                cursor: 0,
                sweep_boxes,
                samples,
                sample_count,
            })
        }
    } else {
        None
    };

    let door_streams: Vec<DoorLuxelStream> = if pending.is_some() {
        affected_doors
            .iter()
            .map(|&vi| DoorLuxelStream {
                valve_idx: vi,
                last_open_t: valves[vi].open_t,
                luxels: Vec::new(),
            })
            .collect()
    } else {
        Vec::new()
    };

    let gi_hybrid_inject = if compute_hybrid_gi {
        sample_point_light_hybrid_bounce(
            pl,
            render_tris,
            world_bvh,
            bvh,
            valves,
            tri_albedo,
            graph,
            node_grid,
        )
    } else {
        Vec::new()
    };

    let anchor_node = node_grid
        .query_nearest(graph, pl.pos, 4.5)
        .map(|(nid, _)| nid);
    let entry = CachedPointLight {
        base_sig,
        anchor_node,
        activity: PointLightActivity::Active,
        door_epoch,
        door_lm_hash,
        door_gi_hash,
        gi_hybrid_valid: compute_hybrid_gi,
        baking: pending.is_some(),
        affected_doors,
        tri_deltas: Vec::new(),
        static_lm_deltas: Vec::new(),
        door_streams,
        door_luxels: Vec::new(),
        gi_hybrid_inject,
    };
    (entry, pending)
}

/// Slab test for segment `a -> b` against an axis-aligned box `[min, max]`.
#[inline]
fn segment_intersects_aabb(a: Vec3, b: Vec3, min: Vec3, max: Vec3) -> bool {
    let d = b - a;
    let (mut tmin, mut tmax) = (0.0f32, 1.0f32);
    for (orig, dir, lo, hi) in [
        (a.x, d.x, min.x, max.x),
        (a.y, d.y, min.y, max.y),
        (a.z, d.z, min.z, max.z),
    ] {
        if dir.abs() < 1e-6 {
            if orig < lo || orig > hi {
                return false;
            }
        } else {
            let inv = 1.0 / dir;
            let mut t0 = (lo - orig) * inv;
            let mut t1 = (hi - orig) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
    }
    true
}

/// Ray-vs-AABB intersection returning `(hit_t, outward_normal)` within `(1e-4, max_t]`.
#[inline]
fn ray_intersects_aabb(
    orig: Vec3,
    dir: Vec3,
    max_t: f32,
    min: Vec3,
    max: Vec3,
) -> Option<(f32, Vec3)> {
    let (mut tmin, mut tmax) = (1e-4f32, max_t);
    let mut hit_normal = Vec3::ZERO;
    for (axis, (o, d, lo, hi)) in [
        (0usize, (orig.x, dir.x, min.x, max.x)),
        (1, (orig.y, dir.y, min.y, max.y)),
        (2, (orig.z, dir.z, min.z, max.z)),
    ] {
        if d.abs() < 1e-6 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let (t0, t1, sign) = if inv >= 0.0 {
                ((lo - o) * inv, (hi - o) * inv, -1.0f32)
            } else {
                ((hi - o) * inv, (lo - o) * inv, 1.0f32)
            };
            if t0 > tmin {
                tmin = t0;
                hit_normal = match axis {
                    0 => Vec3::new(sign, 0.0, 0.0),
                    1 => Vec3::new(0.0, sign, 0.0),
                    _ => Vec3::new(0.0, 0.0, sign),
                };
            }
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    (hit_normal.dot(hit_normal) > 0.5).then_some((tmin, hit_normal))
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
    let mut prev_node: Option<u16> = None;
    let mut prev_d2 = f32::INFINITY;
    gi.node_grid
        .for_each_in_radius(graph, cam_pos, 3.2, |nid, d2| {
            if d2 >= prev_d2 {
                return;
            }
            let ni = usize::from(nid);
            let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            if !door_valves_block_segment(&gi.door_valves, cam_pos, npos) {
                prev_d2 = d2;
                prev_node = Some(nid);
            }
        });
    let mut prev_p = cam_pos;
    let mut t = 0.45f32;
    let mut beam_w = 1.0f32;
    let mut passed_door: Option<usize> = None;

    while t <= prof.range {
        let p = cam_pos + cam_fwd * t;
        let mut door_hit: Option<(usize, [f32; 3], f32)> = None;
        for (vi, v) in gi.door_valves.iter().enumerate() {
            if Some(vi) == passed_door || v.open_t >= 0.995 {
                continue;
            }
            if let Some((dt, _)) =
                ray_intersects_aabb(prev_p, cam_fwd, STEP_M, v.jamb_min, v.jamb_max)
            {
                let hit_p = prev_p + cam_fwd * dt;
                let hit_dist = (t - STEP_M + dt).max(0.25);
                let pass = door_ray_pass(v, hit_p, hit_dist, 0.35);
                door_hit = Some((vi, v.albedo, pass));
                break;
            }
        }
        if let Some((vi, alb, pass)) = door_hit {
            let block = 1.0 - pass;
            if let Some(pn) = prev_node
                && block > 0.01
            {
                let hit_t = (t - STEP_M * 0.5).max(0.4);
                gi.add_inject(
                    pn,
                    flashlight_bounce_rgb(prof, hit_t, alb, beam_w * block),
                    stamp,
                );
            }
            beam_w *= pass;
            passed_door = Some(vi);
            prev_node = None;
            if beam_w <= 0.02 {
                break;
            }
        }
        let Some((nid, _)) = gi.node_grid.query_nearest(graph, p, 2.8) else {
            if let Some(pn) = prev_node {
                let alb = sample_env_albedo_along(&gi.env, usize::from(pn), cam_fwd);
                gi.add_inject(pn, flashlight_bounce_rgb(prof, t, alb, beam_w), stamp);
            }
            break;
        };

        if let Some(pn) = prev_node
            && pn != nid
            && !graph.has_edge(pn, nid)
        {
            let hit_t = (t - STEP_M * 0.5).max(0.4);
            let alb = sample_env_albedo_along(&gi.env, usize::from(pn), cam_fwd);
            gi.add_inject(pn, flashlight_bounce_rgb(prof, hit_t, alb, beam_w), stamp);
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
            gi.add_inject(nid, flashlight_bounce_rgb(prof, hit_t, alb, beam_w), stamp);
            break;
        }

        prev_node = Some(nid);
        prev_p = p;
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
    gi.node_grid
        .for_each_in_radius(graph, pl.pos, search_r, |nid, d2| {
            if best_any.is_none_or(|(_, bd2)| d2 < bd2) {
                best_any = Some((nid, d2));
            }
            let ni = usize::from(nid);
            let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            if best_clear.is_none_or(|(_, bd2)| d2 < bd2)
                && !env_blocks_target(&gi.env, ni, npos, pl.pos)
                && !door_valves_block_segment(&gi.door_valves, pl.pos, npos)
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
            let next_trans = trans * graph.edge_weight[edge_idx] * gi.edge_valve[edge_idx];
            if next_dist < pl.range && next_trans > 0.05 && dyn_layer.try_mark_visited(dst) {
                queue[tail] = (dst, next_dist, next_trans, depth + 1);
                tail += 1;
            }
        }
    }
}

/// Distributes a flashlight bounce hit smoothly across up to 3 nearest visible `LightGraph` nodes
/// (zero heap allocations) to eliminate discrete Voronoi cell popping as doors or the beam move.
fn inject_flashlight_nodes(
    graph: &LightGraph,
    gi: &mut ReactiveGiState,
    bvh: &Bvh,
    hit_p: Vec3,
    normal: Vec3,
    rgb: [f32; 3],
    stamp: u32,
) {
    const MAX_R: f32 = 3.6;
    const INV_R: f32 = 1.0 / MAX_R;
    let orig = [hit_p.x, hit_p.y, hit_p.z];
    let mut best = [(u16::MAX, f32::INFINITY); 3];
    let mut count = 0usize;

    gi.node_grid
        .for_each_in_radius(graph, hit_p, MAX_R, |nid, d2| {
            if count == 3 && d2 >= best[2].1 {
                return;
            }
            let ni = usize::from(nid);
            let np = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            if (np - hit_p).dot(normal) < -0.02 {
                return;
            }
            if !bvh.has_line_of_sight(orig, [np.x, np.y, np.z])
                || door_valves_block_segment(&gi.door_valves, hit_p, np)
            {
                return;
            }
            let mut pos = count.min(2);
            if count < 3 {
                count += 1;
            }
            while pos > 0 && d2 < best[pos - 1].1 {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (nid, d2);
        });

    if count == 0 {
        return;
    }
    let mut weights = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    for k in 0..count {
        let u = (1.0 - best[k].1.sqrt() * INV_R).max(0.05);
        let w = u * u;
        weights[k] = w;
        w_sum += w;
    }
    let inv_w = 1.0 / w_sum;
    for k in 0..count {
        let s = weights[k] * inv_w;
        gi.add_inject(best[k].0, [rgb[0] * s, rgb[1] * s, rgb[2] * s], stamp);
    }
}

/// Hybrid flashlight bounce injector: 9 staggered BVH rays feeding the shared `LightGraph` propagator.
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
    // 9 staggered rays covering `[-0.32, +0.32]` vertically so overlapping cone apertures sweep smoothly.
    let rays = [
        (cam_fwd, 0.20f32),
        ((cam_fwd + right * 0.16 + up * 0.09).normalize(), 0.12),
        ((cam_fwd - right * 0.16 - up * 0.09).normalize(), 0.12),
        ((cam_fwd - right * 0.09 + up * 0.18).normalize(), 0.12),
        ((cam_fwd + right * 0.09 - up * 0.18).normalize(), 0.12),
        ((cam_fwd + right * 0.26 - up * 0.26).normalize(), 0.08),
        ((cam_fwd - right * 0.26 + up * 0.26).normalize(), 0.08),
        ((cam_fwd + right * 0.06 + up * 0.32).normalize(), 0.08),
        ((cam_fwd - right * 0.06 - up * 0.32).normalize(), 0.08),
    ];

    for (dir, weight) in rays {
        let mut world_hit: Option<(f32, Vec3, [f32; 3])> = None;

        if let Some((tri_idx, hit)) =
            raycast::raycast_bvh(world_bvh, render_tris, cam_pos, dir, prof.range)
        {
            let tri = &render_tris[tri_idx];
            if tri.tex_id != SKY_TEX
                && !tri.mat_flags.contains(MaterialFlags::TRANSLUCENT)
                && !tri.mat_flags.contains(MaterialFlags::ADDITIVE)
            {
                world_hit = Some((hit.t, tri.normal(), gi.tri_albedo[tri_idx]));
            }
        }

        let door_limit = world_hit.map_or(prof.range, |(t, _, _)| t);
        let mut door_hit: Option<(f32, Vec3, [f32; 3], f32)> = None;
        for valve in &gi.door_valves {
            if valve.open_t >= 0.995 {
                continue;
            }
            if let Some((dt, dn)) =
                ray_intersects_aabb(cam_pos, dir, door_limit, valve.jamb_min, valve.jamb_max)
                && door_hit.is_none_or(|(bt, _, _, _)| dt < bt)
            {
                let pass = door_ray_pass(valve, cam_pos + dir * dt, dt, 0.22);
                door_hit = Some((dt, dn, valve.albedo, pass));
            }
        }

        let mut rem_weight = weight;
        if let Some((dt, dn, dalb, pass)) = door_hit {
            let block = 1.0 - pass;
            if block > 0.01 {
                let ndl = (-dn.dot(dir)).clamp(0.15, 1.0);
                let hit_p = cam_pos + dir * dt + dn * 0.10;
                inject_flashlight_nodes(
                    graph,
                    gi,
                    bvh,
                    hit_p,
                    dn,
                    flashlight_bounce_rgb(prof, dt, dalb, weight * block * ndl),
                    stamp,
                );
            }
            rem_weight *= pass;
        }

        if rem_weight > 0.01
            && let Some((hit_t, n, alb)) = world_hit
        {
            let ndl = (-n.dot(dir)).clamp(0.15, 1.0);
            let hit_p = cam_pos + dir * hit_t + n * 0.10;
            inject_flashlight_nodes(
                graph,
                gi,
                bvh,
                hit_p,
                n,
                flashlight_bounce_rgb(prof, hit_t, alb, rem_weight * ndl),
                stamp,
            );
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
    valves: &[DoorValve],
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
        let mut best_hit: Option<(f32, Vec3, [f32; 3])> = None;

        if let Some((tri_idx, hit)) =
            raycast::raycast_bvh(world_bvh, render_tris, pl.pos, dir, pl.range)
        {
            let tri = &render_tris[tri_idx];
            if tri.tex_id != SKY_TEX
                && !tri.mat_flags.contains(MaterialFlags::TRANSLUCENT)
                && !tri.mat_flags.contains(MaterialFlags::ADDITIVE)
            {
                best_hit = Some((hit.t, tri.normal(), tri_albedo[tri_idx]));
            }
        }

        let door_limit = best_hit.map_or(pl.range, |(t, _, _)| t);
        for valve in valves {
            if valve.open_t >= 0.98 {
                continue;
            }
            if let Some((dt, dn)) =
                ray_intersects_aabb(pl.pos, dir, door_limit, valve.cur_min, valve.cur_max)
                && best_hit.is_none_or(|(bt, _, _)| dt < bt)
            {
                best_hit = Some((dt, dn, valve.albedo));
            }
        }

        if let Some((hit_t, n, alb)) = best_hit {
            let ndl = (-n.dot(dir)).clamp(0.15, 1.0);
            let lin = (1.0 - hit_t / pl.range).clamp(0.0, 1.0);
            let s = pl.intensity * (lin * lin) * ndl * GI_POINT_GAIN * ray_weight;
            if s <= 0.005 {
                continue;
            }
            let hit_p = pl.pos + dir * hit_t + n * 0.10;
            if let Some((nid, _)) =
                node_grid.query_nearest_visible(graph, bvh, valves, hit_p, Some(n), 3.2)
            {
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
    /// 0 = skipped/unreachable, bits 0..2: 1 = occluded, 2 = lit; bit 2 (4): interior luxel.
    vis: Vec<u8>,
    strength: Vec<f32>,
    ray_orig: Vec<[f32; 3]>,
}

/// Returns `(dist_sq_to_tri, min_edge_dist_sq, clamped_barycentrics)` in 2D chart space.
#[inline]
fn tri_uv2d_closest(p: [f32; 2], tri: [[f32; 2]; 3]) -> (f32, f32, [f32; 3]) {
    let [a, b, c] = tri;
    let v0 = [b[0] - a[0], b[1] - a[1]];
    let v1 = [c[0] - a[0], c[1] - a[1]];
    let v2 = [p[0] - a[0], p[1] - a[1]];
    let denom = v0[0] * v1[1] - v1[0] * v0[1];
    if denom.abs() > 1e-10 {
        let inv = 1.0 / denom;
        let w1 = (v2[0] * v1[1] - v1[0] * v2[1]) * inv;
        let w2 = (v0[0] * v2[1] - v2[0] * v0[1]) * inv;
        let w0 = 1.0 - w1 - w2;
        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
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
            return (0.0, min_edge_d2, [w0, w1, w2]);
        }
    }

    let mut best_d2 = f32::INFINITY;
    let mut best_w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
    let edges = [
        (a, b, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        (b, c, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        (c, a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ];
    for (p0, p1, ws, we) in edges {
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
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            let inv_t = 1.0 - t;
            best_w = [
                ws[0] * inv_t + we[0] * t,
                ws[1] * inv_t + we[1] * t,
                ws[2] * inv_t + we[2] * t,
            ];
        }
    }
    (best_d2, best_d2, best_w)
}

/// Zero-BVH sample position strictly inside the triangle (exact planar in interior, inset near edges/gutters).
#[inline]
fn safe_chart_sample_pos(
    chart: &TriChart,
    nv: [f32; 3],
    u: f32,
    v: f32,
    dist_sq: f32,
    min_edge_d2: f32,
    w: [f32; 3],
) -> [f32; 3] {
    if dist_sq == 0.0 && min_edge_d2 >= 0.0009 {
        [
            chart.t_axis[0] * u + chart.b_axis[0] * v + nv[0] * chart.plane_d,
            chart.t_axis[1] * u + chart.b_axis[1] * v + nv[1] * chart.plane_d,
            chart.t_axis[2] * u + chart.b_axis[2] * v + nv[2] * chart.plane_d,
        ]
    } else {
        let clamped_p = [
            chart.tri_p[0][0] * w[0] + chart.tri_p[1][0] * w[1] + chart.tri_p[2][0] * w[2],
            chart.tri_p[0][1] * w[0] + chart.tri_p[1][1] * w[1] + chart.tri_p[2][1] * w[2],
            chart.tri_p[0][2] * w[0] + chart.tri_p[1][2] * w[1] + chart.tri_p[2][2] * w[2],
        ];
        inset_toward(clamped_p, chart.centroid, 0.035)
    }
}

type PointLightLmBake = (
    Vec<(u32, [f32; 3])>,
    Vec<(usize, DoorLuxel1D)>,
    Vec<DoorLuxel>,
);

#[allow(clippy::too_many_arguments)]
fn bake_point_light_lm_chunk(
    pl: &DynamicPointLight,
    render_tris: &[Tri],
    cands: &[u32],
    bvh: &Bvh,
    sweep_boxes: &[DoorSweepProbe],
    sample_slice: &[[f32; 3]],
    lm_w: usize,
    lm_h: usize,
    pool: Option<&rayon::ThreadPool>,
) -> PointLightLmBake {
    if cands.is_empty() || pl.range <= 0.0 || pl.intensity <= 1e-4 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let Some(pool) = pool.filter(|_| cands.len() >= 16) else {
        let mut scratch = PointLmScratch::default();
        let mut static_out = Vec::new();
        let mut single_out = Vec::new();
        let mut multi_out = Vec::new();
        for &idx_u32 in cands {
            bake_point_light_lm_tri(
                pl,
                &render_tris[idx_u32 as usize],
                bvh,
                sweep_boxes,
                sample_slice,
                lm_w,
                lm_h,
                &mut scratch,
                &mut static_out,
                &mut single_out,
                &mut multi_out,
            );
        }
        return (static_out, single_out, multi_out);
    };

    let workers = pool.current_num_threads() + 1;
    let mut locals: Vec<PointLightLmBake> = (0..workers)
        .map(|_| (Vec::new(), Vec::new(), Vec::new()))
        .collect();
    let next_idx = AtomicUsize::new(0);
    let next_ref = &next_idx;

    pool.in_place_scope(|s| {
        let (main_out, worker_outs) = locals.split_first_mut().unwrap();
        for out in worker_outs.iter_mut() {
            s.spawn(move |_| {
                let mut scratch = PointLmScratch::default();
                loop {
                    let start = next_ref.fetch_add(16, Ordering::Relaxed);
                    if start >= cands.len() {
                        break;
                    }
                    let end = (start + 16).min(cands.len());
                    for &idx_u32 in &cands[start..end] {
                        bake_point_light_lm_tri(
                            pl,
                            &render_tris[idx_u32 as usize],
                            bvh,
                            sweep_boxes,
                            sample_slice,
                            lm_w,
                            lm_h,
                            &mut scratch,
                            &mut out.0,
                            &mut out.1,
                            &mut out.2,
                        );
                    }
                }
            });
        }

        let mut scratch = PointLmScratch::default();
        loop {
            let start = next_ref.fetch_add(16, Ordering::Relaxed);
            if start >= cands.len() {
                break;
            }
            let end = (start + 16).min(cands.len());
            for &idx_u32 in &cands[start..end] {
                bake_point_light_lm_tri(
                    pl,
                    &render_tris[idx_u32 as usize],
                    bvh,
                    sweep_boxes,
                    sample_slice,
                    lm_w,
                    lm_h,
                    &mut scratch,
                    &mut main_out.0,
                    &mut main_out.1,
                    &mut main_out.2,
                );
            }
        }
    });

    let mut static_out = Vec::new();
    let mut single_out = Vec::new();
    let mut multi_out = Vec::new();
    for (ls, l1, lm) in locals {
        static_out.extend(ls);
        single_out.extend(l1);
        multi_out.extend(lm);
    }
    (static_out, single_out, multi_out)
}

#[allow(clippy::too_many_arguments)]
fn bake_point_light_lm_tri(
    pl: &DynamicPointLight,
    tri: &Tri,
    bvh: &Bvh,
    sweep_boxes: &[DoorSweepProbe],
    samples: &[[f32; 3]],
    lm_w: usize,
    lm_h: usize,
    scratch: &mut PointLmScratch,
    static_deltas: &mut Vec<(u32, [f32; 3])>,
    single_door_luxels: &mut Vec<(usize, DoorLuxel1D)>,
    door_luxels: &mut Vec<DoorLuxel>,
) {
    const MIN_STRENGTH: f32 = 0.004;
    const RGSS_MIN_STRENGTH: f32 = 0.04;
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
    let tmin = Vec3::new(
        tri.p0.x.min(tri.p1.x).min(tri.p2.x),
        tri.p0.y.min(tri.p1.y).min(tri.p2.y),
        tri.p0.z.min(tri.p1.z).min(tri.p2.z),
    );
    let tmax = Vec3::new(
        tri.p0.x.max(tri.p1.x).max(tri.p2.x),
        tri.p0.y.max(tri.p1.y).max(tri.p2.y),
        tri.p0.z.max(tri.p1.z).max(tri.p2.z),
    );
    let d_tri_min = point_aabb_dist_sq(pl.pos, tmin, tmax)
        .sqrt()
        .max(plane_dist);
    if d_tri_min >= pl.range {
        return;
    }
    let pd_hi = plane_dist + 1e-4;
    let lin_tri = 1.0 - d_tri_min / pl.range;
    let ndl_tri = if d_tri_min > 1e-4 {
        (pd_hi / d_tri_min).min(1.0)
    } else {
        1.0
    };
    if pl.intensity * (lin_tri * lin_tri) * ndl_tri <= MIN_STRENGTH {
        return;
    }

    let Some(chart) = reconstruct_tri_chart(tri, n, lm_w, lm_h) else {
        return;
    };
    let cw = chart.lx1 - chart.lx0 + 1;
    let ch = chart.ly1 - chart.ly0 + 1;
    let nv = [n.x, n.y, n.z];
    let pl_range_sq = pl.range * pl.range;
    let max_extrap = (chart.step_u * chart.step_u + chart.step_v * chart.step_v)
        .sqrt()
        .max(0.15)
        * 1.05;
    let max_extrap_sq = max_extrap * max_extrap;
    let raw_range = pl.range + max_extrap;
    let raw_range_sq = raw_range * raw_range;

    let r_plane = (raw_range_sq - plane_dist * plane_dist).max(0.0).sqrt();
    let u_pl = pl.pos.x * chart.t_axis[0] + pl.pos.y * chart.t_axis[1] + pl.pos.z * chart.t_axis[2];
    let v_pl = pl.pos.x * chart.b_axis[0] + pl.pos.y * chart.b_axis[1] + pl.pos.z * chart.b_axis[2];
    let (dx0, dx1) = if chart.step_u > 1e-6 {
        let lo = (((u_pl - r_plane - chart.u_at_lx0) / chart.step_u).floor() as isize).max(0);
        let hi = (((u_pl + r_plane - chart.u_at_lx0) / chart.step_u).ceil() as isize)
            .min(cw as isize - 1);
        if lo > hi {
            return;
        }
        (lo as usize, hi as usize)
    } else {
        (0, cw - 1)
    };
    let (dy0, dy1) = if chart.step_v > 1e-6 {
        let lo = (((v_pl - r_plane - chart.v_at_ly0) / chart.step_v).floor() as isize).max(0);
        let hi = (((v_pl + r_plane - chart.v_at_ly0) / chart.step_v).ceil() as isize)
            .min(ch as isize - 1);
        if lo > hi {
            return;
        }
        (lo as usize, hi as usize)
    } else {
        (0, ch - 1)
    };

    // Micro-triangle fast path: triangles fitting inside ~1 luxel radius need only 1 centroid ray.
    let mut max_v_dist_sq = 0.0f32;
    for p in chart.tri_p {
        let dx = p[0] - chart.centroid[0];
        let dy = p[1] - chart.centroid[1];
        let dz = p[2] - chart.centroid[2];
        max_v_dist_sq = max_v_dist_sq.max(dx * dx + dy * dy + dz * dz);
    }
    if max_v_dist_sq <= 0.16 * 0.16 {
        let sx = pl.pos.x - chart.centroid[0];
        let sy = pl.pos.y - chart.centroid[1];
        let sz = pl.pos.z - chart.centroid[2];
        let d2 = sx * sx + sy * sy + sz * sz;
        if d2 >= pl_range_sq {
            return;
        }
        let (ndl, d) = if d2 > 1e-8 {
            let d = d2.sqrt();
            ((nv[0] * sx + nv[1] * sy + nv[2] * sz) / d, d)
        } else {
            (1.0, 0.0)
        };
        if ndl <= 0.0 {
            return;
        }
        let lin = (1.0 - d / pl.range).clamp(0.0, 1.0);
        let strength = pl.intensity * (lin * lin) * ndl;
        if strength <= MIN_STRENGTH {
            return;
        }
        let ray_orig = [
            chart.centroid[0] + nv[0] * 0.02,
            chart.centroid[1] + nv[1] * 0.02,
            chart.centroid[2] + nv[2] * 0.02,
        ];
        if !bvh.has_line_of_sight(ray_orig, samples[0]) {
            return;
        }
        let rgb = [
            pl.color[0] * strength,
            pl.color[1] * strength,
            pl.color[2] * strength,
        ];
        let ro_v = Vec3::new(ray_orig[0], ray_orig[1], ray_orig[2]);
        let mut hit_count = 0usize;
        let mut first_valve = 0usize;
        let mut first_hit_h = 0.0f32;
        for sb in sweep_boxes {
            if let Some(t_mid) = segment_slab_mid(pl.pos, ro_v, sb.min, sb.max) {
                hit_count += 1;
                if hit_count == 1 {
                    first_valve = sb.valve_idx;
                    let hit_p = pl.pos + (ro_v - pl.pos) * t_mid;
                    first_hit_h = hit_p.dot(sb.open_dir);
                } else {
                    break;
                }
            }
        }
        for dy in dy0..=dy1 {
            let v = chart.v_at_ly0 + dy as f32 * chart.step_v;
            let lm_row = (chart.ly0 + dy) * lm_w;
            for dx in dx0..=dx1 {
                let u = chart.u_at_lx0 + dx as f32 * chart.step_u;
                let (dist_sq, _, _) = tri_uv2d_closest([u, v], chart.tri_uv2d);
                if dist_sq > max_extrap_sq {
                    continue;
                }
                let lm_idx = (lm_row + chart.lx0 + dx) as u32;
                match hit_count {
                    0 => static_deltas.push((lm_idx, rgb)),
                    1 => single_door_luxels.push((
                        first_valve,
                        DoorLuxel1D {
                            lm_idx,
                            base_rgb: rgb,
                            hit_h: first_hit_h,
                            cur_vis: 0.0,
                        },
                    )),
                    _ => door_luxels.push(DoorLuxel {
                        lm_idx,
                        pos: ro_v,
                        base_rgb: rgb,
                        cur_vis: 0.0,
                    }),
                }
            }
        }
        return;
    }

    let total = cw * ch;
    scratch.vis.clear();
    scratch.vis.resize(total, 0);
    scratch.strength.clear();
    scratch.strength.resize(total, 0.0);
    scratch.ray_orig.clear();
    scratch.ray_orig.resize(total, [0.0; 3]);

    let mut any_lit = false;
    let mut any_blocked = false;

    // Pass 1: 2D triangle-reachability cull + single center LOS ray per active luxel.
    for dy in dy0..=dy1 {
        let v = chart.v_at_ly0 + dy as f32 * chart.step_v;
        let row = dy * cw;
        for dx in dx0..=dx1 {
            let u = chart.u_at_lx0 + dx as f32 * chart.step_u;
            let (dist_sq, min_edge_d2, w) = tri_uv2d_closest([u, v], chart.tri_uv2d);
            if dist_sq > max_extrap_sq {
                continue;
            }
            let sample_p = safe_chart_sample_pos(&chart, nv, u, v, dist_sq, min_edge_d2, w);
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
            if strength <= MIN_STRENGTH {
                continue;
            }
            let ray_orig = [
                sample_p[0] + nv[0] * 0.02,
                sample_p[1] + nv[1] * 0.02,
                sample_p[2] + nv[2] * 0.02,
            ];
            let cell = row + dx;
            scratch.strength[cell] = strength;
            scratch.ray_orig[cell] = ray_orig;
            let interior_bit = if dist_sq == 0.0 { 4u8 } else { 0u8 };
            if bvh.has_line_of_sight(ray_orig, samples[0]) {
                scratch.vis[cell] = 2 | interior_bit;
                any_lit = true;
            } else {
                scratch.vis[cell] = 1 | interior_bit;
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

    // Pass 2: emit uniform luxels directly; refine with 2x2 RGSS only on interior shadow edges.
    for dy in dy0..=dy1 {
        let v = chart.v_at_ly0 + dy as f32 * chart.step_v;
        let row = dy * cw;
        let lm_row = (chart.ly0 + dy) * lm_w;

        for dx in dx0..=dx1 {
            let cell = row + dx;
            let cv = scratch.vis[cell];
            if cv == 0 {
                continue;
            }
            let base_cv = cv & 3;
            let is_interior = (cv & 4) != 0;
            let strength = scratch.strength[cell];
            let mut is_edge = false;
            if is_interior && has_shadow_edge && strength >= RGSS_MIN_STRENGTH {
                let opp = 3 - base_cv;
                if (dx > 0 && (scratch.vis[cell - 1] & 3) == opp)
                    || (dx + 1 < cw && (scratch.vis[cell + 1] & 3) == opp)
                    || (dy > 0 && (scratch.vis[cell - cw] & 3) == opp)
                    || (dy + 1 < ch && (scratch.vis[cell + cw] & 3) == opp)
                {
                    is_edge = true;
                }
            }

            let vis = if !is_edge {
                if base_cv == 2 { 1.0 } else { 0.0 }
            } else {
                let u = chart.u_at_lx0 + dx as f32 * chart.step_u;
                let mut hits = u32::from(base_cv == 2);
                for (k, &(ou, ov)) in RGSS_OFFSETS.iter().enumerate() {
                    let su = u + ou * chart.step_u;
                    let sv = v + ov * chart.step_v;
                    let (sd2, s_edge_d2, sw) = tri_uv2d_closest([su, sv], chart.tri_uv2d);
                    let sub_p = safe_chart_sample_pos(&chart, nv, su, sv, sd2, s_edge_d2, sw);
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
                let lm_idx = (lm_row + chart.lx0 + dx) as u32;
                let rgb = [pl.color[0] * s, pl.color[1] * s, pl.color[2] * s];
                let ro = scratch.ray_orig[cell];
                let ro_v = Vec3::new(ro[0], ro[1], ro[2]);
                let mut hit_count = 0usize;
                let mut first_valve = 0usize;
                let mut first_hit_h = 0.0f32;
                for sb in sweep_boxes {
                    if let Some(t_mid) = segment_slab_mid(pl.pos, ro_v, sb.min, sb.max) {
                        hit_count += 1;
                        if hit_count == 1 {
                            first_valve = sb.valve_idx;
                            let hit_p = pl.pos + (ro_v - pl.pos) * t_mid;
                            first_hit_h = hit_p.dot(sb.open_dir);
                        } else {
                            break;
                        }
                    }
                }
                match hit_count {
                    0 => static_deltas.push((lm_idx, rgb)),
                    1 => single_door_luxels.push((
                        first_valve,
                        DoorLuxel1D {
                            lm_idx,
                            base_rgb: rgb,
                            hit_h: first_hit_h,
                            cur_vis: 0.0,
                        },
                    )),
                    _ => door_luxels.push(DoorLuxel {
                        lm_idx,
                        pos: ro_v,
                        base_rgb: rgb,
                        cur_vis: 0.0,
                    }),
                }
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

    #[test]
    fn door_valve_blocks_gi_when_closed_and_transmits_when_open() {
        use crate::entity::{DynamicMesh, Entity, EntityMotion, EntityWorld, Transform};

        // Open hallway along X from -4 to +4 with a door splitting x = 0.
        let mut raw = Vec::new();
        let mut quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, col: [u8; 3]| {
            raw.push(Tri::new(a, b, c, col));
            raw.push(Tri::new(a, c, d, col));
        };
        let (x0, x1, y0, y1, z0, z1) = (-4.0, 4.0, 0.0, 3.0, -1.5, 1.5);
        quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y0, z1),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y0, z0),
            [180, 180, 180],
        );
        quad(
            Vec3::new(x0, y1, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x1, y1, z1),
            Vec3::new(x0, y1, z1),
            [180, 180, 180],
        );
        quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x0, y1, z0),
            [200, 80, 80],
        );
        quad(
            Vec3::new(x0, y0, z1),
            Vec3::new(x0, y1, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x1, y0, z1),
            [200, 80, 80],
        );

        let seeds = vec![[-1.5, 1.2, 0.0], [1.5, 1.2, 0.0]];
        let (mut render_tris, mut state) =
            SceneLighting::bake(&raw, &[], &[], &seeds, 0.02, 2.0, false);
        let world_bvh = crate::raycast::build_scene_bvh(&render_tris);

        let mut entities = EntityWorld::new();
        let door_mesh = entities.add_mesh(DynamicMesh::box_mesh(
            Vec3::new(0.15, 1.5, 1.5),
            [140, 150, 160],
        ));
        let closed = Vec3::new(0.0, 1.5, 0.0);
        entities.spawn(Entity::new(
            door_mesh,
            Transform::from_pos(closed),
            EntityMotion::Door {
                closed_pos: closed,
                open_pos: Vec3::new(0.0, 4.5, 0.0),
                speed: 2.0,
                open_t: 0.0,
                target_open: false,
                auto_close_delay: 4.0,
                open_hold: 0.0,
            },
            true,
        ));
        state.bind_doors(&entities);

        state.gi_mode = GiMode::Hybrid;
        state.flashlight_on = true;
        let cam_pos = Vec3::new(-2.5, 1.2, 0.0);
        let cam_fwd = Vec3::new(1.0, 0.0, 0.0);

        // Closed door: flashlight bounces off the door; right half (x > 0.5) stays dark.
        for _ in 0..5 {
            state.sync_door_valves(&entities);
            state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        }
        let right_closed: u64 = render_tris
            .iter()
            .filter(|t| (t.p0.x + t.p1.x + t.p2.x) > 1.5)
            .flat_map(|t| t.vlight.iter())
            .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
            .sum();

        // Open door: valve opens and bounce propagates into the right half.
        if let EntityMotion::Door { open_t, .. } = &mut entities.entities[0].motion {
            *open_t = 1.0;
        }
        for _ in 0..6 {
            state.sync_door_valves(&entities);
            state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        }
        let right_open: u64 = render_tris
            .iter()
            .filter(|t| (t.p0.x + t.p1.x + t.p2.x) > 1.5)
            .flat_map(|t| t.vlight.iter())
            .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
            .sum();

        assert_eq!(right_closed, 0, "closed door must block GI bounce");
        assert!(right_open > 0, "open door must allow GI bounce through");
    }

    #[test]
    fn point_light_direct_and_gi_respect_closed_and_opening_door() {
        use crate::entity::{DynamicMesh, Entity, EntityMotion, EntityWorld, Transform};

        // Hallway along X from -4 to +4 split by a sliding door at x = 0.
        let mut raw = Vec::new();
        let mut quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, col: [u8; 3]| {
            raw.push(Tri::new(a, b, c, col));
            raw.push(Tri::new(a, c, d, col));
        };
        let (x0, x1, y0, y1, z0, z1) = (-4.0, 4.0, 0.0, 3.0, -1.5, 1.5);
        quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y0, z1),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y0, z0),
            [180, 180, 180],
        );
        quad(
            Vec3::new(x0, y1, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x1, y1, z1),
            Vec3::new(x0, y1, z1),
            [180, 180, 180],
        );
        quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x0, y1, z0),
            [200, 80, 80],
        );
        quad(
            Vec3::new(x0, y0, z1),
            Vec3::new(x0, y1, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x1, y0, z1),
            [200, 80, 80],
        );
        // End caps so the lightmap has clean walls on both sides.
        quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y1, z0),
            Vec3::new(x0, y1, z1),
            Vec3::new(x0, y0, z1),
            [180, 180, 180],
        );
        quad(
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x1, y1, z0),
            [180, 180, 180],
        );

        let seeds = vec![[-1.5, 1.2, 0.0], [1.5, 1.2, 0.0]];
        let (mut render_tris, mut state) =
            SceneLighting::bake(&raw, &[], &[], &seeds, 0.02, 2.0, false);
        let world_bvh = crate::raycast::build_scene_bvh(&render_tris);

        let mut entities = EntityWorld::new();
        let door_mesh = entities.add_mesh(DynamicMesh::box_mesh(
            Vec3::new(0.15, 1.5, 1.5),
            [140, 150, 160],
        ));
        let closed = Vec3::new(0.0, 1.5, 0.0);
        entities.spawn(Entity::new(
            door_mesh,
            Transform::from_pos(closed),
            EntityMotion::Door {
                closed_pos: closed,
                open_pos: Vec3::new(0.0, 4.5, 0.0),
                speed: 2.0,
                open_t: 0.0,
                target_open: false,
                auto_close_delay: 4.0,
                open_hold: 0.0,
            },
            true,
        ));
        state.bind_doors(&entities);

        state.gi_mode = GiMode::Hybrid;
        state.flashlight_on = false;
        let cam_pos = Vec3::new(-2.5, 1.2, 0.0);
        let cam_fwd = Vec3::new(1.0, 0.0, 0.0);

        let lm_total = |st: &SceneLighting| -> u64 {
            st.lightmap
                .as_ref()
                .unwrap()
                .luxels
                .iter()
                .map(|&c| {
                    u64::from((c >> 16) & 0xFF) + u64::from((c >> 8) & 0xFF) + u64::from(c & 0xFF)
                })
                .sum()
        };

        // Drop a point light on the left side while the door is closed.
        state.point_lights.push(DynamicPointLight::new(
            Vec3::new(-1.0, 1.2, 0.0),
            [1.0, 0.5, 0.2],
            7.0,
            1.4,
        ));
        for _ in 0..5 {
            state.sync_door_valves(&entities);
            state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        }
        let lm_closed = lm_total(&state);
        let right_gi_closed: u64 = render_tris
            .iter()
            .filter(|t| (t.p0.x + t.p1.x + t.p2.x) > 1.5)
            .flat_map(|t| t.vlight.iter())
            .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
            .sum();

        // Open the door: direct lightmap luxels and GI bounce must spill into the right half.
        if let EntityMotion::Door { open_t, .. } = &mut entities.entities[0].motion {
            *open_t = 1.0;
        }
        for _ in 0..6 {
            state.sync_door_valves(&entities);
            state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        }
        let lm_open = lm_total(&state);
        let right_gi_open: u64 = render_tris
            .iter()
            .filter(|t| (t.p0.x + t.p1.x + t.p2.x) > 1.5)
            .flat_map(|t| t.vlight.iter())
            .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
            .sum();

        assert_eq!(
            right_gi_closed, 0,
            "closed door must block point-light GI behind it"
        );
        assert!(
            lm_open > lm_closed,
            "opening door must let direct point light into far room"
        );
        assert!(
            right_gi_open > 0,
            "opening door must let GI bounce into far room"
        );
    }
}
