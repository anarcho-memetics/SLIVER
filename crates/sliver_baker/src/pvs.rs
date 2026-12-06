//! Offline cell-based Potentially Visible Set (PVS) baker.
//! 100% safe Rust, zero external dependencies, deterministic parallel bake via `std::thread::scope`.

use crate::raycast::{dot3, sub3};
use std::collections::HashMap;

/// Sentinel stored in `PvsData::cell_to_row` when a grid cell has no walkable viewpoints.
pub const PVS_EMPTY_CELL: u32 = u32::MAX;

/// Input triangle for offline PVS baking.
#[derive(Debug, Clone, Copy)]
pub struct PvsTriInput {
    pub p: [[f32; 3]; 3],
    pub normal: [f32; 3],
    pub is_sky: bool,
    /// False for masked/translucent/additive surfaces so rays pass through without culling behind them.
    pub is_occluder: bool,
}

/// Parameters controlling cell resolution and visibility sampling density.
#[derive(Debug, Clone, Copy)]
pub struct PvsConfig {
    /// Horizontal cell size in world meters (X and Z).
    pub cell_size_xz: f32,
    /// Vertical cell size in world meters (Y).
    pub cell_size_y: f32,
    /// Fibonacci-sphere rays cast per active viewpoint inside each cell.
    pub rays_per_viewpoint: usize,
    /// Maximum viewpoints kept per cell (disconnected room pockets are always preserved).
    pub max_viewpoints_per_cell: usize,
    /// Margin in meters around a cell AABB where triangles are unconditionally marked visible.
    pub local_margin: f32,
}

impl Default for PvsConfig {
    fn default() -> Self {
        Self {
            cell_size_xz: 3.0,
            cell_size_y: 3.0,
            rays_per_viewpoint: 1024,
            max_viewpoints_per_cell: 14,
            local_margin: 1.5,
        }
    }
}

/// Compact 3D cell grid + per-cell triangle visibility bitsets for O(1) runtime culling.
#[derive(Debug, Clone, PartialEq)]
pub struct PvsData {
    pub origin: [f32; 3],
    pub cell_size_xz: f32,
    pub cell_size_y: f32,
    pub dims: [u32; 3],
    pub tri_count: u32,
    pub row_words: usize,
    pub active_cells: u32,
    /// Dense `(gy * dims[2] + gz) * dims[0] + gx` lookup to bitset row index, or `PVS_EMPTY_CELL`.
    pub cell_to_row: Vec<u32>,
    /// Packed visibility rows (`active_cells * row_words` `u64` words).
    pub bitsets: Vec<u64>,
}

impl PvsData {
    pub fn empty(tri_count: usize) -> Self {
        Self {
            origin: [0.0; 3],
            cell_size_xz: 3.0,
            cell_size_y: 3.0,
            dims: [0, 0, 0],
            tri_count: tri_count as u32,
            row_words: tri_count.div_ceil(64),
            active_cells: 0,
            cell_to_row: Vec::new(),
            bitsets: Vec::new(),
        }
    }

    /// Validates internal dimensions and index bounds (called on `.slvg` encode/decode).
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.origin.iter().all(|v| v.is_finite()) {
            return Err("PVS origin contains non-finite value");
        }
        if !self.cell_size_xz.is_finite()
            || self.cell_size_xz <= 0.0
            || !self.cell_size_y.is_finite()
            || self.cell_size_y <= 0.0
        {
            return Err("PVS cell sizes must be positive and finite");
        }
        let expected_words = (self.tri_count as usize).div_ceil(64);
        if self.row_words != expected_words {
            return Err("PVS row_words mismatch");
        }
        let grid_len = (self.dims[0] as usize)
            .checked_mul(self.dims[1] as usize)
            .and_then(|v| v.checked_mul(self.dims[2] as usize))
            .ok_or("PVS grid dimensions overflow")?;
        if self.cell_to_row.len() != grid_len {
            return Err("PVS cell_to_row length mismatch");
        }
        let expected_bits = (self.active_cells as usize)
            .checked_mul(self.row_words)
            .ok_or("PVS bitset size overflow")?;
        if self.bitsets.len() != expected_bits {
            return Err("PVS bitset length mismatch");
        }
        for &row in &self.cell_to_row {
            if row != PVS_EMPTY_CELL && row >= self.active_cells {
                return Err("PVS cell_to_row index out of bounds");
            }
        }
        Ok(())
    }

    /// Returns the visibility bitset row for camera position `pos`, or `None` if outside baked cells.
    #[inline]
    pub fn row_for_pos(&self, pos: [f32; 3]) -> Option<&[u64]> {
        if self.active_cells == 0 || self.row_words == 0 {
            return None;
        }
        let gx = ((pos[0] - self.origin[0]) / self.cell_size_xz).floor() as isize;
        let gy = ((pos[1] - self.origin[1]) / self.cell_size_y).floor() as isize;
        let gz = ((pos[2] - self.origin[2]) / self.cell_size_xz).floor() as isize;
        let dx = self.dims[0] as isize;
        let dy = self.dims[1] as isize;
        let dz = self.dims[2] as isize;
        if gx < 0 || gy < 0 || gz < 0 || gx >= dx || gy >= dy || gz >= dz {
            return None;
        }
        let flat = ((gy as usize) * (dz as usize) + (gz as usize)) * (dx as usize) + (gx as usize);
        let row = self.cell_to_row[flat];
        if row == PVS_EMPTY_CELL {
            return None;
        }
        let start = (row as usize) * self.row_words;
        Some(&self.bitsets[start..start + self.row_words])
    }

    /// Tests whether triangle `tri_idx` is marked visible in a PVS row.
    #[inline(always)]
    pub fn is_tri_visible(row: &[u64], tri_idx: usize) -> bool {
        let word = tri_idx >> 6;
        word < row.len() && ((row[word] >> (tri_idx & 63)) & 1) != 0
    }

    /// Average number of visible triangles across all active cells (for bake diagnostics).
    pub fn avg_visible_tris(&self) -> f32 {
        if self.active_cells == 0 || self.row_words == 0 {
            return 0.0;
        }
        let total: u64 = self.bitsets.iter().map(|w| u64::from(w.count_ones())).sum();
        total as f32 / self.active_cells as f32
    }
}

/// Bakes an offline cell-based PVS in parallel across CPU cores.
/// `extra_seeds` should include walkable anchors (e.g. `LightGraph` nodes and player spawn).
pub fn bake_pvs(tris: &[PvsTriInput], extra_seeds: &[[f32; 3]], cfg: PvsConfig) -> PvsData {
    if tris.is_empty() {
        return PvsData::empty(0);
    }

    let bvh = PvsBvh::build(tris);
    let walkable = collect_walkable_points(tris, extra_seeds, &bvh);
    if walkable.is_empty() {
        return PvsData::empty(tris.len());
    }

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for &p in &walkable {
        for i in 0..3 {
            bmin[i] = bmin[i].min(p[i]);
            bmax[i] = bmax[i].max(p[i]);
        }
    }

    let mut cell_xz = cfg.cell_size_xz.max(0.75);
    let mut cell_y = cfg.cell_size_y.max(0.75);
    let pad_xz = cell_xz * 0.5;
    let pad_y = cell_y * 0.5;
    let origin = [bmin[0] - pad_xz, bmin[1] - pad_y, bmin[2] - pad_xz];
    let span = [
        (bmax[0] + pad_xz - origin[0]).max(cell_xz),
        (bmax[1] + pad_y - origin[1]).max(cell_y),
        (bmax[2] + pad_xz - origin[2]).max(cell_xz),
    ];

    // Guard against excessive dense grid allocations on abnormally huge scenes.
    const MAX_GRID_CELLS: usize = 262_144;
    let (mut dx, mut dy, mut dz);
    loop {
        dx = ((span[0] / cell_xz).ceil() as usize).max(1);
        dy = ((span[1] / cell_y).ceil() as usize).max(1);
        dz = ((span[2] / cell_xz).ceil() as usize).max(1);
        if dx.saturating_mul(dy).saturating_mul(dz) <= MAX_GRID_CELLS {
            break;
        }
        cell_xz *= 1.25;
        cell_y *= 1.25;
    }

    let mut buckets: HashMap<(usize, usize, usize), Vec<[f32; 3]>> = HashMap::new();
    for &p in &walkable {
        let gx =
            (((p[0] - origin[0]) / cell_xz).floor() as isize).clamp(0, dx as isize - 1) as usize;
        let gy =
            (((p[1] - origin[1]) / cell_y).floor() as isize).clamp(0, dy as isize - 1) as usize;
        let gz =
            (((p[2] - origin[2]) / cell_xz).floor() as isize).clamp(0, dz as isize - 1) as usize;
        buckets.entry((gx, gy, gz)).or_default().push(p);
    }

    let mut cell_keys: Vec<(usize, usize, usize)> = buckets.keys().copied().collect();
    cell_keys.sort_unstable();

    let mut cell_to_row = vec![PVS_EMPTY_CELL; dx * dy * dz];
    let mut jobs = Vec::with_capacity(cell_keys.len());
    let max_vps = cfg.max_viewpoints_per_cell.max(1);

    for (row_idx, (gx, gy, gz)) in cell_keys.into_iter().enumerate() {
        let flat = (gy * dz + gz) * dx + gx;
        cell_to_row[flat] = row_idx as u32;
        let cmin = [
            origin[0] + gx as f32 * cell_xz,
            origin[1] + gy as f32 * cell_y,
            origin[2] + gz as f32 * cell_xz,
        ];
        let cmax = [cmin[0] + cell_xz, cmin[1] + cell_y, cmin[2] + cell_xz];
        let pts = buckets.remove(&(gx, gy, gz)).unwrap_or_default();
        let (viewpoints, single_pocket) = select_cell_viewpoints(&pts, cmin, cmax, max_vps, &bvh);
        jobs.push(CellJob {
            cmin,
            cmax,
            viewpoints,
            single_pocket,
        });
    }

    let tri_meta: Vec<TriProbeMeta> = tris.iter().map(build_tri_meta).collect();
    let active_cells = jobs.len();
    let row_words = tris.len().div_ceil(64);
    let mut bitsets = vec![0u64; active_cells * row_words];

    if active_cells > 0 && row_words > 0 {
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(active_cells);
        let chunk_cells = active_cells.div_ceil(threads);
        let rays_per_vp = cfg.rays_per_viewpoint.max(64);
        let local_margin = cfg.local_margin.max(0.0);
        let bvh_ref = &bvh;
        let meta_ref = tri_meta.as_slice();

        std::thread::scope(|s| {
            for (job_chunk, bits_chunk) in jobs
                .chunks(chunk_cells)
                .zip(bitsets.chunks_mut(chunk_cells * row_words))
            {
                s.spawn(move || {
                    for (job, row) in job_chunk.iter().zip(bits_chunk.chunks_mut(row_words)) {
                        bake_single_cell(job, row, bvh_ref, meta_ref, rays_per_vp, local_margin);
                    }
                });
            }
        });

        dilate_visible_neighbors(
            &jobs,
            &cell_to_row,
            [dx, dy, dz],
            row_words,
            &bvh,
            &mut bitsets,
        );
        close_coplanar_and_sky(tris, active_cells, row_words, &mut bitsets);
    }

    PvsData {
        origin,
        cell_size_xz: cell_xz,
        cell_size_y: cell_y,
        dims: [dx as u32, dy as u32, dz as u32],
        tri_count: tris.len() as u32,
        row_words,
        active_cells: active_cells as u32,
        cell_to_row,
        bitsets,
    }
}

struct CellJob {
    cmin: [f32; 3],
    cmax: [f32; 3],
    viewpoints: Vec<[f32; 3]>,
    single_pocket: bool,
}

struct TriProbeMeta {
    p0: [f32; 3],
    normal: [f32; 3],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    probes: [[f32; 3]; 7],
    probe_count: usize,
}

fn build_tri_meta(tri: &PvsTriInput) -> TriProbeMeta {
    let [a, b, c] = tri.p;
    let aabb_min = [
        a[0].min(b[0]).min(c[0]),
        a[1].min(b[1]).min(c[1]),
        a[2].min(b[2]).min(c[2]),
    ];
    let aabb_max = [
        a[0].max(b[0]).max(c[0]),
        a[1].max(b[1]).max(c[1]),
        a[2].max(b[2]).max(c[2]),
    ];
    let centroid = [
        (a[0] + b[0] + c[0]) * (1.0 / 3.0),
        (a[1] + b[1] + c[1]) * (1.0 / 3.0),
        (a[2] + b[2] + c[2]) * (1.0 / 3.0),
    ];
    let lift = |p: [f32; 3]| -> [f32; 3] {
        [
            p[0] + tri.normal[0] * 0.02,
            p[1] + tri.normal[1] * 0.02,
            p[2] + tri.normal[2] * 0.02,
        ]
    };

    let mut probes = [lift(centroid); 7];
    let e0 = sub3(b, a);
    let e1 = sub3(c, b);
    let e2 = sub3(a, c);
    let max_e2 = dot3(e0, e0).max(dot3(e1, e1)).max(dot3(e2, e2));
    let mut probe_count = 1usize;
    if tri.is_sky || max_e2 > 0.36 {
        for (k, &v) in tri.p.iter().enumerate() {
            probes[1 + k] = lift(lerp3(v, centroid, 0.08));
        }
        probe_count = 4;
    }
    if tri.is_sky || max_e2 > 3.24 {
        let mids = [lerp3(a, b, 0.5), lerp3(b, c, 0.5), lerp3(c, a, 0.5)];
        for (k, m) in mids.into_iter().enumerate() {
            probes[4 + k] = lift(lerp3(m, centroid, 0.06));
        }
        probe_count = 7;
    };

    TriProbeMeta {
        p0: a,
        normal: tri.normal,
        aabb_min,
        aabb_max,
        probes,
        probe_count,
    }
}

fn collect_walkable_points(
    tris: &[PvsTriInput],
    extra_seeds: &[[f32; 3]],
    bvh: &PvsBvh,
) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(extra_seeds.len() + tris.len());
    out.extend_from_slice(extra_seeds);

    for tri in tris {
        if tri.is_sky || tri.normal[1] < 0.55 {
            continue;
        }
        let [a, b, c] = tri.p;
        let centroid = [
            (a[0] + b[0] + c[0]) * (1.0 / 3.0),
            (a[1] + b[1] + c[1]) * (1.0 / 3.0),
            (a[2] + b[2] + c[2]) * (1.0 / 3.0),
        ];

        let e0 = sub3(b, a);
        let e1 = sub3(c, b);
        let e2 = sub3(a, c);
        let max_edge = dot3(e0, e0).max(dot3(e1, e1)).max(dot3(e2, e2)).sqrt();
        let n = ((max_edge / 1.2).ceil() as usize).clamp(1, 8);
        let inv_n = 1.0 / n as f32;
        let mut samples = Vec::with_capacity(1 + (n + 1) * (n + 2) / 2);
        samples.push(centroid);
        for i in 0..=n {
            for j in 0..=(n - i) {
                let w0 = i as f32 * inv_n;
                let w1 = j as f32 * inv_n;
                let w2 = 1.0 - w0 - w1;
                let raw = [
                    a[0] * w0 + b[0] * w1 + c[0] * w2,
                    a[1] * w0 + b[1] * w1 + c[1] * w2,
                    a[2] * w0 + b[2] * w1 + c[2] * w2,
                ];
                samples.push(lerp3(raw, centroid, 0.06));
            }
        }

        for p in samples {
            let start = [p[0], p[1] + 0.05, p[2]];
            let ceil_h = bvh
                .closest_hit_front(start, [0.0, 1.0, 0.0], 1e-4, 3.5)
                .map(|(t, _)| t)
                .unwrap_or(3.5);
            let mut added = false;
            for h in [0.45f32, 1.25, 2.05, 2.85] {
                if h + 0.15 < ceil_h {
                    out.push([p[0], p[1] + h, p[2]]);
                    added = true;
                }
            }
            if !added && ceil_h > 0.30 {
                out.push([p[0], p[1] + ceil_h * 0.5, p[2]]);
            }
        }
    }
    out
}

/// Clusters walkable samples inside a cell into a 3x2x3 sub-grid and guarantees at least one
/// viewpoint in every LOS-disconnected pocket (preventing culling when a thin wall bisects a cell).
fn select_cell_viewpoints(
    pts: &[[f32; 3]],
    cmin: [f32; 3],
    cmax: [f32; 3],
    max_vps: usize,
    bvh: &PvsBvh,
) -> (Vec<[f32; 3]>, bool) {
    if pts.is_empty() {
        return (Vec::new(), true);
    }

    let inv_x = 3.0 / (cmax[0] - cmin[0]).max(1e-4);
    let inv_y = 2.0 / (cmax[1] - cmin[1]).max(1e-4);
    let inv_z = 3.0 / (cmax[2] - cmin[2]).max(1e-4);
    let mut sub_best: [Option<([f32; 3], f32)>; 18] = [None; 18];

    for &p in pts {
        let sx = (((p[0] - cmin[0]) * inv_x).floor() as isize).clamp(0, 2) as usize;
        let sy = (((p[1] - cmin[1]) * inv_y).floor() as isize).clamp(0, 1) as usize;
        let sz = (((p[2] - cmin[2]) * inv_z).floor() as isize).clamp(0, 2) as usize;
        let slot = (sy * 3 + sz) * 3 + sx;
        let sc = [
            cmin[0] + (sx as f32 + 0.5) / inv_x,
            cmin[1] + (sy as f32 + 0.5) / inv_y,
            cmin[2] + (sz as f32 + 0.5) / inv_z,
        ];
        let d = sub3(p, sc);
        let d2 = dot3(d, d);
        if sub_best[slot].is_none_or(|(_, best_d2)| d2 < best_d2) {
            sub_best[slot] = Some((p, d2));
        }
    }

    let mut cands: Vec<[f32; 3]> = sub_best.into_iter().flatten().map(|(p, _)| p).collect();

    // If only one sample landed in this cell, probe unobstructed horizontal offsets inside the cell.
    if cands.len() == 1 {
        let base = cands[0];
        let step = ((cmax[0] - cmin[0]) * 0.35).min(0.95);
        for dir in [
            [1.0f32, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            let max_t = bvh
                .closest_hit_front(base, dir, 1e-4, step + 0.15)
                .map(|(t, _)| (t - 0.15).max(0.0))
                .unwrap_or(step);
            if max_t > 0.25 {
                let p = [
                    (base[0] + dir[0] * max_t).clamp(cmin[0] + 0.05, cmax[0] - 0.05),
                    base[1],
                    (base[2] + dir[2] * max_t).clamp(cmin[2] + 0.05, cmax[2] - 0.05),
                ];
                cands.push(p);
            }
        }
    }

    // Connected components by mutual front-face line of sight.
    let n = cands.len();
    let mut comp = vec![usize::MAX; n];
    let mut comp_count = 0usize;
    let mut queue = Vec::with_capacity(n);

    for start in 0..n {
        if comp[start] != usize::MAX {
            continue;
        }
        let cid = comp_count;
        comp_count += 1;
        comp[start] = cid;
        queue.clear();
        queue.push(start);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for v in 0..n {
                if comp[v] == usize::MAX && mutual_los(bvh, cands[u], cands[v]) {
                    comp[v] = cid;
                    queue.push(v);
                }
            }
        }
    }

    let mut chosen = Vec::with_capacity(max_vps.max(comp_count));
    let mut used = vec![false; n];

    // 1) Guarantee at least one viewpoint per disconnected pocket.
    for cid in 0..comp_count {
        if let Some(idx) = (0..n).find(|&i| comp[i] == cid) {
            chosen.push(cands[idx]);
            used[idx] = true;
        }
    }

    // 2) Fill remaining slots via farthest-point sampling across cell volume.
    while chosen.len() < max_vps {
        let mut best_idx = None;
        let mut best_min_d2 = -1.0f32;
        for i in 0..n {
            if used[i] {
                continue;
            }
            let min_d2 = chosen
                .iter()
                .map(|&q| {
                    let d = sub3(cands[i], q);
                    dot3(d, d)
                })
                .fold(f32::INFINITY, f32::min);
            if min_d2 > best_min_d2 {
                best_min_d2 = min_d2;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        used[idx] = true;
        chosen.push(cands[idx]);
    }

    (chosen, comp_count <= 1)
}

fn mutual_los(bvh: &PvsBvh, a: [f32; 3], b: [f32; 3]) -> bool {
    let d = sub3(b, a);
    let dist2 = dot3(d, d);
    if dist2 <= 1e-6 {
        return true;
    }
    let dist = dist2.sqrt();
    let inv = 1.0 / dist;
    let dir_ab = [d[0] * inv, d[1] * inv, d[2] * inv];
    let dir_ba = [-dir_ab[0], -dir_ab[1], -dir_ab[2]];
    let t_max = (dist - 0.01).max(1e-4);
    !bvh.any_hit_front(a, dir_ab, 1e-4, t_max) && !bvh.any_hit_front(b, dir_ba, 1e-4, t_max)
}

#[inline(always)]
fn set_bit(row: &mut [u64], tri_idx: usize) {
    row[tri_idx >> 6] |= 1u64 << (tri_idx & 63);
}

#[inline(always)]
fn get_bit(row: &[u64], tri_idx: usize) -> bool {
    ((row[tri_idx >> 6] >> (tri_idx & 63)) & 1) != 0
}

fn bake_single_cell(
    job: &CellJob,
    row: &mut [u64],
    bvh: &PvsBvh,
    tri_meta: &[TriProbeMeta],
    rays_per_vp: usize,
    local_margin: f32,
) {
    let exp_min = [
        job.cmin[0] - local_margin,
        job.cmin[1] - local_margin,
        job.cmin[2] - local_margin,
    ];
    let exp_max = [
        job.cmax[0] + local_margin,
        job.cmax[1] + local_margin,
        job.cmax[2] + local_margin,
    ];

    // Step 1: Unconditionally mark triangles intersecting the expanded cell AABB.
    for (tri_idx, meta) in tri_meta.iter().enumerate() {
        if meta.aabb_max[0] >= exp_min[0]
            && meta.aabb_min[0] <= exp_max[0]
            && meta.aabb_max[1] >= exp_min[1]
            && meta.aabb_min[1] <= exp_max[1]
            && meta.aabb_max[2] >= exp_min[2]
            && meta.aabb_min[2] <= exp_max[2]
        {
            set_bit(row, tri_idx);
        }
    }

    // Step 2: Omnidirectional Fibonacci-sphere ray spray from each active viewpoint.
    const GOLDEN_ANGLE: f32 = 2.399_963_2; // pi * (3 - sqrt(5))
    let inv_n = 1.0 / rays_per_vp as f32;
    for (vp_idx, &vp) in job.viewpoints.iter().enumerate() {
        let phase = (vp_idx as f32) * GOLDEN_ANGLE;
        for r in 0..rays_per_vp {
            let y = 1.0 - 2.0 * ((r as f32 + 0.5) * inv_n);
            let rad = (1.0 - y * y).max(0.0).sqrt();
            let theta = GOLDEN_ANGLE * r as f32 + phase;
            let dir = [rad * theta.cos(), y, rad * theta.sin()];
            bvh.trace_visibility_ray(vp, dir, 1e-4, 1e6, row);
        }
    }

    // Step 3: Direct centroid/vertex visibility probes for unmarked front-facing triangles.
    for (tri_idx, meta) in tri_meta.iter().enumerate() {
        if get_bit(row, tri_idx) {
            continue;
        }
        let p_far = [
            if meta.normal[0] >= 0.0 {
                job.cmax[0]
            } else {
                job.cmin[0]
            },
            if meta.normal[1] >= 0.0 {
                job.cmax[1]
            } else {
                job.cmin[1]
            },
            if meta.normal[2] >= 0.0 {
                job.cmax[2]
            } else {
                job.cmin[2]
            },
        ];
        if dot3(meta.normal, sub3(p_far, meta.p0)) <= 0.0 {
            continue;
        }

        'vp_loop: for &vp in &job.viewpoints {
            if dot3(meta.normal, sub3(vp, meta.p0)) <= 0.0 {
                continue;
            }
            for &target in &meta.probes[..meta.probe_count] {
                let d = sub3(target, vp);
                let dist2 = dot3(d, d);
                if dist2 <= 1e-4 {
                    set_bit(row, tri_idx);
                    break 'vp_loop;
                }
                let dist = dist2.sqrt();
                let inv = 1.0 / dist;
                let dir = [d[0] * inv, d[1] * inv, d[2] * inv];
                let t_max = (dist - 0.03).max(1e-4);
                if !bvh.any_hit_front(vp, dir, 1e-4, t_max) {
                    set_bit(row, tri_idx);
                    break 'vp_loop;
                }
            }
        }
    }
}

/// Merges visibility between immediate 3D neighbor cells only when at least one pair of
/// viewpoints shares unobstructed mutual line of sight (covers cell borders without wall leaks).
fn dilate_visible_neighbors(
    jobs: &[CellJob],
    cell_to_row: &[u32],
    dims: [usize; 3],
    row_words: usize,
    bvh: &PvsBvh,
    bitsets: &mut [u64],
) {
    let [dx, dy, dz] = dims;
    let orig = bitsets.to_vec();
    let flat = |x: usize, y: usize, z: usize| (y * dz + z) * dx + x;

    for gy in 0..dy {
        let ny0 = gy.saturating_sub(1);
        let ny1 = (gy + 1).min(dy - 1);
        for gz in 0..dz {
            let nz0 = gz.saturating_sub(1);
            let nz1 = (gz + 1).min(dz - 1);
            for gx in 0..dx {
                let row_a = cell_to_row[flat(gx, gy, gz)];
                if row_a == PVS_EMPTY_CELL {
                    continue;
                }
                let nx0 = gx.saturating_sub(1);
                let nx1 = (gx + 1).min(dx - 1);
                let a = row_a as usize;

                for ny in ny0..=ny1 {
                    for nz in nz0..=nz1 {
                        for nx in nx0..=nx1 {
                            let row_b = cell_to_row[flat(nx, ny, nz)];
                            if row_b == PVS_EMPTY_CELL || row_b <= row_a {
                                continue;
                            }
                            let b = row_b as usize;
                            if cells_have_mutual_los(bvh, &jobs[a].viewpoints, &jobs[b].viewpoints)
                            {
                                let off_a = a * row_words;
                                let off_b = b * row_words;
                                if jobs[b].single_pocket {
                                    for (dst, &src) in bitsets[off_a..off_a + row_words]
                                        .iter_mut()
                                        .zip(&orig[off_b..off_b + row_words])
                                    {
                                        *dst |= src;
                                    }
                                }
                                if jobs[a].single_pocket {
                                    for (dst, &src) in bitsets[off_b..off_b + row_words]
                                        .iter_mut()
                                        .zip(&orig[off_a..off_a + row_words])
                                    {
                                        *dst |= src;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn cells_have_mutual_los(bvh: &PvsBvh, vps_a: &[[f32; 3]], vps_b: &[[f32; 3]]) -> bool {
    for &va in vps_a {
        for &vb in vps_b {
            if mutual_los(bvh, va, vb) {
                return true;
            }
        }
    }
    false
}

/// Closes 1-ring coplanar neighbors (split quads / slivers on the same plane without turning
/// corners) and marks all sky triangles visible in any cell that already sees at least one.
fn close_coplanar_and_sky(
    tris: &[PvsTriInput],
    active_cells: usize,
    row_words: usize,
    bitsets: &mut [u64],
) {
    let mut vert_to_tris: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (tri_idx, tri) in tris.iter().enumerate() {
        for p in tri.p {
            let key = [
                (p[0] * 500.0).round() as i32,
                (p[1] * 500.0).round() as i32,
                (p[2] * 500.0).round() as i32,
            ];
            vert_to_tris.entry(key).or_default().push(tri_idx);
        }
    }

    let mut coplanar_adj: Vec<Vec<usize>> = vec![Vec::new(); tris.len()];
    for group in vert_to_tris.values() {
        if group.len() < 2 {
            continue;
        }
        for (idx_a, &a) in group.iter().enumerate() {
            let na = tris[a].normal;
            for &b in &group[idx_a + 1..] {
                if a == b {
                    continue;
                }
                if dot3(na, tris[b].normal) > 0.985 {
                    coplanar_adj[a].push(b);
                    coplanar_adj[b].push(a);
                }
            }
        }
    }
    for adj in &mut coplanar_adj {
        adj.sort_unstable();
        adj.dedup();
    }

    let sky_tris: Vec<usize> = tris
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.is_sky.then_some(i))
        .collect();

    let prev = bitsets.to_vec();
    for row_idx in 0..active_cells {
        let off = row_idx * row_words;
        let src_row = &prev[off..off + row_words];
        let dst_row = &mut bitsets[off..off + row_words];

        for (word_idx, &word_val) in src_row.iter().enumerate() {
            let mut bits = word_val;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let tri_idx = (word_idx << 6) + bit;
                if tri_idx >= tris.len() {
                    break;
                }
                for &nbr in &coplanar_adj[tri_idx] {
                    set_bit(dst_row, nbr);
                }
            }
        }

        if !sky_tris.is_empty() && sky_tris.iter().any(|&i| get_bit(dst_row, i)) {
            for &sky_idx in &sky_tris {
                set_bit(dst_row, sky_idx);
            }
        }
    }
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let inv = 1.0 - t;
    [
        a[0] * inv + b[0] * t,
        a[1] * inv + b[1] * t,
        a[2] * inv + b[2] * t,
    ]
}

// --- Lightweight indexed BVH with front-face-only Möller-Trumbore intersection ---

#[derive(Clone, Copy)]
struct BvhTri {
    p0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
    centroid: [f32; 3],
    tri_idx: u32,
    is_occluder: bool,
}

struct BvhNode {
    bmin: [f32; 3],
    bmax: [f32; 3],
    /// When `count > 0`, `first_or_left` is the start index in `tris`.
    /// When `count == 0`, `first_or_left` is the left child node index (`right = left + 1`).
    first_or_left: u32,
    count: u32,
}

struct PvsBvh {
    nodes: Vec<BvhNode>,
    tris: Vec<BvhTri>,
}

impl PvsBvh {
    fn build(input: &[PvsTriInput]) -> Self {
        let mut tris: Vec<BvhTri> = input
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let [p0, p1, p2] = t.p;
                let bmin = [
                    p0[0].min(p1[0]).min(p2[0]),
                    p0[1].min(p1[1]).min(p2[1]),
                    p0[2].min(p1[2]).min(p2[2]),
                ];
                let bmax = [
                    p0[0].max(p1[0]).max(p2[0]),
                    p0[1].max(p1[1]).max(p2[1]),
                    p0[2].max(p1[2]).max(p2[2]),
                ];
                BvhTri {
                    p0,
                    e1: sub3(p1, p0),
                    e2: sub3(p2, p0),
                    bmin,
                    bmax,
                    centroid: [
                        (bmin[0] + bmax[0]) * 0.5,
                        (bmin[1] + bmax[1]) * 0.5,
                        (bmin[2] + bmax[2]) * 0.5,
                    ],
                    tri_idx: i as u32,
                    is_occluder: t.is_occluder,
                }
            })
            .collect();

        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris,
            };
        }

        let tri_count = tris.len();
        let mut nodes = Vec::with_capacity(tri_count * 2);
        nodes.push(BvhNode {
            bmin: [0.0; 3],
            bmax: [0.0; 3],
            first_or_left: 0,
            count: tri_count as u32,
        });
        Self::build_node(&mut nodes, &mut tris, 0, 0, tri_count, 0);
        Self { nodes, tris }
    }

    fn build_node(
        nodes: &mut Vec<BvhNode>,
        tris: &mut [BvhTri],
        node_idx: usize,
        start: usize,
        end: usize,
        depth: usize,
    ) {
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        let mut cmin = [f32::INFINITY; 3];
        let mut cmax = [f32::NEG_INFINITY; 3];
        for t in &tris[start..end] {
            for i in 0..3 {
                bmin[i] = bmin[i].min(t.bmin[i]);
                bmax[i] = bmax[i].max(t.bmax[i]);
                cmin[i] = cmin[i].min(t.centroid[i]);
                cmax[i] = cmax[i].max(t.centroid[i]);
            }
        }
        nodes[node_idx].bmin = bmin;
        nodes[node_idx].bmax = bmax;

        let count = end - start;
        if count <= 4 || depth >= 56 {
            nodes[node_idx].first_or_left = start as u32;
            nodes[node_idx].count = count as u32;
            return;
        }

        let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };

        let mid = if ext[axis] > 1e-6 {
            let split = (cmin[axis] + cmax[axis]) * 0.5;
            let mut i = start;
            let mut j = end;
            while i < j {
                if tris[i].centroid[axis] < split {
                    i += 1;
                } else {
                    j -= 1;
                    tris.swap(i, j);
                }
            }
            if i == start || i == end {
                start + count / 2
            } else {
                i
            }
        } else {
            start + count / 2
        };

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            bmin: [0.0; 3],
            bmax: [0.0; 3],
            first_or_left: 0,
            count: 0,
        });
        nodes.push(BvhNode {
            bmin: [0.0; 3],
            bmax: [0.0; 3],
            first_or_left: 0,
            count: 0,
        });
        nodes[node_idx].first_or_left = left_idx as u32;
        nodes[node_idx].count = 0;

        Self::build_node(nodes, tris, left_idx, start, mid, depth + 1);
        Self::build_node(nodes, tris, left_idx + 1, mid, end, depth + 1);
    }

    #[inline]
    fn closest_hit_front(
        &self,
        orig: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<(f32, u32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = safe_inv_dir(dir);
        let mut best_t = t_max;
        let mut best_tri = u32::MAX;
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        ray_aabb_hit(
            orig,
            inv_dir,
            self.nodes[0].bmin,
            self.nodes[0].bmax,
            t_min,
            best_t,
        )?;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if node.count > 0 {
                let start = node.first_or_left as usize;
                let end = start + node.count as usize;
                for t in &self.tris[start..end] {
                    if t.is_occluder
                        && let Some(hit_t) = ray_tri_front(orig, dir, t, t_min, best_t)
                    {
                        best_t = hit_t;
                        best_tri = t.tri_idx;
                    }
                }
            } else {
                let left = node.first_or_left as usize;
                let right = left + 1;
                let hl = ray_aabb_hit(
                    orig,
                    inv_dir,
                    self.nodes[left].bmin,
                    self.nodes[left].bmax,
                    t_min,
                    best_t,
                );
                let hr = ray_aabb_hit(
                    orig,
                    inv_dir,
                    self.nodes[right].bmin,
                    self.nodes[right].bmax,
                    t_min,
                    best_t,
                );
                match (hl, hr) {
                    (Some(tl), Some(tr)) => {
                        // Push farther child first so nearer child is visited first.
                        if tl <= tr {
                            stack[sp] = right;
                            stack[sp + 1] = left;
                        } else {
                            stack[sp] = left;
                            stack[sp + 1] = right;
                        }
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = left;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = right;
                        sp += 1;
                    }
                    (None, None) => {}
                }
            }
        }

        if best_tri != u32::MAX {
            Some((best_t, best_tri))
        } else {
            None
        }
    }

    /// Traces a visibility ray: stops at the closest solid occluder and also marks any
    /// non-occluder (masked/translucent/additive) triangles intersected in front of it.
    #[inline]
    fn trace_visibility_ray(
        &self,
        orig: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        t_max: f32,
        row: &mut [u64],
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let inv_dir = safe_inv_dir(dir);
        let mut best_t = t_max;
        let mut best_tri = u32::MAX;
        let mut passthrough = [(0.0f32, 0u32); 16];
        let mut pt_count = 0usize;
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        if ray_aabb_hit(
            orig,
            inv_dir,
            self.nodes[0].bmin,
            self.nodes[0].bmax,
            t_min,
            best_t,
        )
        .is_none()
        {
            return;
        }
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if node.count > 0 {
                let start = node.first_or_left as usize;
                let end = start + node.count as usize;
                for t in &self.tris[start..end] {
                    if let Some(hit_t) = ray_tri_front(orig, dir, t, t_min, best_t) {
                        if t.is_occluder {
                            best_t = hit_t;
                            best_tri = t.tri_idx;
                        } else if pt_count < passthrough.len() {
                            passthrough[pt_count] = (hit_t, t.tri_idx);
                            pt_count += 1;
                        }
                    }
                }
            } else {
                let left = node.first_or_left as usize;
                let right = left + 1;
                let hl = ray_aabb_hit(
                    orig,
                    inv_dir,
                    self.nodes[left].bmin,
                    self.nodes[left].bmax,
                    t_min,
                    best_t,
                );
                let hr = ray_aabb_hit(
                    orig,
                    inv_dir,
                    self.nodes[right].bmin,
                    self.nodes[right].bmax,
                    t_min,
                    best_t,
                );
                match (hl, hr) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            stack[sp] = right;
                            stack[sp + 1] = left;
                        } else {
                            stack[sp] = left;
                            stack[sp + 1] = right;
                        }
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = left;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = right;
                        sp += 1;
                    }
                    (None, None) => {}
                }
            }
        }

        if best_tri != u32::MAX {
            set_bit(row, best_tri as usize);
        }
        for &(ht, tidx) in &passthrough[..pt_count] {
            if ht <= best_t {
                set_bit(row, tidx as usize);
            }
        }
    }

    #[inline]
    fn any_hit_front(&self, orig: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_dir = safe_inv_dir(dir);
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        if ray_aabb_hit(
            orig,
            inv_dir,
            self.nodes[0].bmin,
            self.nodes[0].bmax,
            t_min,
            t_max,
        )
        .is_none()
        {
            return false;
        }
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if node.count > 0 {
                let start = node.first_or_left as usize;
                let end = start + node.count as usize;
                for t in &self.tris[start..end] {
                    if t.is_occluder
                        && ray_tri_front(orig, dir, t, t_min, t_max).is_some()
                    {
                        return true;
                    }
                }
            } else {
                let left = node.first_or_left as usize;
                let right = left + 1;
                if ray_aabb_hit(
                    orig,
                    inv_dir,
                    self.nodes[left].bmin,
                    self.nodes[left].bmax,
                    t_min,
                    t_max,
                )
                .is_some()
                {
                    stack[sp] = left;
                    sp += 1;
                }
                if ray_aabb_hit(
                    orig,
                    inv_dir,
                    self.nodes[right].bmin,
                    self.nodes[right].bmax,
                    t_min,
                    t_max,
                )
                .is_some()
                {
                    stack[sp] = right;
                    sp += 1;
                }
            }
        }
        false
    }
}

#[inline(always)]
fn safe_inv_dir(dir: [f32; 3]) -> [f32; 3] {
    [
        if dir[0].abs() > 1e-12 {
            1.0 / dir[0]
        } else {
            1e12_f32.copysign(dir[0])
        },
        if dir[1].abs() > 1e-12 {
            1.0 / dir[1]
        } else {
            1e12_f32.copysign(dir[1])
        },
        if dir[2].abs() > 1e-12 {
            1.0 / dir[2]
        } else {
            1e12_f32.copysign(dir[2])
        },
    ]
}

#[inline(always)]
fn ray_aabb_hit(
    orig: [f32; 3],
    inv_dir: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let tx0 = (bmin[0] - orig[0]) * inv_dir[0];
    let tx1 = (bmax[0] - orig[0]) * inv_dir[0];
    let mut t0 = t_min.max(tx0.min(tx1));
    let mut t1 = t_max.min(tx0.max(tx1));

    let ty0 = (bmin[1] - orig[1]) * inv_dir[1];
    let ty1 = (bmax[1] - orig[1]) * inv_dir[1];
    t0 = t0.max(ty0.min(ty1));
    t1 = t1.min(ty0.max(ty1));

    let tz0 = (bmin[2] - orig[2]) * inv_dir[2];
    let tz1 = (bmax[2] - orig[2]) * inv_dir[2];
    t0 = t0.max(tz0.min(tz1));
    t1 = t1.min(tz0.max(tz1));

    if t1 >= t0 { Some(t0) } else { None }
}

/// Front-face-only Möller-Trumbore intersection (`det > 0` matches CCW front faces in `raster.rs`).
#[inline(always)]
fn ray_tri_front(
    orig: [f32; 3],
    dir: [f32; 3],
    tri: &BvhTri,
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let h = cross3(dir, tri.e2);
    let det = dot3(tri.e1, h);
    if det <= 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = sub3(orig, tri.p0);
    let u = dot3(s, h) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross3(s, tri.e1);
    let v = dot3(dir, q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot3(tri.e2, q) * inv_det;
    if t >= t_min && t <= t_max {
        Some(t)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_quad(out: &mut Vec<PvsTriInput>, a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) {
        let e1 = sub3(b, a);
        let e2 = sub3(c, a);
        let n = cross3(e1, e2);
        let len = dot3(n, n).sqrt().max(1e-6);
        let normal = [n[0] / len, n[1] / len, n[2] / len];
        out.push(PvsTriInput {
            p: [a, b, c],
            normal,
            is_sky: false,
            is_occluder: true,
        });
        out.push(PvsTriInput {
            p: [a, c, d],
            normal,
            is_sky: false,
            is_occluder: true,
        });
    }

    fn push_closed_room(
        out: &mut Vec<PvsTriInput>,
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        z0: f32,
        z1: f32,
    ) {
        // Floor (+Y)
        push_quad(out, [x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]);
        // Ceiling (-Y)
        push_quad(out, [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]);
        // North (-Z, normal +Z)
        push_quad(out, [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]);
        // South (+Z, normal -Z)
        push_quad(out, [x1, y0, z1], [x0, y0, z1], [x0, y1, z1], [x1, y1, z1]);
        // West (-X, normal +X)
        push_quad(out, [x0, y0, z1], [x0, y0, z0], [x0, y1, z0], [x0, y1, z1]);
        // East (+X, normal -X)
        push_quad(out, [x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]);
    }

    #[test]
    fn separated_rooms_cull_each_other_completely() {
        let mut tris = Vec::new();
        // Room A at x in [0, 6], Room B at x in [12, 18] (no connecting portal).
        push_closed_room(&mut tris, 0.0, 6.0, 0.0, 4.0, 0.0, 6.0);
        let room_a_end = tris.len();
        push_closed_room(&mut tris, 12.0, 18.0, 0.0, 4.0, 0.0, 6.0);

        let pvs = bake_pvs(
            &tris,
            &[[3.0, 1.5, 3.0], [15.0, 1.5, 3.0]],
            PvsConfig::default(),
        );
        pvs.validate().unwrap();

        let row_a = pvs.row_for_pos([3.0, 1.5, 3.0]).expect("room A cell");
        let row_b = pvs.row_for_pos([15.0, 1.5, 3.0]).expect("room B cell");

        // Room A sees all of Room A and zero triangles of Room B.
        for i in 0..room_a_end {
            assert!(
                PvsData::is_tri_visible(row_a, i),
                "room A missing own tri {i}"
            );
            assert!(!PvsData::is_tri_visible(row_b, i), "room B leaked tri {i}");
        }
        for i in room_a_end..tris.len() {
            assert!(!PvsData::is_tri_visible(row_a, i), "room A leaked tri {i}");
            assert!(
                PvsData::is_tri_visible(row_b, i),
                "room B missing own tri {i}"
            );
        }
    }

    #[test]
    fn doorway_exposes_large_back_wall_even_when_corners_are_occluded() {
        let mut tris = Vec::new();
        // Long hall x in [0, 12], z in [-6, 6] split at x = 6 by a wall with a narrow 1.2 m doorway.
        push_quad(
            &mut tris,
            [0.0, 0.0, -6.0],
            [0.0, 0.0, 6.0],
            [12.0, 0.0, 6.0],
            [12.0, 0.0, -6.0],
        );
        // Left & right divider panels at x = 6 leaving z in [-0.6, 0.6] open.
        push_quad(
            &mut tris,
            [6.0, 0.0, -6.0],
            [6.0, 0.0, -0.6],
            [6.0, 4.0, -0.6],
            [6.0, 4.0, -6.0],
        );
        push_quad(
            &mut tris,
            [6.0, 0.0, 0.6],
            [6.0, 0.0, 6.0],
            [6.0, 4.0, 6.0],
            [6.0, 4.0, 0.6],
        );
        // Huge 12 m back wall at x = 12 facing -X: its corners are completely behind the divider.
        let back_wall_start = tris.len();
        push_quad(
            &mut tris,
            [12.0, 0.0, -6.0],
            [12.0, 0.0, 6.0],
            [12.0, 4.0, 6.0],
            [12.0, 4.0, -6.0],
        );

        let pvs = bake_pvs(&tris, &[[2.0, 1.5, 0.0]], PvsConfig::default());
        let row = pvs.row_for_pos([2.0, 1.5, 0.0]).expect("front cell");
        let sees_back = (back_wall_start..tris.len()).any(|i| PvsData::is_tri_visible(row, i));
        assert!(
            sees_back,
            "back wall strip visible through doorway must be in PVS"
        );
    }

    #[test]
    fn thin_wall_bisecting_single_cell_keeps_both_sides_visible() {
        let mut tris = Vec::new();
        // Two rooms separated by a 0.2 m wall right at x = 4.9..5.1 so a 4 m cell straddles both.
        push_closed_room(&mut tris, 0.0, 4.9, 0.0, 3.5, 0.0, 5.0);
        let split = tris.len();
        push_closed_room(&mut tris, 5.1, 10.0, 0.0, 3.5, 0.0, 5.0);

        let cfg = PvsConfig {
            cell_size_xz: 4.0,
            cell_size_y: 4.0,
            local_margin: 0.0,
            ..PvsConfig::default()
        };
        let pvs = bake_pvs(&tris, &[[4.2, 1.5, 2.5], [5.8, 1.5, 2.5]], cfg);
        let row_left = pvs.row_for_pos([4.2, 1.5, 2.5]).expect("left pocket");
        let row_right = pvs.row_for_pos([5.8, 1.5, 2.5]).expect("right pocket");

        assert!(
            PvsData::is_tri_visible(row_left, 0),
            "left room floor must remain visible"
        );
        assert!(
            PvsData::is_tri_visible(row_right, split),
            "right room floor must remain visible"
        );
    }

    #[test]
    fn neighbor_dilation_does_not_leak_across_solid_wall() {
        let mut tris = Vec::new();
        // Two adjacent rooms separated by a 0.2 m solid wall (immediate grid neighbors).
        push_closed_room(&mut tris, 0.0, 3.0, 0.0, 3.5, 0.0, 3.0);
        let split = tris.len();
        push_closed_room(&mut tris, 3.2, 6.2, 0.0, 3.5, 0.0, 3.0);

        let cfg = PvsConfig {
            cell_size_xz: 3.0,
            cell_size_y: 3.5,
            local_margin: 0.0,
            ..PvsConfig::default()
        };
        let pvs = bake_pvs(&tris, &[[1.5, 1.5, 1.5], [4.7, 1.5, 1.5]], cfg);
        let row_a = pvs.row_for_pos([1.5, 1.5, 1.5]).expect("room A cell");
        let row_b = pvs.row_for_pos([4.7, 1.5, 1.5]).expect("room B cell");

        for i in 0..split {
            assert!(!PvsData::is_tri_visible(row_b, i), "room B leaked tri {i}");
        }
        for i in split..tris.len() {
            assert!(!PvsData::is_tri_visible(row_a, i), "room A leaked tri {i}");
        }
    }

    #[test]
    fn coplanar_and_sky_closure_prevent_partial_holes() {
        let tris = vec![
            // Coplanar wall quad on z = -5 (normal +Z)
            PvsTriInput {
                p: [[0.0, 0.0, -5.0], [4.0, 0.0, -5.0], [4.0, 4.0, -5.0]],
                normal: [0.0, 0.0, 1.0],
                is_sky: false,
                is_occluder: true,
            },
            PvsTriInput {
                p: [[0.0, 0.0, -5.0], [4.0, 4.0, -5.0], [0.0, 4.0, -5.0]],
                normal: [0.0, 0.0, 1.0],
                is_sky: false,
                is_occluder: true,
            },
            // Perpendicular wall sharing vertex (0, 0, -5) (normal +X)
            PvsTriInput {
                p: [[0.0, 0.0, -5.0], [0.0, 4.0, -5.0], [0.0, 4.0, 0.0]],
                normal: [1.0, 0.0, 0.0],
                is_sky: false,
                is_occluder: true,
            },
            // Two sky triangles
            PvsTriInput {
                p: [[0.0, 6.0, -5.0], [4.0, 6.0, -5.0], [4.0, 6.0, 0.0]],
                normal: [0.0, -1.0, 0.0],
                is_sky: true,
                is_occluder: true,
            },
            PvsTriInput {
                p: [[10.0, 6.0, -5.0], [14.0, 6.0, -5.0], [14.0, 6.0, 0.0]],
                normal: [0.0, -1.0, 0.0],
                is_sky: true,
                is_occluder: true,
            },
        ];

        // Row 0 sees tri #0 + sky #3; Row 1 sees only tri #0 (indoor, no sky).
        let mut bitsets = vec![0b01001, 0b00001];
        close_coplanar_and_sky(&tris, 2, 1, &mut bitsets);

        assert_eq!(
            bitsets[0], 0b11011,
            "must close coplanar quad + all sky without turning corner"
        );
        assert_eq!(
            bitsets[1], 0b00011,
            "indoor row must close coplanar quad without pulling in sky"
        );
    }
}