//! Part of the lighting runtime (see `mod.rs`).

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_point_light_lm_bake(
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
    view: (Vec3, Vec3),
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
            // Bake what the player can see first: triangles behind the camera are deferred
            // (4x distance penalty) so the lit area appears where the player is looking.
            let behind = (c - view.0).dot(view.1) < 0.0;
            let priority = if behind { d.dot(d) * 4.0 } else { d.dot(d) };
            sorted.push((priority, idx_u32));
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

pub(super) struct TriChart {
    pub(super) lx0: usize,
    pub(super) lx1: usize,
    pub(super) ly0: usize,
    pub(super) ly1: usize,
    pub(super) t_axis: [f32; 3],
    pub(super) b_axis: [f32; 3],
    pub(super) tri_p: [[f32; 3]; 3],
    pub(super) tri_uv2d: [[f32; 2]; 3],
    pub(super) centroid: [f32; 3],
    pub(super) plane_d: f32,
    pub(super) u_at_lx0: f32,
    pub(super) v_at_ly0: f32,
    pub(super) step_u: f32,
    pub(super) step_v: f32,
}

pub(super) fn reconstruct_tri_chart(
    tri: &Tri,
    n: Vec3,
    lm_w: usize,
    lm_h: usize,
) -> Option<TriChart> {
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

pub(super) fn build_point_light_samples(pos: Vec3, bvh: &Bvh) -> ([[f32; 3]; 5], usize) {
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
pub(super) struct PointLmScratch {
    /// 0 = skipped/unreachable, bits 0..2: 1 = occluded, 2 = lit; bit 2 (4): interior luxel.
    pub(super) vis: Vec<u8>,
    /// Per-luxel shadow coverage in `[0, 1]` (binary or RGSS) before the penumbra filter.
    pub(super) vis_f: Vec<f32>,
    /// Padded (2 luxels per side) coverage cache used by the penumbra filter; `NaN` = unknown.
    pub(super) pad: Vec<f32>,
    pub(super) strength: Vec<f32>,
    pub(super) ray_orig: Vec<[f32; 3]>,
}

/// Returns `(dist_sq_to_tri, min_edge_dist_sq, clamped_barycentrics)` in 2D chart space.
#[inline]
pub(super) fn tri_uv2d_closest(p: [f32; 2], tri: [[f32; 2]; 3]) -> (f32, f32, [f32; 3]) {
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

/// Binary shadow coverage of a luxel position outside a chart box (planar extension of the
/// triangle), used only to feed the penumbra filter across triangle borders.
/// Returns `NaN` when the position is not usable (out of range, back-facing, wall-adjacent).
#[allow(clippy::too_many_arguments)]
fn ring_coverage(
    chart: &TriChart,
    nv: [f32; 3],
    u: f32,
    v: f32,
    light_pos: [f32; 3],
    light_range_sq: f32,
    bvh: &Bvh,
    sample0: [f32; 3],
) -> f32 {
    let pe = [
        chart.t_axis[0] * u + chart.b_axis[0] * v + nv[0] * chart.plane_d,
        chart.t_axis[1] * u + chart.b_axis[1] * v + nv[1] * chart.plane_d,
        chart.t_axis[2] * u + chart.b_axis[2] * v + nv[2] * chart.plane_d,
    ];
    let to_l = [
        light_pos[0] - pe[0],
        light_pos[1] - pe[1],
        light_pos[2] - pe[2],
    ];
    let d2 = to_l[0] * to_l[0] + to_l[1] * to_l[1] + to_l[2] * to_l[2];
    if d2 >= light_range_sq || nv[0] * to_l[0] + nv[1] * to_l[1] + nv[2] * to_l[2] <= 0.0 {
        return f32::NAN;
    }
    let ro = [
        pe[0] + nv[0] * 0.02,
        pe[1] + nv[1] * 0.02,
        pe[2] + nv[2] * 0.02,
    ];
    if bvh.has_line_of_sight(ro, sample0) {
        return 1.0;
    }
    let dir = [sample0[0] - ro[0], sample0[1] - ro[1], sample0[2] - ro[2]];
    let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if len_sq <= EXTRAP_WALL_DIST * EXTRAP_WALL_DIST {
        return f32::NAN;
    }
    let t_wall = EXTRAP_WALL_DIST / len_sq.sqrt();
    if bvh.any_hit(ro, dir, 1e-4, t_wall) {
        f32::NAN
    } else {
        0.0
    }
}

/// Blockers closer than this to an extended margin luxel are treated as adjacent walls, not shadows.
const EXTRAP_WALL_DIST: f32 = 0.5;

/// Zero-BVH sample position strictly inside the triangle (exact planar in interior, inset near edges/gutters).
#[inline]
pub(super) fn safe_chart_sample_pos(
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

pub(super) type PointLightLmBake = (
    Vec<(u32, [f32; 3])>,
    Vec<(usize, DoorLuxel1D)>,
    Vec<DoorLuxel>,
);

#[allow(clippy::too_many_arguments)]
pub(super) fn bake_point_light_lm_chunk(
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
pub(super) fn bake_point_light_lm_tri(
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
    scratch.vis_f.clear();
    scratch.vis_f.resize(total, 0.0);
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
            let mut sample_p = safe_chart_sample_pos(&chart, nv, u, v, dist_sq, min_edge_d2, w);
            // Margin/edge luxels: prefer the exact planar extrapolation so coplanar neighbour
            // charts sample the same continuous function (no brightness seam at shared edges).
            // Fall back to the inset in-triangle sample when the extension is occluded (corners).
            let mut extrap_lit = false;
            let mut extrap_shadow = false;
            if dist_sq > 0.0 || min_edge_d2 < 0.0009 {
                let pe = [
                    chart.t_axis[0] * u + chart.b_axis[0] * v + nv[0] * chart.plane_d,
                    chart.t_axis[1] * u + chart.b_axis[1] * v + nv[1] * chart.plane_d,
                    chart.t_axis[2] * u + chart.b_axis[2] * v + nv[2] * chart.plane_d,
                ];
                // Skip margin BVH rays when neither `pe` nor `sample_p` can pass range/strength.
                let d2_pe = (pl.pos.x - pe[0]).powi(2)
                    + (pl.pos.y - pe[1]).powi(2)
                    + (pl.pos.z - pe[2]).powi(2);
                let d2_safe = (pl.pos.x - sample_p[0]).powi(2)
                    + (pl.pos.y - sample_p[1]).powi(2)
                    + (pl.pos.z - sample_p[2]).powi(2);
                let d2_min = d2_pe.min(d2_safe);
                if d2_min >= pl_range_sq {
                    continue;
                }
                if d2_min > 1e-8 {
                    let d_min = d2_min.sqrt();
                    let lin_max = (1.0 - d_min / pl.range).clamp(0.0, 1.0);
                    let ndl_max = (plane_dist / d_min).min(1.0);
                    if pl.intensity * (lin_max * lin_max) * ndl_max <= MIN_STRENGTH {
                        continue;
                    }
                }

                let ro = [
                    pe[0] + nv[0] * 0.02,
                    pe[1] + nv[1] * 0.02,
                    pe[2] + nv[2] * 0.02,
                ];
                if bvh.has_line_of_sight(ro, samples[0]) {
                    sample_p = pe;
                    extrap_lit = true;
                } else {
                    // Blocked extension: a nearby blocker means the extension pokes into a wall
                    // (keep the inset in-triangle sample); a distant one is a real occluder, so
                    // the margin luxel must be shadowed too or the shadow edge jumps at the border.
                    let dir = [
                        samples[0][0] - ro[0],
                        samples[0][1] - ro[1],
                        samples[0][2] - ro[2],
                    ];
                    let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
                    if len_sq > EXTRAP_WALL_DIST * EXTRAP_WALL_DIST {
                        let t_wall = EXTRAP_WALL_DIST / len_sq.sqrt();
                        if !bvh.any_hit(ro, dir, 1e-4, t_wall) {
                            sample_p = pe;
                            extrap_shadow = true;
                        }
                    }
                }
            }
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
            if extrap_lit || (!extrap_shadow && bvh.has_line_of_sight(ray_orig, samples[0])) {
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

    // Pass 2a: per-luxel coverage; refine with 2x2 RGSS only on interior shadow edges.
    for dy in dy0..=dy1 {
        let v = chart.v_at_ly0 + dy as f32 * chart.step_v;
        let row = dy * cw;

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

            scratch.vis_f[cell] = vis;
        }
    }

    // Pass 2b: 5x5 tent filter on coverage so shadow edges get a smooth penumbra instead of
    // a luxel staircase. Neighbours outside the chart box are ray-tested on the planar extension
    // (only for charts that contain a shadow edge) so the filter is not truncated at triangle
    // borders; unusable neighbours reuse the centre value.
    let pw = cw + 2;
    if has_shadow_edge {
        scratch.pad.clear();
        scratch.pad.resize(pw * (ch + 2), f32::NAN);
        for dy in 0..ch {
            for dx in 0..cw {
                let c = dy * cw + dx;
                if scratch.vis[c] != 0 {
                    scratch.pad[(dy + 1) * pw + dx + 1] = scratch.vis_f[c];
                }
            }
        }
    }
    let pl_pos = [pl.pos.x, pl.pos.y, pl.pos.z];
    for dy in dy0..=dy1 {
        let row = dy * cw;
        let lm_row = (chart.ly0 + dy) * lm_w;
        for dx in dx0..=dx1 {
            let cell = row + dx;
            if scratch.vis[cell] == 0 {
                continue;
            }
            let strength = scratch.strength[cell];
            let centre = scratch.vis_f[cell];
            let vis = if has_shadow_edge {
                let mut acc = 0.0f32;
                let mut wsum = 0.0f32;
                for oy in -2isize..=2 {
                    for ox in -2isize..=2 {
                        let qx = (dx as isize + ox).clamp(-1, cw as isize);
                        let qy = (dy as isize + oy).clamp(-1, ch as isize);
                        let w = ((3 - ox.abs()) * (3 - oy.abs())) as f32;
                        let pidx = (qy + 1) as usize * pw + (qx + 1) as usize;
                        let mut val = scratch.pad[pidx];
                        let inside = qx >= 0 && qy >= 0 && (qx as usize) < cw && (qy as usize) < ch;
                        if val.is_nan() && !inside {
                            let u = chart.u_at_lx0 + qx as f32 * chart.step_u;
                            let v = chart.v_at_ly0 + qy as f32 * chart.step_v;
                            val = ring_coverage(
                                &chart,
                                nv,
                                u,
                                v,
                                pl_pos,
                                pl_range_sq,
                                bvh,
                                samples[0],
                            );
                            // Cache even NaN results as "checked" by using a sentinel of -1.
                            scratch.pad[pidx] = if val.is_nan() { -1.0 } else { val };
                        }
                        if val.is_nan() || val < 0.0 {
                            val = centre;
                        }
                        acc += w * val;
                        wsum += w;
                    }
                }
                acc / wsum
            } else {
                centre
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
pub(super) fn uncompress_channel(u8_val: u32) -> f32 {
    let y = (u8_val as f32) * (1.0 / 255.0);
    if y <= SOFT_THRESHOLD {
        return y;
    }
    let m = 1.0 - SOFT_THRESHOLD;
    let dy = (y - SOFT_THRESHOLD).min(m - 1e-4);
    SOFT_THRESHOLD + m * dy / (m - dy)
}

#[inline]
pub(super) fn add_linear_to_packed_luxel(base_packed: u32, add_rgb: [f32; 3]) -> u32 {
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
