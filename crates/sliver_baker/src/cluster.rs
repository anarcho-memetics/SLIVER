//! Spatial + normal-coherent triangle clustering (`#![forbid(unsafe_code)]`).
//!
//! Groups triangles into L1-friendly clusters (up to 64 tris) with tight AABBs and
//! conservative zero-`sqrt` normal-cone bounds for early backface rejection in Phase 1.

/// Default maximum triangles per cluster (matches 1 PVS `u64` word and L1 working set).
pub const DEFAULT_CLUSTER_TRIS: usize = 64;
/// Disabled cone marker (`d^2 <= |v|^2 < 2.0 * |v|^2`, so cone rejection never fires).
pub const CONE_DISABLED_CUTOFF_SQ: f32 = 2.0;

#[derive(Clone, Copy, Debug)]
pub struct ClusterTriInput {
    pub p: [[f32; 3]; 3],
    pub two_sided: bool,
}

/// Compact per-cluster culling bounds and range into `ClusterData::tri_order`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterDesc {
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    /// Conservative apex positioned behind every triangle plane in the cluster.
    pub cone_apex: [f32; 3],
    /// Unit average normal of triangles in the cluster.
    pub cone_axis: [f32; 3],
    /// `sin^2(half_angle + eps)`, or `>= 2.0` when normal-cone culling is disabled.
    pub cone_cutoff_sq: f32,
    /// First slot inside `tri_order` / `BvhTriCache`.
    pub tri_start: u32,
    /// Number of triangles in this cluster.
    pub tri_count: u16,
    /// Reserved for Phase 2 LOD flags (`0` in Phase 1).
    pub flags: u16,
}

impl ClusterDesc {
    /// Returns `true` only when EVERY triangle in the cluster is strictly backfacing from `cam_pos`.
    /// Zero `sqrt`, conservative, and branchless when `cone_cutoff_sq >= 2.0`.
    #[inline(always)]
    pub fn is_backfacing(&self, cam_pos: [f32; 3]) -> bool {
        let vx = cam_pos[0] - self.cone_apex[0];
        let vy = cam_pos[1] - self.cone_apex[1];
        let vz = cam_pos[2] - self.cone_apex[2];
        let d = vx * self.cone_axis[0] + vy * self.cone_axis[1] + vz * self.cone_axis[2];
        d < 0.0 && (d * d) >= (vx * vx + vy * vy + vz * vz) * self.cone_cutoff_sq
    }
}

/// Complete cluster partition over a triangle array (`tri_order` is a permutation of `0..N`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClusterData {
    pub clusters: Vec<ClusterDesc>,
    pub tri_order: Vec<u32>,
}

impl ClusterData {
    pub fn validate(&self, expected_tris: usize) -> Result<(), &'static str> {
        if self.tri_order.len() != expected_tris {
            return Err("CLST tri_order length does not match GEOM");
        }
        let n = self.tri_order.len();
        for &orig in &self.tri_order {
            if (orig as usize) >= n {
                return Err("CLST tri_order index out of bounds");
            }
        }
        let mut covered = 0usize;
        for c in &self.clusters {
            let start = c.tri_start as usize;
            let count = usize::from(c.tri_count);
            let end = start.checked_add(count).ok_or("CLST range overflow")?;
            if end > n {
                return Err("CLST cluster range out of bounds");
            }
            covered += count;
        }
        if covered != n {
            return Err("CLST cluster triangle counts do not sum to tri_order length");
        }
        Ok(())
    }
}

struct TriPrep {
    centroid: [f32; 3],
    unit_n: [f32; 3],
    bucket: u8,
    valid_cone: bool,
}

/// Builds spatial + normal-coherent clusters of at most `max_cluster_tris` triangles.
pub fn build_clusters(tris: &[ClusterTriInput], max_cluster_tris: usize) -> ClusterData {
    if tris.is_empty() {
        return ClusterData::default();
    }
    let max_tris = max_cluster_tris.clamp(1, usize::from(u16::MAX));
    let spatial_leaf = max_tris.saturating_mul(4);

    let prep: Vec<TriPrep> = tris
        .iter()
        .map(|t| {
            let c = [
                (t.p[0][0] + t.p[1][0] + t.p[2][0]) * (1.0 / 3.0),
                (t.p[0][1] + t.p[1][1] + t.p[2][1]) * (1.0 / 3.0),
                (t.p[0][2] + t.p[1][2] + t.p[2][2]) * (1.0 / 3.0),
            ];
            let e1 = sub3(t.p[1], t.p[0]);
            let e2 = sub3(t.p[2], t.p[0]);
            let raw_n = cross3(e1, e2);
            let len2 = dot3(raw_n, raw_n);
            if t.two_sided || len2 <= 1e-12 {
                TriPrep {
                    centroid: c,
                    unit_n: [0.0; 3],
                    bucket: 6,
                    valid_cone: false,
                }
            } else {
                let inv = 1.0 / len2.sqrt();
                let n = [raw_n[0] * inv, raw_n[1] * inv, raw_n[2] * inv];
                TriPrep {
                    centroid: c,
                    unit_n: n,
                    bucket: normal_bucket(n),
                    valid_cone: true,
                }
            }
        })
        .collect();

    let mut work: Vec<u32> = (0..tris.len() as u32).collect();
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    split_spatial(&mut work, &prep, 0, tris.len(), spatial_leaf, &mut blocks);

    let mut tri_order = Vec::with_capacity(tris.len());
    let mut clusters = Vec::with_capacity(tris.len().div_ceil(max_tris) * 2);
    let mut buckets: [Vec<u32>; 7] = std::array::from_fn(|_| Vec::new());
    let mut sub_ranges: Vec<(usize, usize)> = Vec::new();

    for (b_start, b_end) in blocks {
        for b in &mut buckets {
            b.clear();
        }
        for &ti in &work[b_start..b_end] {
            buckets[usize::from(prep[ti as usize].bucket)].push(ti);
        }
        for bucket in &mut buckets {
            if bucket.is_empty() {
                continue;
            }
            sub_ranges.clear();
            let blen = bucket.len();
            split_spatial(bucket, &prep, 0, blen, max_tris, &mut sub_ranges);
            for &(s, e) in &sub_ranges {
                let tri_start = tri_order.len() as u32;
                let slice = &bucket[s..e];
                tri_order.extend_from_slice(slice);
                clusters.push(build_cluster_desc(tris, &prep, slice, tri_start));
            }
        }
    }

    ClusterData {
        clusters,
        tri_order,
    }
}

fn split_spatial(
    indices: &mut [u32],
    prep: &[TriPrep],
    start: usize,
    end: usize,
    max_len: usize,
    out_ranges: &mut Vec<(usize, usize)>,
) {
    let count = end - start;
    if count <= max_len {
        out_ranges.push((start, end));
        return;
    }

    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for &ti in &indices[start..end] {
        let c = prep[ti as usize].centroid;
        for ax in 0..3 {
            cmin[ax] = cmin[ax].min(c[ax]);
            cmax[ax] = cmax[ax].max(c[ax]);
        }
    }
    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };

    let mid = start + count / 2;
    indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        prep[a as usize].centroid[axis].total_cmp(&prep[b as usize].centroid[axis])
    });

    split_spatial(indices, prep, start, mid, max_len, out_ranges);
    split_spatial(indices, prep, mid, end, max_len, out_ranges);
}

fn build_cluster_desc(
    tris: &[ClusterTriInput],
    prep: &[TriPrep],
    slice: &[u32],
    tri_start: u32,
) -> ClusterDesc {
    let mut aabb_min = [f32::INFINITY; 3];
    let mut aabb_max = [f32::NEG_INFINITY; 3];
    let mut sum_n = [0.0f64; 3];
    let mut cone_ok = !slice.is_empty();

    for &ti in slice {
        let t = &tris[ti as usize];
        for p in t.p {
            for ax in 0..3 {
                aabb_min[ax] = aabb_min[ax].min(p[ax]);
                aabb_max[ax] = aabb_max[ax].max(p[ax]);
            }
        }
        let tp = &prep[ti as usize];
        if !tp.valid_cone {
            cone_ok = false;
        } else {
            sum_n[0] += f64::from(tp.unit_n[0]);
            sum_n[1] += f64::from(tp.unit_n[1]);
            sum_n[2] += f64::from(tp.unit_n[2]);
        }
    }

    let center = [
        0.5 * (aabb_min[0] + aabb_max[0]),
        0.5 * (aabb_min[1] + aabb_max[1]),
        0.5 * (aabb_min[2] + aabb_max[2]),
    ];
    let mut cone_apex = center;
    let mut cone_axis = [0.0f32; 3];
    let mut cone_cutoff_sq = CONE_DISABLED_CUTOFF_SQ;

    if cone_ok {
        let alen = (sum_n[0] * sum_n[0] + sum_n[1] * sum_n[1] + sum_n[2] * sum_n[2]).sqrt();
        if alen > 1e-6 {
            let axis = [
                (sum_n[0] / alen) as f32,
                (sum_n[1] / alen) as f32,
                (sum_n[2] / alen) as f32,
            ];
            let mut min_dot = 1.0f32;
            let mut max_t = f32::NEG_INFINITY;
            for &ti in slice {
                let n = prep[ti as usize].unit_n;
                let d = dot3(n, axis);
                min_dot = min_dot.min(d);
                if d > 0.05 {
                    let p0 = tris[ti as usize].p[0];
                    let t_val = dot3(n, sub3(center, p0)) / d;
                    max_t = max_t.max(t_val);
                }
            }
            if min_dot > 0.05 && max_t.is_finite() {
                let diag = (aabb_max[0] - aabb_min[0])
                    .max(aabb_max[1] - aabb_min[1])
                    .max(aabb_max[2] - aabb_min[2])
                    .max(1.0);
                // Push apex slightly further back so floating-point rounding never false-culls.
                let t = max_t + 1e-4 * diag;
                let sin_theta = (1.0 - min_dot * min_dot).max(0.0).sqrt() + 1e-4;
                if sin_theta < 0.995 {
                    cone_apex = [
                        center[0] - axis[0] * t,
                        center[1] - axis[1] * t,
                        center[2] - axis[2] * t,
                    ];
                    cone_axis = axis;
                    cone_cutoff_sq = sin_theta * sin_theta;
                }
            }
        }
    }

    ClusterDesc {
        aabb_min,
        aabb_max,
        cone_apex,
        cone_axis,
        cone_cutoff_sq,
        tri_start,
        tri_count: slice.len() as u16,
        flags: 0,
    }
}

#[inline]
fn normal_bucket(n: [f32; 3]) -> u8 {
    let ax = n[0].abs();
    let ay = n[1].abs();
    let az = n[2].abs();
    if ax >= ay && ax >= az {
        if n[0] >= 0.0 { 0 } else { 1 }
    } else if ay >= az {
        if n[1] >= 0.0 { 2 } else { 3 }
    } else if n[2] >= 0.0 {
        4
    } else {
        5
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cylinder_tris(segs: usize, rings: usize) -> Vec<ClusterTriInput> {
        let mut out = Vec::new();
        for r in 0..rings {
            let y0 = r as f32 * 0.5;
            let y1 = y0 + 0.5;
            for s in 0..segs {
                let a0 = s as f32 * std::f32::consts::TAU / segs as f32;
                let a1 = (s + 1) as f32 * std::f32::consts::TAU / segs as f32;
                let p00 = [a0.cos(), y0, a0.sin()];
                let p10 = [a1.cos(), y0, a1.sin()];
                let p11 = [a1.cos(), y1, a1.sin()];
                let p01 = [a0.cos(), y1, a0.sin()];
                out.push(ClusterTriInput {
                    p: [p00, p10, p11],
                    two_sided: false,
                });
                out.push(ClusterTriInput {
                    p: [p00, p11, p01],
                    two_sided: false,
                });
            }
        }
        out
    }

    #[test]
    fn clusters_cover_every_triangle_and_cone_never_false_culls() {
        let tris = cylinder_tris(24, 6);
        let data = build_clusters(&tris, DEFAULT_CLUSTER_TRIS);
        data.validate(tris.len()).unwrap();

        let mut seen = vec![false; tris.len()];
        for &idx in &data.tri_order {
            assert!(!seen[idx as usize]);
            seen[idx as usize] = true;
        }
        assert!(seen.iter().all(|&v| v));

        let mut culled_count = 0usize;
        for iz in -3..=3 {
            for ix in -3..=3 {
                for iy in -1..=4 {
                    let cam = [
                        ix as f32 * 1.7 + 0.13,
                        iy as f32 * 1.1,
                        iz as f32 * 1.7 - 0.21,
                    ];
                    for c in &data.clusters {
                        if c.is_backfacing(cam) {
                            culled_count += 1;
                            let start = c.tri_start as usize;
                            let end = start + usize::from(c.tri_count);
                            for &ti in &data.tri_order[start..end] {
                                let t = &tris[ti as usize];
                                let raw_n = cross3(sub3(t.p[1], t.p[0]), sub3(t.p[2], t.p[0]));
                                let d = dot3(raw_n, sub3(cam, t.p[0]));
                                assert!(d <= 1e-4, "false cone cull on tri {ti}: d={d}");
                            }
                        }
                    }
                }
            }
        }
        assert!(
            culled_count > 0,
            "expected cone culling to reject rear clusters"
        );
    }
}
