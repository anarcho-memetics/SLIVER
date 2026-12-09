//! Offline coplanar vertex-collapse mesh simplifier (`#![forbid(unsafe_code)]`).
//!
//! Reduces over-tessellated planar surfaces (floors, walls, ceilings, trims) without
//! altering silhouettes, creating T-junctions, distorting affine UVs, or flipping faces.

use std::collections::HashMap;

/// Input/output triangle representation for offline coplanar simplification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimplifyTri {
    pub p: [[f32; 3]; 3],
    pub uv: [[f32; 2]; 3],
    pub color: [u8; 3],
    pub vlight: [[u8; 3]; 3],
    pub light: u8,
    pub tex_id: u16,
    pub mat_flags: u8,
    pub opacity: u8,
    pub scroll_uv: [i8; 2],
    pub skip: bool,
}

/// Configuration parameters for [`simplify_coplanar`].
#[derive(Debug, Clone, Copy)]
pub struct SimplifyConfig {
    /// Maximum allowed edge length (meters) after merging, keeping reactive vertex GI bounded.
    pub max_edge_len: f32,
    /// Maximum UV deviation (in texels) allowed across merged coplanar faces.
    pub max_uv_error: f32,
    /// Minimum normalized equilateral quality `4*sqrt(3)*A / sum(l_i^2)` for retriangulated faces.
    pub min_tri_quality: f32,
    /// Maximum iterative collapse passes.
    pub max_passes: usize,
}

impl Default for SimplifyConfig {
    fn default() -> Self {
        Self {
            max_edge_len: 3.0,
            max_uv_error: 0.05,
            min_tri_quality: 0.04,
            max_passes: 8,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MatSig {
    tex_id: u16,
    mat_flags: u8,
    opacity: u8,
    scroll_uv: [i8; 2],
    light: u8,
    color: [u8; 3],
}

impl MatSig {
    #[inline]
    fn from_tri(t: &SimplifyTri) -> Self {
        Self {
            tex_id: t.tex_id,
            mat_flags: t.mat_flags,
            opacity: t.opacity,
            scroll_uv: t.scroll_uv,
            light: t.light,
            color: t.color,
        }
    }
}

#[derive(Clone, Copy)]
struct MeshTri {
    v: [usize; 3],
    uv: [[f32; 2]; 3],
    vlight: [[u8; 3]; 3],
    sig: MatSig,
    skip: bool,
    normal: [f64; 3],
    plane_d: f64,
    area2: f64,
    alive: bool,
}

/// Simplifies coplanar, same-material regions in `tris` via topology-safe half-edge collapses.
pub fn simplify_coplanar(tris: &[SimplifyTri], cfg: SimplifyConfig) -> Vec<SimplifyTri> {
    if tris.len() < 2 {
        return tris.to_vec();
    }

    // 1. Weld vertices by quantized 3D position (0.1 mm grid).
    let mut vert_map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(tris.len());
    let mut verts_f64: Vec<[f64; 3]> = Vec::with_capacity(tris.len());
    let mut verts_f32: Vec<[f32; 3]> = Vec::with_capacity(tris.len());

    let mut mesh: Vec<MeshTri> = Vec::with_capacity(tris.len());
    for t in tris {
        let v = [
            intern_vert(t.p[0], &mut vert_map, &mut verts_f64, &mut verts_f32),
            intern_vert(t.p[1], &mut vert_map, &mut verts_f64, &mut verts_f32),
            intern_vert(t.p[2], &mut vert_map, &mut verts_f64, &mut verts_f32),
        ];
        if v[0] == v[1] || v[1] == v[2] || v[2] == v[0] {
            continue;
        }
        let (normal, plane_d, area2) = tri_plane_f64(verts_f64[v[0]], verts_f64[v[1]], verts_f64[v[2]]);
        if area2 <= 1e-10 {
            continue;
        }
        mesh.push(MeshTri {
            v,
            uv: t.uv,
            vlight: t.vlight,
            sig: MatSig::from_tri(t),
            skip: t.skip,
            normal,
            plane_d,
            area2,
            alive: true,
        });
    }

    let num_verts = verts_f64.len();
    let max_edge_sq = f64::from(cfg.max_edge_len) * f64::from(cfg.max_edge_len);
    let max_uv_err = f64::from(cfg.max_uv_error);
    let min_qual = f64::from(cfg.min_tri_quality);

    let mut incident: Vec<Vec<usize>> = vec![Vec::new(); num_verts];
    let mut locked = vec![false; num_verts];

    for _pass in 0..cfg.max_passes {
        for list in &mut incident {
            list.clear();
        }
        locked.fill(false);

        for (ti, mt) in mesh.iter().enumerate() {
            if !mt.alive {
                continue;
            }
            for &vi in &mt.v {
                incident[vi].push(ti);
            }
        }

        let mut collapsed_any = false;
        for va in 0..num_verts {
            if locked[va] || incident[va].len() < 2 {
                continue;
            }
            if let Some(plan) =
                evaluate_vertex_collapse(va, &incident[va], &mesh, &verts_f64, max_edge_sq, max_uv_err, min_qual)
            {
                locked[va] = true;
                for &nb in &plan.lock_verts {
                    locked[nb] = true;
                }
                for &ti in &plan.remove_tris {
                    mesh[ti].alive = false;
                }
                for &(ti, corner, new_uv, new_vl) in &plan.update_tris {
                    let mt = &mut mesh[ti];
                    mt.v[corner] = plan.target_vb;
                    mt.uv[corner] = new_uv;
                    mt.vlight[corner] = new_vl;
                    let (n, d, a2) = tri_plane_f64(
                        verts_f64[mt.v[0]],
                        verts_f64[mt.v[1]],
                        verts_f64[mt.v[2]],
                    );
                    mt.normal = n;
                    mt.plane_d = d;
                    mt.area2 = a2;
                }
                collapsed_any = true;
            }
        }

        if !collapsed_any {
            break;
        }
    }

    let mut out = Vec::with_capacity(mesh.len());
    for mt in &mesh {
        if !mt.alive {
            continue;
        }
        out.push(SimplifyTri {
            p: [
                verts_f32[mt.v[0]],
                verts_f32[mt.v[1]],
                verts_f32[mt.v[2]],
            ],
            uv: mt.uv,
            color: mt.sig.color,
            vlight: mt.vlight,
            light: mt.sig.light,
            tex_id: mt.sig.tex_id,
            mat_flags: mt.sig.mat_flags,
            opacity: mt.sig.opacity,
            scroll_uv: mt.sig.scroll_uv,
            skip: mt.skip,
        });
    }
    out
}

fn intern_vert(
    p: [f32; 3],
    vert_map: &mut HashMap<(i64, i64, i64), usize>,
    verts_f64: &mut Vec<[f64; 3]>,
    verts_f32: &mut Vec<[f32; 3]>,
) -> usize {
    let key = (
        (f64::from(p[0]) * 10_000.0).round() as i64,
        (f64::from(p[1]) * 10_000.0).round() as i64,
        (f64::from(p[2]) * 10_000.0).round() as i64,
    );
    if let Some(&idx) = vert_map.get(&key) {
        idx
    } else {
        let idx = verts_f64.len();
        verts_f64.push([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
        verts_f32.push(p);
        vert_map.insert(key, idx);
        idx
    }
}

struct CollapsePlan {
    target_vb: usize,
    remove_tris: Vec<usize>,
    update_tris: Vec<(usize, usize, [f32; 2], [u8; 3])>,
    lock_verts: Vec<usize>,
}

fn evaluate_vertex_collapse(
    va: usize,
    inc_tris: &[usize],
    mesh: &[MeshTri],
    verts: &[[f64; 3]],
    max_edge_sq: f64,
    max_uv_err: f64,
    min_qual: f64,
) -> Option<CollapsePlan> {
    let first = &mesh[inc_tris[0]];
    if !first.alive || first.skip {
        return None;
    }
    let ref_sig = first.sig;
    let ref_n = first.normal;
    let ref_d = first.plane_d;

    // 1. All incident triangles must share material, plane normal/offset, and vertex light at `va`.
    let mut best_tri_idx = inc_tris[0];
    let mut best_area2 = first.area2;
    let mut ref_vl_va = [0u8; 3];
    for k in 0..3 {
        if first.v[k] == va {
            ref_vl_va = first.vlight[k];
            break;
        }
    }

    struct FanElem {
        tri_idx: usize,
        va_corner: usize,
        u_vert: usize,
        w_vert: usize,
        u_uv: [f32; 2],
        u_vl: [u8; 3],
        w_uv: [f32; 2],
        w_vl: [u8; 3],
    }

    let mut fan = Vec::with_capacity(inc_tris.len());
    for &ti in inc_tris {
        let mt = &mesh[ti];
        if !mt.alive || mt.skip || mt.sig != ref_sig {
            return None;
        }
        if dot3(mt.normal, ref_n) < 0.99995 || (mt.plane_d - ref_d).abs() > 1e-4 {
            return None;
        }
        if mt.area2 > best_area2 {
            best_area2 = mt.area2;
            best_tri_idx = ti;
        }
        let c0 = if mt.v[0] == va {
            0
        } else if mt.v[1] == va {
            1
        } else if mt.v[2] == va {
            2
        } else {
            return None;
        };
        if mt.vlight[c0] != ref_vl_va {
            return None;
        }
        let c1 = (c0 + 1) % 3;
        let c2 = (c0 + 2) % 3;
        fan.push(FanElem {
            tri_idx: ti,
            va_corner: c0,
            u_vert: mt.v[c1],
            w_vert: mt.v[c2],
            u_uv: mt.uv[c1],
            u_vl: mt.vlight[c1],
            w_uv: mt.uv[c2],
            w_vl: mt.vlight[c2],
        });
    }

    // 2. Verify affine UV continuity across all corners in the incident fan.
    let best_mt = &mesh[best_tri_idx];
    let p0 = verts[best_mt.v[0]];
    let p1 = verts[best_mt.v[1]];
    let p2 = verts[best_mt.v[2]];
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let e1_perp = cross3(best_mt.normal, e1);
    let e2_perp = cross3(best_mt.normal, e2);
    let inv_2a = 1.0 / best_mt.area2;
    let du1 = f64::from(best_mt.uv[1][0] - best_mt.uv[0][0]);
    let du2 = f64::from(best_mt.uv[2][0] - best_mt.uv[0][0]);
    let dv1 = f64::from(best_mt.uv[1][1] - best_mt.uv[0][1]);
    let dv2 = f64::from(best_mt.uv[2][1] - best_mt.uv[0][1]);
    let gu = [
        (du2 * e1_perp[0] - du1 * e2_perp[0]) * inv_2a,
        (du2 * e1_perp[1] - du1 * e2_perp[1]) * inv_2a,
        (du2 * e1_perp[2] - du1 * e2_perp[2]) * inv_2a,
    ];
    let gv = [
        (dv2 * e1_perp[0] - dv1 * e2_perp[0]) * inv_2a,
        (dv2 * e1_perp[1] - dv1 * e2_perp[1]) * inv_2a,
        (dv2 * e1_perp[2] - dv1 * e2_perp[2]) * inv_2a,
    ];
    let u_base = f64::from(best_mt.uv[0][0]);
    let v_base = f64::from(best_mt.uv[0][1]);

    for &ti in inc_tris {
        let mt = &mesh[ti];
        for k in 0..3 {
            let dp = sub3(verts[mt.v[k]], p0);
            let pred_u = u_base + dot3(gu, dp);
            let pred_v = v_base + dot3(gv, dp);
            if (pred_u - f64::from(mt.uv[k][0])).abs() > max_uv_err
                || (pred_v - f64::from(mt.uv[k][1])).abs() > max_uv_err
            {
                return None;
            }
        }
    }

    // 3. Reconstruct the topological fan link around `va` (closed interior or straight boundary).
    let mut next_edge: Vec<(usize, usize)> = Vec::with_capacity(fan.len());
    for (idx, elem) in fan.iter().enumerate() {
        if elem.u_vert == elem.w_vert {
            return None;
        }
        if next_edge.iter().any(|&(u, _)| u == elem.u_vert) {
            return None;
        }
        next_edge.push((elem.u_vert, idx));
    }

    let start_u = fan
        .iter()
        .find(|e| !fan.iter().any(|o| o.w_vert == e.u_vert))
        .map(|e| e.u_vert);

    let mut ordered_link: Vec<usize> = Vec::with_capacity(fan.len() + 1);
    let mut visited = 0usize;
    let mut cur_u = start_u.unwrap_or(fan[0].u_vert);
    ordered_link.push(cur_u);
    while visited < fan.len() {
        let Some(&(_, f_idx)) = next_edge.iter().find(|&&(u, _)| u == cur_u) else {
            break;
        };
        visited += 1;
        cur_u = fan[f_idx].w_vert;
        ordered_link.push(cur_u);
        if start_u.is_none() && cur_u == ordered_link[0] {
            break;
        }
    }
    if visited != fan.len() {
        return None;
    }

    let candidates: Vec<usize> = if let Some(u0) = start_u {
        // Open fan: only allow collapsing along strictly collinear boundary edges (no corner drift).
        let w_end = *ordered_link.last()?;
        let pa = verts[va];
        let d1 = sub3(pa, verts[u0]);
        let d2 = sub3(verts[w_end], pa);
        let l1 = dot3(d1, d1).sqrt();
        let l2 = dot3(d2, d2).sqrt();
        if l1 <= 1e-6 || l2 <= 1e-6 || dot3(d1, d2) / (l1 * l2) < 0.999995 {
            return None;
        }
        vec![u0, w_end]
    } else {
        // Closed interior fan: every ring vertex is a potential collapse target.
        ordered_link[..fan.len()].to_vec()
    };

    // 4. Pick the valid collapse target `vb` that maximizes the worst surviving triangle quality.
    let mut best_target: Option<(usize, f64)> = None;
    for vb in candidates {
        let pb = verts[vb];
        let mut worst_q = f64::INFINITY;
        let mut valid = true;
        for elem in &fan {
            if elem.u_vert == vb || elem.w_vert == vb {
                continue;
            }
            let pu = verts[elem.u_vert];
            let pw = verts[elem.w_vert];
            let e_bu = sub3(pu, pb);
            let e_bw = sub3(pw, pb);
            let e_uw = sub3(pw, pu);
            let area2 = dot3(cross3(e_bu, e_bw), ref_n);
            if area2 <= 1e-6 {
                valid = false;
                break;
            }
            let l0_sq = dot3(e_bu, e_bu);
            let l1_sq = dot3(e_bw, e_bw);
            let l2_sq = dot3(e_uw, e_uw);
            if l0_sq > max_edge_sq || l1_sq > max_edge_sq || l2_sq > max_edge_sq {
                valid = false;
                break;
            }
            // Equilateral quality in [0, 1]: 2*sqrt(3) * (2*Area) / (l0^2 + l1^2 + l2^2).
            let q = (3.464_101_615 * area2) / (l0_sq + l1_sq + l2_sq).max(1e-12);
            if q < min_qual {
                valid = false;
                break;
            }
            worst_q = worst_q.min(q);
        }
        if valid && worst_q.is_finite() {
            if best_target.is_none_or(|(_, prev_q)| worst_q > prev_q) {
                best_target = Some((vb, worst_q));
            }
        }
    }

    let (target_vb, _) = best_target?;

    // Retrieve exact UV and vlight at `target_vb` from the incident fan.
    let mut vb_uv = [0.0f32; 2];
    let mut vb_vl = ref_vl_va;
    for elem in &fan {
        if elem.u_vert == target_vb {
            vb_uv = elem.u_uv;
            vb_vl = elem.u_vl;
            break;
        }
        if elem.w_vert == target_vb {
            vb_uv = elem.w_uv;
            vb_vl = elem.w_vl;
            break;
        }
    }

    let mut remove_tris = Vec::with_capacity(2);
    let mut update_tris = Vec::with_capacity(fan.len());
    let mut lock_verts = Vec::with_capacity(fan.len());
    for elem in &fan {
        lock_verts.push(elem.u_vert);
        lock_verts.push(elem.w_vert);
        if elem.u_vert == target_vb || elem.w_vert == target_vb {
            remove_tris.push(elem.tri_idx);
        } else {
            update_tris.push((elem.tri_idx, elem.va_corner, vb_uv, vb_vl));
        }
    }

    Some(CollapsePlan {
        target_vb,
        remove_tris,
        update_tris,
        lock_verts,
    })
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn tri_plane_f64(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> ([f64; 3], f64, f64) {
    let cr = cross3(sub3(b, a), sub3(c, a));
    let area2 = dot3(cr, cr).sqrt();
    if area2 <= 1e-12 {
        return ([0.0, 1.0, 0.0], 0.0, 0.0);
    }
    let inv = 1.0 / area2;
    let n = [cr[0] * inv, cr[1] * inv, cr[2] * inv];
    (n, dot3(n, a), area2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tri(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], tex_id: u16) -> SimplifyTri {
        SimplifyTri {
            p: [p0, p1, p2],
            uv: [
                [p0[0] * 64.0, p0[2] * 64.0],
                [p1[0] * 64.0, p1[2] * 64.0],
                [p2[0] * 64.0, p2[2] * 64.0],
            ],
            color: [200, 200, 200],
            vlight: [[200, 200, 200]; 3],
            light: 200,
            tex_id,
            mat_flags: 0,
            opacity: 255,
            scroll_uv: [0, 0],
            skip: false,
        }
    }

    #[test]
    fn grid_floor_reduces_from_32_tris_to_2_tris() {
        let mut tris = Vec::new();
        for ix in 0..4 {
            for iz in 0..4 {
                let x0 = ix as f32 * 0.5;
                let z0 = iz as f32 * 0.5;
                let x1 = x0 + 0.5;
                let z1 = z0 + 0.5;
                tris.push(make_tri([x0, 0.0, z0], [x0, 0.0, z1], [x1, 0.0, z1], 1));
                tris.push(make_tri([x0, 0.0, z0], [x1, 0.0, z1], [x1, 0.0, z0], 1));
            }
        }
        assert_eq!(tris.len(), 32);
        let out = simplify_coplanar(&tris, SimplifyConfig::default());
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn prevents_t_junctions_where_perpendicular_wall_meets_floor() {
        // 2x1 floor along X with midpoint (1, 0, 0) shared with a vertical wall segment.
        let tris = vec![
            make_tri([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], 1),
            make_tri([0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0], 1),
            make_tri([1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0], 1),
            make_tri([1.0, 0.0, 0.0], [2.0, 0.0, 1.0], [2.0, 0.0, 0.0], 1),
            // Perpendicular wall attached ONLY to the left half [0..1] at z = 0:
            make_tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], 2),
        ];
        let out = simplify_coplanar(&tris, SimplifyConfig::default());
        // Free opposite vertex (1, 0, 1) collapses (4 -> 3 floor tris + 1 wall = 4),
        // while (1, 0, 0) MUST remain in the floor to avoid a T-junction along z = 0.
        assert_eq!(out.len(), 4);
        let floor_keeps_junction = out
            .iter()
            .filter(|t| t.tex_id == 1)
            .any(|t| t.p.contains(&[1.0, 0.0, 0.0]));
        assert!(floor_keeps_junction);
    }

    #[test]
    fn preserves_mirrored_uv_seams_on_coplanar_quads() {
        let mut left0 = make_tri([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], 1);
        let mut left1 = make_tri([0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0], 1);
        // Right half mirrors U back from 64 -> 0 instead of 64 -> 128.
        let mut right0 = make_tri([1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0], 1);
        let mut right1 = make_tri([1.0, 0.0, 0.0], [2.0, 0.0, 1.0], [2.0, 0.0, 0.0], 1);
        left0.uv = [[0.0, 0.0], [0.0, 64.0], [64.0, 64.0]];
        left1.uv = [[0.0, 0.0], [64.0, 64.0], [64.0, 0.0]];
        right0.uv = [[64.0, 0.0], [64.0, 64.0], [0.0, 64.0]];
        right1.uv = [[64.0, 0.0], [0.0, 64.0], [0.0, 0.0]];

        let out = simplify_coplanar(&[left0, left1, right0, right1], SimplifyConfig::default());
        assert_eq!(out.len(), 4);
    }
}