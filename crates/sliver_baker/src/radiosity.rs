//! Offline multi-bounce diffuse radiosity solver (100% safe Rust, parallel via `std::thread::scope`).
//!
//! Builds surface patches from lightmap charts, estimates exact visibility-aware form factors via
//! deterministic stratified cosine-weighted hemisphere raycasting, solves multi-bounce diffuse
//! transport over a sparse CSR matrix, smooths across coplanar triangle seams, and projects the
//! solved indirect field onto both `LightmapAtlas` luxels and `LightGraph` nodes.

use crate::graph::LightGraph;
use crate::lightmap::{ChartDirectSamples, ChartPlan, LightmapTriInput, surface_basis};
use crate::raycast::{Bvh, Triangle, dot3, sub3};
use std::collections::HashMap;

const RAY_BIAS: f32 = 0.02;
const OCCLUDER_EPS: f32 = 2e-3;
const NODE_SPHERE_SAMPLES: usize = 32;

/// Output mode for offline radiosity baking and visual A/B inspection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RadiosityMode {
    /// Standard output: shadowed direct light + multi-bounce diffuse radiosity.
    #[default]
    Combined,
    /// Direct lighting only (zero indirect bounce) for A/B comparison.
    DirectOnly,
    /// Pure radiosity bounces and area emission (zero direct light, zero ambient floor).
    IndirectOnly,
    /// Legacy `LightGraph` bounce fallback.
    LegacyGraph,
}

/// Configuration for the offline multi-bounce radiosity pass.
#[derive(Debug, Clone, Copy)]
pub struct RadiosityConfig {
    /// Enables multi-bounce patch radiosity (when false, falls back to graph-only bounces).
    pub enabled: bool,
    /// Selects combined output or diagnostic A/B views (`direct` / `only` / `off`).
    pub mode: RadiosityMode,
    /// Number of interior luxels grouped per patch axis (`4` => ~0.60 m patches at 0.15 m luxels).
    pub patch_stride: usize,
    /// Stratified cosine-weighted hemisphere rays per patch (rounded up to a square grid).
    pub hemisphere_samples: usize,
    /// Maximum number of indirect bounce iterations.
    pub bounces: usize,
    /// Multiplier on bounced direct energy (keeps multi-bounce decay contractive).
    pub bounce_scale: f32,
    /// Hue-preserving perceptual toe lift for low-luminance indirect bounce on 8-bit linear lightmaps.
    pub shadow_lift: f32,
    /// Chroma boost applied to bounce albedos around luminance (`1.0` = unchanged; leaves neutral grays untouched).
    pub saturation_boost: f32,
    /// Upper clamp on per-channel surface albedo to guarantee bounded convergence in closed rooms.
    pub max_albedo: f32,
    /// Maximum hemisphere gather ray distance in world meters.
    pub max_ray_dist: f32,
    /// Early-out threshold when the peak bounce increment falls below this linear value.
    pub convergence_eps: f32,
    /// Number of coplanar visibility-guarded spatial smoothing passes across triangle seams.
    pub smooth_passes: usize,
}

impl Default for RadiosityConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: RadiosityMode::Combined,
            patch_stride: 4,
            hemisphere_samples: 64,
            bounces: 6,
            bounce_scale: 1.65,
            shadow_lift: 1.4,
            saturation_boost: 1.25,
            max_albedo: 0.80,
            max_ray_dist: 40.0,
            convergence_eps: 1e-4,
            smooth_passes: 1,
        }
    }
}

/// Summary metrics reported by a radiosity bake.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RadiosityStats {
    pub num_patches: usize,
    pub num_emitters: usize,
    pub num_links: usize,
    pub bounces_run: usize,
    pub avg_indirect: [f32; 3],
    pub max_indirect: [f32; 3],
}

/// Smooth hue-preserving shadow lift (`0 -> 0`, boosts dim linear bounce without blowing out highlights).
#[inline]
pub(crate) fn apply_shadow_lift(rgb: [f32; 3], lift: f32) -> [f32; 3] {
    if lift <= 0.0 {
        return rgb;
    }
    let peak = rgb[0].max(rgb[1]).max(rgb[2]);
    if peak <= 1e-6 {
        return [0.0; 3];
    }
    let scale = 1.0 + lift / (1.0 + 4.0 * peak);
    [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale]
}

pub(crate) struct ExtractedPatches {
    pub patches: Vec<RadiosityPatch>,
    pub grids: Vec<ChartPatchGrid>,
    pub emitter_tris: Vec<usize>,
    pub receiving_count: usize,
}

pub(crate) struct RadiosityPatch {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub albedo: [f32; 3],
    pub direct_rgb: [f32; 3],
    pub emissive_rgb: [f32; 3],
}

pub(crate) struct ChartPatchGrid {
    pub pw: usize,
    pub ph: usize,
    pub stride: usize,
    pub cell_patch: Vec<u32>,
    pub fallback_patch: u32,
}

pub(crate) struct RadiositySolution {
    pub indirect: Vec<[f32; 3]>,
    pub stats: RadiosityStats,
}

#[inline]
fn boost_bounce_albedo(rgb: [f32; 3], sat: f32, max_alb: f32) -> [f32; 3] {
    let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    let s = sat.max(0.0);
    [
        (lum + (rgb[0] - lum) * s).clamp(0.0, max_alb),
        (lum + (rgb[1] - lum) * s).clamp(0.0, max_alb),
        (lum + (rgb[2] - lum) * s).clamp(0.0, max_alb),
    ]
}

/// Extracts surface patches from direct-lit lightmap charts plus pure area-light emitters
/// from `skip: true` emissive triangles (e.g. `UNLIT | EMISSIVE` panels, lava, screens).
pub(crate) fn extract_chart_patches(
    plans: &[ChartPlan],
    tris: &[LightmapTriInput],
    tri_albedos: &[[f32; 3]],
    chart_direct: &[ChartDirectSamples],
    cfg: RadiosityConfig,
) -> ExtractedPatches {
    let stride = cfg.patch_stride.max(1);
    let max_alb = cfg.max_albedo.clamp(0.0, 0.90);
    let mut patches = Vec::with_capacity(plans.len() * 2);
    let mut grids = Vec::with_capacity(plans.len());

    for (plan, (aa_rgb, sample_pos)) in plans.iter().zip(chart_direct.iter()) {
        let tri = &tris[plan.tri_idx];
        let raw_alb = tri_albedos
            .get(plan.tri_idx)
            .copied()
            .unwrap_or([0.5, 0.5, 0.5]);
        let albedo = boost_bounce_albedo(raw_alb, cfg.saturation_boost, max_alb);
        let emissive_rgb = [
            tri.emissive[0].max(0.0),
            tri.emissive[1].max(0.0),
            tri.emissive[2].max(0.0),
        ];

        let w_in = plan.chart_w.saturating_sub(2).max(1);
        let h_in = plan.chart_h.saturating_sub(2).max(1);
        let pw = w_in.div_ceil(stride).max(1);
        let ph = h_in.div_ceil(stride).max(1);
        let mut cell_patch = vec![u32::MAX; pw * ph];
        let mut fallback_patch = u32::MAX;

        for py in 0..ph {
            let ly0 = py * stride;
            let ly1 = ((py + 1) * stride).min(h_in);
            for px in 0..pw {
                let lx0 = px * stride;
                let lx1 = ((px + 1) * stride).min(w_in);

                let mut pos_sum = [0.0f32; 3];
                let mut dir_sum = [0.0f32; 3];
                let mut count = 0u32;

                for ly_in in ly0..ly1 {
                    let v = plan.v_origin + ly_in as f32 * plan.step_v;
                    let row = (ly_in + 1) * plan.chart_w;
                    for lx_in in lx0..lx1 {
                        let u = plan.u_origin + lx_in as f32 * plan.step_u;
                        if !point_in_tri_2d([u, v], plan.tri_uv2d) {
                            continue;
                        }
                        let idx = row + (lx_in + 1);
                        let sp = sample_pos[idx];
                        let rgb = aa_rgb[idx];
                        pos_sum[0] += sp[0];
                        pos_sum[1] += sp[1];
                        pos_sum[2] += sp[2];
                        dir_sum[0] += rgb[0];
                        dir_sum[1] += rgb[1];
                        dir_sum[2] += rgb[2];
                        count += 1;
                    }
                }

                if count > 0 {
                    let inv = 1.0 / count as f32;
                    let pid = patches.len() as u32;
                    patches.push(RadiosityPatch {
                        pos: [pos_sum[0] * inv, pos_sum[1] * inv, pos_sum[2] * inv],
                        normal: tri.normal,
                        albedo,
                        direct_rgb: [dir_sum[0] * inv, dir_sum[1] * inv, dir_sum[2] * inv],
                        emissive_rgb,
                    });
                    cell_patch[py * pw + px] = pid;
                    if fallback_patch == u32::MAX {
                        fallback_patch = pid;
                    }
                }
            }
        }

        // Small triangles falling between luxel centers still emit one representative patch.
        if fallback_patch == u32::MAX {
            let centroid = [
                (tri.p[0][0] + tri.p[1][0] + tri.p[2][0]) * (1.0 / 3.0),
                (tri.p[0][1] + tri.p[1][1] + tri.p[2][1]) * (1.0 / 3.0),
                (tri.p[0][2] + tri.p[1][2] + tri.p[2][2]) * (1.0 / 3.0),
            ];
            let mut dir_sum = [0.0f32; 3];
            let mut count = 0u32;
            for ly_in in 0..h_in {
                let row = (ly_in + 1) * plan.chart_w;
                for lx_in in 0..w_in {
                    let rgb = aa_rgb[row + lx_in + 1];
                    dir_sum[0] += rgb[0];
                    dir_sum[1] += rgb[1];
                    dir_sum[2] += rgb[2];
                    count += 1;
                }
            }
            let inv = if count > 0 { 1.0 / count as f32 } else { 0.0 };
            let pid = patches.len() as u32;
            patches.push(RadiosityPatch {
                pos: centroid,
                normal: tri.normal,
                albedo,
                direct_rgb: [dir_sum[0] * inv, dir_sum[1] * inv, dir_sum[2] * inv],
                emissive_rgb,
            });
            cell_patch.fill(pid);
            fallback_patch = pid;
        }

        grids.push(ChartPatchGrid {
            pw,
            ph,
            stride,
            cell_patch,
            fallback_patch,
        });
    }

    let receiving_count = patches.len();
    let mut emitter_tris = Vec::new();
    for (tri_idx, t) in tris.iter().enumerate() {
        if !t.skip {
            continue;
        }
        let em = [
            t.emissive[0].max(0.0),
            t.emissive[1].max(0.0),
            t.emissive[2].max(0.0),
        ];
        if em[0].max(em[1]).max(em[2]) <= 1e-4 {
            continue;
        }
        let e01 = sub3(t.p[1], t.p[0]);
        let e02 = sub3(t.p[2], t.p[0]);
        let c = [
            e01[1] * e02[2] - e01[2] * e02[1],
            e01[2] * e02[0] - e01[0] * e02[2],
            e01[0] * e02[1] - e01[1] * e02[0],
        ];
        if dot3(c, c) <= 1e-10 {
            continue;
        }
        let centroid = [
            (t.p[0][0] + t.p[1][0] + t.p[2][0]) * (1.0 / 3.0),
            (t.p[0][1] + t.p[1][1] + t.p[2][1]) * (1.0 / 3.0),
            (t.p[0][2] + t.p[1][2] + t.p[2][2]) * (1.0 / 3.0),
        ];
        patches.push(RadiosityPatch {
            pos: centroid,
            normal: t.normal,
            albedo: [0.0; 3],
            direct_rgb: [0.0; 3],
            emissive_rgb: em,
        });
        emitter_tris.push(tri_idx);
    }

    ExtractedPatches {
        patches,
        grids,
        emitter_tris,
        receiving_count,
    }
}

/// Builds the sparse CSR form-factor matrix, runs iterative multi-bounce radiosity, smooths
/// coplanar seams, and syncs solved indirect bounce back into `graph.l_fixed_{r,g,b}`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_and_project_radiosity(
    plans: &[ChartPlan],
    tris: &[LightmapTriInput],
    extracted: &ExtractedPatches,
    scene_bvh: &Bvh,
    graph: &mut LightGraph,
    old_indirect: &[[f32; 3]],
    luxel_size: f32,
    cfg: RadiosityConfig,
) -> RadiositySolution {
    let patches = extracted.patches.as_slice();
    let grids = extracted.grids.as_slice();
    let emitter_tris = extracted.emitter_tris.as_slice();
    let receiving_count = extracted.receiving_count;
    let n = patches.len();
    if receiving_count == 0 || cfg.bounces == 0 {
        return RadiositySolution {
            indirect: vec![[0.0; 3]; n],
            stats: RadiosityStats {
                num_patches: receiving_count,
                num_emitters: emitter_tris.len(),
                num_links: 0,
                bounces_run: 0,
                avg_indirect: [0.0; 3],
                max_indirect: [0.0; 3],
            },
        };
    }

    // BVH over mapped chart triangles (`0..plans.len()`) + skipped emissive triangles (`plans.len()..`).
    let num_plan_tris = plans.len();
    let mut patch_tris = Vec::with_capacity(num_plan_tris + emitter_tris.len());
    for p in plans {
        let t = &tris[p.tri_idx];
        patch_tris.push(Triangle::new(t.p[0], t.p[1], t.p[2]));
    }
    for &tri_idx in emitter_tris {
        let t = &tris[tri_idx];
        patch_tris.push(Triangle::new(t.p[0], t.p[1], t.p[2]));
    }
    let patch_bvh = Bvh::build(patch_tris);

    let side = (cfg.hemisphere_samples.max(4) as f32).sqrt().ceil() as usize;
    let total_samples = side * side;
    let inv_samples = 1.0 / total_samples as f32;
    let max_dist = cfg.max_ray_dist.max(1.0);

    // 1) Parallel CSR form-factor construction via stratified cosine-weighted hemisphere rays.
    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(receiving_count.max(1));
    let chunk_size = receiving_count.div_ceil(threads);
    let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); receiving_count];

    std::thread::scope(|s| {
        for (chunk_idx, row_chunk) in rows.chunks_mut(chunk_size).enumerate() {
            let base_idx = chunk_idx * chunk_size;
            let patch_bvh_ref = &patch_bvh;
            s.spawn(move || {
                let mut hits = Vec::with_capacity(total_samples);
                for (local_i, dst_row) in row_chunk.iter_mut().enumerate() {
                    let pid = base_idx + local_i;
                    let patch = &patches[pid];
                    let (t_axis, b_axis) = surface_basis(patch.normal);
                    let origin = [
                        patch.pos[0] + patch.normal[0] * RAY_BIAS,
                        patch.pos[1] + patch.normal[1] * RAY_BIAS,
                        patch.pos[2] + patch.normal[2] * RAY_BIAS,
                    ];

                    hits.clear();
                    let mut rng = splitmix64_init(pid as u64);
                    let inv_side = 1.0 / side as f32;

                    for sy in 0..side {
                        for sx in 0..side {
                            let u1 = ((sx as f32 + rand_f32(&mut rng)) * inv_side).min(0.995);
                            let u2 = (sy as f32 + rand_f32(&mut rng)) * inv_side;
                            let r = u1.sqrt();
                            let phi = std::f32::consts::TAU * u2;
                            let (sin_p, cos_p) = phi.sin_cos();
                            let lx = r * cos_p;
                            let ly = r * sin_p;
                            let lz = (1.0 - u1).max(0.0).sqrt();

                            let dir = [
                                t_axis[0] * lx + b_axis[0] * ly + patch.normal[0] * lz,
                                t_axis[1] * lx + b_axis[1] * ly + patch.normal[1] * lz,
                                t_axis[2] * lx + b_axis[2] * ly + patch.normal[2] * lz,
                            ];

                            if let Some((hit_idx, t_hit)) =
                                patch_bvh_ref.closest_hit_tri(origin, dir, 1e-4, max_dist)
                            {
                                let hit_n = if hit_idx < num_plan_tris {
                                    tris[plans[hit_idx].tri_idx].normal
                                } else {
                                    tris[emitter_tris[hit_idx - num_plan_tris]].normal
                                };
                                if dot3(dir, hit_n) >= -1e-4 {
                                    continue;
                                }
                                if t_hit > OCCLUDER_EPS + 1e-3
                                    && scene_bvh.any_hit(origin, dir, 1e-4, t_hit - OCCLUDER_EPS)
                                {
                                    continue;
                                }
                                let dst_pid = if hit_idx < num_plan_tris {
                                    let hit_p = [
                                        origin[0] + dir[0] * t_hit,
                                        origin[1] + dir[1] * t_hit,
                                        origin[2] + dir[2] * t_hit,
                                    ];
                                    lookup_hit_patch(&plans[hit_idx], &grids[hit_idx], hit_p)
                                } else {
                                    (receiving_count + (hit_idx - num_plan_tris)) as u32
                                };
                                if dst_pid != pid as u32 {
                                    hits.push(dst_pid);
                                }
                            }
                        }
                    }

                    hits.sort_unstable();
                    let mut k = 0;
                    while k < hits.len() {
                        let dst = hits[k];
                        let mut count = 1usize;
                        while k + count < hits.len() && hits[k + count] == dst {
                            count += 1;
                        }
                        dst_row.push((dst, count as f32 * inv_samples));
                        k += count;
                    }
                }
            });
        }
    });

    let total_links: usize = rows.iter().map(Vec::len).sum();
    let mut row_offsets = Vec::with_capacity(receiving_count + 1);
    let mut col_dst = Vec::with_capacity(total_links);
    let mut col_ff = Vec::with_capacity(total_links);
    row_offsets.push(0u32);
    for row in &rows {
        for &(dst, ff) in row {
            col_dst.push(dst);
            col_ff.push(ff);
        }
        row_offsets.push(col_dst.len() as u32);
    }

    // 2) Strictly contractive iterative multi-bounce transport over CSR.
    let scale = cfg.bounce_scale.max(0.0);
    let mut outgoing: Vec<[f32; 3]> = patches
        .iter()
        .map(|p| {
            [
                p.albedo[0] * p.direct_rgb[0] * scale + p.emissive_rgb[0],
                p.albedo[1] * p.direct_rgb[1] * scale + p.emissive_rgb[1],
                p.albedo[2] * p.direct_rgb[2] * scale + p.emissive_rgb[2],
            ]
        })
        .collect();
    let mut next_outgoing = vec![[0.0f32; 3]; n];
    let mut indirect = vec![[0.0f32; 3]; receiving_count];
    let mut bounces_run = 0usize;

    for _ in 0..cfg.bounces {
        bounces_run += 1;
        let mut max_delta = 0.0f32;
        for i in 0..receiving_count {
            let start = row_offsets[i] as usize;
            let end = row_offsets[i + 1] as usize;
            let mut recv = [0.0f32; 3];
            for e in start..end {
                let j = col_dst[e] as usize;
                let ff = col_ff[e];
                let o = outgoing[j];
                recv[0] += o[0] * ff;
                recv[1] += o[1] * ff;
                recv[2] += o[2] * ff;
            }
            indirect[i][0] += recv[0];
            indirect[i][1] += recv[1];
            indirect[i][2] += recv[2];

            let alb = patches[i].albedo;
            next_outgoing[i] = [alb[0] * recv[0], alb[1] * recv[1], alb[2] * recv[2]];
            max_delta = max_delta.max(recv[0].max(recv[1]).max(recv[2]));
        }
        // Pure emitters inject constant area light on bounce 1 only; subsequent bounces propagate its reflections.
        for slot in &mut next_outgoing[receiving_count..n] {
            *slot = [0.0; 3];
        }
        std::mem::swap(&mut outgoing, &mut next_outgoing);
        if max_delta < cfg.convergence_eps {
            break;
        }
    }

    // 3) Coplanar visibility-guarded smoothing across triangle seams (receiving patches only).
    let approx_patch_size = luxel_size * cfg.patch_stride.max(1) as f32;
    for _ in 0..cfg.smooth_passes {
        indirect = smooth_coplanar_indirect(
            &patches[..receiving_count],
            &indirect,
            scene_bvh,
            approx_patch_size,
        );
    }

    // 4) Hue-preserving perceptual lift so low-luminance bounces read clearly on 8-bit linear lightmaps.
    let mut sum_ind = [0.0f32; 3];
    let mut max_ind = [0.0f32; 3];
    for c in &mut indirect {
        *c = apply_shadow_lift(*c, cfg.shadow_lift);
        sum_ind[0] += c[0];
        sum_ind[1] += c[1];
        sum_ind[2] += c[2];
        max_ind[0] = max_ind[0].max(c[0]);
        max_ind[1] = max_ind[1].max(c[1]);
        max_ind[2] = max_ind[2].max(c[2]);
    }
    let inv_recv = 1.0 / receiving_count as f32;
    let avg_indirect = [
        sum_ind[0] * inv_recv,
        sum_ind[1] * inv_recv,
        sum_ind[2] * inv_recv,
    ];

    // 5) Sync solved radiosity bounce + area emission into `LightGraph` for dynamic entities/doors.
    project_radiosity_to_graph(
        graph,
        old_indirect,
        &patch_bvh,
        scene_bvh,
        plans,
        tris,
        extracted,
        &indirect,
        cfg,
    );

    RadiositySolution {
        indirect,
        stats: RadiosityStats {
            num_patches: receiving_count,
            num_emitters: emitter_tris.len(),
            num_links: total_links,
            bounces_run,
            avg_indirect,
            max_indirect: max_ind,
        },
    }
}

/// Bilinearly reconstructs per-luxel indirect RGB from a chart's coarse patch grid.
pub(crate) fn reconstruct_chart_indirect(
    grid: &ChartPatchGrid,
    indirect: &[[f32; 3]],
    chart_w: usize,
    chart_h: usize,
) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; chart_w * chart_h];
    let inv_stride = 1.0 / grid.stride.max(1) as f32;
    let max_gx = (grid.pw - 1) as f32;
    let max_gy = (grid.ph - 1) as f32;
    let fallback_rgb = indirect[grid.fallback_patch as usize];

    for ly in 0..chart_h {
        let ly_in = ly as f32 - 1.0;
        let gy = ((ly_in + 0.5) * inv_stride - 0.5).clamp(0.0, max_gy);
        let y0 = gy.floor() as usize;
        let y1 = (y0 + 1).min(grid.ph - 1);
        let ty = gy - y0 as f32;
        let row_off = ly * chart_w;

        for lx in 0..chart_w {
            let lx_in = lx as f32 - 1.0;
            let gx = ((lx_in + 0.5) * inv_stride - 0.5).clamp(0.0, max_gx);
            let x0 = gx.floor() as usize;
            let x1 = (x0 + 1).min(grid.pw - 1);
            let tx = gx - x0 as f32;

            let corners = [
                (grid.cell_patch[y0 * grid.pw + x0], (1.0 - tx) * (1.0 - ty)),
                (grid.cell_patch[y0 * grid.pw + x1], tx * (1.0 - ty)),
                (grid.cell_patch[y1 * grid.pw + x0], (1.0 - tx) * ty),
                (grid.cell_patch[y1 * grid.pw + x1], tx * ty),
            ];

            let mut acc = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for (pid, w) in corners {
                if pid != u32::MAX && w > 0.0 {
                    let c = indirect[pid as usize];
                    acc[0] += c[0] * w;
                    acc[1] += c[1] * w;
                    acc[2] += c[2] * w;
                    w_sum += w;
                }
            }
            out[row_off + lx] = if w_sum > 1e-6 {
                let inv = 1.0 / w_sum;
                [acc[0] * inv, acc[1] * inv, acc[2] * inv]
            } else {
                fallback_rgb
            };
        }
    }
    out
}

fn smooth_coplanar_indirect(
    patches: &[RadiosityPatch],
    indirect: &[[f32; 3]],
    scene_bvh: &Bvh,
    approx_patch_size: f32,
) -> Vec<[f32; 3]> {
    let n = patches.len();
    if n <= 1 {
        return indirect.to_vec();
    }
    let smooth_r = (approx_patch_size * 1.35).max(0.45);
    let smooth_r2 = smooth_r * smooth_r;
    let inv_cell = 1.0 / smooth_r;

    let cell_of = |p: [f32; 3]| -> (i32, i32, i32) {
        (
            (p[0] * inv_cell).floor() as i32,
            (p[1] * inv_cell).floor() as i32,
            (p[2] * inv_cell).floor() as i32,
        )
    };

    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::with_capacity(n);
    for (i, p) in patches.iter().enumerate() {
        grid.entry(cell_of(p.pos)).or_default().push(i as u32);
    }

    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(n);
    let chunk_size = n.div_ceil(threads);
    let mut out = vec![[0.0f32; 3]; n];
    let grid_ref = &grid;

    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_size).enumerate() {
            let base = chunk_idx * chunk_size;
            s.spawn(move || {
                for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                    let i = base + local_i;
                    let pi = &patches[i];
                    let ci = indirect[i];
                    let lifted_i = [
                        pi.pos[0] + pi.normal[0] * 0.03,
                        pi.pos[1] + pi.normal[1] * 0.03,
                        pi.pos[2] + pi.normal[2] * 0.03,
                    ];

                    let mut acc = [ci[0] * 2.0, ci[1] * 2.0, ci[2] * 2.0];
                    let mut w_sum = 2.0f32;
                    let (cx, cy, cz) = cell_of(pi.pos);

                    for dz in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                let Some(bucket) = grid_ref.get(&(cx + dx, cy + dy, cz + dz))
                                else {
                                    continue;
                                };
                                for &j_u32 in bucket {
                                    let j = j_u32 as usize;
                                    if j == i {
                                        continue;
                                    }
                                    let pj = &patches[j];
                                    if dot3(pi.normal, pj.normal) < 0.95 {
                                        continue;
                                    }
                                    let delta = sub3(pj.pos, pi.pos);
                                    if dot3(delta, pi.normal).abs() > 0.08 {
                                        continue;
                                    }
                                    let d2 = dot3(delta, delta);
                                    if d2 >= smooth_r2 {
                                        continue;
                                    }
                                    let lifted_j = [
                                        pj.pos[0] + pj.normal[0] * 0.03,
                                        pj.pos[1] + pj.normal[1] * 0.03,
                                        pj.pos[2] + pj.normal[2] * 0.03,
                                    ];
                                    if !scene_bvh.has_line_of_sight(lifted_i, lifted_j) {
                                        continue;
                                    }
                                    let w = 1.0 - d2.sqrt() * inv_cell;
                                    let cj = indirect[j];
                                    acc[0] += cj[0] * w;
                                    acc[1] += cj[1] * w;
                                    acc[2] += cj[2] * w;
                                    w_sum += w;
                                }
                            }
                        }
                    }

                    let inv = 1.0 / w_sum;
                    *dst = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                }
            });
        }
    });

    out
}

#[allow(clippy::too_many_arguments)]
fn project_radiosity_to_graph(
    graph: &mut LightGraph,
    old_indirect: &[[f32; 3]],
    patch_bvh: &Bvh,
    scene_bvh: &Bvh,
    plans: &[ChartPlan],
    tris: &[LightmapTriInput],
    extracted: &ExtractedPatches,
    indirect: &[[f32; 3]],
    cfg: RadiosityConfig,
) {
    let patches = extracted.patches.as_slice();
    let grids = extracted.grids.as_slice();
    let emitter_tris = extracted.emitter_tris.as_slice();
    let receiving_count = extracted.receiving_count;
    let num_plan_tris = plans.len();

    let num_nodes = graph.num_nodes();
    if num_nodes == 0 || patches.is_empty() {
        return;
    }
    assert_eq!(
        old_indirect.len(),
        num_nodes,
        "old_indirect.len() must match graph.num_nodes()"
    );

    let scale = cfg.bounce_scale.max(0.0);
    let mut total_outgoing = Vec::with_capacity(patches.len());
    for (i, p) in patches.iter().enumerate() {
        let ind = if i < receiving_count {
            indirect[i]
        } else {
            [0.0; 3]
        };
        total_outgoing.push([
            p.albedo[0] * (p.direct_rgb[0] * scale + ind[0]) + p.emissive_rgb[0],
            p.albedo[1] * (p.direct_rgb[1] * scale + ind[1]) + p.emissive_rgb[1],
            p.albedo[2] * (p.direct_rgb[2] * scale + ind[2]) + p.emissive_rgb[2],
        ]);
    }

    let golden_angle = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    let mut dirs = [[0.0f32; 3]; NODE_SPHERE_SAMPLES];
    for (k, d) in dirs.iter_mut().enumerate() {
        let y = 1.0 - (2.0 * (k as f32 + 0.5)) / NODE_SPHERE_SAMPLES as f32;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden_angle * k as f32;
        let (s, c) = theta.sin_cos();
        *d = [r * c, y, r * s];
    }

    let max_dist = cfg.max_ray_dist.max(1.0);
    let inv_samples = 1.0 / NODE_SPHERE_SAMPLES as f32;
    let node_pos: Vec<[f32; 3]> = (0..num_nodes)
        .map(|i| [graph.pos_x[i], graph.pos_y[i], graph.pos_z[i]])
        .collect();

    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(num_nodes);
    let chunk_size = num_nodes.div_ceil(threads);
    let mut node_rad: Vec<Option<[f32; 3]>> = vec![None; num_nodes];

    std::thread::scope(|s| {
        for (pos_chunk, out_chunk) in node_pos
            .chunks(chunk_size)
            .zip(node_rad.chunks_mut(chunk_size))
        {
            let total_out_ref = &total_outgoing;
            let dirs_ref = &dirs;
            s.spawn(move || {
                for (&orig, dst) in pos_chunk.iter().zip(out_chunk.iter_mut()) {
                    let mut acc = [0.0f32; 3];
                    let mut hits = 0u32;
                    for &dir in dirs_ref {
                        if let Some((hit_idx, t_hit)) =
                            patch_bvh.closest_hit_tri(orig, dir, 1e-4, max_dist)
                        {
                            let hit_n = if hit_idx < num_plan_tris {
                                tris[plans[hit_idx].tri_idx].normal
                            } else {
                                tris[emitter_tris[hit_idx - num_plan_tris]].normal
                            };
                            if dot3(dir, hit_n) >= -1e-4 {
                                continue;
                            }
                            if t_hit > OCCLUDER_EPS + 1e-3
                                && scene_bvh.any_hit(orig, dir, 1e-4, t_hit - OCCLUDER_EPS)
                            {
                                continue;
                            }
                            let pid = if hit_idx < num_plan_tris {
                                let hit_p = [
                                    orig[0] + dir[0] * t_hit,
                                    orig[1] + dir[1] * t_hit,
                                    orig[2] + dir[2] * t_hit,
                                ];
                                lookup_hit_patch(&plans[hit_idx], &grids[hit_idx], hit_p) as usize
                            } else {
                                receiving_count + (hit_idx - num_plan_tris)
                            };
                            let o = total_out_ref[pid];
                            acc[0] += o[0];
                            acc[1] += o[1];
                            acc[2] += o[2];
                            hits += 1;
                        }
                    }
                    if hits > 0 {
                        *dst = Some([
                            acc[0] * inv_samples,
                            acc[1] * inv_samples,
                            acc[2] * inv_samples,
                        ]);
                    }
                }
            });
        }
    });

    for (i, rad) in node_rad.into_iter().enumerate() {
        if let Some(raw_ind) = rad {
            let ind = apply_shadow_lift(raw_ind, cfg.shadow_lift);
            if cfg.mode == RadiosityMode::IndirectOnly {
                graph.l_fixed_r[i] = ind[0];
                graph.l_fixed_g[i] = ind[1];
                graph.l_fixed_b[i] = ind[2];
            } else {
                let direct_r = (graph.l_fixed_r[i] - old_indirect[i][0]).max(0.0);
                let direct_g = (graph.l_fixed_g[i] - old_indirect[i][1]).max(0.0);
                let direct_b = (graph.l_fixed_b[i] - old_indirect[i][2]).max(0.0);
                graph.l_fixed_r[i] = direct_r + ind[0];
                graph.l_fixed_g[i] = direct_g + ind[1];
                graph.l_fixed_b[i] = direct_b + ind[2];
            }
        }
    }
}

fn lookup_hit_patch(plan: &ChartPlan, grid: &ChartPatchGrid, hit_p: [f32; 3]) -> u32 {
    let u = dot3(hit_p, plan.t_axis);
    let v = dot3(hit_p, plan.b_axis);
    let lx_in = ((u - plan.u_origin) / plan.step_u).round() as isize;
    let ly_in = ((v - plan.v_origin) / plan.step_v).round() as isize;
    let px = (lx_in.max(0) as usize / grid.stride).min(grid.pw - 1);
    let py = (ly_in.max(0) as usize / grid.stride).min(grid.ph - 1);
    let direct = grid.cell_patch[py * grid.pw + px];
    if direct != u32::MAX {
        return direct;
    }
    let y0 = py.saturating_sub(1);
    let y1 = (py + 1).min(grid.ph - 1);
    let x0 = px.saturating_sub(1);
    let x1 = (px + 1).min(grid.pw - 1);
    for ny in y0..=y1 {
        let row = ny * grid.pw;
        for nx in x0..=x1 {
            let pid = grid.cell_patch[row + nx];
            if pid != u32::MAX {
                return pid;
            }
        }
    }
    grid.fallback_patch
}

#[inline]
fn point_in_tri_2d(p: [f32; 2], tri: [[f32; 2]; 3]) -> bool {
    let [a, b, c] = tri;
    let v0 = [b[0] - a[0], b[1] - a[1]];
    let v1 = [c[0] - a[0], c[1] - a[1]];
    let v2 = [p[0] - a[0], p[1] - a[1]];
    let denom = v0[0] * v1[1] - v1[0] * v0[1];
    if denom.abs() <= 1e-10 {
        return false;
    }
    let inv = 1.0 / denom;
    let w1 = (v2[0] * v1[1] - v1[0] * v2[1]) * inv;
    let w2 = (v0[0] * v2[1] - v2[0] * v0[1]) * inv;
    let w0 = 1.0 - w1 - w2;
    w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4
}

#[inline]
fn splitmix64_init(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rand_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // 24-bit mantissa in [0.0, 1.0)
    ((z >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::{BakeConfig, StaticLight, bake_graph_static};
    use crate::graph::GraphBuilder;
    use crate::ini::LightProfile;
    use crate::lightmap::{LightmapConfig, bake_lightmap_atlas_radiosity};

    #[derive(Default)]
    struct BoxBuilder {
        tris: Vec<LightmapTriInput>,
        albedos: Vec<[f32; 3]>,
        bvh_tris: Vec<Triangle>,
    }

    impl BoxBuilder {
        fn push_quad(&mut self, c: [[f32; 3]; 4], normal: [f32; 3], albedo: [f32; 3]) {
            for p in [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] {
                self.tris.push(LightmapTriInput {
                    p,
                    normal,
                    ambient_floor: 0.0,
                    emissive: [0.0; 3],
                    skip: false,
                });
                self.albedos.push(albedo);
                self.bvh_tris.push(Triangle::new(p[0], p[1], p[2]));
            }
        }
    }

    fn build_closed_box(
        min: [f32; 3],
        max: [f32; 3],
        left_albedo: [f32; 3],
        other_albedo: [f32; 3],
    ) -> (Vec<LightmapTriInput>, Vec<[f32; 3]>, Bvh) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let mut b = BoxBuilder::default();

        // Floor (+Y)
        b.push_quad(
            [[x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]],
            [0.0, 1.0, 0.0],
            other_albedo,
        );
        // Ceiling (-Y)
        b.push_quad(
            [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
            [0.0, -1.0, 0.0],
            other_albedo,
        );
        // Left wall (+X)
        b.push_quad(
            [[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]],
            [1.0, 0.0, 0.0],
            left_albedo,
        );
        // Right wall (-X)
        b.push_quad(
            [[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]],
            [-1.0, 0.0, 0.0],
            other_albedo,
        );
        // Back wall (+Z)
        b.push_quad(
            [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],
            [0.0, 0.0, 1.0],
            other_albedo,
        );
        // Front wall (-Z)
        b.push_quad(
            [[x0, y0, z1], [x0, y1, z1], [x1, y1, z1], [x1, y0, z1]],
            [0.0, 0.0, -1.0],
            other_albedo,
        );

        (b.tris, b.albedos, Bvh::build(b.bvh_tris))
    }

    fn white_lamp(pos: [f32; 3], range: f32, intensity: f32) -> StaticLight {
        let falloff_k = 0.12;
        StaticLight {
            pos,
            dir: [0.0, -1.0, 0.0],
            profile: LightProfile {
                range,
                falloff_k,
                f_range: 1.0 / (1.0 + falloff_k * range * range),
                cos_outer: -1.0,
                cos_inner: -1.0,
                cos_search: -1.0,
                color: [1.0, 1.0, 1.0],
                intensity,
            },
        }
    }

    #[test]
    fn cornell_box_red_wall_bleeds_red_onto_white_surfaces_and_graph() {
        let (tris, albedos, bvh) = build_closed_box(
            [-2.0, 0.0, -2.0],
            [2.0, 3.0, 2.0],
            [0.85, 0.05, 0.05],
            [0.65, 0.65, 0.65],
        );
        let mut gb = GraphBuilder::new();
        gb.add_node([0.0, 1.5, 0.0]);
        let mut graph = gb.build();

        let lamp = white_lamp([-1.1, 1.5, 0.0], 10.0, 0.50);
        let bake_cfg = BakeConfig::default();
        let old_ind = bake_graph_static(
            &mut graph,
            &bvh,
            std::slice::from_ref(&lamp),
            &[[0.5; 3]],
            bake_cfg,
        );

        let lm_cfg = LightmapConfig {
            luxel_size: 0.25,
            ..LightmapConfig::default()
        };
        let (atlas, stats) = bake_lightmap_atlas_radiosity(
            &tris,
            &albedos,
            &mut graph,
            &old_ind,
            &bvh,
            None,
            &[lamp],
            bake_cfg,
            lm_cfg,
            RadiosityConfig::default(),
        );

        assert!(stats.num_patches >= 12);
        assert!(stats.num_links > 0);
        assert!(stats.bounces_run >= 2);

        // Sample white floor triangle (tri 0) center: red bounce from the left wall must tint R > B.
        let uv = atlas.tri_uvs[0];
        let cx = ((uv[0][0] + uv[1][0] + uv[2][0]) / 3.0).floor() as usize;
        let cy = ((uv[0][1] + uv[1][1] + uv[2][1]) / 3.0).floor() as usize;
        let px = atlas.luxels[cy * atlas.width + cx];
        let r = (px >> 16) & 0xFF;
        let g = (px >> 8) & 0xFF;
        let b = px & 0xFF;
        assert!(
            r > g + 8 && r > b + 8,
            "expected red color bleed on white floor, got RGB=({r}, {g}, {b})"
        );
        assert!(
            graph.l_fixed_r[0] > graph.l_fixed_b[0] + 0.05,
            "LightGraph node should reflect red wall bleed: r={} b={}",
            graph.l_fixed_r[0],
            graph.l_fixed_b[0]
        );
    }

    #[test]
    fn wall_occluder_blocks_radiosity_bleed_between_rooms() {
        // Two sealed rooms side-by-side: Room A [-4, 0], Room B [0.1, 4.1].
        let (mut tris, mut albedos, _) = build_closed_box(
            [-4.0, 0.0, -2.0],
            [0.0, 3.0, 2.0],
            [0.8, 0.8, 0.8],
            [0.8, 0.8, 0.8],
        );
        let (tris_b, albedos_b, _) = build_closed_box(
            [0.1, 0.0, -2.0],
            [4.1, 3.0, 2.0],
            [0.8, 0.8, 0.8],
            [0.8, 0.8, 0.8],
        );
        let room_b_start = tris.len();
        tris.extend(tris_b);
        albedos.extend(albedos_b);
        let bvh = Bvh::build(
            tris.iter()
                .map(|t| Triangle::new(t.p[0], t.p[1], t.p[2]))
                .collect(),
        );

        let mut gb = GraphBuilder::new();
        gb.add_node([-2.0, 1.5, 0.0]);
        gb.add_node([2.1, 1.5, 0.0]);
        let mut graph = gb.build();

        let lamp = white_lamp([-2.0, 1.5, 0.0], 10.0, 1.5);
        let bake_cfg = BakeConfig::default();
        let old_ind = bake_graph_static(
            &mut graph,
            &bvh,
            std::slice::from_ref(&lamp),
            &[[0.5; 3]; 2],
            bake_cfg,
        );

        let lm_cfg = LightmapConfig {
            luxel_size: 0.30,
            ..LightmapConfig::default()
        };
        let (atlas, _) = bake_lightmap_atlas_radiosity(
            &tris,
            &albedos,
            &mut graph,
            &old_ind,
            &bvh,
            None,
            &[lamp],
            bake_cfg,
            lm_cfg,
            RadiosityConfig::default(),
        );

        // Room B floor (index `room_b_start`) must remain completely dark.
        let uv = atlas.tri_uvs[room_b_start];
        let cx = ((uv[0][0] + uv[1][0] + uv[2][0]) / 3.0).floor() as usize;
        let cy = ((uv[0][1] + uv[1][1] + uv[2][1]) / 3.0).floor() as usize;
        assert_eq!(
            atlas.luxels[cy * atlas.width + cx],
            0,
            "sealed wall must block all radiosity into Room B"
        );
        assert_eq!(graph.l_fixed_r[1], 0.0);
    }

    #[test]
    fn radiosity_bake_is_deterministic_bit_for_bit() {
        let (tris, albedos, bvh) = build_closed_box(
            [-2.0, 0.0, -2.0],
            [2.0, 3.0, 2.0],
            [0.8, 0.3, 0.2],
            [0.6, 0.6, 0.6],
        );
        let lamp = white_lamp([0.0, 2.2, 0.0], 10.0, 1.0);
        let bake_cfg = BakeConfig::default();
        let lm_cfg = LightmapConfig {
            luxel_size: 0.30,
            ..LightmapConfig::default()
        };

        let run = || {
            let mut gb = GraphBuilder::new();
            gb.add_node([0.0, 1.5, 0.0]);
            let mut graph = gb.build();
            let old_ind = bake_graph_static(
                &mut graph,
                &bvh,
                std::slice::from_ref(&lamp),
                &[[0.5; 3]],
                bake_cfg,
            );
            let (atlas, stats) = bake_lightmap_atlas_radiosity(
                &tris,
                &albedos,
                &mut graph,
                &old_ind,
                &bvh,
                None,
                std::slice::from_ref(&lamp),
                bake_cfg,
                lm_cfg,
                RadiosityConfig::default(),
            );
            (atlas, graph, stats)
        };

        let (a1, g1, s1) = run();
        let (a2, g2, s2) = run();
        assert_eq!(a1, a2);
        assert_eq!(g1, g2);
        assert_eq!(s1, s2);
    }

    #[test]
    fn emissive_unlit_panel_lights_room_without_point_lights() {
        let (mut tris, mut albedos, _) = build_closed_box(
            [-2.0, 0.0, -2.0],
            [2.0, 3.0, 2.0],
            [0.65, 0.65, 0.65],
            [0.65, 0.65, 0.65],
        );
        // Add a skipped (UNLIT) glowing amber panel flush in front of the left wall.
        let panel = [
            [-1.95, 0.8, -1.0],
            [-1.95, 2.2, -1.0],
            [-1.95, 2.2, 1.0],
            [-1.95, 0.8, 1.0],
        ];
        for p in [
            [panel[0], panel[1], panel[2]],
            [panel[0], panel[2], panel[3]],
        ] {
            tris.push(LightmapTriInput {
                p,
                normal: [1.0, 0.0, 0.0],
                ambient_floor: 0.0,
                emissive: [2.2, 0.7, 0.15],
                skip: true,
            });
            albedos.push([0.9, 0.35, 0.1]);
        }
        let bvh = Bvh::build(
            tris.iter()
                .map(|t| Triangle::new(t.p[0], t.p[1], t.p[2]))
                .collect(),
        );

        let mut gb = GraphBuilder::new();
        gb.add_node([0.0, 1.5, 0.0]);
        let mut graph = gb.build();
        let bake_cfg = BakeConfig::default();
        let old_ind = bake_graph_static(&mut graph, &bvh, &[], &[[0.5; 3]], bake_cfg);

        let lm_cfg = LightmapConfig {
            luxel_size: 0.30,
            ..LightmapConfig::default()
        };
        let (atlas, stats) = bake_lightmap_atlas_radiosity(
            &tris,
            &albedos,
            &mut graph,
            &old_ind,
            &bvh,
            None,
            &[],
            bake_cfg,
            lm_cfg,
            RadiosityConfig::default(),
        );

        assert_eq!(stats.num_emitters, 2);
        // Opposite right wall (tri index 6) and LightGraph node must receive warm amber area light.
        let uv = atlas.tri_uvs[6];
        let cx = ((uv[0][0] + uv[1][0] + uv[2][0]) / 3.0).floor() as usize;
        let cy = ((uv[0][1] + uv[1][1] + uv[2][1]) / 3.0).floor() as usize;
        let px = atlas.luxels[cy * atlas.width + cx];
        let r = (px >> 16) & 0xFF;
        let g = (px >> 8) & 0xFF;
        let b = px & 0xFF;
        assert!(
            r > 40 && r > g + 15 && g > b + 5,
            "expected warm area light on opposite wall, got RGB=({r}, {g}, {b})"
        );
        assert!(
            graph.l_fixed_r[0] > graph.l_fixed_b[0] + 0.05,
            "LightGraph node should receive emissive panel glow: r={} b={}",
            graph.l_fixed_r[0],
            graph.l_fixed_b[0]
        );
    }
}
