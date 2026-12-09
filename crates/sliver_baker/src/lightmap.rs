//! Offline static lightmap atlas baker (100% safe Rust, parallel via `std::thread::scope`).

use crate::direct::{
    BakeConfig, StaticLight, eval_point_direct_rgb, eval_point_static_rgb, prepare_lights,
    quantize_light_u8, soft_compress_rgb,
};
use crate::graph::LightGraph;
use crate::radiosity::{
    RadiosityConfig, RadiosityMode, RadiosityStats, extract_chart_patches,
    reconstruct_chart_indirect, solve_and_project_radiosity,
};
use crate::raycast::{Bvh, dot3, sub3};

/// Sentinel UV coordinate marking triangles without a lightmap chart (e.g. sky or degenerate).
pub const UNMAPPED_LM_UV: [[f32; 2]; 3] = [[-1.0, -1.0]; 3];

/// Linear RGB contrast threshold against 8-neighbors that triggers adaptive 2x2 RGSS supersampling.
const EDGE_AA_THRESHOLD: f32 = 0.06;
/// Rotated-grid 2x2 sub-luxel offsets (breaks axis-aligned staircase aliasing on diagonal shadows).
const RGSS_OFFSETS: [(f32, f32); 4] = [
    (-0.375, -0.125),
    (0.125, -0.375),
    (0.375, 0.125),
    (-0.125, 0.375),
];

/// Input triangle geometry for offline lightmap baking.
#[derive(Debug, Clone, Copy)]
pub struct LightmapTriInput {
    pub p: [[f32; 3]; 3],
    pub normal: [f32; 3],
    /// Per-triangle additive ambient floor (e.g. base ambient + sector light).
    pub ambient_floor: f32,
    /// Linear RGB area emission for offline radiosity (works even when `skip` is true).
    pub emissive: [f32; 3],
    /// When true, skips atlas allocation and writes `UNMAPPED_LM_UV`.
    pub skip: bool,
}

/// Parameters controlling lightmap luxel density and atlas layout.
#[derive(Debug, Clone, Copy)]
pub struct LightmapConfig {
    /// World meters per luxel (smaller = sharper shadows, larger atlas).
    pub luxel_size: f32,
    /// Maximum interior luxels per triangle axis (excludes 1-luxel gutter per side).
    pub max_chart_dim: usize,
    /// Power-of-two atlas width in luxels (allows bit-shift row addressing in the rasterizer).
    pub atlas_width: usize,
    /// Rule 3A soft compression threshold (matches runtime `SOFT_THRESHOLD`).
    pub soft_threshold: f32,
}

impl Default for LightmapConfig {
    fn default() -> Self {
        Self {
            luxel_size: 0.15,
            max_chart_dim: 64,
            atlas_width: 1024,
            soft_threshold: 0.85,
        }
    }
}

/// Baked static lightmap atlas ready for `.slvg` persistence and software rasterization.
#[derive(Debug, Clone, PartialEq)]
pub struct LightmapAtlas {
    pub width: usize,
    pub height: usize,
    /// Packed `0x00RRGGBB` pre-compressed luxels (`width * height`).
    pub luxels: Vec<u32>,
    /// Per-triangle lightmap UVs in luxel coordinates (`UNMAPPED_LM_UV` if unmapped).
    pub tri_uvs: Vec<[[f32; 2]; 3]>,
}

pub(crate) struct ChartPlan {
    pub(crate) tri_idx: usize,
    pub(crate) chart_w: usize,
    pub(crate) chart_h: usize,
    pub(crate) ox: usize,
    pub(crate) oy: usize,
    pub(crate) u_origin: f32,
    pub(crate) v_origin: f32,
    pub(crate) step_u: f32,
    pub(crate) step_v: f32,
    pub(crate) t_axis: [f32; 3],
    pub(crate) b_axis: [f32; 3],
    pub(crate) tri_uv2d: [[f32; 2]; 3],
}

type PackedPlans = (usize, usize, Vec<ChartPlan>, Vec<[[f32; 2]; 3]>);
pub(crate) type ChartDirectSamples = (Vec<[f32; 3]>, Vec<[f32; 3]>);

fn build_and_pack_charts(tris: &[LightmapTriInput], lm_cfg: LightmapConfig) -> PackedPlans {
    let atlas_w = lm_cfg.atlas_width.max(64).next_power_of_two();
    let max_in = lm_cfg.max_chart_dim.clamp(2, atlas_w - 2);
    let luxel_size = lm_cfg.luxel_size.max(0.05);

    let mut plans = Vec::with_capacity(tris.len());
    for (tri_idx, t) in tris.iter().enumerate() {
        if t.skip {
            continue;
        }
        let e01 = sub3(t.p[1], t.p[0]);
        let e02 = sub3(t.p[2], t.p[0]);
        let area2 = dot3(cross3(e01, e02), cross3(e01, e02));
        if area2 <= 1e-10 {
            continue;
        }

        let (t_axis, b_axis) = surface_basis(t.normal);
        let uv2d = [
            [dot3(t.p[0], t_axis), dot3(t.p[0], b_axis)],
            [dot3(t.p[1], t_axis), dot3(t.p[1], b_axis)],
            [dot3(t.p[2], t_axis), dot3(t.p[2], b_axis)],
        ];
        let u_min = uv2d[0][0].min(uv2d[1][0]).min(uv2d[2][0]);
        let u_max = uv2d[0][0].max(uv2d[1][0]).max(uv2d[2][0]);
        let v_min = uv2d[0][1].min(uv2d[1][1]).min(uv2d[2][1]);
        let v_max = uv2d[0][1].max(uv2d[1][1]).max(uv2d[2][1]);

        // Snap chart bounds to a shared world-space luxel grid so coplanar triangles align seamlessly.
        let u_origin = (u_min / luxel_size).floor() * luxel_size;
        let u_end = ((u_max / luxel_size).ceil() * luxel_size).max(u_origin + luxel_size);
        let v_origin = (v_min / luxel_size).floor() * luxel_size;
        let v_end = ((v_max / luxel_size).ceil() * luxel_size).max(v_origin + luxel_size);
        let cells_u = (((u_end - u_origin) / luxel_size).round() as usize).max(1);
        let cells_v = (((v_end - v_origin) / luxel_size).round() as usize).max(1);
        let w_in = (cells_u + 1).min(max_in);
        let h_in = (cells_v + 1).min(max_in);
        let step_u = ((u_end - u_origin) / (w_in - 1) as f32).max(1e-5);
        let step_v = ((v_end - v_origin) / (h_in - 1) as f32).max(1e-5);

        plans.push(ChartPlan {
            tri_idx,
            chart_w: w_in + 2,
            chart_h: h_in + 2,
            ox: 0,
            oy: 0,
            u_origin,
            v_origin,
            step_u,
            step_v,
            t_axis,
            b_axis,
            tri_uv2d: uv2d,
        });
    }

    if plans.is_empty() {
        return (atlas_w, 1, plans, vec![UNMAPPED_LM_UV; tris.len()]);
    }

    // Shelf-pack sorted by chart height descending for tight atlas utilization.
    plans.sort_unstable_by(|a, b| {
        b.chart_h
            .cmp(&a.chart_h)
            .then_with(|| b.chart_w.cmp(&a.chart_w))
            .then_with(|| a.tri_idx.cmp(&b.tri_idx))
    });

    let mut cur_x = 0usize;
    let mut cur_y = 0usize;
    let mut shelf_h = 0usize;
    for plan in &mut plans {
        if cur_x + plan.chart_w > atlas_w {
            cur_y += shelf_h;
            cur_x = 0;
            shelf_h = 0;
        }
        plan.ox = cur_x;
        plan.oy = cur_y;
        cur_x += plan.chart_w;
        shelf_h = shelf_h.max(plan.chart_h);
    }
    let atlas_h = (cur_y + shelf_h).max(1);

    let mut tri_uvs = vec![UNMAPPED_LM_UV; tris.len()];
    for plan in &plans {
        let mut uvs = [[0.0f32; 2]; 3];
        for (k, p2) in plan.tri_uv2d.iter().enumerate() {
            let lu = plan.ox as f32 + 1.5 + (p2[0] - plan.u_origin) / plan.step_u;
            let lv = plan.oy as f32 + 1.5 + (p2[1] - plan.v_origin) / plan.step_v;
            uvs[k] = [lu, lv];
        }
        tri_uvs[plan.tri_idx] = uvs;
    }

    (atlas_w, atlas_h, plans, tri_uvs)
}

fn assemble_atlas(
    plans: &[ChartPlan],
    chart_pixels: &[Vec<u32>],
    atlas_w: usize,
    atlas_h: usize,
    tri_uvs: Vec<[[f32; 2]; 3]>,
) -> LightmapAtlas {
    let mut luxels = vec![0u32; atlas_w * atlas_h];
    for (plan, pixels) in plans.iter().zip(chart_pixels) {
        for ly in 0..plan.chart_h {
            let src_off = ly * plan.chart_w;
            let dst_off = (plan.oy + ly) * atlas_w + plan.ox;
            luxels[dst_off..dst_off + plan.chart_w]
                .copy_from_slice(&pixels[src_off..src_off + plan.chart_w]);
        }
    }
    LightmapAtlas {
        width: atlas_w,
        height: atlas_h,
        luxels,
        tri_uvs,
    }
}

/// Packs and bakes a static lightmap atlas in parallel across CPU cores.
#[allow(clippy::too_many_arguments)]
pub fn bake_lightmap_atlas(
    tris: &[LightmapTriInput],
    graph: &LightGraph,
    indirect_nodes: &[[f32; 3]],
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[StaticLight],
    bake_cfg: BakeConfig,
    lm_cfg: LightmapConfig,
) -> LightmapAtlas {
    let (atlas_w, atlas_h, plans, tri_uvs) = build_and_pack_charts(tris, lm_cfg);
    if plans.is_empty() {
        return LightmapAtlas {
            width: atlas_w,
            height: 1,
            luxels: vec![0; atlas_w],
            tri_uvs,
        };
    }

    let n = graph.num_nodes();
    assert_eq!(
        indirect_nodes.len(),
        n,
        "indirect_nodes.len() must match num_nodes"
    );
    let mut ind_r = Vec::with_capacity(n);
    let mut ind_g = Vec::with_capacity(n);
    let mut ind_b = Vec::with_capacity(n);
    for c in indirect_nodes {
        ind_r.push(c[0]);
        ind_g.push(c[1]);
        ind_b.push(c[2]);
    }
    let ind = [ind_r.as_slice(), ind_g.as_slice(), ind_b.as_slice()];
    let prepared = prepare_lights(lights, bvh);
    let prepared_ref = prepared.as_slice();

    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(plans.len().max(1));

    let mut chart_pixels: Vec<Vec<u32>> = vec![Vec::new(); plans.len()];
    let chunk_size = plans.len().div_ceil(threads);

    std::thread::scope(|s| {
        for (plan_chunk, out_chunk) in plans
            .chunks(chunk_size)
            .zip(chart_pixels.chunks_mut(chunk_size))
        {
            s.spawn(move || {
                for (plan, dst) in plan_chunk.iter().zip(out_chunk.iter_mut()) {
                    let tri = &tris[plan.tri_idx];
                    let (aa_rgb, sample_pos) = bake_chart_direct_and_aa(
                        plan,
                        tri,
                        Some((graph, ind)),
                        bvh,
                        sky_bvh,
                        prepared_ref,
                        bake_cfg,
                    );
                    *dst = smooth_and_pack_chart(
                        plan,
                        tri,
                        &aa_rgb,
                        &sample_pos,
                        bvh,
                        lm_cfg.soft_threshold,
                    );
                }
            });
        }
    });

    assemble_atlas(&plans, &chart_pixels, atlas_w, atlas_h, tri_uvs)
}

/// Packs and bakes a static lightmap atlas with multi-bounce diffuse patch radiosity,
/// updating `graph.l_fixed_{r,g,b}` so dynamic entities and doors match the radiosity color bleed.
#[allow(clippy::too_many_arguments)]
pub fn bake_lightmap_atlas_radiosity(
    tris: &[LightmapTriInput],
    tri_albedos: &[[f32; 3]],
    graph: &mut LightGraph,
    old_indirect_nodes: &[[f32; 3]],
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[StaticLight],
    bake_cfg: BakeConfig,
    lm_cfg: LightmapConfig,
    rad_cfg: RadiosityConfig,
) -> (LightmapAtlas, RadiosityStats) {
    if !rad_cfg.enabled || rad_cfg.mode == RadiosityMode::LegacyGraph {
        let atlas = bake_lightmap_atlas(
            tris,
            graph,
            old_indirect_nodes,
            bvh,
            sky_bvh,
            lights,
            bake_cfg,
            lm_cfg,
        );
        return (atlas, RadiosityStats::default());
    }

    let (atlas_w, atlas_h, plans, tri_uvs) = build_and_pack_charts(tris, lm_cfg);
    if plans.is_empty() {
        return (
            LightmapAtlas {
                width: atlas_w,
                height: 1,
                luxels: vec![0; atlas_w],
                tri_uvs,
            },
            RadiosityStats::default(),
        );
    }

    let prepared = prepare_lights(lights, bvh);
    let prepared_ref = prepared.as_slice();
    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(plans.len().max(1));
    let chunk_size = plans.len().div_ceil(threads);

    // Stage 1: direct lighting + adaptive 2x2 RGSS on shadow edges (no graph indirect yet).
    let mut chart_direct: Vec<ChartDirectSamples> = vec![(Vec::new(), Vec::new()); plans.len()];
    std::thread::scope(|s| {
        for (plan_chunk, out_chunk) in plans
            .chunks(chunk_size)
            .zip(chart_direct.chunks_mut(chunk_size))
        {
            s.spawn(move || {
                for (plan, dst) in plan_chunk.iter().zip(out_chunk.iter_mut()) {
                    *dst = bake_chart_direct_and_aa(
                        plan,
                        &tris[plan.tri_idx],
                        None,
                        bvh,
                        sky_bvh,
                        prepared_ref,
                        bake_cfg,
                    );
                }
            });
        }
    });

    if rad_cfg.mode == RadiosityMode::DirectOnly {
        let mut chart_pixels: Vec<Vec<u32>> = vec![Vec::new(); plans.len()];
        std::thread::scope(|s| {
            for ((plan_chunk, direct_chunk), out_chunk) in plans
                .chunks(chunk_size)
                .zip(chart_direct.chunks(chunk_size))
                .zip(chart_pixels.chunks_mut(chunk_size))
            {
                s.spawn(move || {
                    for ((plan, (aa_rgb, sample_pos)), dst) in plan_chunk
                        .iter()
                        .zip(direct_chunk.iter())
                        .zip(out_chunk.iter_mut())
                    {
                        *dst = smooth_and_pack_chart(
                            plan,
                            &tris[plan.tri_idx],
                            aa_rgb,
                            sample_pos,
                            bvh,
                            lm_cfg.soft_threshold,
                        );
                    }
                });
            }
        });
        for (i, ind) in old_indirect_nodes.iter().enumerate() {
            graph.l_fixed_r[i] = (graph.l_fixed_r[i] - ind[0]).max(0.0);
            graph.l_fixed_g[i] = (graph.l_fixed_g[i] - ind[1]).max(0.0);
            graph.l_fixed_b[i] = (graph.l_fixed_b[i] - ind[2]).max(0.0);
        }
        return (
            assemble_atlas(&plans, &chart_pixels, atlas_w, atlas_h, tri_uvs),
            RadiosityStats::default(),
        );
    }

    // Stage 2: extract surface patches (+ skipped emissive area lights), solve radiosity, and sync LightGraph.
    let extracted = extract_chart_patches(&plans, tris, tri_albedos, &chart_direct, rad_cfg);
    let luxel_size = lm_cfg.luxel_size.max(0.05);
    let solution = solve_and_project_radiosity(
        &plans,
        tris,
        &extracted,
        bvh,
        graph,
        old_indirect_nodes,
        luxel_size,
        rad_cfg,
    );

    // Stage 3: reconstruct smooth bilinear indirect per luxel, combine (or isolate), filter & pack.
    let indirect_only = rad_cfg.mode == RadiosityMode::IndirectOnly;
    let mut chart_pixels: Vec<Vec<u32>> = vec![Vec::new(); plans.len()];
    let indirect_ref = solution.indirect.as_slice();
    let grids_ref = extracted.grids.as_slice();
    std::thread::scope(|s| {
        for (((plan_chunk, grid_chunk), direct_chunk), out_chunk) in plans
            .chunks(chunk_size)
            .zip(grids_ref.chunks(chunk_size))
            .zip(chart_direct.chunks(chunk_size))
            .zip(chart_pixels.chunks_mut(chunk_size))
        {
            s.spawn(move || {
                for (((plan, grid), (aa_rgb, sample_pos)), dst) in plan_chunk
                    .iter()
                    .zip(grid_chunk.iter())
                    .zip(direct_chunk.iter())
                    .zip(out_chunk.iter_mut())
                {
                    let ind_luxels =
                        reconstruct_chart_indirect(grid, indirect_ref, plan.chart_w, plan.chart_h);
                    let mut tri_pack = tris[plan.tri_idx];
                    let combined: Vec<[f32; 3]> = if indirect_only {
                        tri_pack.ambient_floor = 0.0;
                        ind_luxels
                    } else {
                        aa_rgb
                            .iter()
                            .zip(ind_luxels.iter())
                            .map(|(d, ind)| [d[0] + ind[0], d[1] + ind[1], d[2] + ind[2]])
                            .collect()
                    };
                    *dst = smooth_and_pack_chart(
                        plan,
                        &tri_pack,
                        &combined,
                        sample_pos,
                        bvh,
                        lm_cfg.soft_threshold,
                    );
                }
            });
        }
    });

    (
        assemble_atlas(&plans, &chart_pixels, atlas_w, atlas_h, tri_uvs),
        solution.stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn bake_chart_direct_and_aa(
    plan: &ChartPlan,
    tri: &LightmapTriInput,
    graph_indirect: Option<(&LightGraph, [&[f32]; 3])>,
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[crate::direct::PreparedLight<'_>],
    bake_cfg: BakeConfig,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let w = plan.chart_w;
    let h = plan.chart_h;
    let total = w * h;
    let centroid = [
        (tri.p[0][0] + tri.p[1][0] + tri.p[2][0]) * (1.0 / 3.0),
        (tri.p[0][1] + tri.p[1][1] + tri.p[2][1]) * (1.0 / 3.0),
        (tri.p[0][2] + tri.p[1][2] + tri.p[2][2]) * (1.0 / 3.0),
    ];

    let plane_d = dot3(tri.p[0], tri.normal);
    let max_extrap = plan.step_u.max(plan.step_v) * 1.5;
    let lift = 0.025f32;
    let mut raw_rgb = vec![[0.0f32; 3]; total];
    let mut sample_pos = vec![[0.0f32; 3]; total];

    let eval_pt = |p: [f32; 3]| -> [f32; 3] {
        if let Some((graph, indirect_rgb)) = graph_indirect {
            eval_point_static_rgb(
                graph,
                indirect_rgb,
                bvh,
                sky_bvh,
                lights,
                p,
                tri.normal,
                bake_cfg,
            )
        } else {
            eval_point_direct_rgb(bvh, sky_bvh, lights, p, tri.normal, bake_cfg)
        }
    };

    // Pass 1: base center evaluation per luxel.
    for ly in 0..h {
        let v = plan.v_origin + (ly as f32 - 1.0) * plan.step_v;
        let row_off = ly * w;
        for lx in 0..w {
            let u = plan.u_origin + (lx as f32 - 1.0) * plan.step_u;
            let sample_p = resolve_chart_sample_pos(
                tri.p,
                tri.normal,
                plan.t_axis,
                plan.b_axis,
                plan.tri_uv2d,
                centroid,
                plane_d,
                u,
                v,
                max_extrap,
                bvh,
            );
            sample_pos[row_off + lx] = sample_p;
            raw_rgb[row_off + lx] = eval_pt(sample_p);
        }
    }

    // Pass 2: adaptive 2x2 RGSS refinement only on shadow / high-contrast edges.
    let mut aa_rgb = raw_rgb.clone();
    for ly in 0..h {
        let v = plan.v_origin + (ly as f32 - 1.0) * plan.step_v;
        let y0 = ly.saturating_sub(1);
        let y1 = (ly + 1).min(h - 1);
        for lx in 0..w {
            let idx = ly * w + lx;
            let c_rgb = raw_rgb[idx];
            let x0 = lx.saturating_sub(1);
            let x1 = (lx + 1).min(w - 1);

            let mut is_edge = false;
            'nb: for ny in y0..=y1 {
                let nrow = ny * w;
                for nx in x0..=x1 {
                    if rgb_max_diff(c_rgb, raw_rgb[nrow + nx]) > EDGE_AA_THRESHOLD {
                        is_edge = true;
                        break 'nb;
                    }
                }
            }
            if !is_edge {
                continue;
            }

            let u = plan.u_origin + (lx as f32 - 1.0) * plan.step_u;
            let cp = sample_pos[idx];
            let lifted_c = [
                cp[0] + tri.normal[0] * lift,
                cp[1] + tri.normal[1] * lift,
                cp[2] + tri.normal[2] * lift,
            ];
            let mut acc = c_rgb;
            for &(ou, ov) in &RGSS_OFFSETS {
                let sub_p = resolve_chart_sample_pos(
                    tri.p,
                    tri.normal,
                    plan.t_axis,
                    plan.b_axis,
                    plan.tri_uv2d,
                    centroid,
                    plane_d,
                    u + ou * plan.step_u,
                    v + ov * plan.step_v,
                    max_extrap,
                    bvh,
                );
                let lifted_s = [
                    sub_p[0] + tri.normal[0] * lift,
                    sub_p[1] + tri.normal[1] * lift,
                    sub_p[2] + tri.normal[2] * lift,
                ];
                let s_rgb = if seg_clear(bvh, lifted_c, lifted_s) {
                    eval_pt(sub_p)
                } else {
                    c_rgb
                };
                acc[0] += s_rgb[0];
                acc[1] += s_rgb[1];
                acc[2] += s_rgb[2];
            }
            aa_rgb[idx] = [acc[0] * 0.2, acc[1] * 0.2, acc[2] * 0.2];
        }
    }

    (aa_rgb, sample_pos)
}

fn smooth_and_pack_chart(
    plan: &ChartPlan,
    tri: &LightmapTriInput,
    aa_rgb: &[[f32; 3]],
    sample_pos: &[[f32; 3]],
    bvh: &Bvh,
    soft_threshold: f32,
) -> Vec<u32> {
    let w = plan.chart_w;
    let h = plan.chart_h;
    let lift = 0.025f32;
    let mut out = vec![0u32; w * h];

    // Pass 3: visibility-guarded 3x3 smoothing in linear space, then soft-compress & pack.
    for ly in 0..h {
        let y0 = ly.saturating_sub(1);
        let y1 = (ly + 1).min(h - 1);
        for lx in 0..w {
            let idx = ly * w + lx;
            let c_rgb = aa_rgb[idx];
            let cp = sample_pos[idx];
            let lifted_c = [
                cp[0] + tri.normal[0] * lift,
                cp[1] + tri.normal[1] * lift,
                cp[2] + tri.normal[2] * lift,
            ];
            let x0 = lx.saturating_sub(1);
            let x1 = (lx + 1).min(w - 1);

            let mut sum = [c_rgb[0] * 6.0, c_rgb[1] * 6.0, c_rgb[2] * 6.0];
            let mut w_sum = 6.0f32;
            for ny in y0..=y1 {
                let dy = ny.abs_diff(ly);
                let nrow = ny * w;
                for nx in x0..=x1 {
                    let dx = nx.abs_diff(lx);
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nidx = nrow + nx;
                    let n_rgb = aa_rgb[nidx];
                    if rgb_max_diff(c_rgb, n_rgb) > 0.02 {
                        let np = sample_pos[nidx];
                        let lifted_n = [
                            np[0] + tri.normal[0] * lift,
                            np[1] + tri.normal[1] * lift,
                            np[2] + tri.normal[2] * lift,
                        ];
                        if !seg_clear(bvh, lifted_c, lifted_n) {
                            continue;
                        }
                    }
                    let wt = if dx + dy == 1 { 2.0f32 } else { 1.0f32 };
                    sum[0] += n_rgb[0] * wt;
                    sum[1] += n_rgb[1] * wt;
                    sum[2] += n_rgb[2] * wt;
                    w_sum += wt;
                }
            }
            let inv_w = 1.0 / w_sum;
            let rgb = [
                sum[0] * inv_w + tri.ambient_floor,
                sum[1] * inv_w + tri.ambient_floor,
                sum[2] * inv_w + tri.ambient_floor,
            ];
            let comp = soft_compress_rgb(rgb, soft_threshold);
            let r = u32::from(quantize_light_u8(comp[0]));
            let g = u32::from(quantize_light_u8(comp[1]));
            let b = u32::from(quantize_light_u8(comp[2]));
            out[idx] = (r << 16) | (g << 8) | b;
        }
    }
    out
}

#[inline]
fn rgb_max_diff(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}

#[inline]
fn seg_clear(bvh: &Bvh, a: [f32; 3], b: [f32; 3]) -> bool {
    let d = sub3(b, a);
    dot3(d, d) <= 1e-6 || bvh.has_line_of_sight(a, b)
}

/// Resolves the 3D world-space sample point for a chart luxel at `(u, v)`.
/// Uses the exact coplanar position when within `max_extrap` of the triangle and unobstructed
/// (with a 2.5 cm overshoot check so luxels flush against walls or stair risers fall back cleanly
/// inside the triangle instead of self-shadowing or leaking across corners).
#[allow(clippy::too_many_arguments)]
pub fn resolve_chart_sample_pos(
    tri_p: [[f32; 3]; 3],
    normal: [f32; 3],
    t_axis: [f32; 3],
    b_axis: [f32; 3],
    tri_uv2d: [[f32; 2]; 3],
    centroid: [f32; 3],
    plane_d: f32,
    u: f32,
    v: f32,
    max_extrap: f32,
    bvh: &Bvh,
) -> [f32; 3] {
    let planar_p = [
        t_axis[0] * u + b_axis[0] * v + normal[0] * plane_d,
        t_axis[1] * u + b_axis[1] * v + normal[1] * plane_d,
        t_axis[2] * u + b_axis[2] * v + normal[2] * plane_d,
    ];
    let (w0, w1, w2) = clamped_barycentric_2d([u, v], tri_uv2d[0], tri_uv2d[1], tri_uv2d[2]);
    let clamped_p = [
        tri_p[0][0] * w0 + tri_p[1][0] * w1 + tri_p[2][0] * w2,
        tri_p[0][1] * w0 + tri_p[1][1] * w1 + tri_p[2][1] * w2,
        tri_p[0][2] * w0 + tri_p[1][2] * w1 + tri_p[2][2] * w2,
    ];
    let inward_p = inset_toward(clamped_p, centroid, 0.035);

    let d = sub3(planar_p, clamped_p);
    if dot3(d, d) <= max_extrap * max_extrap {
        let lift = 0.025f32;
        let lifted_in = [
            inward_p[0] + normal[0] * lift,
            inward_p[1] + normal[1] * lift,
            inward_p[2] + normal[2] * lift,
        ];
        let lifted_pl = [
            planar_p[0] + normal[0] * lift,
            planar_p[1] + normal[1] * lift,
            planar_p[2] + normal[2] * lift,
        ];
        let seg = sub3(lifted_pl, lifted_in);
        let seg_len2 = dot3(seg, seg);
        if seg_len2 <= 1e-8 {
            return planar_p;
        }
        let seg_len = seg_len2.sqrt();
        let inv = 1.0 / seg_len;
        let dir = [seg[0] * inv, seg[1] * inv, seg[2] * inv];
        if !bvh.any_hit(lifted_in, dir, 1e-4, seg_len + 0.025) {
            return planar_p;
        }
    }
    inward_p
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
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// World-aligned orthonormal tangent frame `(T, B)` for a surface normal `n`.
pub fn surface_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let ref_axis = if n[1].abs() > 0.7 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t = normalize3(cross3(ref_axis, n));
    let b = normalize3(cross3(n, t));
    (t, b)
}

#[inline]
pub fn inset_toward(p: [f32; 3], centroid: [f32; 3], max_shift: f32) -> [f32; 3] {
    let d = sub3(centroid, p);
    let dist = dot3(d, d).sqrt();
    if dist <= 1e-5 {
        return p;
    }
    let shift = max_shift.min(dist * 0.25);
    let s = shift / dist;
    [p[0] + d[0] * s, p[1] + d[1] * s, p[2] + d[2] * s]
}

/// Returns barycentric weights `(w0, w1, w2)` of `p` clamped to triangle `(a, b, c)` in 2D.
fn clamped_barycentric_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> (f32, f32, f32) {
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
            return (w0, w1, w2);
        }
    }

    // Outside triangle: pick the closest point across the 3 edges.
    let edges = [
        (a, b, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        (b, c, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        (c, a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ];
    let mut best_d2 = f32::INFINITY;
    let mut best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    for (p0, p1, w_start, w_end) in edges {
        let ex = p1[0] - p0[0];
        let ey = p1[1] - p0[1];
        let len2 = ex * ex + ey * ey;
        let t = if len2 > 1e-10 {
            (((p[0] - p0[0]) * ex + (p[1] - p0[1]) * ey) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let qx = p0[0] + ex * t;
        let qy = p0[1] + ey * t;
        let d2 = (p[0] - qx) * (p[0] - qx) + (p[1] - qy) * (p[1] - qy);
        if d2 < best_d2 {
            best_d2 = d2;
            let inv_t = 1.0 - t;
            best_w = (
                w_start[0] * inv_t + w_end[0] * t,
                w_start[1] * inv_t + w_end[1] * t,
                w_start[2] * inv_t + w_end[2] * t,
            );
        }
    }
    best_w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::bake_graph_static;
    use crate::graph::GraphBuilder;
    use crate::ini::LightProfile;
    use crate::raycast::Triangle;

    #[test]
    fn lightmap_atlas_captures_shadow_inside_single_large_triangle() {
        // Large 8x8 m floor quad (only 2 triangles) with a wall casting a shadow across the middle.
        let floor = [
            LightmapTriInput {
                p: [[-4.0, 0.0, -4.0], [-4.0, 0.0, 4.0], [4.0, 0.0, 4.0]],
                normal: [0.0, 1.0, 0.0],
                ambient_floor: 0.02,
                emissive: [0.0; 3],
                skip: false,
            },
            LightmapTriInput {
                p: [[-4.0, 0.0, -4.0], [4.0, 0.0, 4.0], [4.0, 0.0, -4.0]],
                normal: [0.0, 1.0, 0.0],
                ambient_floor: 0.02,
                emissive: [0.0; 3],
                skip: false,
            },
        ];
        let blocker = vec![
            Triangle::new([0.0, 0.0, -4.0], [0.0, 3.0, -4.0], [0.0, 3.0, 4.0]),
            Triangle::new([0.0, 0.0, -4.0], [0.0, 3.0, 4.0], [0.0, 0.0, 4.0]),
        ];
        let bvh = Bvh::build(blocker);

        let mut gb = GraphBuilder::new();
        gb.add_node([-2.0, 1.5, 0.0]);
        let mut graph = gb.build();

        let lamp = StaticLight {
            pos: [-2.0, 2.5, 0.0],
            dir: [0.0, -1.0, 0.0],
            profile: LightProfile {
                range: 12.0,
                falloff_k: 0.15,
                f_range: 1.0 / (1.0 + 0.15 * 144.0),
                cos_outer: -1.0,
                cos_inner: -1.0,
                cos_search: -1.0,
                color: [1.0, 1.0, 1.0],
                intensity: 1.0,
            },
        };
        let cfg = BakeConfig::default();
        let indirect = bake_graph_static(
            &mut graph,
            &bvh,
            std::slice::from_ref(&lamp),
            &[[0.8; 3]],
            cfg,
        );

        let atlas = bake_lightmap_atlas(
            &floor,
            &graph,
            &indirect,
            &bvh,
            None,
            &[lamp],
            cfg,
            LightmapConfig::default(),
        );

        assert_eq!(atlas.tri_uvs.len(), 2);
        assert_eq!(atlas.luxels.len(), atlas.width * atlas.height);
        // Interior point directly under the lamp (-2,0,0) vs shadowed corner (4,0,4).
        let sample = |uv: [f32; 2]| -> u32 {
            let x = (uv[0].floor() as usize).min(atlas.width - 1);
            let y = (uv[1].floor() as usize).min(atlas.height - 1);
            atlas.luxels[y * atlas.width + x] & 0xFF
        };
        let uv = atlas.tri_uvs[0];
        let uv_under_lamp = [
            uv[0][0] * 0.5 + uv[1][0] * 0.25 + uv[2][0] * 0.25,
            uv[0][1] * 0.5 + uv[1][1] * 0.25 + uv[2][1] * 0.25,
        ];
        let lit = sample(uv_under_lamp);
        let shd = sample(uv[2]);
        assert!(lit > shd + 80, "expected lit ({lit}) >> shadowed ({shd})");
    }

    #[test]
    fn diagonal_shadow_has_antialiased_edge_without_wall_bleed() {
        // 8x8 m floor with a corner wall casting a ~45 deg diagonal shadow across the open floor.
        let floor = [
            LightmapTriInput {
                p: [[-4.0, 0.0, -4.0], [-4.0, 0.0, 4.0], [4.0, 0.0, 4.0]],
                normal: [0.0, 1.0, 0.0],
                ambient_floor: 0.02,
                emissive: [0.0; 3],
                skip: false,
            },
            LightmapTriInput {
                p: [[-4.0, 0.0, -4.0], [4.0, 0.0, 4.0], [4.0, 0.0, -4.0]],
                normal: [0.0, 1.0, 0.0],
                ambient_floor: 0.02,
                emissive: [0.0; 3],
                skip: false,
            },
        ];
        // Wall along x = 0 from z = -4 to z = 0 casts a diagonal shadow into (+x, +z) from (-2, 2.5, -2).
        let blocker = vec![
            Triangle::new([0.0, 0.0, -4.0], [0.0, 3.0, -4.0], [0.0, 3.0, 0.0]),
            Triangle::new([0.0, 0.0, -4.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0]),
        ];
        let bvh = Bvh::build(blocker);

        let mut gb = GraphBuilder::new();
        gb.add_node([-2.0, 1.5, -2.0]);
        let mut graph = gb.build();

        let lamp = StaticLight {
            pos: [-2.0, 2.5, -2.0],
            dir: [0.0, -1.0, 0.0],
            profile: LightProfile {
                range: 14.0,
                falloff_k: 0.12,
                f_range: 1.0 / (1.0 + 0.12 * 196.0),
                cos_outer: -1.0,
                cos_inner: -1.0,
                cos_search: -1.0,
                color: [1.0, 1.0, 1.0],
                intensity: 1.0,
            },
        };
        let cfg = BakeConfig::default();
        let indirect = bake_graph_static(
            &mut graph,
            &bvh,
            std::slice::from_ref(&lamp),
            &[[0.5; 3]],
            cfg,
        );
        let atlas = bake_lightmap_atlas(
            &floor,
            &graph,
            &indirect,
            &bvh,
            None,
            &[lamp],
            cfg,
            LightmapConfig::default(),
        );

        // Count intermediate luxel values along the cast diagonal penumbra (strictly between dark & lit).
        let mid_count = atlas
            .luxels
            .iter()
            .map(|&c| c & 0xFF)
            .filter(|&b| b > 25 && b < 140)
            .count();
        assert!(
            mid_count >= 12,
            "expected smooth antialiased penumbra luxels, found only {mid_count}"
        );
    }
}
