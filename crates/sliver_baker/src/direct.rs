use crate::bounce::bake_bounces;
use crate::graph::LightGraph;
use crate::ini::LightProfile;
use crate::raycast::{Bvh, dot3, sub3};
use crate::weights::{DEFAULT_RAY_BIAS, VertexBinding, compute_vertex_binding};

/// Static light source placed in the level for offline baking.
#[derive(Debug, Clone)]
pub struct StaticLight {
    pub pos: [f32; 3],
    /// Unit forward direction (ignored for 360-degree omnidirectional profiles).
    pub dir: [f32; 3],
    pub profile: LightProfile,
}

/// Geometry vertex input for offline static light baking.
#[derive(Debug, Clone, Copy)]
pub struct VertexInput {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

/// Renderer-agnostic baked per-vertex lighting payload (Variant 7A).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakedVertex {
    /// Static RGB lighting (shadowed direct + indirect bounces), pre-compression.
    pub static_rgb: [f32; 3],
    /// Continuous Rule 4 graph bindings for runtime dynamic light sampling.
    pub binding: VertexBinding,
    /// True for floors/steps (Rule 5B contact shadows apply only when true).
    pub upward_facing: bool,
}

/// Directional sunlight + sky hemisphere ambient for open-sky sectors (offline bake).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunLight {
    /// Unit vector pointing toward the sun.
    pub to_sun: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub sky_color: [f32; 3],
    pub sky_intensity: f32,
}

impl SunLight {
    /// Balanced afternoon sun + cool sky fill for outdoor WAD courtyards.
    pub fn default_outdoor() -> Self {
        let len = (0.45f32 * 0.45 + 0.82 * 0.82 + 0.35 * 0.35).sqrt();
        Self {
            to_sun: [0.45 / len, 0.82 / len, 0.35 / len],
            sun_color: [1.0, 0.94, 0.82],
            sun_intensity: 0.72,
            sky_color: [0.68, 0.80, 1.0],
            sky_intensity: 0.24,
        }
    }
}

/// Offline static bake parameters.
#[derive(Debug, Clone, Copy)]
pub struct BakeConfig {
    pub reflectivity: f32,
    pub bounce_passes: usize,
    pub ray_bias: f32,
    pub sun: Option<SunLight>,
}

impl Default for BakeConfig {
    fn default() -> Self {
        Self {
            reflectivity: 0.4,
            bounce_passes: 2,
            ray_bias: DEFAULT_RAY_BIAS,
            sun: None,
        }
    }
}

/// Rule 1: shifted inverse-square attenuation clamped cleanly to 0 at `profile.range`.
#[inline]
pub fn attenuation_inv_sq(dist_sq: f32, profile: &LightProfile) -> f32 {
    let range_sq = profile.range * profile.range;
    if dist_sq >= range_sq {
        return 0.0;
    }
    let denom = 1.0 - profile.f_range;
    if denom <= 1e-6 {
        return 0.0;
    }
    let f_d = 1.0 / (1.0 + profile.falloff_k * dist_sq);
    ((f_d - profile.f_range) / denom).clamp(0.0, 1.0)
}

/// Rule 1: linear attenuation for short-range projectile lights.
#[inline]
pub fn attenuation_linear(dist: f32, range: f32) -> f32 {
    if range <= 0.0 || dist >= range {
        return 0.0;
    }
    (1.0 - dist / range).clamp(0.0, 1.0)
}

/// Rule 2: Lambertian surface incidence (`max(0, dot(N, L_to_light))`).
#[inline]
pub fn surface_incidence(normal: [f32; 3], to_light_unit: [f32; 3]) -> f32 {
    dot3(normal, to_light_unit).max(0.0)
}

/// Rule 2: smooth spotlight cone falloff from precomputed cosines.
#[inline]
pub fn cone_factor(
    light_dir_unit: [f32; 3],
    to_target_unit: [f32; 3],
    profile: &LightProfile,
) -> f32 {
    let alignment = dot3(light_dir_unit, to_target_unit);
    if alignment <= profile.cos_outer {
        return 0.0;
    }
    let span = profile.cos_inner - profile.cos_outer;
    if span <= 1e-6 {
        return 1.0;
    }
    ((alignment - profile.cos_outer) / span).clamp(0.0, 1.0)
}

/// Rule 3A: C1 per-channel soft shoulder compression (monotone, strictly < 1.0).
#[inline]
pub fn soft_compress_channel(raw: f32, threshold: f32) -> f32 {
    let v = raw.max(0.0);
    if v <= threshold {
        return v;
    }
    let m = (1.0 - threshold).max(1e-6);
    let x = v - threshold;
    threshold + m * (x / (x + m))
}

#[inline]
pub fn soft_compress_rgb(raw: [f32; 3], threshold: f32) -> [f32; 3] {
    [
        soft_compress_channel(raw[0], threshold),
        soft_compress_channel(raw[1], threshold),
        soft_compress_channel(raw[2], threshold),
    ]
}

/// Quantizes compressed light in `[0, 1)` to `0..=255` so `(texel * light) >> 8 <= 255`
/// even under `16.16` fixed-point span rounding without a `min(255, ...)` in the pixel loop.
#[inline]
pub fn quantize_light_u8(compressed: f32) -> u8 {
    (compressed.clamp(0.0, 1.0) * 255.0).round() as u8
}

const LIGHT_SOFT_RADIUS: f32 = 0.65;

pub(crate) struct PreparedLight<'a> {
    pub(crate) light: &'a StaticLight,
    pub(crate) samples: [[f32; 3]; 5],
    pub(crate) sample_count: usize,
}

pub(crate) fn prepare_lights<'a>(lights: &'a [StaticLight], bvh: &Bvh) -> Vec<PreparedLight<'a>> {
    lights
        .iter()
        .map(|light| {
            let (samples, sample_count) = build_light_samples(light, bvh);
            PreparedLight {
                light,
                samples,
                sample_count,
            }
        })
        .collect()
}

/// Precomputes up to 5 shadow sample points (center + 4 horizontal offsets) around a static light,
/// keeping only offsets visible from `light.pos` so penumbras never leak through walls.
fn build_light_samples(light: &StaticLight, bvh: &Bvh) -> ([[f32; 3]; 5], usize) {
    let c = light.pos;
    let r = LIGHT_SOFT_RADIUS;
    let candidates = [
        [c[0] + r, c[1], c[2]],
        [c[0] - r, c[1], c[2]],
        [c[0], c[1], c[2] + r],
        [c[0], c[1], c[2] - r],
    ];
    let mut out = [c; 5];
    let mut count = 1usize;
    for cand in candidates {
        if bvh.has_line_of_sight(c, cand) {
            out[count] = cand;
            count += 1;
        }
    }
    (out, count)
}

/// Evaluates direct light from `light` at `target_pos` (optional `surface_normal`).
fn eval_static_light(
    light: &StaticLight,
    samples: Option<&[[f32; 3]]>,
    bvh: &Bvh,
    target_pos: [f32; 3],
    ray_origin: [f32; 3],
    surface_normal: Option<[f32; 3]>,
) -> ([f32; 3], [f32; 3], f32) {
    let from_light = sub3(target_pos, light.pos);
    let dist_sq = dot3(from_light, from_light);
    let atten = attenuation_inv_sq(dist_sq, &light.profile);
    if atten <= 0.0 {
        return ([0.0; 3], [0.0, -1.0, 0.0], 0.0);
    }

    let (dir_from_light, to_light) = if dist_sq > 1e-12 {
        let inv = 1.0 / dist_sq.sqrt();
        let d = [
            from_light[0] * inv,
            from_light[1] * inv,
            from_light[2] * inv,
        ];
        (d, [-d[0], -d[1], -d[2]])
    } else {
        ([0.0, -1.0, 0.0], [0.0, 1.0, 0.0])
    };

    let wall = match surface_normal {
        Some(n) => {
            let f = surface_incidence(n, to_light);
            if f <= 0.0 {
                return ([0.0; 3], dir_from_light, 0.0);
            }
            f
        }
        None => 1.0,
    };

    let cone = cone_factor(light.dir, dir_from_light, &light.profile);
    if cone <= 0.0 {
        return ([0.0; 3], dir_from_light, 0.0);
    }

    let vis = if let Some(pts) = samples {
        let mut hits = 0u32;
        for &p in pts {
            if bvh.has_line_of_sight(ray_origin, p) {
                hits += 1;
            }
        }
        hits as f32 / pts.len() as f32
    } else if bvh.has_line_of_sight(ray_origin, light.pos) {
        1.0
    } else {
        0.0
    };
    if vis <= 0.0 {
        return ([0.0; 3], dir_from_light, 0.0);
    }

    let strength = light.profile.intensity * atten * wall * cone * vis;
    let rgb = [
        light.profile.color[0] * strength,
        light.profile.color[1] * strength,
        light.profile.color[2] * strength,
    ];
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    (rgb, dir_from_light, luma)
}

const SUN_RAY_DIST: f32 = 500.0;
const SUN_RAY_TMIN: f32 = 1e-4;
const SUN_SOFT_SPREAD: f32 = 0.15;
const SKY_SOFT_SPREAD: f32 = 0.42;

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn ortho_basis(dir: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let up = if dir[1].abs() < 0.9 {
        [0.0f32, 1.0, 0.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let t1 = normalize3([
        up[1] * dir[2] - up[2] * dir[1],
        up[2] * dir[0] - up[0] * dir[2],
        up[0] * dir[1] - up[1] * dir[0],
    ]);
    let t2 = [
        dir[1] * t1[2] - dir[2] * t1[1],
        dir[2] * t1[0] - dir[0] * t1[2],
        dir[0] * t1[1] - dir[1] * t1[0],
    ];
    (t1, t2)
}

/// Checks whether a unit-direction ray reaches open sky without hitting solid geometry first.
/// When `sky_bvh` is provided (e.g. WAD `F_SKY1`), the ray must actually hit a sky surface so
/// leaks into the map void never receive sunlight.
#[inline]
fn ray_reaches_sky(bvh: &Bvh, sky_bvh: Option<&Bvh>, origin: [f32; 3], dir_unit: [f32; 3]) -> bool {
    if let Some(sky) = sky_bvh {
        let Some(t_sky) = sky.closest_hit(origin, dir_unit, SUN_RAY_TMIN, SUN_RAY_DIST) else {
            return false;
        };
        let t_solid_max = (t_sky - 1e-3).max(SUN_RAY_TMIN);
        !bvh.any_hit(origin, dir_unit, SUN_RAY_TMIN, t_solid_max)
    } else {
        !bvh.any_hit(origin, dir_unit, SUN_RAY_TMIN, SUN_RAY_DIST)
    }
}
/// Evaluates directional sunlight + upward sky hemisphere fill at `ray_origin`.
fn eval_sun_light(
    sun: &SunLight,
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    ray_origin: [f32; 3],
    surface_normal: Option<[f32; 3]>,
) -> ([f32; 3], [f32; 3], f32) {
    let mut rgb = [0.0f32; 3];
    let dir_from_sun = [-sun.to_sun[0], -sun.to_sun[1], -sun.to_sun[2]];
    let mut sun_luma = 0.0f32;

    if sun.sun_intensity > 0.0 {
        let wall = match surface_normal {
            Some(n) => surface_incidence(n, sun.to_sun),
            None => 1.0,
        };
        if wall > 0.0 {
            let (t1, t2) = ortho_basis(sun.to_sun);
            let dirs = [
                sun.to_sun,
                normalize3([
                    sun.to_sun[0] + t1[0] * SUN_SOFT_SPREAD,
                    sun.to_sun[1] + t1[1] * SUN_SOFT_SPREAD,
                    sun.to_sun[2] + t1[2] * SUN_SOFT_SPREAD,
                ]),
                normalize3([
                    sun.to_sun[0] - t1[0] * SUN_SOFT_SPREAD,
                    sun.to_sun[1] - t1[1] * SUN_SOFT_SPREAD,
                    sun.to_sun[2] - t1[2] * SUN_SOFT_SPREAD,
                ]),
                normalize3([
                    sun.to_sun[0] + t2[0] * SUN_SOFT_SPREAD,
                    sun.to_sun[1] + t2[1] * SUN_SOFT_SPREAD,
                    sun.to_sun[2] + t2[2] * SUN_SOFT_SPREAD,
                ]),
                normalize3([
                    sun.to_sun[0] - t2[0] * SUN_SOFT_SPREAD,
                    sun.to_sun[1] - t2[1] * SUN_SOFT_SPREAD,
                    sun.to_sun[2] - t2[2] * SUN_SOFT_SPREAD,
                ]),
            ];
            let mut hits = 0u32;
            for d in dirs {
                if ray_reaches_sky(bvh, sky_bvh, ray_origin, d) {
                    hits += 1;
                }
            }
            if hits > 0 {
                let s = sun.sun_intensity * wall * (hits as f32 * 0.2);
                rgb[0] += sun.sun_color[0] * s;
                rgb[1] += sun.sun_color[1] * s;
                rgb[2] += sun.sun_color[2] * s;
                sun_luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            }
        }
    }

    if sun.sky_intensity > 0.0 {
        let sky_dirs = [
            [0.0, 1.0, 0.0],
            normalize3([SKY_SOFT_SPREAD, 1.0, 0.0]),
            normalize3([-SKY_SOFT_SPREAD, 1.0, 0.0]),
            normalize3([0.0, 1.0, SKY_SOFT_SPREAD]),
            normalize3([0.0, 1.0, -SKY_SOFT_SPREAD]),
        ];
        let mut hits = 0u32;
        for d in sky_dirs {
            if ray_reaches_sky(bvh, sky_bvh, ray_origin, d) {
                hits += 1;
            }
        }
        if hits > 0 {
            let hemi = match surface_normal {
                Some(n) => (0.5 + 0.5 * n[1]).clamp(0.25, 1.0),
                None => 1.0,
            };
            let s = sun.sky_intensity * hemi * (hits as f32 * 0.2);
            rgb[0] += sun.sky_color[0] * s;
            rgb[1] += sun.sky_color[1] * s;
            rgb[2] += sun.sky_color[2] * s;
        }
    }

    (rgb, dir_from_sun, sun_luma)
}

/// Bakes static direct lighting, dominant light direction (`dir_*`, `l_dir`),
/// and Rule 3B bounces into `graph`.
///
/// Returns per-node indirect bounce light (`E^(1) + E^(2)`) so vertex baking can combine
/// per-vertex shadowed direct light with smooth graph indirect bounces without double-counting.
pub fn bake_graph_static(
    graph: &mut LightGraph,
    bvh: &Bvh,
    lights: &[StaticLight],
    tints: &[[f32; 3]],
    config: BakeConfig,
) -> Vec<[f32; 3]> {
    bake_graph_static_with_sky(graph, bvh, None, lights, tints, config)
}

/// Same as [`bake_graph_static`], restricting sunlight/sky rays to actual `sky_bvh` surfaces
/// when provided.
pub fn bake_graph_static_with_sky(
    graph: &mut LightGraph,
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[StaticLight],
    tints: &[[f32; 3]],
    config: BakeConfig,
) -> Vec<[f32; 3]> {
    let n = graph.num_nodes();
    assert_eq!(tints.len(), n, "tints.len() must match num_nodes");

    let mut direct = vec![[0.0f32; 3]; n];

    for (i, d_slot) in direct.iter_mut().enumerate() {
        let pos = [graph.pos_x[i], graph.pos_y[i], graph.pos_z[i]];
        let mut sum = [0.0f32; 3];
        let mut best_luma = 0.0f32;
        let mut best_dir = [0.0f32, -1.0, 0.0];

        for light in lights {
            let (rgb, dir_from_light, luma) = eval_static_light(light, None, bvh, pos, pos, None);
            sum[0] += rgb[0];
            sum[1] += rgb[1];
            sum[2] += rgb[2];
            if luma > best_luma {
                best_luma = luma;
                best_dir = dir_from_light;
            }
        }
        if let Some(sun) = config.sun.as_ref() {
            let (rgb, dir_from_sun, luma) = eval_sun_light(sun, bvh, sky_bvh, pos, None);
            sum[0] += rgb[0];
            sum[1] += rgb[1];
            sum[2] += rgb[2];
            if luma > best_luma {
                best_luma = luma;
                best_dir = dir_from_sun;
            }
        }

        *d_slot = sum;
        graph.dir_x[i] = best_dir[0];
        graph.dir_y[i] = best_dir[1];
        graph.dir_z[i] = best_dir[2];
        graph.l_dir[i] = best_luma;
    }

    bake_bounces(
        graph,
        &direct,
        tints,
        config.reflectivity,
        config.bounce_passes,
    );

    let mut indirect = vec![[0.0f32; 3]; n];
    for (i, slot) in indirect.iter_mut().enumerate() {
        slot[0] = (graph.l_fixed_r[i] - direct[i][0]).max(0.0);
        slot[1] = (graph.l_fixed_g[i] - direct[i][1]).max(0.0);
        slot[2] = (graph.l_fixed_b[i] - direct[i][2]).max(0.0);
    }
    indirect
}

/// Bakes a single vertex: Rule 4 visibility-masked binding + shadowed direct light + indirect bounces.
pub fn bake_single_vertex(
    graph: &LightGraph,
    indirect_rgb: [&[f32]; 3],
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[StaticLight],
    vertex: VertexInput,
    config: BakeConfig,
) -> BakedVertex {
    let prepared = prepare_lights(lights, bvh);
    bake_single_vertex_prepared(graph, indirect_rgb, bvh, sky_bvh, &prepared, vertex, config)
}

fn bake_single_vertex_prepared(
    graph: &LightGraph,
    indirect_rgb: [&[f32]; 3],
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[PreparedLight<'_>],
    vertex: VertexInput,
    config: BakeConfig,
) -> BakedVertex {
    let binding = compute_vertex_binding(graph, bvh, vertex.pos, vertex.normal, config.ray_bias);
    let static_rgb = eval_point_with_binding(
        &binding,
        indirect_rgb,
        bvh,
        sky_bvh,
        lights,
        vertex.pos,
        vertex.normal,
        config,
    );
    BakedVertex {
        static_rgb,
        binding,
        upward_facing: vertex.normal[1] >= 0.7,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_point_static_rgb(
    graph: &LightGraph,
    indirect_rgb: [&[f32]; 3],
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[PreparedLight<'_>],
    pos: [f32; 3],
    normal: [f32; 3],
    config: BakeConfig,
) -> [f32; 3] {
    let binding = compute_vertex_binding(graph, bvh, pos, normal, config.ray_bias);
    eval_point_with_binding(
        &binding,
        indirect_rgb,
        bvh,
        sky_bvh,
        lights,
        pos,
        normal,
        config,
    )
}

/// Evaluates shadowed direct lights + directional sunlight/sky without graph indirect bounce.
pub(crate) fn eval_point_direct_rgb(
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[PreparedLight<'_>],
    pos: [f32; 3],
    normal: [f32; 3],
    config: BakeConfig,
) -> [f32; 3] {
    let ray_origin = [
        pos[0] + normal[0] * config.ray_bias,
        pos[1] + normal[1] * config.ray_bias,
        pos[2] + normal[2] * config.ray_bias,
    ];

    let mut direct_sum = [0.0f32; 3];
    for prep in lights {
        let (rgb, _, _) = eval_static_light(
            prep.light,
            Some(&prep.samples[..prep.sample_count]),
            bvh,
            pos,
            ray_origin,
            Some(normal),
        );
        direct_sum[0] += rgb[0];
        direct_sum[1] += rgb[1];
        direct_sum[2] += rgb[2];
    }
    if let Some(sun) = config.sun.as_ref() {
        let (rgb, _, _) = eval_sun_light(sun, bvh, sky_bvh, ray_origin, Some(normal));
        direct_sum[0] += rgb[0];
        direct_sum[1] += rgb[1];
        direct_sum[2] += rgb[2];
    }
    direct_sum
}

#[allow(clippy::too_many_arguments)]
fn eval_point_with_binding(
    binding: &VertexBinding,
    indirect_rgb: [&[f32]; 3],
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[PreparedLight<'_>],
    pos: [f32; 3],
    normal: [f32; 3],
    config: BakeConfig,
) -> [f32; 3] {
    let indirect = binding.sample_rgb(indirect_rgb[0], indirect_rgb[1], indirect_rgb[2]);
    let direct_sum = eval_point_direct_rgb(bvh, sky_bvh, lights, pos, normal, config);

    [
        direct_sum[0] + indirect[0],
        direct_sum[1] + indirect[1],
        direct_sum[2] + indirect[2],
    ]
}

/// Bakes static vertex lighting in parallel across CPU cores using `std::thread::scope`.
pub fn bake_vertices_parallel(
    graph: &LightGraph,
    indirect_nodes: &[[f32; 3]],
    bvh: &Bvh,
    sky_bvh: Option<&Bvh>,
    lights: &[StaticLight],
    vertices: &[VertexInput],
    config: BakeConfig,
) -> Vec<BakedVertex> {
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
        .min(vertices.len().max(1));

    if threads <= 1 || vertices.len() < 64 {
        return vertices
            .iter()
            .map(|&v| {
                bake_single_vertex_prepared(graph, ind, bvh, sky_bvh, prepared_ref, v, config)
            })
            .collect();
    }

    let placeholder = BakedVertex {
        static_rgb: [0.0; 3],
        binding: VertexBinding::EMPTY,
        upward_facing: false,
    };
    let mut out = vec![placeholder; vertices.len()];
    let chunk_size = vertices.len().div_ceil(threads);

    std::thread::scope(|s| {
        for (in_chunk, out_chunk) in vertices.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
            s.spawn(move || {
                for (v, dst) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *dst = bake_single_vertex_prepared(
                        graph,
                        ind,
                        bvh,
                        sky_bvh,
                        prepared_ref,
                        *v,
                        config,
                    );
                }
            });
        }
    });

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;
    use crate::raycast::Triangle;

    fn omni_profile(range: f32, falloff_k: f32, color: [f32; 3], intensity: f32) -> LightProfile {
        let f_range = 1.0 / (1.0 + falloff_k * range * range);
        LightProfile {
            range,
            falloff_k,
            f_range,
            cos_outer: -1.0,
            cos_inner: -1.0,
            cos_search: -1.0,
            color,
            intensity,
        }
    }

    #[test]
    fn rule1_and_rule3a_boundary_conditions() {
        let prof = omni_profile(8.0, 0.25, [1.0, 1.0, 1.0], 0.7);
        assert!((attenuation_inv_sq(0.0, &prof) - 1.0).abs() < 1e-6);
        assert_eq!(attenuation_inv_sq(64.0, &prof), 0.0);
        assert_eq!(attenuation_inv_sq(100.0, &prof), 0.0);

        // Rule 3A: identity below u, strictly < 1.0 above u
        assert!((soft_compress_channel(0.5, 0.75) - 0.5).abs() < 1e-6);
        assert!((soft_compress_channel(1.0, 0.75) - 0.875).abs() < 1e-6);
        assert!(soft_compress_channel(100.0, 0.75) < 1.0);
        assert_eq!(quantize_light_u8(soft_compress_channel(100.0, 0.75)), 255);
    }

    #[test]
    fn static_bake_casts_shadow_and_keeps_indirect_bounce() {
        // Pillar blocking direct light between lamp at (0, 3, 0) and vertex at (3, 0, 0)
        let blocker = vec![
            Triangle::new([1.5, 0.0, -1.0], [1.5, 3.5, -1.0], [1.5, 3.5, 1.0]),
            Triangle::new([1.5, 0.0, -1.0], [1.5, 3.5, 1.0], [1.5, 0.0, 1.0]),
        ];
        let bvh = Bvh::build(blocker);

        let mut gb = GraphBuilder::new();
        let lit_node = gb.add_node([0.0, 1.0, 0.0]);
        let corridor_node = gb.add_node([1.5, 1.0, 2.5]);
        let shadow_node = gb.add_node([3.0, 1.0, 0.0]);
        gb.add_undirected_edge(lit_node, corridor_node, 1.0);
        gb.add_undirected_edge(corridor_node, shadow_node, 1.0);
        let mut graph = gb.build();

        let lamp = StaticLight {
            pos: [0.0, 3.0, 0.0],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(12.0, 0.2, [1.0, 0.85, 0.65], 0.8),
        };
        let tints = vec![[1.0, 1.0, 1.0]; 3];
        let cfg = BakeConfig::default();

        let indirect =
            bake_graph_static(&mut graph, &bvh, std::slice::from_ref(&lamp), &tints, cfg);

        // Dominant direction at lit_node points straight down (-Y)
        assert!(graph.dir_y[0] < -0.99);
        assert!(graph.l_dir[0] > 0.0);

        let v_lit = VertexInput {
            pos: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        };
        let v_shadow = VertexInput {
            pos: [3.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        };

        let baked = bake_vertices_parallel(
            &graph,
            &indirect,
            &bvh,
            None,
            &[lamp],
            &[v_lit, v_shadow],
            cfg,
        );

        assert!(baked[0].upward_facing);
        assert!(baked[0].static_rgb[0] > baked[1].static_rgb[0]);
        // Shadowed vertex still receives soft indirect bounce around the pillar
        assert!(baked[1].static_rgb[0] > 0.0);
    }

    #[test]
    fn parallel_vertex_bake_matches_single_threaded_bit_for_bit() {
        let mut gb = GraphBuilder::new();
        let n0 = gb.add_node([0.0, 1.0, 0.0]);
        let n1 = gb.add_node([2.0, 1.0, 0.0]);
        gb.add_undirected_edge(n0, n1, 1.0);
        let mut graph = gb.build();
        let bvh = Bvh::build(Vec::new());

        let lamp = StaticLight {
            pos: [1.0, 3.0, 0.0],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(10.0, 0.25, [0.9, 0.95, 1.0], 0.75),
        };
        let lamp_slice = std::slice::from_ref(&lamp);
        let tints = vec![[0.8, 0.8, 0.8]; 2];
        let cfg = BakeConfig::default();
        let indirect = bake_graph_static(&mut graph, &bvh, lamp_slice, &tints, cfg);

        // 128 vertices triggers the multi-threaded std::thread::scope path
        let vertices: Vec<VertexInput> = (0..128)
            .map(|i| VertexInput {
                pos: [i as f32 * 0.015, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
            })
            .collect();

        let par = bake_vertices_parallel(&graph, &indirect, &bvh, None, lamp_slice, &vertices, cfg);

        let ind_r: Vec<f32> = indirect.iter().map(|c| c[0]).collect();
        let ind_g: Vec<f32> = indirect.iter().map(|c| c[1]).collect();
        let ind_b: Vec<f32> = indirect.iter().map(|c| c[2]).collect();
        let ind = [ind_r.as_slice(), ind_g.as_slice(), ind_b.as_slice()];

        for (v, par_res) in vertices.iter().zip(&par) {
            let seq_res = bake_single_vertex(&graph, ind, &bvh, None, lamp_slice, *v, cfg);
            assert_eq!(*par_res, seq_res);
        }
    }

    #[test]
    fn sun_casts_directional_shadow_and_sky_fills_open_courtyard() {
        // Wall at x = 0 blocks sun coming from (+X, +Y) for points at x < 0,
        // while leaving the sky directly above (+Y) open.
        let wall = vec![
            Triangle::new([0.0, 0.0, -4.0], [0.0, 4.0, -4.0], [0.0, 4.0, 4.0]),
            Triangle::new([0.0, 0.0, -4.0], [0.0, 4.0, 4.0], [0.0, 0.0, 4.0]),
        ];
        let bvh = Bvh::build(wall);
        let mut gb = GraphBuilder::new();
        let n_lit = gb.add_node([2.0, 1.0, 0.0]);
        let n_shd = gb.add_node([-1.0, 1.0, 0.0]);
        gb.add_undirected_edge(n_lit, n_shd, 0.5);
        let mut graph = gb.build();

        let cfg = BakeConfig {
            sun: Some(SunLight::default_outdoor()),
            ..BakeConfig::default()
        };
        let tints = vec![[1.0, 1.0, 1.0]; 2];
        let indirect = bake_graph_static(&mut graph, &bvh, &[], &tints, cfg);

        let v_lit = VertexInput {
            pos: [2.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        };
        let v_shd = VertexInput {
            pos: [-1.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        };
        let baked =
            bake_vertices_parallel(&graph, &indirect, &bvh, None, &[], &[v_lit, v_shd], cfg);

        assert!(baked[0].static_rgb[0] > baked[1].static_rgb[0]);
        // Shadowed courtyard floor still gets cool sky hemisphere light (> 0).
        assert!(baked[1].static_rgb[2] > 0.15);
    }

    #[test]
    fn sky_bvh_blocks_void_leaks_and_lights_only_real_sky() {
        // Only x in [0, 4] has an actual sky ceiling; x < 0 opens to void (no sky surface).
        let sky = Bvh::build(vec![
            Triangle::new([0.0, 4.0, -4.0], [4.0, 4.0, -4.0], [4.0, 4.0, 4.0]),
            Triangle::new([0.0, 4.0, -4.0], [4.0, 4.0, 4.0], [0.0, 4.0, 4.0]),
        ]);
        let solid = Bvh::build(Vec::new());
        let mut gb = GraphBuilder::new();
        gb.add_node([2.0, 1.0, 0.0]);
        let mut graph = gb.build();
        let cfg = BakeConfig {
            sun: Some(SunLight::default_outdoor()),
            ..BakeConfig::default()
        };
        let indirect =
            bake_graph_static_with_sky(&mut graph, &solid, Some(&sky), &[], &[[1.0; 3]], cfg);

        let v_under_sky = VertexInput {
            pos: [1.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        };
        let v_void_side = VertexInput {
            pos: [-5.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        };
        let baked = bake_vertices_parallel(
            &graph,
            &indirect,
            &solid,
            Some(&sky),
            &[],
            &[v_under_sky, v_void_side],
            cfg,
        );
        assert!(baked[0].static_rgb[0] > 0.4);
        assert_eq!(baked[1].static_rgb, [0.0, 0.0, 0.0]);
    }
}
