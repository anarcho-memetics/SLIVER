//! Part of the lighting runtime (see `mod.rs`).

use super::*;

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
    pub(super) fn compute_avg_albedos(&self) -> Vec<[f32; 3]> {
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

pub(super) fn compute_tri_albedos(tris: &[Tri], textures: &[Texture]) -> Vec<[f32; 3]> {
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
pub(super) fn populate_vertex_bindings(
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
