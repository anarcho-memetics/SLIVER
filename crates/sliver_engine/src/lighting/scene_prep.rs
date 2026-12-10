//! Part of the lighting runtime (see `mod.rs`).

use super::*;

pub(super) fn build_unique_vertex_map(render_tris: &[Tri]) -> (Vec<[u32; 3]>, usize) {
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

pub(super) fn subdivide_world_tris(tris: &[Tri], max_edge_len: f32, max_passes: usize) -> Vec<Tri> {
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

pub(super) fn build_bvh_from_tris(tris: &[Tri]) -> Bvh {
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

pub(super) fn build_sky_bvh_from_tris(tris: &[Tri]) -> Option<Bvh> {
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

pub(super) fn avg_texture_rgb(tex: &Texture) -> [f32; 3] {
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

pub(super) fn estimate_node_tints(
    graph: &LightGraph,
    tris: &[Tri],
    textures: &[Texture],
) -> Vec<[f32; 3]> {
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
