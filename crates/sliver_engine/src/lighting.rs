//! Runtime bridge between `sliver_baker` (LightGraph, static bake, zero-alloc BFS) and `sliver_engine`.

use crate::scene::{NO_TEX, SKY_TEX, Texture, Tri};
use crate::wad::WadLightHint;
use sliver_baker::direct::{
    BakeConfig, BakedVertex, StaticLight, SunLight, VertexInput, bake_graph_static_with_sky,
    bake_vertices_parallel,};
use sliver_baker::dynamic::{
    BfsConfig, Flashlight, evaluate_vertex_rgb_u8, propagate_flashlight,
};
use sliver_baker::graph::{DynamicLayer, LightGraph};
use sliver_baker::ini::LightProfile;
use sliver_baker::raycast::{Bvh, Triangle};
use sliver_baker::seeder::{SeedConfig, seed_light_graph};
use sliver_baker::subdivide::{SubdivConfig, SubdivTriangle, SubdivVertex, subdivide_mesh};
use sliver_math::Vec3;

const SOFT_THRESHOLD: f32 = 0.85;
const CONTACT_ALPHA: f32 = 0.45;
const VIS_UNSEEN: f32 = -1.0;
const VIS_SMOOTH_ALPHA: f32 = 0.60;

/// Runtime omnidirectional dynamic light (torches, flares, projectiles, explosions).
#[derive(Debug, Clone, Copy)]
pub struct DynamicPointLight {
    pub pos: Vec3,
    pub color: [f32; 3],
    pub range: f32,
    pub intensity: f32,
    /// Cached graph anchor for O(degree) incremental tracking across frames.
    anchor_hint: Option<u16>,
}

impl DynamicPointLight {
    pub fn new(pos: Vec3, color: [f32; 3], range: f32, intensity: f32) -> Self {
        Self {
            pos,
            color,
            range,
            intensity,
            anchor_hint: None,
        }
    }
}

/// Baked lighting state + zero-allocation per-frame dynamic propagation for one scene.
pub struct SceneLighting {
    pub graph: LightGraph,
    pub dyn_layer: DynamicLayer,
    bvh: Bvh,
    baked_tris: Vec<[BakedVertex; 3]>,
    /// Cached static-only `u8` RGB per triangle vertex for fast skip outside the flashlight beam.
    static_u8: Vec<[[u8; 3]; 3]>,
    /// Per-vertex temporal visibility cache (`VIS_UNSEEN` when outside the beam) to avoid corner pops.
    vis_cache: Vec<f32>,
    /// Deduplicated candidate triangle indices touched by active dynamic lights this frame.
    cand_tris: Vec<u32>,
    scratch_cands: Vec<u32>,
    /// Triangle indices modified on the previous frame that may need static restoration.
    dirty_tris: Vec<u32>,
    /// Per-triangle state bits: bit 0 = dirty on previous frame, bit 1 = candidate in current frame.
    dirty_flags: Vec<u8>,
    /// Active omnidirectional dynamic lights evaluated alongside the flashlight.
    pub point_lights: Vec<DynamicPointLight>,
    /// Indices into `point_lights` whose influence sphere intersects the camera view cone.
    visible_points: Vec<usize>,
    pub flashlight_profile: LightProfile,
    pub bfs_config: BfsConfig,
    pub player_anchor: u16,
    anchor_valid: bool,
    pub flashlight_on: bool,
    pub last_visited_nodes: usize,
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
        let mut bake_verts = Vec::with_capacity(render_tris.len() * 3);
        for tri in &render_tris {
            let n = tri.normal();
            let nv = [n.x, n.y, n.z];
            let centroid = (tri.p0 + tri.p1 + tri.p2) * (1.0 / 3.0);
            for p in [tri.p0, tri.p1, tri.p2] {
                seed_verts.push(VertexInput {
                    pos: [p.x, p.y, p.z],
                    normal: nv,
                });
                bake_verts.push(VertexInput {
                    pos: inset_sample_pos(p, centroid),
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
        let mut baked_flat = bake_vertices_parallel(
            &graph,
            &indirect,
            &bvh,
            sky_bvh.as_ref(),
            lights,
            &bake_verts,
            bake_cfg,
        );
        for (tri_idx, tri) in render_tris.iter().enumerate() {
            let floor = if is_wad {
                ambient_floor + 0.10 * (tri.light as f32 / 255.0)
            } else {
                ambient_floor
            };
            let base = tri_idx * 3;
            for b in &mut baked_flat[base..base + 3] {
                b.static_rgb[0] += floor;
                b.static_rgb[1] += floor;
                b.static_rgb[2] += floor;
            }
        }
        weld_coplanar_baked_lighting(&render_tris, &bake_verts, &bvh, &mut baked_flat);
        smooth_coplanar_baked_lighting(&render_tris, &mut baked_flat);
        weld_coplanar_baked_lighting(&render_tris, &bake_verts, &bvh, &mut baked_flat);
        snap_tjunction_baked_lighting(&render_tris, &bake_verts, &bvh, &mut baked_flat);

        let dyn_layer = DynamicLayer::new(graph.num_nodes());
        let mut baked_tris = Vec::with_capacity(render_tris.len());
        let mut static_u8 = Vec::with_capacity(render_tris.len());

        for (tri_idx, tri) in render_tris.iter_mut().enumerate() {
            let base = tri_idx * 3;
            let b0 = baked_flat[base];
            let b1 = baked_flat[base + 1];
            let b2 = baked_flat[base + 2];
            let s_rgb = [
                evaluate_vertex_rgb_u8(&b0, &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
                evaluate_vertex_rgb_u8(&b1, &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
                evaluate_vertex_rgb_u8(&b2, &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
            ];
            tri.vlight = s_rgb;
            baked_tris.push([b0, b1, b2]);
            static_u8.push(s_rgb);
        }

        let vis_cache = vec![VIS_UNSEEN; render_tris.len() * 3];
        let dirty_flags = vec![0u8; render_tris.len()];
        let state = Self {
            graph,
            dyn_layer,
            bvh,
            baked_tris,
            static_u8,
            vis_cache,
            cand_tris: Vec::with_capacity(2048),
            scratch_cands: Vec::with_capacity(2048),
            dirty_tris: Vec::with_capacity(2048),
            dirty_flags,
            point_lights: Vec::new(),
            visible_points: Vec::with_capacity(16),
            flashlight_profile: default_flashlight_profile(),
            bfs_config: BfsConfig::default(),
            player_anchor: 0,
            anchor_valid: false,
            flashlight_on: true,
            last_visited_nodes: 0,
            static_synced: true,
        };
        (render_tris, state)
    }

    /// Read-only access to baked per-triangle vertex payloads for `.slvg` export.
    pub fn baked_tris(&self) -> &[[BakedVertex; 3]] {
        &self.baked_tris
    }

    /// Restores a baked `SceneLighting` loaded from `.slvg` without running `bake()`.
    /// Recomputes `static_u8`, updates `render_tris[i].vlight`, and rebuilds the raycast BVH.
    pub fn from_baked(
        render_tris: &mut [Tri],
        graph: LightGraph,
        baked_tris: Vec<[BakedVertex; 3]>,
    ) -> Result<Self, &'static str> {
        graph.validate()?;
        if baked_tris.len() != render_tris.len() {
            return Err("baked_tris length does not match render_tris");
        }
        let bvh = build_bvh_from_tris(render_tris);
        let dyn_layer = DynamicLayer::new(graph.num_nodes());
        let mut static_u8 = Vec::with_capacity(render_tris.len());

        for (tri, baked) in render_tris.iter_mut().zip(&baked_tris) {
            let s_rgb = [
                evaluate_vertex_rgb_u8(&baked[0], &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
                evaluate_vertex_rgb_u8(&baked[1], &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
                evaluate_vertex_rgb_u8(&baked[2], &dyn_layer, SOFT_THRESHOLD, CONTACT_ALPHA),
            ];
            tri.vlight = s_rgb;
            static_u8.push(s_rgb);
        }

        let vis_cache = vec![VIS_UNSEEN; render_tris.len() * 3];
        let dirty_flags = vec![0u8; render_tris.len()];
        Ok(Self {
            graph,
            dyn_layer,
            bvh,
            baked_tris,
            static_u8,
            vis_cache,
            cand_tris: Vec::with_capacity(2048),
            scratch_cands: Vec::with_capacity(2048),
            dirty_tris: Vec::with_capacity(2048),
            dirty_flags,
            point_lights: Vec::new(),
            visible_points: Vec::with_capacity(16),
            flashlight_profile: default_flashlight_profile(),
            bfs_config: BfsConfig::default(),
            player_anchor: 0,
            anchor_valid: false,
            flashlight_on: true,
            last_visited_nodes: 0,
            static_synced: true,
        })
    }

    /// Runs once per frame BEFORE `BandPool` / SBS dispatch (zero heap allocations).
    /// Returns the number of graph nodes visited by the BFS pass.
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

        self.dyn_layer.reset_dirty();

        // Broad view-cone sphere cull (~62 deg half-angle) so off-screen lights cost 0 ms.
        const CULL_TAN: f32 = 1.88;
        const CULL_INV_COS: f32 = 2.13;
        self.visible_points.clear();
        for (idx, pl) in self.point_lights.iter().enumerate() {
            if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                continue;
            }
            let r = pl.range + 2.5;
            let rel = pl.pos - cam_pos;
            let fwd = rel.dot(cam_fwd);
            if fwd < -r {
                continue;
            }
            let perp_sq = (rel.dot(rel) - fwd * fwd).max(0.0);
            let max_perp = fwd.max(0.0) * CULL_TAN + r * CULL_INV_COS;
            if perp_sq <= max_perp * max_perp {
                self.visible_points.push(idx);
            }
        }
        let has_active_points = !self.visible_points.is_empty();

        if !self.flashlight_on && !has_active_points {
            self.last_visited_nodes = 0;
            if !self.static_synced {
                for &idx in &self.dirty_tris {
                    let i = idx as usize;
                    render_tris[i].vlight = self.static_u8[i];
                    let v_base = i * 3;
                    for v in &mut self.vis_cache[v_base..v_base + 3] {
                        *v = VIS_UNSEEN;
                    }
                    self.dirty_flags[i] = 0;
                }
                self.dirty_tris.clear();
                self.static_synced = true;
            }
            return 0;
        }

        let prof = self.flashlight_profile.clone();
        let mut visited = 0usize;

        if self.flashlight_on {
            let anchor_hint = if self.anchor_valid {
                Some(self.player_anchor)
            } else {
                None
            };
            self.player_anchor = find_visible_anchor(&self.graph, &self.bvh, cam_pos, anchor_hint);
            self.anchor_valid = true;
            // Flat-falloff BFS carrier: steady room reachability mask without node-hop intensity steps.
            let bfs_range = prof.range + 2.0;
            let bfs_k = 0.005f32;
            let bfs_profile = LightProfile {
                range: bfs_range,
                falloff_k: bfs_k,
                f_range: 1.0 / (1.0 + bfs_k * bfs_range * bfs_range),
                cos_outer: -1.0,
                cos_inner: -1.0,
                cos_search: 95.0f32.to_radians().cos(),
                color: prof.color,
                intensity: 0.0,
            };
            let fl = Flashlight {
                origin: [cam_pos.x, cam_pos.y, cam_pos.z],
                dir: [cam_fwd.x, cam_fwd.y, cam_fwd.z],
                anchor_node: self.player_anchor,
                profile: bfs_profile,
            };
            visited += propagate_flashlight(&self.graph, &mut self.dyn_layer, &fl, self.bfs_config);
        }

        if has_active_points {
            visited += self.visible_points.len();
        }

        self.last_visited_nodes = visited;
        self.static_synced = false;

        let range_sq = prof.range * prof.range;
        let inv_range_span = 1.0 / (1.0 - prof.f_range).max(1e-4);
        let cam_orig = [cam_pos.x, cam_pos.y, cam_pos.z];
        let max_tri_r2 = (prof.range + 3.0) * (prof.range + 3.0);

        // Precompute up to 3 collision-safe flashlight lens origins for soft shadow penumbras.
        let mut lens_origins = [cam_orig; 3];
        let mut lens_count = 1usize;
        if self.flashlight_on {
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
        }
        self.cand_tris.clear();
        if self.flashlight_on {
            world_bvh.query_sphere(cam_pos, prof.range + 2.5, &mut self.scratch_cands);
            for &idx in &self.scratch_cands {
                let i = idx as usize;
                if (self.dirty_flags[i] & 2) == 0 {
                    self.dirty_flags[i] |= 2;
                    self.cand_tris.push(idx);
                }
            }
        }
        if has_active_points {
            for &p_idx in &self.visible_points {
                let pl = &self.point_lights[p_idx];
                world_bvh.query_sphere(pl.pos, pl.range + 2.5, &mut self.scratch_cands);
                for &idx in &self.scratch_cands {
                    let i = idx as usize;
                    if (self.dirty_flags[i] & 2) == 0 {
                        self.dirty_flags[i] |= 2;
                        self.cand_tris.push(idx);
                    }
                }
            }
        }

        // Restore triangles that were lit last frame and have now left the query sphere.
        for &idx in &self.dirty_tris {
            let i = idx as usize;
            if (self.dirty_flags[i] & 2) == 0 {
                render_tris[i].vlight = self.static_u8[i];
                let v_base = i * 3;
                for v in &mut self.vis_cache[v_base..v_base + 3] {
                    *v = VIS_UNSEEN;
                }
                self.dirty_flags[i] = 0;
            }
        }
        self.dirty_tris.clear();

        // Evaluate graph bounce + continuous spotlight only on triangles within the query sphere.
        for &idx_u32 in &self.cand_tris {
            let tri_idx = idx_u32 as usize;
            let was_dirty = (self.dirty_flags[tri_idx] & 1) != 0;
            self.dirty_flags[tri_idx] = 0;

            let tri = &mut render_tris[tri_idx];
            if tri.tex_id == SKY_TEX {
                continue;
            }
            let baked = &self.baked_tris[tri_idx];
            let s_rgb = self.static_u8[tri_idx];
            let active = [
                has_active_dynamic_light(&baked[0], &self.dyn_layer),
                has_active_dynamic_light(&baked[1], &self.dyn_layer),
                has_active_dynamic_light(&baked[2], &self.dyn_layer),
            ];
            let any_active = active[0] || active[1] || active[2];
            let v_base = tri_idx * 3;

            let tri_centroid = (tri.p0 + tri.p1 + tri.p2) * (1.0 / 3.0);
            let n = tri.normal();
            // Skip triangles facing away from the camera (with SBS eye-offset slack).
            if n.dot(cam_pos - tri.p0) <= -0.15 {
                if was_dirty {
                    tri.vlight = s_rgb;
                    for v in &mut self.vis_cache[v_base..v_base + 3] {
                        if *v >= 0.0 {
                            *v = VIS_UNSEEN;
                        }
                    }
                }
                continue;
            }
            let cx = tri_centroid.x - cam_pos.x;
            let cy = tri_centroid.y - cam_pos.y;
            let cz = tri_centroid.z - cam_pos.z;
            let c_d2 = cx * cx + cy * cy + cz * cz;
            let c_fwd = cx * cam_fwd.x + cy * cam_fwd.y + cz * cam_fwd.z;

            let mut can_spot = self.flashlight_on
                && c_d2 <= max_tri_r2
                && c_fwd > -3.0
                && -(n.x * cx + n.y * cy + n.z * cz) > 0.0;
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

            let can_point = has_active_points
                && self.visible_points.iter().any(|&p_idx| {
                    let pl = &self.point_lights[p_idx];
                    let d = tri_centroid - pl.pos;
                    let max_r = pl.range + 3.0;
                    d.dot(d) <= max_r * max_r && n.dot(pl.pos - tri.p0) > 0.0
                });

            if !any_active && !can_spot && !can_point {
                if was_dirty {
                    tri.vlight = s_rgb;
                    for v in &mut self.vis_cache[v_base..v_base + 3] {
                        if *v >= 0.0 {
                            *v = VIS_UNSEEN;
                        }
                    }
                }
                continue;
            }

            let mut any_in_beam = false;
            let mut any_direct_point = false;
            let verts_pos = [tri.p0, tri.p1, tri.p2];
            for k in 0..3 {
                let bv = &baked[k];
                let v_idx = v_base + k;
                let mut spot = 0.0f32;
                let mut in_beam = false;
                let vp = verts_pos[k];
                let sample_pos = [
                    vp.x + n.x * 0.02,
                    vp.y + n.y * 0.02,
                    vp.z + n.z * 0.02,
                ];

                if can_spot {
                    // Continuous per-vertex spotlight from exact camera pose.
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
                                    let prev = self.vis_cache[v_idx];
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
                                    self.vis_cache[v_idx] = vis;
                                    spot = raw_spot * vis;
                                }
                            }
                        }
                    }
                }
                if !in_beam && self.vis_cache[v_idx] >= 0.0 {
                    self.vis_cache[v_idx] = VIS_UNSEEN;
                }

                let mut pt_rgb = [0.0f32; 3];
                if can_point {
                    for &p_idx in &self.visible_points {
                        let pl = &self.point_lights[p_idx];
                        let lx = pl.pos.x - vp.x;
                        let ly = pl.pos.y - vp.y;
                        let lz = pl.pos.z - vp.z;
                        let d2 = lx * lx + ly * ly + lz * lz;
                        let pl_range_sq = pl.range * pl.range;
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
                        let sx = sample_pos[0] - pl.pos.x;
                        let sy = sample_pos[1] - pl.pos.y;
                        let sz = sample_pos[2] - pl.pos.z;
                        let sd2 = sx * sx + sy * sy + sz * sz;
                        let visible = sd2 <= 1e-4 || {
                            let sd = sd2.sqrt();
                            let inv_sd = 1.0 / sd;
                            let rdir = [sx * inv_sd, sy * inv_sd, sz * inv_sd];
                            let t_max = (sd - 0.01).max(1e-4);
                            !self.bvh.any_hit([pl.pos.x, pl.pos.y, pl.pos.z], rdir, 1e-4, t_max)
                        };
                        if visible {
                            pt_rgb[0] += pl.color[0] * strength;
                            pt_rgb[1] += pl.color[1] * strength;
                            pt_rgb[2] += pl.color[2] * strength;
                            any_direct_point = true;
                        }
                    }
                }

                let has_pt = pt_rgb[0] > 0.0 || pt_rgb[1] > 0.0 || pt_rgb[2] > 0.0;
                if active[k] || spot > 0.0 || has_pt {
                    let mut eval_bv = *bv;
                    eval_bv.static_rgb[0] += prof.color[0] * spot + pt_rgb[0];
                    eval_bv.static_rgb[1] += prof.color[1] * spot + pt_rgb[1];
                    eval_bv.static_rgb[2] += prof.color[2] * spot + pt_rgb[2];
                    tri.vlight[k] = evaluate_vertex_rgb_u8(
                        &eval_bv,
                        &self.dyn_layer,
                        SOFT_THRESHOLD,
                        CONTACT_ALPHA,
                    );
                } else {
                    tri.vlight[k] = s_rgb[k];
                }
            }

            if any_active || any_in_beam || any_direct_point {
                self.dirty_flags[tri_idx] = 1;
                self.dirty_tris.push(idx_u32);
            }
        }

        visited
    }

    /// Shades transient dynamic geometry (e.g. demo spinner) from the nearest graph node.
    pub fn shade_dynamic_tris(&self, tris: &mut [Tri], center: Vec3) {
        if self.graph.num_nodes() == 0 {
            return;
        }
        let node = find_nearest_node(&self.graph, center);
        let idx = usize::from(node);
        let inv = 1.0 / sliver_baker::graph::DYN_LIGHT_SCALE;
        let dr = f32::from(self.dyn_layer.l_dyn_r[idx]) * inv;
        let dg = f32::from(self.dyn_layer.l_dyn_g[idx]) * inv;
        let db = f32::from(self.dyn_layer.l_dyn_b[idx]) * inv;
        let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };

        for tri in tris.iter_mut() {
            let n = tri.normal();
            let hemi = 0.42 + 0.25 * (n.y * 0.5 + 0.5);
            let rgb = [to_u8(hemi + dr), to_u8(hemi + dg), to_u8(hemi + db)];
            tri.vlight = [rgb; 3];
        }
    }
}

#[inline(always)]
fn has_active_dynamic_light(v: &BakedVertex, dyn_layer: &DynamicLayer) -> bool {
    let count = v.binding.len();
    for k in 0..count {
        let idx = usize::from(v.binding.nodes[k]);
        if (dyn_layer.l_dyn_r[idx] | dyn_layer.l_dyn_g[idx] | dyn_layer.l_dyn_b[idx]) != 0
            || dyn_layer.t_free[idx] < 0.999
        {
            return true;
        }
    }
    false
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
            out.push(Tri::new_textured(
                Vec3::new(sub.v[0].pos[0], sub.v[0].pos[1], sub.v[0].pos[2]),
                Vec3::new(sub.v[1].pos[0], sub.v[1].pos[1], sub.v[1].pos[2]),
                Vec3::new(sub.v[2].pos[0], sub.v[2].pos[1], sub.v[2].pos[2]),
                sub.v[0].uv,
                sub.v[1].uv,
                sub.v[2].uv,
                tri.color,
                tri.tex_id,
                tri.light,
            ));
        }
    }
    out
}

fn build_bvh_from_tris(tris: &[Tri]) -> Bvh {
    let mut bvh_tris = Vec::with_capacity(tris.len());
    for t in tris {
        if t.tex_id == SKY_TEX {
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

/// Pulls a vertex sample position slightly toward its triangle centroid so floor/wall seam
/// vertices stay strictly inside their own room/sector during shadow and binding raycasts.
#[inline]
fn inset_sample_pos(v: Vec3, centroid: Vec3) -> [f32; 3] {
    let to_c = centroid - v;
    let dist = to_c.len();
    if dist <= 1e-5 {
        return [v.x, v.y, v.z];
    }
    let shift = 0.035f32.min(dist * 0.35);
    let p = v + to_c * (shift / dist);
    [p.x, p.y, p.z]
}

const COPLANAR_LOS_LIFT: f32 = 0.03;

/// Averages `static_rgb` across coplanar triangles sharing the same world vertex when their
/// inset sample points have clear line of sight, removing diagonal Gouraud seams without leaks.
fn weld_coplanar_baked_lighting(
    render_tris: &[Tri],
    bake_verts: &[VertexInput],
    bvh: &Bvh,
    baked_flat: &mut [BakedVertex],
) {
    use std::collections::HashMap;

    let mut groups: HashMap<([i32; 3], [i32; 3]), Vec<usize>> =
        HashMap::with_capacity(baked_flat.len() / 2);

    for (tri_idx, tri) in render_tris.iter().enumerate() {
        if tri.tex_id == SKY_TEX {
            continue;
        }
        let n = tri.normal();
        let nk = [
            (n.x * 100.0).round() as i32,
            (n.y * 100.0).round() as i32,
            (n.z * 100.0).round() as i32,
        ];
        let base = tri_idx * 3;
        for (k, p) in [tri.p0, tri.p1, tri.p2].into_iter().enumerate() {
            let pk = [
                (p.x * 1000.0).round() as i32,
                (p.y * 1000.0).round() as i32,
                (p.z * 1000.0).round() as i32,
            ];
            groups.entry((pk, nk)).or_default().push(base + k);
        }
    }

    let orig_rgb: Vec<[f32; 3]> = baked_flat.iter().map(|b| b.static_rgb).collect();

    for indices in groups.values() {
        if indices.len() < 2 {
            continue;
        }
        let lifted: Vec<[f32; 3]> = indices
            .iter()
            .map(|&idx| {
                let v = bake_verts[idx];
                [
                    v.pos[0] + v.normal[0] * COPLANAR_LOS_LIFT,
                    v.pos[1] + v.normal[1] * COPLANAR_LOS_LIFT,
                    v.pos[2] + v.normal[2] * COPLANAR_LOS_LIFT,
                ]
            })
            .collect();

        for (a_i, &idx_a) in indices.iter().enumerate() {
            let mut sum = orig_rgb[idx_a];
            let mut count = 1u32;
            let pa = lifted[a_i];
            for (b_i, &idx_b) in indices.iter().enumerate() {
                if a_i == b_i {
                    continue;
                }
                if bvh.has_line_of_sight(pa, lifted[b_i]) {
                    let c = orig_rgb[idx_b];
                    sum[0] += c[0];
                    sum[1] += c[1];
                    sum[2] += c[2];
                    count += 1;
                }
            }
            if count > 1 {
                let inv = 1.0 / (count as f32);
                baked_flat[idx_a].static_rgb = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            }
        }
    }
}

/// One gentle relaxation pass inside each triangle before re-welding coplanar vertices,
/// rounding off sharp Gouraud Mach-band creases on coarse floor and wall triangles.
fn smooth_coplanar_baked_lighting(render_tris: &[Tri], baked_flat: &mut [BakedVertex]) {
    const ALPHA: f32 = 0.28;
    let orig: Vec<[f32; 3]> = baked_flat.iter().map(|b| b.static_rgb).collect();
    for (tri_idx, tri) in render_tris.iter().enumerate() {
        if tri.tex_id == SKY_TEX {
            continue;
        }
        let base = tri_idx * 3;
        let c = [orig[base], orig[base + 1], orig[base + 2]];
        for k in 0..3 {
            let a = c[(k + 1) % 3];
            let b = c[(k + 2) % 3];
            let avg = [
                (a[0] + b[0]) * 0.5,
                (a[1] + b[1]) * 0.5,
                (a[2] + b[2]) * 0.5,
            ];
            let dst = &mut baked_flat[base + k].static_rgb;
            dst[0] = c[k][0] * (1.0 - ALPHA) + avg[0] * ALPHA;
            dst[1] = c[k][1] * (1.0 - ALPHA) + avg[1] * ALPHA;
            dst[2] = c[k][2] * (1.0 - ALPHA) + avg[2] * ALPHA;
        }
    }
}

/// Matches T-junction vertices lying on the interior of a coplanar neighbor edge to that edge's
/// linear Gouraud interpolation, removing straight floor/wall seams across BSP/subdiv splits.
fn snap_tjunction_baked_lighting(
    render_tris: &[Tri],
    bake_verts: &[VertexInput],
    bvh: &Bvh,
    baked_flat: &mut [BakedVertex],
) {
    use std::collections::HashMap;

    struct PlaneVert {
        idx: usize,
        pos: Vec3,
        lifted: [f32; 3],
    }

    const CELL_INV: f32 = 0.5;
    const EDGE_TOL_SQ: f32 = 0.015 * 0.015;
    const PAD: f32 = 0.02;

    let mut planes: HashMap<([i32; 3], i32), Vec<usize>> = HashMap::new();
    for (tri_idx, tri) in render_tris.iter().enumerate() {
        if tri.tex_id == SKY_TEX {
            continue;
        }
        let n = tri.normal();
        let nk = [
            (n.x * 100.0).round() as i32,
            (n.y * 100.0).round() as i32,
            (n.z * 100.0).round() as i32,
        ];
        let dk = (n.dot(tri.p0) * 100.0).round() as i32;
        planes.entry((nk, dk)).or_default().push(tri_idx);
    }

    let mut cell_map: HashMap<[i32; 3], Vec<PlaneVert>> = HashMap::new();

    for _ in 0..2 {
        let snapshot: Vec<[f32; 3]> = baked_flat.iter().map(|b| b.static_rgb).collect();
        let mut accum = vec![[0.0f32; 3]; baked_flat.len()];
        let mut counts = vec![0u32; baked_flat.len()];

        for tri_indices in planes.values() {
            if tri_indices.len() < 2 {
                continue;
            }
            cell_map.clear();
            for &tri_idx in tri_indices {
                let tri = &render_tris[tri_idx];
                let base = tri_idx * 3;
                for (k, pos) in [tri.p0, tri.p1, tri.p2].into_iter().enumerate() {
                    let idx = base + k;
                    let bv = bake_verts[idx];
                    let lifted = [
                        bv.pos[0] + bv.normal[0] * COPLANAR_LOS_LIFT,
                        bv.pos[1] + bv.normal[1] * COPLANAR_LOS_LIFT,
                        bv.pos[2] + bv.normal[2] * COPLANAR_LOS_LIFT,
                    ];
                    let cell = [
                        (pos.x * CELL_INV).floor() as i32,
                        (pos.y * CELL_INV).floor() as i32,
                        (pos.z * CELL_INV).floor() as i32,
                    ];
                    cell_map
                        .entry(cell)
                        .or_default()
                        .push(PlaneVert { idx, pos, lifted });
                }
            }

            for &tri_idx in tri_indices {
                let tri = &render_tris[tri_idx];
                let n = tri.normal();
                let centroid = (tri.p0 + tri.p1 + tri.p2) * (1.0 / 3.0);
                let base = tri_idx * 3;
                let pts = [tri.p0, tri.p1, tri.p2];

                for (e0, e1) in [(0usize, 1usize), (1, 2), (2, 0)] {
                    let pa = pts[e0];
                    let pb = pts[e1];
                    let ab = pb - pa;
                    let len2 = ab.dot(ab);
                    if len2 < 1e-4 {
                        continue;
                    }
                    let rgb_a = snapshot[base + e0];
                    let rgb_b = snapshot[base + e1];

                    let min_x = ((pa.x.min(pb.x) - PAD) * CELL_INV).floor() as i32;
                    let max_x = ((pa.x.max(pb.x) + PAD) * CELL_INV).floor() as i32;
                    let min_y = ((pa.y.min(pb.y) - PAD) * CELL_INV).floor() as i32;
                    let max_y = ((pa.y.max(pb.y) + PAD) * CELL_INV).floor() as i32;
                    let min_z = ((pa.z.min(pb.z) - PAD) * CELL_INV).floor() as i32;
                    let max_z = ((pa.z.max(pb.z) + PAD) * CELL_INV).floor() as i32;

                    for cx in min_x..=max_x {
                        for cy in min_y..=max_y {
                            for cz in min_z..=max_z {
                                let Some(verts) = cell_map.get(&[cx, cy, cz]) else {
                                    continue;
                                };
                                for v in verts {
                                    if (base..base + 3).contains(&v.idx) {
                                        continue;
                                    }
                                    let t = (v.pos - pa).dot(ab) / len2;
                                    if !(0.02..=0.98).contains(&t) {
                                        continue;
                                    }
                                    let proj = pa + ab * t;
                                    let d = v.pos - proj;
                                    if d.dot(d) > EDGE_TOL_SQ {
                                        continue;
                                    }
                                    let proj_in = inset_sample_pos(proj, centroid);
                                    let lifted_proj = [
                                        proj_in[0] + n.x * COPLANAR_LOS_LIFT,
                                        proj_in[1] + n.y * COPLANAR_LOS_LIFT,
                                        proj_in[2] + n.z * COPLANAR_LOS_LIFT,
                                    ];
                                    if !bvh.has_line_of_sight(v.lifted, lifted_proj) {
                                        continue;
                                    }
                                    let inv_t = 1.0 - t;
                                    accum[v.idx][0] += rgb_a[0] * inv_t + rgb_b[0] * t;
                                    accum[v.idx][1] += rgb_a[1] * inv_t + rgb_b[1] * t;
                                    accum[v.idx][2] += rgb_a[2] * inv_t + rgb_b[2] * t;
                                    counts[v.idx] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        for (dst, (sum, &cnt)) in baked_flat.iter_mut().zip(accum.iter().zip(counts.iter())) {
            if cnt > 0 {
                let inv = 1.0 / (cnt as f32);
                dst.static_rgb = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            }
        }
    }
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
fn find_visible_anchor_opt(graph: &LightGraph, bvh: &Bvh, pos: Vec3, hint: Option<u16>) -> Option<u16> {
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

fn find_visible_anchor(graph: &LightGraph, bvh: &Bvh, pos: Vec3, hint: Option<u16>) -> u16 {
    find_visible_anchor_opt(graph, bvh, pos, hint)
        .unwrap_or_else(|| find_nearest_node(graph, pos))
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

        let rgb_sums = |tris: &[Tri]| -> [u64; 3] {
            tris.iter().flat_map(|t| t.vlight.iter()).fold([0u64; 3], |acc, c| {
                [acc[0] + u64::from(c[0]), acc[1] + u64::from(c[1]), acc[2] + u64::from(c[2])]
            })
        };
        let base = rgb_sums(&render_tris);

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
        let lit = rgb_sums(&render_tris);
        assert!(visited > 0);
        assert!(lit[0] > base[0], "red channel should rise: {lit:?} vs {base:?}");
        assert!(lit[2] > base[2], "blue channel should rise: {lit:?} vs {base:?}");

        state.point_lights.clear();
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
        assert_eq!(
            rgb_sums(&render_tris),
            base,
            "clearing point lights must restore exact static lighting"
        );
        assert!(state.dirty_tris.is_empty());
    }
}