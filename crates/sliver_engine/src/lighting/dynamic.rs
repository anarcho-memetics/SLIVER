//! Part of the lighting runtime (see `mod.rs`).

use super::*;

impl SceneLighting {
    /// Continuously samples static + dynamic irradiance and unnormalized dominant light vector
    /// from all `LightGraph` nodes within `PROBE_RADIUS` using a C1 smooth cubic falloff
    /// (no discrete Voronoi anchor jumps as entities move along straight paths).
    pub(super) fn sample_graph_probe(&self, pos: Vec3) -> ([f32; 3], Vec3, f32) {
        const PROBE_RADIUS: f32 = 7.0;
        const INV_PROBE_R: f32 = 1.0 / PROBE_RADIUS;

        let n = self.graph.num_nodes();
        if n == 0 {
            return ([0.35; 3], Vec3::ZERO, 0.0);
        }
        let pos_v = Vec3::new(pos.x, pos.y + 0.20, pos.z);
        let pos_arr = [pos_v.x, pos_v.y, pos_v.z];
        let inv_dyn = 1.0 / sliver_baker::graph::DYN_LIGHT_SCALE;
        let dir_sign = if GRAPH_DIR_POINTS_TO_LIGHT { 1.0 } else { -1.0 };

        let mut vis_rgb = [0.0f32; 3];
        let mut vis_dir = Vec3::ZERO;
        let mut vis_l_dir = 0.0f32;
        let mut vis_w = 0.0f32;

        let mut all_rgb = [0.0f32; 3];
        let mut all_dir = Vec3::ZERO;
        let mut all_l_dir = 0.0f32;
        let mut all_w = 0.0f32;

        self.gi
            .node_grid
            .for_each_in_radius(&self.graph, pos, PROBE_RADIUS, |nid, d2| {
                let i = usize::from(nid);
                let np = [
                    self.graph.pos_x[i],
                    self.graph.pos_y[i],
                    self.graph.pos_z[i],
                ];
                let u = 1.0 - d2.sqrt() * INV_PROBE_R;
                let w = u * u;
                let dyn_r = f32::from(self.dyn_layer.l_dyn_r[i]) * inv_dyn;
                let dyn_g = f32::from(self.dyn_layer.l_dyn_g[i]) * inv_dyn;
                let dyn_b = f32::from(self.dyn_layer.l_dyn_b[i]) * inv_dyn;
                let door_trans = if dyn_r > 0.0 || dyn_g > 0.0 || dyn_b > 0.0 {
                    let np_v = Vec3::new(np[0], np[1], np[2]);
                    if let Some((d_vi, jamb_c, face_n)) = self.gi.active_door_face {
                        let mut trans = if (np_v - jamb_c).dot(face_n) < -0.02 {
                            smoothstep01(self.gi.door_valves[d_vi].open_t)
                        } else {
                            1.0
                        };
                        if trans > 1e-4 {
                            let seg = np_v - pos_v;
                            let seg_len = seg.len();
                            if seg_len > 1e-4 {
                                let seg_dir = seg * (1.0 / seg_len);
                                for (ovi, ov) in self.gi.door_valves.iter().enumerate() {
                                    if ovi == d_vi || ov.open_t >= 0.995 {
                                        continue;
                                    }
                                    if ray_intersects_aabb(
                                        pos_v, seg_dir, seg_len, ov.cur_min, ov.cur_max,
                                    )
                                    .is_some()
                                    {
                                        trans *= smoothstep01(ov.open_t);
                                        if trans <= 1e-4 {
                                            trans = 0.0;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        trans
                    } else {
                        door_valves_segment_trans(&self.gi.door_valves, pos_v, np_v)
                    }
                } else {
                    1.0
                };
                let rgb = [
                    self.graph.l_fixed_r[i] + dyn_r * door_trans,
                    self.graph.l_fixed_g[i] + dyn_g * door_trans,
                    self.graph.l_fixed_b[i] + dyn_b * door_trans,
                ];
                let ld = self.graph.l_dir[i].max(0.0);
                let dvec = Vec3::new(
                    self.graph.dir_x[i] * dir_sign,
                    self.graph.dir_y[i] * dir_sign,
                    self.graph.dir_z[i] * dir_sign,
                ) * (ld * w);

                all_rgb[0] += rgb[0] * w;
                all_rgb[1] += rgb[1] * w;
                all_rgb[2] += rgb[2] * w;
                all_dir = all_dir + dvec;
                all_l_dir += ld * w;
                all_w += w;

                if self.bvh.has_line_of_sight(pos_arr, np) {
                    vis_rgb[0] += rgb[0] * w;
                    vis_rgb[1] += rgb[1] * w;
                    vis_rgb[2] += rgb[2] * w;
                    vis_dir = vis_dir + dvec;
                    vis_l_dir += ld * w;
                    vis_w += w;
                }
            });

        if all_w <= 1e-6 {
            let i = usize::from(find_nearest_node(&self.graph, pos));
            let rgb = [
                self.graph.l_fixed_r[i] + f32::from(self.dyn_layer.l_dyn_r[i]) * inv_dyn,
                self.graph.l_fixed_g[i] + f32::from(self.dyn_layer.l_dyn_g[i]) * inv_dyn,
                self.graph.l_fixed_b[i] + f32::from(self.dyn_layer.l_dyn_b[i]) * inv_dyn,
            ];
            let ld = self.graph.l_dir[i].max(0.0);
            let dvec = Vec3::new(
                self.graph.dir_x[i] * dir_sign,
                self.graph.dir_y[i] * dir_sign,
                self.graph.dir_z[i] * dir_sign,
            ) * ld;
            return (rgb, dvec, ld);
        }

        let (rgb, dir_sum, l_dir_sum, w_sum) = if vis_w > 1e-5 {
            (vis_rgb, vis_dir, vis_l_dir, vis_w)
        } else {
            (all_rgb, all_dir, all_l_dir, all_w)
        };
        let inv_w = 1.0 / w_sum;
        let out_rgb = [rgb[0] * inv_w, rgb[1] * inv_w, rgb[2] * inv_w];
        (out_rgb, dir_sum * inv_w, l_dir_sum * inv_w)
    }
}

impl SceneLighting {
    pub(super) fn sample_graph_probe_cached(&mut self, pos: Vec3) -> ([f32; 3], Vec3, f32) {
        if self.probe_cache_gi_epoch != self.dyn_gi_epoch {
            self.probe_cache.clear();
            self.probe_cache_gi_epoch = self.dyn_gi_epoch;
        }
        let key = [pos.x.to_bits(), pos.y.to_bits(), pos.z.to_bits()];
        if let Some(entry) = self.probe_cache.get_mut(&key) {
            entry.3 = self.probe_epoch;
            return (entry.0, entry.1, entry.2);
        }
        let res = self.sample_graph_probe(pos);
        if self.probe_cache.len() >= 128 {
            let epoch = self.probe_epoch;
            self.probe_cache.retain(|_, v| epoch.wrapping_sub(v.3) <= 4);
            if self.probe_cache.len() >= 256 {
                self.probe_cache.clear();
            }
        }
        self.probe_cache
            .insert(key, (res.0, res.1, res.2, self.probe_epoch));
        res
    }
}

impl SceneLighting {
    /// Resolves the dominant light direction (pointing toward the light, clamped to the upper
    /// hemisphere) and shadow opacity `[0.0, 0.56]` at `center`.
    pub(super) fn dominant_shadow_light(&mut self, center: Vec3, cam_pos: Vec3) -> (Vec3, f32) {
        let (graph_rgb, graph_dir_vec, graph_ldir) = self.sample_graph_probe_cached(center);
        let amb_lum = 0.299 * graph_rgb[0] + 0.587 * graph_rgb[1] + 0.114 * graph_rgb[2];
        let mut dir_acc = graph_dir_vec;
        let mut dir_weight = graph_ldir;

        let c_arr = [center.x, center.y, center.z];
        let use_active = self.cached_points.len() == self.point_lights.len();
        let pl_count = if use_active {
            self.active_point_lights.len()
        } else {
            self.point_lights.len()
        };
        for slot in 0..pl_count {
            let idx = if use_active {
                usize::from(self.active_point_lights[slot])
            } else {
                slot
            };
            let pl = &self.point_lights[idx];
            if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                continue;
            }
            if !use_active && !self.light_within_margin(pl, None, cam_pos, SAFE_RUN_MARGIN) {
                continue;
            }
            let d = pl.pos - center;
            let d2 = d.dot(d);
            if d2 <= 1e-5 || d2 >= pl.range * pl.range {
                continue;
            }
            let dist = d2.sqrt();
            let lin = (1.0 - dist / pl.range).clamp(0.0, 1.0);
            let pl_lum = 0.299 * pl.color[0] + 0.587 * pl.color[1] + 0.114 * pl.color[2];
            let w = pl.intensity * (lin * lin) * pl_lum;
            if w > 0.02
                && self
                    .bvh
                    .has_line_of_sight(c_arr, [pl.pos.x, pl.pos.y, pl.pos.z])
            {
                dir_acc = dir_acc + d * (w / dist);
                dir_weight += w;
            }
        }

        let net_len = dir_acc.len();
        if net_len > 0.025 {
            let coherence = (net_len / dir_weight.max(1e-4)).clamp(0.0, 1.0);
            let raw = dir_acc * (1.0 / net_len);
            // Dampen lateral tilt when opposing lights cancel so shadows settle underneath
            // instead of orbiting around the entity.
            let up_bias = (1.0 - coherence) * 0.90;
            let mut blended = Vec3::new(
                raw.x * coherence,
                raw.y.max(0.0) + up_bias,
                raw.z * coherence,
            );
            if blended.y < 0.50 {
                blended.y = 0.50;
            }
            let to_light = blended.normalize();
            let contrast = (net_len / (amb_lum + net_len + 0.30)).clamp(0.18, 0.56);
            (to_light, contrast)
        } else if amb_lum > 0.08 {
            (Vec3::new(0.0, 1.0, 0.0), (amb_lum * 0.42).clamp(0.15, 0.30))
        } else {
            (Vec3::new(0.0, 1.0, 0.0), 0.0)
        }
    }
}

impl SceneLighting {
    /// Casts 5 perpendicular probe rays through each shadow-casting entity along `-to_light`
    /// to detect up to 2 receiving planes, then emits per-pixel multiplicative `ShadowDecal`s
    /// using the mesh's precomputed octahedral shadow mask.
    pub fn collect_entity_shadow_decals(
        &mut self,
        entities: &EntityWorld,
        collision_tris: &[Tri],
        collision_bvh: &sliver_math::Bvh,
        cam_pos: Vec3,
        out: &mut Vec<ShadowDecal>,
    ) {
        const MAX_SHADOW_DIST: f32 = 5.5;
        const MAX_CASTER_CAM_DIST_SQ: f32 = 28.0 * 28.0;
        const MASK_HALF_SCALE: f32 = 16.0 / (16.0 - 2.0 * SHADOW_MARGIN);

        out.clear();

        for e in &entities.entities {
            if !e.visible || !e.casts_shadow {
                continue;
            }
            let Some(mesh) = entities.meshes.get(e.mesh_id) else {
                continue;
            };
            let r = e.world_radius(mesh);
            if r < 0.05 {
                continue;
            }
            let to_cam = e.transform.pos - cam_pos;
            if to_cam.dot(to_cam) > MAX_CASTER_CAM_DIST_SQ {
                continue;
            }

            let (to_light, strength) = self.dominant_shadow_light(e.transform.pos, cam_pos);
            if strength < 0.08 {
                continue;
            }
            let shadow_dir = Vec3::new(-to_light.x, -to_light.y, -to_light.z);
            let local_to_light = e.transform.inv_rotate_dir(to_light).normalize();
            let (local_t, local_b) = shadow_basis(local_to_light);
            let world_t = e.transform.rotate_dir(local_t);
            let world_b = e.transform.rotate_dir(local_b);
            let probe_r = r * 0.55;
            let probes = [
                e.transform.pos,
                e.transform.pos + world_t * probe_r,
                e.transform.pos - world_t * probe_r,
                e.transform.pos + world_b * probe_r,
                e.transform.pos - world_b * probe_r,
            ];

            let mut planes = [(Vec3::ZERO, Vec3::ZERO, f32::INFINITY); 2];
            let mut plane_count = 0usize;
            for orig in probes {
                if let Some((tri_idx, hit)) = raycast::raycast_bvh(
                    collision_bvh,
                    collision_tris,
                    orig,
                    shadow_dir,
                    MAX_SHADOW_DIST,
                ) {
                    let n = collision_tris[tri_idx].normal();
                    if n.dot(to_light) <= 0.28 {
                        continue;
                    }
                    let hp = orig + shadow_dir * hit.t;
                    let mut merged = false;
                    for p in &mut planes[..plane_count] {
                        if p.1.dot(n) > 0.96 && (hp - p.0).dot(p.1).abs() < 0.08 {
                            p.2 = p.2.min(hit.t);
                            merged = true;
                            break;
                        }
                    }
                    if !merged && plane_count < 2 {
                        planes[plane_count] = (hp, n, hit.t);
                        plane_count += 1;
                    }
                }
            }
            if plane_count == 0 {
                continue;
            }

            let mask = mesh.shadow_masks.bake_mask(local_to_light);
            let half = r * MASK_HALF_SCALE;
            let q = [
                e.transform.pos - world_t * half - world_b * half,
                e.transform.pos + world_t * half - world_b * half,
                e.transform.pos + world_t * half + world_b * half,
                e.transform.pos - world_t * half + world_b * half,
            ];

            for &(plane_pt, plane_n, min_t) in &planes[..plane_count] {
                let denom = plane_n.dot(to_light);
                let lifted = plane_pt + plane_n * 0.008;
                let mut corners = [Vec3::ZERO; 4];
                for k in 0..4 {
                    let t = (q[k] - lifted).dot(plane_n) / denom;
                    corners[k] = q[k] + shadow_dir * t;
                }
                let mut uvs = [[0.0, 0.0], [16.0, 0.0], [16.0, 16.0], [0.0, 16.0]];
                if (corners[1] - corners[0])
                    .cross(corners[2] - corners[0])
                    .dot(plane_n)
                    < 0.0
                {
                    corners.swap(1, 3);
                    uvs.swap(1, 3);
                }
                let fade = (1.0 - min_t / (MAX_SHADOW_DIST + 0.5)).clamp(0.0, 1.0);
                let opacity = (strength * fade).clamp(0.0, 0.62);
                if opacity <= 0.02 {
                    continue;
                }
                out.push(ShadowDecal {
                    corners,
                    uvs,
                    normal: plane_n,
                    opacity,
                    back_tol: 0.16,
                    mask,
                });
            }
        }
    }
}

impl SceneLighting {
    /// Shades dynamic geometry (entities, props, doors) using the nearest `LightGraph` node,
    /// active dynamic point lights (`G`) with BVH shadows, and the camera flashlight (`F`).
    /// Collects point lights touching visible dynamic entities for per-16 px analytical shading in
    /// `raster.rs`, distinguishing each door face so front faces stay lit even when far away
    /// (sleeping lights) while back faces never receive direct light from behind.
    pub fn collect_dynamic_point_lights(
        &self,
        tris: &[Tri],
        spans: &[EntityDrawSpan],
        cam_pos: Vec3,
        out_lights: &mut Vec<PointLightSpec>,
        out_masks: &mut Vec<u32>,
    ) {
        out_lights.clear();
        out_masks.clear();
        if self.lightmap.is_none()
            || self.point_lights.is_empty()
            || spans.is_empty()
            || tris.is_empty()
        {
            return;
        }
        let tri_count = tris.len();
        let has_cache = self.cached_points.len() == self.point_lights.len();
        let mut pl_to_slot = [u8::MAX; MAX_RASTER_POINT_LIGHTS];
        let mut dyn_pl_slots: Vec<u8> = if self.point_lights.len() > MAX_RASTER_POINT_LIGHTS {
            vec![u8::MAX; self.point_lights.len()]
        } else {
            Vec::new()
        };

        let mut assign_slot = |pl_idx: usize,
                               pl: &DynamicPointLight,
                               out_lights: &mut Vec<PointLightSpec>|
         -> Option<u32> {
            let slot_ref = if pl_idx < MAX_RASTER_POINT_LIGHTS {
                &mut pl_to_slot[pl_idx]
            } else {
                &mut dyn_pl_slots[pl_idx]
            };
            if *slot_ref != u8::MAX {
                return Some(u32::from(*slot_ref));
            }
            if out_lights.len() >= MAX_RASTER_POINT_LIGHTS {
                return None;
            }
            let slot = out_lights.len() as u8;
            *slot_ref = slot;
            out_lights.push(PointLightSpec {
                pos: pl.pos,
                color: pl.color,
                range: pl.range,
                intensity: pl.intensity,
            });
            Some(u32::from(slot))
        };

        for span in spans {
            let start = span.start.min(tri_count);
            let end = span.end.min(tri_count);
            if start >= end {
                continue;
            }
            let door_vi = self.gi.door_valves.iter().position(|v| {
                span.center.x >= v.sweep_min.x - 0.05
                    && span.center.x <= v.sweep_max.x + 0.05
                    && span.center.y >= v.sweep_min.y - 0.05
                    && span.center.y <= v.sweep_max.y + 0.05
                    && span.center.z >= v.sweep_min.z - 0.05
                    && span.center.z <= v.sweep_max.z + 0.05
            });

            if let Some(vi) = door_vi {
                let v = &self.gi.door_valves[vi];
                let jamb_center = (v.jamb_min + v.jamb_max) * 0.5;
                let jamb_arr = [jamb_center.x, jamb_center.y, jamb_center.z];

                for (ti, tri) in tris[start..end].iter().enumerate() {
                    let n = tri.normal();
                    if n.dot(cam_pos - tri.p0) <= 0.0 {
                        continue;
                    }
                    let face_sample = if n.y.abs() < 0.5 {
                        let face_dist = (tri.p0 - span.center).dot(n).abs().clamp(0.05, 0.35);
                        let cand = jamb_center + n * (face_dist + 0.06);
                        if self
                            .bvh
                            .has_line_of_sight(jamb_arr, [cand.x, cand.y, cand.z])
                        {
                            cand
                        } else {
                            jamb_center + n * 0.03
                        }
                    } else {
                        let tc_y = (tri.p0.y + tri.p1.y + tri.p2.y) * (1.0 / 3.0);
                        Vec3::new(jamb_center.x, tc_y + n.y * 0.06, jamb_center.z)
                    };
                    let sample_arr = [face_sample.x, face_sample.y, face_sample.z];

                    let mut mask = 0u32;
                    for (pl_idx, pl) in self.point_lights.iter().enumerate() {
                        if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                            continue;
                        }
                        // Strict half-space test per face: back faces never receive front lights.
                        let plane_d = n.dot(pl.pos - tri.p0);
                        if plane_d <= 0.0 || plane_d >= pl.range {
                            continue;
                        }
                        if point_aabb_dist_sq(pl.pos, v.jamb_min, v.jamb_max) >= pl.range * pl.range
                        {
                            continue;
                        }
                        let in_door = if has_cache {
                            self.cached_points[pl_idx].affected_doors.contains(&vi)
                        } else {
                            light_sees_door_jamb(&self.bvh, pl.pos, v)
                        };
                        if !in_door {
                            continue;
                        }
                        if !self
                            .bvh
                            .has_line_of_sight(sample_arr, [pl.pos.x, pl.pos.y, pl.pos.z])
                        {
                            continue;
                        }
                        let to_pl = pl.pos - face_sample;
                        let to_pl_len = to_pl.len();
                        let blocked_by_other_door = to_pl_len > 1e-4 && {
                            let dir = to_pl * (1.0 / to_pl_len);
                            self.gi.door_valves.iter().enumerate().any(|(ovi, ov)| {
                                ovi != vi
                                    && ov.open_t < 0.99
                                    && ray_intersects_aabb(
                                        face_sample,
                                        dir,
                                        to_pl_len,
                                        ov.cur_min,
                                        ov.cur_max,
                                    )
                                    .is_some()
                            })
                        };
                        if blocked_by_other_door {
                            continue;
                        }
                        if let Some(slot) = assign_slot(pl_idx, pl, out_lights) {
                            mask |= 1u32 << slot;
                        }
                    }
                    if mask != 0 {
                        if out_masks.is_empty() {
                            out_masks.resize(tri_count, 0);
                        }
                        out_masks[start + ti] = mask;
                    }
                }
            } else {
                let mut mask = 0u32;
                let c_arr = [span.center.x, span.center.y, span.center.z];
                for (pl_idx, pl) in self.point_lights.iter().enumerate() {
                    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
                        continue;
                    }
                    let dc = pl.pos - span.center;
                    let bound_r = pl.range + 4.5;
                    if dc.dot(dc) <= bound_r * bound_r
                        && self
                            .bvh
                            .has_line_of_sight(c_arr, [pl.pos.x, pl.pos.y, pl.pos.z])
                        && !door_valves_block_segment(&self.gi.door_valves, span.center, pl.pos)
                        && let Some(slot) = assign_slot(pl_idx, pl, out_lights)
                    {
                        mask |= 1u32 << slot;
                    }
                }
                if mask != 0 {
                    if out_masks.is_empty() {
                        out_masks.resize(tri_count, 0);
                    }
                    out_masks[start..end].fill(mask);
                }
            }
        }
    }
}

impl SceneLighting {
    pub fn shade_dynamic_tris(
        &mut self,
        tris: &mut [Tri],
        center: Vec3,
        cam_pos: Vec3,
        cam_fwd: Vec3,
    ) {
        let per_vertex_point_lights = self.lightmap.is_none();
        self.shade_dynamic_tris_mode(tris, center, cam_pos, cam_fwd, per_vertex_point_lights);
    }
}

impl SceneLighting {
    /// Variant of `shade_dynamic_tris` allowing callers to delegate point lights to per-span rasterization.
    pub fn shade_dynamic_tris_mode(
        &mut self,
        tris: &mut [Tri],
        center: Vec3,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        per_vertex_point_lights: bool,
    ) {
        if self.graph.num_nodes() == 0 || tris.is_empty() {
            return;
        }
        let (probe_center, door_face) = self
            .gi
            .door_valves
            .iter()
            .enumerate()
            .find(|(_, v)| {
                center.x >= v.sweep_min.x - 0.05
                    && center.x <= v.sweep_max.x + 0.05
                    && center.y >= v.sweep_min.y - 0.05
                    && center.y <= v.sweep_max.y + 0.05
                    && center.z >= v.sweep_min.z - 0.05
                    && center.z <= v.sweep_max.z + 0.05
            })
            .map_or((center, None), |(vi, v)| {
                let jamb_center = (v.jamb_min + v.jamb_max) * 0.5;
                let mut front_n = Vec3::ZERO;
                let mut front_dist = 0.12f32;
                let mut best_area2 = 0.0f32;
                for tri in tris.iter() {
                    let cross = (tri.p1 - tri.p0).cross(tri.p2 - tri.p0);
                    let area2 = cross.dot(cross);
                    if area2 <= best_area2 {
                        continue;
                    }
                    let n = cross * (1.0 / area2.sqrt());
                    if n.y.abs() < 0.35 && n.dot(cam_pos - tri.p0) > 0.0 {
                        best_area2 = area2;
                        front_n = n;
                        front_dist = (tri.p0 - center).dot(n).abs();
                    }
                }
                if best_area2 > 0.0 {
                    let offset = front_dist.clamp(0.05, 0.35) + 0.08;
                    let cand = jamb_center + front_n * offset;
                    let pos = if self.bvh.has_line_of_sight(
                        [jamb_center.x, jamb_center.y, jamb_center.z],
                        [cand.x, cand.y, cand.z],
                    ) {
                        cand
                    } else {
                        jamb_center + front_n * 0.04
                    };
                    (pos, Some((vi, jamb_center, front_n)))
                } else {
                    (jamb_center, None)
                }
            });
        self.gi.active_door_face = door_face;
        let (graph_rgb, dir_vec, _) = self.sample_graph_probe_cached(probe_center);
        self.gi.active_door_face = None;
        let dir_str = dir_vec.len();
        let to_light = if dir_str > 1e-3 {
            dir_vec * (1.0 / dir_str)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };

        let mut active_pls = [0usize; 32];
        let mut active_pl_count = 0usize;
        if per_vertex_point_lights {
            let use_active = self.cached_points.len() == self.point_lights.len();
            let pl_count = if use_active {
                self.active_point_lights.len()
            } else {
                self.point_lights.len()
            };
            for slot in 0..pl_count {
                let idx = if use_active {
                    usize::from(self.active_point_lights[slot])
                } else {
                    slot
                };
                let pl = &self.point_lights[idx];
                if active_pl_count >= active_pls.len() || pl.range <= 0.0 || pl.intensity <= 1e-4 {
                    continue;
                }
                if !use_active && !self.light_within_margin(pl, None, cam_pos, SAFE_RUN_MARGIN) {
                    continue;
                }
                let dc = pl.pos - center;
                let bound_r = pl.range + 4.5;
                if dc.dot(dc) <= bound_r * bound_r {
                    active_pls[active_pl_count] = idx;
                    active_pl_count += 1;
                }
            }
        }

        let fl = &self.flashlight_profile;
        let to_ent = center - cam_pos;
        let fl_bound = fl.range + 4.5;
        // Lightmapped scenes evaluate the flashlight analytically per 16 px span in `raster.rs`
        // (including dynamic doors/entities), avoiding coarse Gouraud stepping on large quads.
        let fl_active = self.lightmap.is_none()
            && self.flashlight_on
            && fl.range > 0.0
            && fl.intensity > 0.0
            && to_ent.dot(to_ent) <= fl_bound * fl_bound;
        if active_pl_count == 0 && !fl_active {
            for tri in tris.iter_mut() {
                let n = tri.normal();
                let dir_mod = if dir_str > 1e-3 {
                    0.68 + 0.52 * n.dot(to_light).max(0.0)
                } else {
                    0.76 + 0.32 * (n.y * 0.5 + 0.5)
                };
                let comp = soft_compress_rgb(
                    [
                        (graph_rgb[0] * dir_mod).max(0.06),
                        (graph_rgb[1] * dir_mod).max(0.06),
                        (graph_rgb[2] * dir_mod).max(0.06),
                    ],
                    SOFT_THRESHOLD,
                );
                let q = [
                    quantize_light_u8(comp[0]),
                    quantize_light_u8(comp[1]),
                    quantize_light_u8(comp[2]),
                ];
                tri.vlight = [q; 3];
            }
            return;
        }
        let fl_range_sq = fl.range * fl.range;
        let fl_inv_range_span = 1.0 / (1.0 - fl.f_range).max(1e-4);
        let fl_inv_cone_span = 1.0 / (fl.cos_inner - fl.cos_outer).max(1e-4);
        let cam_orig = [cam_pos.x, cam_pos.y, cam_pos.z];

        for tri in tris.iter_mut() {
            let n = tri.normal();
            let dir_mod = if dir_str > 1e-3 {
                0.68 + 0.52 * n.dot(to_light).max(0.0)
            } else {
                0.76 + 0.32 * (n.y * 0.5 + 0.5)
            };
            let verts = [tri.p0, tri.p1, tri.p2];
            let c_arr = [
                (tri.p0.x + tri.p1.x + tri.p2.x) * (1.0 / 3.0),
                (tri.p0.y + tri.p1.y + tri.p2.y) * (1.0 / 3.0),
                (tri.p0.z + tri.p1.z + tri.p2.z) * (1.0 / 3.0),
            ];

            for (k, &vp) in verts.iter().enumerate() {
                let mut r = (graph_rgb[0] * dir_mod).max(0.06);
                let mut g = (graph_rgb[1] * dir_mod).max(0.06);
                let mut b = (graph_rgb[2] * dir_mod).max(0.06);
                let p_in = inset_toward([vp.x, vp.y, vp.z], c_arr, 0.04);
                let sample = [
                    p_in[0] + n.x * 0.025,
                    p_in[1] + n.y * 0.025,
                    p_in[2] + n.z * 0.025,
                ];

                for &pl_idx in &active_pls[..active_pl_count] {
                    let pl = &self.point_lights[pl_idx];
                    let d = pl.pos - vp;
                    let d2 = d.dot(d);
                    if d2 >= pl.range * pl.range {
                        continue;
                    }
                    let (ndl, dist) = if d2 > 1e-8 {
                        let dist = d2.sqrt();
                        (n.dot(d) / dist, dist)
                    } else {
                        (1.0, 0.0)
                    };
                    if ndl <= 0.0 {
                        continue;
                    }
                    let lin = (1.0 - dist / pl.range).clamp(0.0, 1.0);
                    let strength = pl.intensity * (lin * lin) * ndl;
                    if strength <= 1e-3 {
                        continue;
                    }
                    if self
                        .bvh
                        .has_line_of_sight(sample, [pl.pos.x, pl.pos.y, pl.pos.z])
                    {
                        r += pl.color[0] * strength;
                        g += pl.color[1] * strength;
                        b += pl.color[2] * strength;
                    }
                }

                if fl_active {
                    let d = vp - cam_pos;
                    let d2 = d.dot(d);
                    let fwd_dist = d.dot(cam_fwd);
                    if d2 > 1e-6 && d2 < fl_range_sq && fwd_dist > -0.25 {
                        let dist = d2.sqrt();
                        let ndl = -(n.dot(d) / dist);
                        if ndl > 0.0 {
                            let cd = d + cam_fwd * 1.5;
                            let cd_len = cd.len().max(1e-4);
                            let align = cam_fwd.dot(cd) / cd_len;
                            if align > fl.cos_outer {
                                let t = ((align - fl.cos_outer) * fl_inv_cone_span).clamp(0.0, 1.0);
                                let cone = t * t * (3.0 - 2.0 * t);
                                let raw_atten = 1.0 / (1.0 + fl.falloff_k * d2);
                                let atten =
                                    ((raw_atten - fl.f_range) * fl_inv_range_span).clamp(0.0, 1.0);
                                let facing = ndl.min(1.0).sqrt();
                                let spot = fl.intensity * atten * cone * facing;
                                if spot > 0.002 && self.bvh.has_line_of_sight(cam_orig, sample) {
                                    r += fl.color[0] * spot;
                                    g += fl.color[1] * spot;
                                    b += fl.color[2] * spot;
                                }
                            }
                        }
                    }
                }

                let comp = soft_compress_rgb([r, g, b], SOFT_THRESHOLD);
                tri.vlight[k] = [
                    quantize_light_u8(comp[0]),
                    quantize_light_u8(comp[1]),
                    quantize_light_u8(comp[2]),
                ];
            }
        }
    }
}
