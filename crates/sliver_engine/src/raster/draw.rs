//! Part of the rasterizer (see `mod.rs`).

use super::*;
use std::sync::atomic::AtomicUsize;

impl Framebuffer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_triangles_inner(
        &mut self,
        tris: &[Tri],
        bvh: Option<&Bvh>,
        bvh_cache: Option<&BvhTriCache>,
        textures: &[Texture],
        lightmap: Option<&LightmapAtlas>,
        pvs: Option<&PvsData>,
        point_lights: &[PointLightSpec],
        tri_light_masks: Option<&[u32]>,
        cam: &Camera,
        cfg: &RenderConfig,
    ) -> usize {
        if self.width == 0 || self.height == 0 {
            return 0;
        }
        let lm_view = lightmap.and_then(|lm| {
            if lm.width > 0
                && lm.height > 0
                && lm.width.is_power_of_two()
                && lm.luxels.len() == lm.width * lm.height
            {
                Some(LightmapView {
                    luxels: &lm.luxels,
                    w_shift: lm.width.trailing_zeros(),
                    max_x: lm.width - 1,
                    max_y: lm.height - 1,
                })
            } else {
                None
            }
        });
        let pvs_row = pvs.and_then(|p| p.row_for_pos([cam.pos.x, cam.pos.y, cam.pos.z]));

        let (right, up, forward) = cam.basis();

        let wf = self.width as f32;
        let hf = self.height as f32;
        let focal = (hf * 0.5) / (cam.fov_y_rad * 0.5).tan();
        let iz_near = 1.0 / cfg.fog_start.max(1e-4);
        let iz_far = 1.0 / cfg.fog_end.max(cfg.fog_start + 1e-4);
        let fog = FogParams {
            packed: pack_rgb(cfg.fog_color[0], cfg.fog_color[1], cfg.fog_color[2]),
            start: cfg.fog_start,
            iz_near,
            iz_far,
            inv_iz_span: 256.0 / (iz_near - iz_far),
            enabled: cfg.fog_enabled,
        };
        let spec = SpecParams {
            l_view: [
                cfg.light_dir.dot(right),
                cfg.light_dir.dot(up),
                cfg.light_dir.dot(forward),
            ],
            inv_focal: 1.0 / focal,
            cx: wf * 0.5,
            cy: hf * 0.5,
        };
        let flashlight = match self.flashlight {
            Some(fl)
                if fl.range > 0.0
                    && fl.intensity > 0.0
                    && cfg.vertex_lighting
                    && !cfg.debug_slivers =>
            {
                FlashlightParams {
                    enabled: true,
                    range_sq: fl.range * fl.range,
                    inv_range: 1.0 / fl.range,
                    falloff_k: fl.falloff_k,
                    f_range: fl.f_range,
                    inv_range_span: 1.0 / (1.0 - fl.f_range).max(1e-4),
                    cos_outer: fl.cos_outer,
                    cos_outer_sq: fl.cos_outer.max(0.0) * fl.cos_outer.max(0.0),
                    inv_cone_span: 1.0 / (fl.cos_inner - fl.cos_outer).max(1e-4),
                    color: fl.color,
                    intensity: fl.intensity,
                    inv_focal: 1.0 / focal,
                    cx: wf * 0.5,
                    cy: hf * 0.5,
                }
            }
            _ => FlashlightParams {
                enabled: false,
                range_sq: 0.0,
                inv_range: 0.0,
                falloff_k: 0.0,
                f_range: 0.0,
                inv_range_span: 0.0,
                cos_outer: 1.0,
                cos_outer_sq: 1.0,
                inv_cone_span: 0.0,
                color: [0.0; 3],
                intensity: 0.0,
                inv_focal: 0.0,
                cx: 0.0,
                cy: 0.0,
            },
        };
        self.point_lights_view.clear();
        // The world pass (BVH) receives the transient projectile lights; entity passes receive
        // their own list through `point_lights`.
        let world_pass = bvh.is_some();
        let world_lights = self.world_lights;
        let point_lights: &[PointLightSpec] = if world_pass {
            &world_lights[..self.world_lights_len]
        } else {
            point_lights
        };
        if !point_lights.is_empty() && cfg.vertex_lighting && !cfg.debug_slivers {
            for (i, pl) in point_lights
                .iter()
                .take(MAX_RASTER_POINT_LIGHTS)
                .enumerate()
            {
                let pv = cam.world_to_view(pl.pos, right, up, forward);
                let inv_range = if pl.range > 1e-4 { 1.0 / pl.range } else { 0.0 };
                let shadow_idx = if world_pass
                    && i < MAX_WORLD_LIGHTS
                    && (self.world_light_shadow_mask & (1u8 << i)) != 0
                {
                    i as u8
                } else {
                    u8::MAX
                };
                self.point_lights_view.push(PointLightView {
                    pos: [pv.x, pv.y, pv.z],
                    color_int: [
                        pl.color[0] * pl.intensity,
                        pl.color[1] * pl.intensity,
                        pl.color[2] * pl.intensity,
                    ],
                    range_sq: pl.range * pl.range,
                    inv_range,
                    shadow_idx,
                });
            }
        }
        let pl_count = self.point_lights_view.len();
        let world_light_mask = if world_pass && pl_count > 0 {
            if pl_count >= 32 {
                u32::MAX
            } else {
                (1u32 << pl_count) - 1
            }
        } else {
            0
        };

        let pctx = ProjCtx {
            width: self.width,
            height: self.height,
            wf,
            hf,
            cx: wf * 0.5,
            cy: hf * 0.5,
            focal,
            inv_focal: 1.0 / focal,
            fog_enabled: fog.enabled,
            fog_start: fog.start,
            fl_inv_range: flashlight.inv_range,
            fl_range_sq: flashlight.range_sq,
            fl_cos_outer_sq: flashlight.cos_outer_sq,
            fl_has_cone: flashlight.cos_outer > 0.0,
        };

        let active_sky_tex = if cfg.textures_enabled && !cfg.debug_slivers {
            cfg.sky_tex_id.filter(|&id| {
                textures
                    .get(id as usize)
                    .is_some_and(|t| t.width > 0 && t.height > 0)
            })
        } else {
            None
        };
        let mut has_sky = false;
        let mut any_lit = false;
        let use_sky_backdrop = self.has_sky_backdrop
            && !cfg.debug_slivers
            && self.sky_backdrop.len() == self.color.len();
        let time_sec = self.time_sec;

        // Phase 1: cull, clip against near plane, shade, and project into a reusable buffer.
        let t0 = Instant::now();
        let active_cache =
            bvh.and_then(|b| bvh_cache.filter(|c| c.len() == b.prim_indices().len()));
        let mut cached_cand_count = 0usize;
        if let Some(bvh) = bvh {
            // Add a 1 px safety margin per edge so float rounding never drops border triangles.
            let frustum = Frustum::from_camera(
                cam.pos,
                right,
                up,
                forward,
                wf + 2.0,
                hf + 2.0,
                focal,
                cam.near,
                None,
            );
            if let Some(cache) = active_cache {
                cached_cand_count = if cache.has_clusters() {
                    cache.query_frustum_cluster_ranges(
                        &frustum,
                        cam.pos,
                        pvs,
                        pvs_row,
                        &mut self.visible_ranges,
                    )
                } else {
                    bvh.query_frustum_ranges(&frustum, &mut self.visible_ranges)
                };
            } else {
                bvh.query_frustum(&frustum, &mut self.visible_indices);
            }
        }
        let t1 = Instant::now();

        self.projected.clear();
        self.trans_projected.clear();
        self.gouraud.clear();
        self.trans_gouraud.clear();

        let p1 = Phase1Ctx {
            cam,
            right,
            up,
            forward,
            cfg,
            textures,
            pvs_row,
            point_lights,
            tri_light_masks,
            pctx,
            time_sec,
            use_sky_backdrop,
            active_sky_tex,
            has_lightmap: lm_view.is_some(),
            flashlight_enabled: flashlight.enabled,
            pl_count,
            world_light_mask,
        };

        let cand_count = if active_cache.is_some() {
            cached_cand_count
        } else if bvh.is_some() {
            self.visible_indices.len()
        } else {
            tris.len()
        };
        let workers = self
            .num_threads
            .min(self.phase1_scratch.len() + 1)
            .min(MAX_THREADS);
        if workers > 1
            && cand_count >= 512
            && let Some(pool) = self.pool.as_ref()
        {
            const P1_BATCH: usize = 256;
            let next_item = AtomicUsize::new(0);
            let next_ref = &next_item;
            let vis_slice = (active_cache.is_none() && bvh.is_some())
                .then_some(self.visible_indices.as_slice());
            let ranges_slice = active_cache.map(|_| self.visible_ranges.as_slice());
            let projected_main = &mut self.projected;
            let trans_main = &mut self.trans_projected;
            let gouraud_main = &mut self.gouraud;
            let trans_gouraud_main = &mut self.trans_gouraud;
            let scratch = &mut self.phase1_scratch[..workers - 1];
            let mut worker_flags = [(false, false); MAX_THREADS];
            let p1_ref = &p1;

            pool.in_place_scope(|s| {
                for (flags, w) in worker_flags[..workers - 1]
                    .iter_mut()
                    .zip(scratch.iter_mut())
                {
                    w.proj.clear();
                    w.trans.clear();
                    w.gouraud.clear();
                    w.trans_gouraud.clear();
                    s.spawn(move |_| {
                        let mut w_sky = false;
                        let mut w_lit = false;
                        if let (Some(cache), Some(ranges)) = (active_cache, ranges_slice) {
                            let mut cursor = RangeCursor::new(ranges);
                            loop {
                                let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                                if start >= cand_count {
                                    break;
                                }
                                let take = P1_BATCH.min(cand_count - start);
                                cursor.for_each_next(start, take, |a, b| {
                                    for slot in a..b {
                                        process_cached_tri_into(
                                            slot,
                                            cache,
                                            tris,
                                            p1_ref,
                                            &mut w.proj,
                                            &mut w.trans,
                                            &mut w.gouraud,
                                            &mut w.trans_gouraud,
                                            &mut w_sky,
                                            &mut w_lit,
                                        );
                                    }
                                });
                            }
                        } else if let Some(vis) = vis_slice {
                            loop {
                                let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                                if start >= cand_count {
                                    break;
                                }
                                let end = (start + P1_BATCH).min(cand_count);
                                for &idx in &vis[start..end] {
                                    process_tri_into(
                                        idx as usize,
                                        &tris[idx as usize],
                                        p1_ref,
                                        &mut w.proj,
                                        &mut w.trans,
                                        &mut w.gouraud,
                                        &mut w.trans_gouraud,
                                        &mut w_sky,
                                        &mut w_lit,
                                    );
                                }
                            }
                        } else {
                            loop {
                                let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                                if start >= cand_count {
                                    break;
                                }
                                let end = (start + P1_BATCH).min(cand_count);
                                for (idx, tri) in tris[start..end].iter().enumerate() {
                                    process_tri_into(
                                        start + idx,
                                        tri,
                                        p1_ref,
                                        &mut w.proj,
                                        &mut w.trans,
                                        &mut w.gouraud,
                                        &mut w.trans_gouraud,
                                        &mut w_sky,
                                        &mut w_lit,
                                    );
                                }
                            }
                        }
                        *flags = (w_sky, w_lit);
                    });
                }

                if let (Some(cache), Some(ranges)) = (active_cache, ranges_slice) {
                    let mut cursor = RangeCursor::new(ranges);
                    loop {
                        let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                        if start >= cand_count {
                            break;
                        }
                        let take = P1_BATCH.min(cand_count - start);
                        cursor.for_each_next(start, take, |a, b| {
                            for slot in a..b {
                                process_cached_tri_into(
                                    slot,
                                    cache,
                                    tris,
                                    p1_ref,
                                    projected_main,
                                    trans_main,
                                    gouraud_main,
                                    trans_gouraud_main,
                                    &mut has_sky,
                                    &mut any_lit,
                                );
                            }
                        });
                    }
                } else if let Some(vis) = vis_slice {
                    loop {
                        let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                        if start >= cand_count {
                            break;
                        }
                        let end = (start + P1_BATCH).min(cand_count);
                        for &idx in &vis[start..end] {
                            process_tri_into(
                                idx as usize,
                                &tris[idx as usize],
                                p1_ref,
                                projected_main,
                                trans_main,
                                gouraud_main,
                                trans_gouraud_main,
                                &mut has_sky,
                                &mut any_lit,
                            );
                        }
                    }
                } else {
                    loop {
                        let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                        if start >= cand_count {
                            break;
                        }
                        let end = (start + P1_BATCH).min(cand_count);
                        for (idx, tri) in tris[start..end].iter().enumerate() {
                            process_tri_into(
                                start + idx,
                                tri,
                                p1_ref,
                                projected_main,
                                trans_main,
                                gouraud_main,
                                trans_gouraud_main,
                                &mut has_sky,
                                &mut any_lit,
                            );
                        }
                    }
                }
            });

            let extra_proj: usize = scratch.iter().map(|w| w.proj.len()).sum();
            let extra_trans: usize = scratch.iter().map(|w| w.trans.len()).sum();
            let extra_g: usize = scratch.iter().map(|w| w.gouraud.len()).sum();
            let extra_tg: usize = scratch.iter().map(|w| w.trans_gouraud.len()).sum();
            projected_main.reserve(extra_proj);
            trans_main.reserve(extra_trans);
            gouraud_main.reserve(extra_g);
            trans_gouraud_main.reserve(extra_tg);
            for (&(w_sky, w_lit), w) in worker_flags[..workers - 1].iter().zip(scratch.iter()) {
                has_sky |= w_sky;
                any_lit |= w_lit;
                let g_off = gouraud_main.len() as u32;
                if g_off == 0 || w.gouraud.is_empty() {
                    projected_main.extend_from_slice(&w.proj);
                } else {
                    projected_main.extend(w.proj.iter().map(|&t| {
                        let mut t = t;
                        if t.gouraud_idx != u32::MAX {
                            t.gouraud_idx += g_off;
                        }
                        t
                    }));
                }
                gouraud_main.extend_from_slice(&w.gouraud);

                let tg_off = trans_gouraud_main.len() as u32;
                if tg_off == 0 || w.trans_gouraud.is_empty() {
                    trans_main.extend_from_slice(&w.trans);
                } else {
                    trans_main.extend(w.trans.iter().map(|&t| {
                        let mut t = t;
                        if t.gouraud_idx != u32::MAX {
                            t.gouraud_idx += tg_off;
                        }
                        t
                    }));
                }
                trans_gouraud_main.extend_from_slice(&w.trans_gouraud);
            }
        } else if let Some(cache) = active_cache {
            for &(s, e) in &self.visible_ranges {
                for slot in s as usize..e as usize {
                    process_cached_tri_into(
                        slot,
                        cache,
                        tris,
                        &p1,
                        &mut self.projected,
                        &mut self.trans_projected,
                        &mut self.gouraud,
                        &mut self.trans_gouraud,
                        &mut has_sky,
                        &mut any_lit,
                    );
                }
            }
        } else if bvh.is_some() {
            for &idx in &self.visible_indices {
                process_tri_into(
                    idx as usize,
                    &tris[idx as usize],
                    &p1,
                    &mut self.projected,
                    &mut self.trans_projected,
                    &mut self.gouraud,
                    &mut self.trans_gouraud,
                    &mut has_sky,
                    &mut any_lit,
                );
            }
        } else {
            for (idx, tri) in tris.iter().enumerate() {
                process_tri_into(
                    idx,
                    tri,
                    &p1,
                    &mut self.projected,
                    &mut self.trans_projected,
                    &mut self.gouraud,
                    &mut self.trans_gouraud,
                    &mut has_sky,
                    &mut any_lit,
                );
            }
        }

        let t2 = Instant::now();
        let Some((drawn, bin_ns, p2_ns, p2_stats)) = self.finish_phase2(
            textures,
            lm_view,
            fog,
            spec,
            flashlight,
            cam,
            &pctx,
            use_sky_backdrop,
            active_sky_tex,
            has_sky,
            any_lit,
        ) else {
            return 0;
        };

        if self.prof_enabled && bvh.is_some() && drawn >= 200 {
            self.record_rast_prof(
                (t1 - t0).as_nanos() as u64,
                (t2 - t1).as_nanos() as u64,
                bin_ns,
                p2_ns,
                cand_count,
                drawn,
                self.strip_bins.iter().map(Vec::len).sum(),
                &p2_stats,
            );
        }

        drawn
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_world_stereo_inner(
        &mut self,
        right_fb: &mut Framebuffer,
        tris: &[Tri],
        bvh: Option<&Bvh>,
        bvh_cache: Option<&BvhTriCache>,
        textures: &[Texture],
        lightmap: Option<&LightmapAtlas>,
        pvs: Option<&PvsData>,
        cam: &Camera,
        half_ipd: f32,
        cfg: &RenderConfig,
    ) -> usize {
        if self.width == 0 || self.height == 0 {
            return 0;
        }
        let lm_view = lightmap.and_then(|lm| {
            if lm.width > 0
                && lm.height > 0
                && lm.width.is_power_of_two()
                && lm.luxels.len() == lm.width * lm.height
            {
                Some(LightmapView {
                    luxels: &lm.luxels,
                    w_shift: lm.width.trailing_zeros(),
                    max_x: lm.width - 1,
                    max_y: lm.height - 1,
                })
            } else {
                None
            }
        });
        let (right, up, forward) = cam.basis();
        let cam_l = Camera {
            pos: cam.pos - right * half_ipd,
            yaw: cam.yaw,
            pitch: cam.pitch,
            fov_y_rad: cam.fov_y_rad,
            near: cam.near,
        };
        let cam_r = Camera {
            pos: cam.pos + right * half_ipd,
            yaw: cam.yaw,
            pitch: cam.pitch,
            fov_y_rad: cam.fov_y_rad,
            near: cam.near,
        };
        let pvs_l = pvs.and_then(|p| p.row_for_pos([cam_l.pos.x, cam_l.pos.y, cam_l.pos.z]));
        let pvs_r = pvs.and_then(|p| p.row_for_pos([cam_r.pos.x, cam_r.pos.y, cam_r.pos.z]));

        let wf = self.width as f32;
        let hf = self.height as f32;
        let focal = (hf * 0.5) / (cam.fov_y_rad * 0.5).tan();
        let iz_near = 1.0 / cfg.fog_start.max(1e-4);
        let iz_far = 1.0 / cfg.fog_end.max(cfg.fog_start + 1e-4);
        let fog = FogParams {
            packed: pack_rgb(cfg.fog_color[0], cfg.fog_color[1], cfg.fog_color[2]),
            start: cfg.fog_start,
            iz_near,
            iz_far,
            inv_iz_span: 256.0 / (iz_near - iz_far),
            enabled: cfg.fog_enabled,
        };
        let spec = SpecParams {
            l_view: [
                cfg.light_dir.dot(right),
                cfg.light_dir.dot(up),
                cfg.light_dir.dot(forward),
            ],
            inv_focal: 1.0 / focal,
            cx: wf * 0.5,
            cy: hf * 0.5,
        };
        let flashlight = match self.flashlight {
            Some(fl)
                if fl.range > 0.0
                    && fl.intensity > 0.0
                    && cfg.vertex_lighting
                    && !cfg.debug_slivers =>
            {
                FlashlightParams {
                    enabled: true,
                    range_sq: fl.range * fl.range,
                    inv_range: 1.0 / fl.range,
                    falloff_k: fl.falloff_k,
                    f_range: fl.f_range,
                    inv_range_span: 1.0 / (1.0 - fl.f_range).max(1e-4),
                    cos_outer: fl.cos_outer,
                    cos_outer_sq: fl.cos_outer.max(0.0) * fl.cos_outer.max(0.0),
                    inv_cone_span: 1.0 / (fl.cos_inner - fl.cos_outer).max(1e-4),
                    color: fl.color,
                    intensity: fl.intensity,
                    inv_focal: 1.0 / focal,
                    cx: wf * 0.5,
                    cy: hf * 0.5,
                }
            }
            _ => FlashlightParams {
                enabled: false,
                range_sq: 0.0,
                inv_range: 0.0,
                falloff_k: 0.0,
                f_range: 0.0,
                inv_range_span: 0.0,
                cos_outer: 1.0,
                cos_outer_sq: 1.0,
                inv_cone_span: 0.0,
                color: [0.0; 3],
                intensity: 0.0,
                inv_focal: 0.0,
                cx: 0.0,
                cy: 0.0,
            },
        };
        self.point_lights_view.clear();
        right_fb.point_lights_view.clear();
        let world_lights = self.world_lights;
        let world_lights = &world_lights[..self.world_lights_len];
        let shadow_mask = self.world_light_shadow_mask;
        if !world_lights.is_empty() && cfg.vertex_lighting && !cfg.debug_slivers {
            for (i, pl) in world_lights
                .iter()
                .take(MAX_RASTER_POINT_LIGHTS)
                .enumerate()
            {
                let inv_range = if pl.range > 1e-4 { 1.0 / pl.range } else { 0.0 };
                let shadow_idx = if i < MAX_WORLD_LIGHTS && (shadow_mask & (1u8 << i)) != 0 {
                    i as u8
                } else {
                    u8::MAX
                };
                for (fb, eye_cam) in [(&mut *self, &cam_l), (&mut *right_fb, &cam_r)] {
                    let pv = eye_cam.world_to_view(pl.pos, right, up, forward);
                    fb.point_lights_view.push(PointLightView {
                        pos: [pv.x, pv.y, pv.z],
                        color_int: [
                            pl.color[0] * pl.intensity,
                            pl.color[1] * pl.intensity,
                            pl.color[2] * pl.intensity,
                        ],
                        range_sq: pl.range * pl.range,
                        inv_range,
                        shadow_idx,
                    });
                }
            }
        }
        let world_pl_count = self.point_lights_view.len();
        let world_light_mask = if world_pl_count >= 32 {
            u32::MAX
        } else {
            (1u32 << world_pl_count) - 1
        };

        let pctx = ProjCtx {
            width: self.width,
            height: self.height,
            wf,
            hf,
            cx: wf * 0.5,
            cy: hf * 0.5,
            focal,
            inv_focal: 1.0 / focal,
            fog_enabled: fog.enabled,
            fog_start: fog.start,
            fl_inv_range: flashlight.inv_range,
            fl_range_sq: flashlight.range_sq,
            fl_cos_outer_sq: flashlight.cos_outer_sq,
            fl_has_cone: flashlight.cos_outer > 0.0,
        };

        let active_sky_tex = if cfg.textures_enabled && !cfg.debug_slivers {
            cfg.sky_tex_id.filter(|&id| {
                textures
                    .get(id as usize)
                    .is_some_and(|t| t.width > 0 && t.height > 0)
            })
        } else {
            None
        };
        let use_sky_backdrop_l = self.has_sky_backdrop
            && !cfg.debug_slivers
            && self.sky_backdrop.len() == self.color.len();
        let use_sky_backdrop_r = right_fb.has_sky_backdrop
            && !cfg.debug_slivers
            && right_fb.sky_backdrop.len() == right_fb.color.len();

        let t0 = Instant::now();
        let active_cache =
            bvh.and_then(|b| bvh_cache.filter(|c| c.len() == b.prim_indices().len()));
        let mut cached_cand_count = 0usize;
        if let Some(bvh) = bvh {
            let half_w = wf * 0.5 + 1.0;
            let apex_dz = half_ipd * focal / half_w;
            let frustum = Frustum::from_camera(
                cam.pos - forward * apex_dz,
                right,
                up,
                forward,
                wf + 2.0,
                hf + 2.0,
                focal,
                cam.near + apex_dz,
                None,
            );
            if let Some(cache) = active_cache {
                cached_cand_count = if cache.has_clusters() {
                    cache.query_frustum_cluster_ranges_stereo(
                        &frustum,
                        cam_l.pos,
                        cam_r.pos,
                        pvs,
                        pvs_l,
                        pvs_r,
                        &mut self.visible_ranges,
                    )
                } else {
                    bvh.query_frustum_ranges(&frustum, &mut self.visible_ranges)
                };
            } else {
                bvh.query_frustum(&frustum, &mut self.visible_indices);
            }
        }
        let t1 = Instant::now();

        self.projected.clear();
        self.trans_projected.clear();
        self.gouraud.clear();
        self.trans_gouraud.clear();
        right_fb.projected.clear();
        right_fb.trans_projected.clear();
        right_fb.gouraud.clear();
        right_fb.trans_gouraud.clear();

        let mut has_sky_l = false;
        let mut any_lit_l = false;
        let mut has_sky_r = false;
        let mut any_lit_r = false;

        let p1 = Phase1Ctx {
            cam,
            right,
            up,
            forward,
            cfg,
            textures,
            pvs_row: pvs_l,
            point_lights: &world_lights[..world_pl_count],
            tri_light_masks: None,
            pctx,
            time_sec: self.time_sec,
            use_sky_backdrop: use_sky_backdrop_l || use_sky_backdrop_r,
            active_sky_tex,
            has_lightmap: lm_view.is_some(),
            flashlight_enabled: flashlight.enabled,
            pl_count: world_pl_count,
            world_light_mask,
        };

        let cand_count = if active_cache.is_some() {
            cached_cand_count
        } else if bvh.is_some() {
            self.visible_indices.len()
        } else {
            tris.len()
        };
        let workers = self.num_threads.min(MAX_THREADS);
        if workers > 1
            && cand_count >= 512
            && let Some(pool) = self.pool.as_ref()
        {
            const P1_BATCH: usize = 256;
            if self.stereo_scratch.len() < workers - 1 {
                self.stereo_scratch
                    .resize_with(workers - 1, StereoPhase1Scratch::default);
            }
            let next_item = AtomicUsize::new(0);
            let next_ref = &next_item;
            let vis_slice = (active_cache.is_none() && bvh.is_some())
                .then_some(self.visible_indices.as_slice());
            let ranges_slice = active_cache.map(|_| self.visible_ranges.as_slice());
            let proj_l_main = &mut self.projected;
            let trans_l_main = &mut self.trans_projected;
            let gouraud_l_main = &mut self.gouraud;
            let trans_gouraud_l_main = &mut self.trans_gouraud;
            let proj_r_main = &mut right_fb.projected;
            let trans_r_main = &mut right_fb.trans_projected;
            let gouraud_r_main = &mut right_fb.gouraud;
            let trans_gouraud_r_main = &mut right_fb.trans_gouraud;
            let scratch = &mut self.stereo_scratch[..workers - 1];
            let mut worker_flags = [(false, false, false, false); MAX_THREADS];
            let p1_ref = &p1;

            pool.in_place_scope(|s| {
                for (flags, w) in worker_flags[..workers - 1]
                    .iter_mut()
                    .zip(scratch.iter_mut())
                {
                    w.proj_l.clear();
                    w.trans_l.clear();
                    w.gouraud_l.clear();
                    w.trans_gouraud_l.clear();
                    w.proj_r.clear();
                    w.trans_r.clear();
                    w.gouraud_r.clear();
                    w.trans_gouraud_r.clear();
                    s.spawn(move |_| {
                        let mut w_sky_l = false;
                        let mut w_lit_l = false;
                        let mut w_sky_r = false;
                        let mut w_lit_r = false;
                        if let (Some(cache), Some(ranges)) = (active_cache, ranges_slice) {
                            let mut cursor = RangeCursor::new(ranges);
                            loop {
                                let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                                if start >= cand_count {
                                    break;
                                }
                                let take = P1_BATCH.min(cand_count - start);
                                cursor.for_each_next(start, take, |a, b| {
                                    for slot in a..b {
                                        process_cached_tri_stereo_into(
                                            slot,
                                            cache,
                                            tris,
                                            p1_ref,
                                            pvs_r,
                                            half_ipd,
                                            &mut w.proj_l,
                                            &mut w.trans_l,
                                            &mut w.gouraud_l,
                                            &mut w.trans_gouraud_l,
                                            &mut w.proj_r,
                                            &mut w.trans_r,
                                            &mut w.gouraud_r,
                                            &mut w.trans_gouraud_r,
                                            &mut w_sky_l,
                                            &mut w_lit_l,
                                            &mut w_sky_r,
                                            &mut w_lit_r,
                                        );
                                    }
                                });
                            }
                        } else if let Some(vis) = vis_slice {
                            loop {
                                let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                                if start >= cand_count {
                                    break;
                                }
                                let end = (start + P1_BATCH).min(cand_count);
                                for &idx in &vis[start..end] {
                                    process_tri_stereo_into(
                                        idx as usize,
                                        &tris[idx as usize],
                                        p1_ref,
                                        pvs_r,
                                        half_ipd,
                                        &mut w.proj_l,
                                        &mut w.trans_l,
                                        &mut w.gouraud_l,
                                        &mut w.trans_gouraud_l,
                                        &mut w.proj_r,
                                        &mut w.trans_r,
                                        &mut w.gouraud_r,
                                        &mut w.trans_gouraud_r,
                                        &mut w_sky_l,
                                        &mut w_lit_l,
                                        &mut w_sky_r,
                                        &mut w_lit_r,
                                    );
                                }
                            }
                        } else {
                            loop {
                                let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                                if start >= cand_count {
                                    break;
                                }
                                let end = (start + P1_BATCH).min(cand_count);
                                for (idx, tri) in tris[start..end].iter().enumerate() {
                                    process_tri_stereo_into(
                                        start + idx,
                                        tri,
                                        p1_ref,
                                        pvs_r,
                                        half_ipd,
                                        &mut w.proj_l,
                                        &mut w.trans_l,
                                        &mut w.gouraud_l,
                                        &mut w.trans_gouraud_l,
                                        &mut w.proj_r,
                                        &mut w.trans_r,
                                        &mut w.gouraud_r,
                                        &mut w.trans_gouraud_r,
                                        &mut w_sky_l,
                                        &mut w_lit_l,
                                        &mut w_sky_r,
                                        &mut w_lit_r,
                                    );
                                }
                            }
                        }
                        *flags = (w_sky_l, w_lit_l, w_sky_r, w_lit_r);
                    });
                }

                if let (Some(cache), Some(ranges)) = (active_cache, ranges_slice) {
                    let mut cursor = RangeCursor::new(ranges);
                    loop {
                        let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                        if start >= cand_count {
                            break;
                        }
                        let take = P1_BATCH.min(cand_count - start);
                        cursor.for_each_next(start, take, |a, b| {
                            for slot in a..b {
                                process_cached_tri_stereo_into(
                                    slot,
                                    cache,
                                    tris,
                                    p1_ref,
                                    pvs_r,
                                    half_ipd,
                                    proj_l_main,
                                    trans_l_main,
                                    gouraud_l_main,
                                    trans_gouraud_l_main,
                                    proj_r_main,
                                    trans_r_main,
                                    gouraud_r_main,
                                    trans_gouraud_r_main,
                                    &mut has_sky_l,
                                    &mut any_lit_l,
                                    &mut has_sky_r,
                                    &mut any_lit_r,
                                );
                            }
                        });
                    }
                } else if let Some(vis) = vis_slice {
                    loop {
                        let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                        if start >= cand_count {
                            break;
                        }
                        let end = (start + P1_BATCH).min(cand_count);
                        for &idx in &vis[start..end] {
                            process_tri_stereo_into(
                                idx as usize,
                                &tris[idx as usize],
                                p1_ref,
                                pvs_r,
                                half_ipd,
                                proj_l_main,
                                trans_l_main,
                                gouraud_l_main,
                                trans_gouraud_l_main,
                                proj_r_main,
                                trans_r_main,
                                gouraud_r_main,
                                trans_gouraud_r_main,
                                &mut has_sky_l,
                                &mut any_lit_l,
                                &mut has_sky_r,
                                &mut any_lit_r,
                            );
                        }
                    }
                } else {
                    loop {
                        let start = next_ref.fetch_add(P1_BATCH, Ordering::Relaxed);
                        if start >= cand_count {
                            break;
                        }
                        let end = (start + P1_BATCH).min(cand_count);
                        for (idx, tri) in tris[start..end].iter().enumerate() {
                            process_tri_stereo_into(
                                start + idx,
                                tri,
                                p1_ref,
                                pvs_r,
                                half_ipd,
                                proj_l_main,
                                trans_l_main,
                                gouraud_l_main,
                                trans_gouraud_l_main,
                                proj_r_main,
                                trans_r_main,
                                gouraud_r_main,
                                trans_gouraud_r_main,
                                &mut has_sky_l,
                                &mut any_lit_l,
                                &mut has_sky_r,
                                &mut any_lit_r,
                            );
                        }
                    }
                }
            });

            proj_l_main.reserve(scratch.iter().map(|w| w.proj_l.len()).sum());
            trans_l_main.reserve(scratch.iter().map(|w| w.trans_l.len()).sum());
            gouraud_l_main.reserve(scratch.iter().map(|w| w.gouraud_l.len()).sum());
            trans_gouraud_l_main.reserve(scratch.iter().map(|w| w.trans_gouraud_l.len()).sum());
            proj_r_main.reserve(scratch.iter().map(|w| w.proj_r.len()).sum());
            trans_r_main.reserve(scratch.iter().map(|w| w.trans_r.len()).sum());
            gouraud_r_main.reserve(scratch.iter().map(|w| w.gouraud_r.len()).sum());
            trans_gouraud_r_main.reserve(scratch.iter().map(|w| w.trans_gouraud_r.len()).sum());

            for (&(wsl, wll, wsr, wlr), w) in worker_flags[..workers - 1].iter().zip(scratch.iter())
            {
                has_sky_l |= wsl;
                any_lit_l |= wll;
                has_sky_r |= wsr;
                any_lit_r |= wlr;

                merge_projected_slice(proj_l_main, gouraud_l_main, &w.proj_l, &w.gouraud_l);
                merge_projected_slice(
                    trans_l_main,
                    trans_gouraud_l_main,
                    &w.trans_l,
                    &w.trans_gouraud_l,
                );
                merge_projected_slice(proj_r_main, gouraud_r_main, &w.proj_r, &w.gouraud_r);
                merge_projected_slice(
                    trans_r_main,
                    trans_gouraud_r_main,
                    &w.trans_r,
                    &w.trans_gouraud_r,
                );
            }
        } else if let Some(cache) = active_cache {
            for &(s, e) in &self.visible_ranges {
                for slot in s as usize..e as usize {
                    process_cached_tri_stereo_into(
                        slot,
                        cache,
                        tris,
                        &p1,
                        pvs_r,
                        half_ipd,
                        &mut self.projected,
                        &mut self.trans_projected,
                        &mut self.gouraud,
                        &mut self.trans_gouraud,
                        &mut right_fb.projected,
                        &mut right_fb.trans_projected,
                        &mut right_fb.gouraud,
                        &mut right_fb.trans_gouraud,
                        &mut has_sky_l,
                        &mut any_lit_l,
                        &mut has_sky_r,
                        &mut any_lit_r,
                    );
                }
            }
        } else if bvh.is_some() {
            for &idx in &self.visible_indices {
                process_tri_stereo_into(
                    idx as usize,
                    &tris[idx as usize],
                    &p1,
                    pvs_r,
                    half_ipd,
                    &mut self.projected,
                    &mut self.trans_projected,
                    &mut self.gouraud,
                    &mut self.trans_gouraud,
                    &mut right_fb.projected,
                    &mut right_fb.trans_projected,
                    &mut right_fb.gouraud,
                    &mut right_fb.trans_gouraud,
                    &mut has_sky_l,
                    &mut any_lit_l,
                    &mut has_sky_r,
                    &mut any_lit_r,
                );
            }
        } else {
            for (idx, tri) in tris.iter().enumerate() {
                process_tri_stereo_into(
                    idx,
                    tri,
                    &p1,
                    pvs_r,
                    half_ipd,
                    &mut self.projected,
                    &mut self.trans_projected,
                    &mut self.gouraud,
                    &mut self.trans_gouraud,
                    &mut right_fb.projected,
                    &mut right_fb.trans_projected,
                    &mut right_fb.gouraud,
                    &mut right_fb.trans_gouraud,
                    &mut has_sky_l,
                    &mut any_lit_l,
                    &mut has_sky_r,
                    &mut any_lit_r,
                );
            }
        }
        let t2 = Instant::now();

        let left_res = self.finish_phase2(
            textures,
            lm_view,
            fog,
            spec,
            flashlight,
            &cam_l,
            &pctx,
            use_sky_backdrop_l,
            active_sky_tex,
            has_sky_l,
            any_lit_l,
        );
        let right_res = right_fb.finish_phase2(
            textures,
            lm_view,
            fog,
            spec,
            flashlight,
            &cam_r,
            &pctx,
            use_sky_backdrop_r,
            active_sky_tex,
            has_sky_r,
            any_lit_r,
        );

        let drawn_l = left_res.as_ref().map_or(0, |r| r.0);
        let drawn_r = right_res.as_ref().map_or(0, |r| r.0);
        let drawn = drawn_l + drawn_r;

        if self.prof_enabled && drawn >= 200 {
            let bin_ns =
                left_res.as_ref().map_or(0, |r| r.1) + right_res.as_ref().map_or(0, |r| r.1);
            let p2_ns =
                left_res.as_ref().map_or(0, |r| r.2) + right_res.as_ref().map_or(0, |r| r.2);
            let merged_p2 = P2Stats::default();
            for res in [&left_res, &right_res].into_iter().flatten() {
                merged_p2
                    .hiz_cull
                    .fetch_add(res.3.hiz_cull.load(Ordering::Relaxed), Ordering::Relaxed);
                merged_p2
                    .hiz_recomp
                    .fetch_add(res.3.hiz_recomp.load(Ordering::Relaxed), Ordering::Relaxed);
                merged_p2
                    .span_full
                    .fetch_add(res.3.span_full.load(Ordering::Relaxed), Ordering::Relaxed);
                merged_p2
                    .span_part
                    .fetch_add(res.3.span_part.load(Ordering::Relaxed), Ordering::Relaxed);
                merged_p2
                    .span_skip
                    .fetch_add(res.3.span_skip.load(Ordering::Relaxed), Ordering::Relaxed);
            }
            let bin_refs: usize = self.strip_bins.iter().map(Vec::len).sum::<usize>()
                + right_fb.strip_bins.iter().map(Vec::len).sum::<usize>();
            self.record_rast_prof(
                (t1 - t0).as_nanos() as u64,
                (t2 - t1).as_nanos() as u64,
                bin_ns,
                p2_ns,
                cand_count,
                drawn,
                bin_refs,
                &merged_p2,
            );
        }

        drawn
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_phase2(
        &mut self,
        textures: &[Texture],
        lm_view: Option<LightmapView<'_>>,
        fog: FogParams,
        spec: SpecParams,
        flashlight: FlashlightParams,
        cam: &Camera,
        pctx: &ProjCtx,
        use_sky_backdrop: bool,
        active_sky_tex: Option<u16>,
        has_sky: bool,
        any_lit: bool,
    ) -> Option<(usize, u64, u64, P2Stats)> {
        let t2 = Instant::now();
        let pending_clear = self.pending_clear.take();
        let pending_depth_clear = self.pending_depth_clear;
        self.pending_depth_clear = false;
        let clean_clear = self.clean_clear.take();
        let drawn = self.projected.len() + self.trans_projected.len();
        if drawn == 0 {
            if let Some(packed) = pending_clear {
                self.color.fill(packed);
                self.inv_z.fill(0.0);
            } else if pending_depth_clear {
                self.inv_z.fill(0.0);
            }
            return None;
        }

        if has_sky
            && !use_sky_backdrop
            && let Some(sky_id) = active_sky_tex
        {
            build_sky_lut(
                &mut self.sky_lut,
                sky_id,
                &textures[sky_id as usize],
                cam,
                pctx,
            );
        }

        bin_in_depth_order::<false>(
            &self.projected,
            |t| !t.sort_iz.to_bits(),
            &mut self.draw_order,
            &mut self.order_tmp,
            Some(&mut self.projected_bounds),
            &mut self.strip_bins,
        );
        bin_in_depth_order::<true>(
            &self.trans_projected,
            |t| t.sort_iz.to_bits(),
            &mut self.draw_order,
            &mut self.order_tmp,
            None,
            &mut self.strip_trans_bins,
        );
        let t3 = Instant::now();

        let (cam_right, cam_up, cam_fwd) = cam.basis();
        let width = self.width;
        let strip_px = STRIP_ROWS * width;
        let p2_stats = P2Stats::default();
        let pass = StripPass {
            width,
            pending_clear,
            pending_depth_clear,
            was_clean_clear: clean_clear.is_some(),
            hiz_enabled: self.hiz_enabled,
            ctx: RasterCtx {
                projected: &self.projected,
                projected_bounds: &self.projected_bounds,
                trans_projected: &self.trans_projected,
                gouraud: &self.gouraud,
                trans_gouraud: &self.trans_gouraud,
                textures,
                sky_lut: &self.sky_lut,
                sky_backdrop: use_sky_backdrop.then_some(self.sky_backdrop.as_slice()),
                lightmap: lm_view,
                fog,
                spec,
                flashlight,
                point_lights: PointLightsCtx {
                    lights: &self.point_lights_view,
                    shadows: &self.world_light_shadows,
                    right: [cam_right.x, cam_right.y, cam_right.z],
                    up: [cam_up.x, cam_up.y, cam_up.z],
                    forward: [cam_fwd.x, cam_fwd.y, cam_fwd.z],
                    inv_focal: pctx.inv_focal,
                    cx: pctx.cx,
                    cy: pctx.cy,
                },
            },
            stats: &p2_stats,
        };

        let needs_strip_init =
            pass.pending_clear.is_some() || pass.pending_depth_clear || pass.was_clean_clear;
        let active_strips = if needs_strip_init {
            self.strip_bins.len()
        } else {
            self.strip_bins
                .iter()
                .zip(self.strip_trans_bins.iter())
                .filter(|(b, tb)| !b.is_empty() || !tb.is_empty())
                .count()
        };

        let min_mt_tris = if any_lit { MT_TRI_THRESHOLD } else { 32 };
        let active_threads = if self.num_threads <= 1
            || active_strips <= 2
            || (drawn < min_mt_tris && !needs_strip_init && active_strips < 6)
        {
            1
        } else {
            self.num_threads.min(active_strips)
        };

        if active_threads <= 1 || self.pool.is_none() {
            for (strip_idx, ((((color, inv_z), hiz), bin), trans_bin)) in self
                .color
                .chunks_mut(strip_px)
                .zip(self.inv_z.chunks_mut(strip_px))
                .zip(self.strip_hiz.iter_mut())
                .zip(self.strip_bins.iter())
                .zip(self.strip_trans_bins.iter())
                .enumerate()
            {
                let bin_slice = bin.as_slice();
                let trans_slice = trans_bin.as_slice();
                if !needs_strip_init && bin_slice.is_empty() && trans_slice.is_empty() {
                    continue;
                }
                let job = StripJob {
                    y0: strip_idx * STRIP_ROWS,
                    color,
                    inv_z,
                    hiz,
                    bin: bin_slice,
                    trans_bin: trans_slice,
                };
                process_strip(job, pass);
            }
        } else if let Some(pool) = self.pool.as_ref() {
            let mut slots: [Option<StripJob<'_>>; MAX_STRIP_SLOTS] =
                [const { None }; MAX_STRIP_SLOTS];
            let mut count = 0usize;
            for (strip_idx, ((((color, inv_z), hiz), bin), trans_bin)) in self
                .color
                .chunks_mut(strip_px)
                .zip(self.inv_z.chunks_mut(strip_px))
                .zip(self.strip_hiz.iter_mut())
                .zip(self.strip_bins.iter())
                .zip(self.strip_trans_bins.iter())
                .enumerate()
            {
                let bin_slice = bin.as_slice();
                let trans_slice = trans_bin.as_slice();
                if !needs_strip_init && bin_slice.is_empty() && trans_slice.is_empty() {
                    continue;
                }
                let job = StripJob {
                    y0: strip_idx * STRIP_ROWS,
                    color,
                    inv_z,
                    hiz,
                    bin: bin_slice,
                    trans_bin: trans_slice,
                };
                if count < slots.len() {
                    slots[count] = Some(job);
                    count += 1;
                } else {
                    process_strip(job, pass);
                }
            }
            let queue = Mutex::new(StripQueue {
                next: 0,
                count,
                slots,
            });
            let queue_ref = &queue;
            pool.in_place_scope(|s| {
                for _ in 1..active_threads {
                    s.spawn(move |_| {
                        drain_strip_queue(queue_ref, pass);
                    });
                }
                drain_strip_queue(queue_ref, pass);
            });
        }
        let t4 = Instant::now();

        Some((
            drawn,
            (t3 - t2).as_nanos() as u64,
            (t4 - t3).as_nanos() as u64,
            p2_stats,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_rast_prof(
        &mut self,
        bvh_ns: u64,
        p1_ns: u64,
        bin_ns: u64,
        p2_ns: u64,
        cand_count: usize,
        drawn: usize,
        bin_refs: usize,
        p2_stats: &P2Stats,
    ) {
        self.prof_frames += 1;
        self.prof_bvh_ns += bvh_ns;
        self.prof_p1_ns += p1_ns;
        self.prof_bin_ns += bin_ns;
        self.prof_p2_ns += p2_ns;
        self.prof_cand += cand_count as u64;
        self.prof_drawn += drawn as u64;
        self.prof_bin_refs += bin_refs as u64;
        self.prof_hiz_cull += p2_stats.hiz_cull.load(Ordering::Relaxed);
        self.prof_hiz_recomp += p2_stats.hiz_recomp.load(Ordering::Relaxed);
        self.prof_span_full += p2_stats.span_full.load(Ordering::Relaxed);
        self.prof_span_part += p2_stats.span_part.load(Ordering::Relaxed);
        self.prof_span_skip += p2_stats.span_skip.load(Ordering::Relaxed);
        if self.prof_frames >= 60 {
            let n = f64::from(self.prof_frames);
            let nu = u64::from(self.prof_frames);
            let to_ms = 1.0 / (n * 1_000_000.0);
            let bvh_ms = self.prof_bvh_ns as f64 * to_ms;
            let p1_ms = self.prof_p1_ns as f64 * to_ms;
            let bin_ms = self.prof_bin_ns as f64 * to_ms;
            let p2_ms = self.prof_p2_ns as f64 * to_ms;
            eprintln!(
                "[RAST-PROF] bvh {:5.2} | p1 {:5.2} | bin {:5.2} | p2 {:5.2} | tot {:5.2} ms | cand {:5} -> drawn {:5} | refs {:6} | thr {} | hiz c {:5} r {:5} | sp f {:5} p {:5} s {:5}",
                bvh_ms,
                p1_ms,
                bin_ms,
                p2_ms,
                bvh_ms + p1_ms + bin_ms + p2_ms,
                self.prof_cand / nu,
                self.prof_drawn / nu,
                self.prof_bin_refs / nu,
                self.num_threads,
                self.prof_hiz_cull / nu,
                self.prof_hiz_recomp / nu,
                self.prof_span_full / nu,
                self.prof_span_part / nu,
                self.prof_span_skip / nu,
            );
            self.prof_frames = 0;
            self.prof_bvh_ns = 0;
            self.prof_p1_ns = 0;
            self.prof_bin_ns = 0;
            self.prof_p2_ns = 0;
            self.prof_cand = 0;
            self.prof_drawn = 0;
            self.prof_bin_refs = 0;
            self.prof_hiz_cull = 0;
            self.prof_hiz_recomp = 0;
            self.prof_span_full = 0;
            self.prof_span_part = 0;
            self.prof_span_skip = 0;
        }
    }
}

#[inline]
fn merge_projected_slice(
    dst_proj: &mut Vec<ProjectedTri>,
    dst_gouraud: &mut Vec<GouraudGrads>,
    src_proj: &[ProjectedTri],
    src_gouraud: &[GouraudGrads],
) {
    let g_off = dst_gouraud.len() as u32;
    if g_off == 0 || src_gouraud.is_empty() {
        dst_proj.extend_from_slice(src_proj);
    } else {
        dst_proj.extend(src_proj.iter().map(|&t| {
            let mut t = t;
            if t.gouraud_idx != u32::MAX {
                t.gouraud_idx += g_off;
            }
            t
        }));
    }
    dst_gouraud.extend_from_slice(src_gouraud);
}

#[derive(Clone, Copy)]
pub(super) struct Phase1Ctx<'a> {
    pub(super) cam: &'a Camera,
    pub(super) right: Vec3,
    pub(super) up: Vec3,
    pub(super) forward: Vec3,
    pub(super) cfg: &'a RenderConfig,
    pub(super) textures: &'a [Texture],
    pub(super) pvs_row: Option<&'a [u64]>,
    pub(super) point_lights: &'a [PointLightSpec],
    pub(super) tri_light_masks: Option<&'a [u32]>,
    pub(super) pctx: ProjCtx,
    pub(super) time_sec: f32,
    pub(super) use_sky_backdrop: bool,
    pub(super) active_sky_tex: Option<u16>,
    pub(super) has_lightmap: bool,
    pub(super) flashlight_enabled: bool,
    pub(super) pl_count: usize,
    /// Bits of `point_lights` that also light lightmapped triangles (transient world lights).
    pub(super) world_light_mask: u32,
}

struct RangeCursor<'a> {
    ranges: &'a [(u32, u32)],
    r_idx: usize,
    r_off: usize,
    pos: usize,
}

impl<'a> RangeCursor<'a> {
    #[inline]
    fn new(ranges: &'a [(u32, u32)]) -> Self {
        Self {
            ranges,
            r_idx: 0,
            r_off: 0,
            pos: 0,
        }
    }

    #[inline]
    fn for_each_next(&mut self, start: usize, mut take: usize, mut f: impl FnMut(usize, usize)) {
        let mut skip = start - self.pos;
        while self.r_idx < self.ranges.len() && skip > 0 {
            let (s, e) = self.ranges[self.r_idx];
            let rem = (e - s) as usize - self.r_off;
            if skip >= rem {
                skip -= rem;
                self.r_idx += 1;
                self.r_off = 0;
            } else {
                self.r_off += skip;
                skip = 0;
            }
        }
        self.pos = start;
        while self.r_idx < self.ranges.len() && take > 0 {
            let (s, e) = self.ranges[self.r_idx];
            let rem = (e - s) as usize - self.r_off;
            let n = rem.min(take);
            let a = s as usize + self.r_off;
            f(a, a + n);
            self.r_off += n;
            self.pos += n;
            take -= n;
            if self.r_off == (e - s) as usize {
                self.r_idx += 1;
                self.r_off = 0;
            }
        }
    }
}
