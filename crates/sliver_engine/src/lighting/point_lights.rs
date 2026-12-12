//! Part of the lighting runtime (see `mod.rs`).

use super::*;

/// Runtime omnidirectional dynamic light (torches, flares, projectiles, explosions).
#[derive(Debug, Clone, Copy)]
pub struct DynamicPointLight {
    pub pos: Vec3,
    pub color: [f32; 3],
    pub range: f32,
    pub intensity: f32,
}

impl DynamicPointLight {
    pub fn new(pos: Vec3, color: [f32; 3], range: f32, intensity: f32) -> Self {
        Self {
            pos,
            color,
            range,
            intensity,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PointLightBaseSig {
    pub(super) pos: [u32; 3],
    pub(super) color: [u32; 3],
    pub(super) range: u32,
    pub(super) intensity: u32,
}

impl PointLightBaseSig {
    pub(super) fn from_light(pl: &DynamicPointLight) -> Self {
        Self {
            pos: [pl.pos.x.to_bits(), pl.pos.y.to_bits(), pl.pos.z.to_bits()],
            color: [
                pl.color[0].to_bits(),
                pl.color[1].to_bits(),
                pl.color[2].to_bits(),
            ],
            range: pl.range.to_bits(),
            intensity: pl.intensity.to_bits(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PointLightActivity {
    Sleeping,
    Waking,
    Active,
}

pub(super) struct CachedPointLight {
    pub(super) base_sig: PointLightBaseSig,
    pub(super) anchor_node: Option<u16>,
    pub(super) activity: PointLightActivity,
    pub(super) door_epoch: u32,
    pub(super) door_lm_hash: u64,
    pub(super) door_gi_hash: u64,
    pub(super) gi_hybrid_valid: bool,
    pub(super) baking: bool,
    pub(super) affected_doors: Vec<usize>,
    pub(super) tri_deltas: Vec<(u32, [[f32; 3]; 3])>,
    pub(super) static_lm_deltas: Vec<(u32, [f32; 3])>,
    pub(super) door_streams: Vec<DoorLuxelStream>,
    pub(super) door_luxels: Vec<DoorLuxel>,
    pub(super) gi_hybrid_inject: Vec<(u16, [f32; 3])>,
}

pub(super) struct PendingPointBake {
    pub(super) light_idx: usize,
    pub(super) pl: DynamicPointLight,
    pub(super) cands: Vec<u32>,
    pub(super) cursor: usize,
    pub(super) sweep_boxes: Vec<DoorSweepProbe>,
    pub(super) samples: [[f32; 3]; 5],
    pub(super) sample_count: usize,
}

pub(super) fn build_bake_pool() -> Option<rayon::ThreadPool> {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let workers = avail.saturating_sub(1).clamp(1, 6);
    if avail <= 1 {
        return None;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .thread_name(|i| format!("sliver-light-{i}"))
        .build()
        .ok()
}

impl SceneLighting {
    /// Camera-direction-independent reachability test using Euclidean sphere + `LightGraph` walking distance.
    #[inline]
    pub(super) fn light_within_margin(
        &self,
        pl: &DynamicPointLight,
        anchor_node: Option<u16>,
        cam_pos: Vec3,
        margin: f32,
    ) -> bool {
        let max_r = margin + pl.range.max(0.0);
        let dx = pl.pos.x - cam_pos.x;
        let dy = pl.pos.y - cam_pos.y;
        let dz = pl.pos.z - cam_pos.z;
        if dx * dx + dy * dy + dz * dz > max_r * max_r {
            return false;
        }
        if self.gi.reach_anchor != u16::MAX
            && let Some(lnid) = anchor_node
        {
            let li = usize::from(lnid);
            if self.gi.reach_stamp[li] != self.gi.reach_epoch || self.gi.reach_dist[li] > max_r {
                return false;
            }
        }
        true
    }
}

impl SceneLighting {
    /// Updates `Sleeping <-> Waking -> Active` hysteresis state and rebuilds compact active/waking lists.
    pub(super) fn refresh_point_light_states(&mut self, cam_pos: Vec3) {
        self.active_point_lights.clear();
        self.waking_point_lights.clear();
        let count = self.point_lights.len().min(self.cached_points.len());
        let sleep_margin = SAFE_RUN_MARGIN + LIGHT_HYSTERESIS_MARGIN;
        for idx in 0..count {
            let pl = self.point_lights[idx];
            let anchor = self.cached_points[idx].anchor_node;
            let next_state = match self.cached_points[idx].activity {
                PointLightActivity::Sleeping => {
                    if self.light_within_margin(&pl, anchor, cam_pos, SAFE_RUN_MARGIN) {
                        PointLightActivity::Waking
                    } else {
                        PointLightActivity::Sleeping
                    }
                }
                PointLightActivity::Waking => {
                    if self.light_within_margin(&pl, anchor, cam_pos, sleep_margin) {
                        PointLightActivity::Waking
                    } else {
                        PointLightActivity::Sleeping
                    }
                }
                PointLightActivity::Active => {
                    if self.light_within_margin(&pl, anchor, cam_pos, sleep_margin) {
                        PointLightActivity::Active
                    } else {
                        PointLightActivity::Sleeping
                    }
                }
            };
            self.cached_points[idx].activity = next_state;
            match next_state {
                PointLightActivity::Active => self.active_point_lights.push(idx as u16),
                PointLightActivity::Waking => self.waking_point_lights.push(idx as u16),
                PointLightActivity::Sleeping => {}
            }
        }
        if self.waking_point_lights.len() > 1 {
            let pls = &self.point_lights;
            self.waking_point_lights.sort_unstable_by(|&a, &b| {
                let da = pls[usize::from(a)].pos - cam_pos;
                let db = pls[usize::from(b)].pos - cam_pos;
                da.dot(da).total_cmp(&db.dot(db))
            });
        }
    }
}

impl SceneLighting {
    pub(super) fn sync_point_lights(
        &mut self,
        render_tris: &mut [Tri],
        world_bvh: &sliver_math::Bvh,
        cam_pos: Vec3,
        cam_fwd: Vec3,
    ) {
        if let Some((lm_w, lm_h)) = self.lightmap.as_ref().map(|lm| (lm.width, lm.height)) {
            let door_lm_dirty = std::mem::take(&mut self.gi.door_lm_dirty);
            let same_lights = self.point_lights.len() == self.cached_points.len()
                && self
                    .point_lights
                    .iter()
                    .zip(&self.cached_points)
                    .all(|(pl, c)| {
                        c.door_epoch == self.door_epoch
                            && PointLightBaseSig::from_light(pl) == c.base_sig
                    });

            if same_lights {
                if self.point_lights.is_empty() {
                    self.active_point_lights.clear();
                    self.waking_point_lights.clear();
                    self.pending_bakes.clear();
                    return;
                }
                self.refresh_point_light_states(cam_pos);

                // 0) Keep persistent lightmap luxels synced whenever a door moves, even for sleeping
                // lights whose room is still visible from afar (0 cost when no door is moving).
                if door_lm_dirty {
                    for idx in 0..self.cached_points.len() {
                        if self.cached_points[idx].affected_doors.is_empty() {
                            continue;
                        }
                        let new_lm_hash = compute_door_lm_hash(
                            &self.cached_points[idx].affected_doors,
                            &self.gi.door_valves,
                        );
                        if new_lm_hash != self.cached_points[idx].door_lm_hash {
                            let pl_pos = self.point_lights[idx].pos;
                            let lm = self.lightmap.as_mut().unwrap();
                            sync_cached_point_light_doors(
                                pl_pos,
                                &mut self.cached_points[idx],
                                &self.gi.door_valves,
                                &self.static_luxels,
                                &mut self.lm_point_accum,
                                &mut self.lm_point_flags,
                                &mut self.lm_point_dirty,
                                &mut lm.luxels,
                                new_lm_hash,
                            );
                        }
                    }
                }

                // 1) Wake at most `MAX_WAKES_PER_FRAME` sleeping lights (cold cache stays in RAM).
                let wake_count = self.waking_point_lights.len().min(MAX_WAKES_PER_FRAME);
                for &idx_u16 in &self.waking_point_lights[..wake_count] {
                    let idx = usize::from(idx_u16);
                    let pl = self.point_lights[idx];
                    if !self.cached_points[idx].affected_doors.is_empty() {
                        let new_lm_hash = compute_door_lm_hash(
                            &self.cached_points[idx].affected_doors,
                            &self.gi.door_valves,
                        );
                        if new_lm_hash != self.cached_points[idx].door_lm_hash {
                            let lm = self.lightmap.as_mut().unwrap();
                            sync_cached_point_light_doors(
                                pl.pos,
                                &mut self.cached_points[idx],
                                &self.gi.door_valves,
                                &self.static_luxels,
                                &mut self.lm_point_accum,
                                &mut self.lm_point_flags,
                                &mut self.lm_point_dirty,
                                &mut lm.luxels,
                                new_lm_hash,
                            );
                        }
                    }
                    let new_gi_hash = compute_door_gi_hash(
                        &self.cached_points[idx].affected_doors,
                        &self.gi.door_valves,
                    );
                    if self.gi_mode == GiMode::Hybrid
                        && (!self.cached_points[idx].gi_hybrid_valid
                            || new_gi_hash != self.cached_points[idx].door_gi_hash)
                    {
                        self.cached_points[idx].gi_hybrid_inject = sample_point_light_hybrid_bounce(
                            &pl,
                            render_tris,
                            world_bvh,
                            &self.bvh,
                            &self.gi.door_valves,
                            &self.gi.tri_albedo,
                            &self.graph,
                            &self.gi.node_grid,
                        );
                        self.cached_points[idx].door_gi_hash = new_gi_hash;
                        self.cached_points[idx].gi_hybrid_valid = true;
                    }
                    self.cached_points[idx].activity = PointLightActivity::Active;
                    self.active_point_lights.push(idx_u16);
                }

                // 2) Update only active lights (0 iterations when all lights are sleeping).
                const MAX_GI_DOOR_UPDATES_PER_FRAME: usize = 2;
                let mut gi_updates = 0usize;
                for &idx_u16 in &self.active_point_lights {
                    let idx = usize::from(idx_u16);
                    if !self.cached_points[idx].affected_doors.is_empty() {
                        let new_lm_hash = compute_door_lm_hash(
                            &self.cached_points[idx].affected_doors,
                            &self.gi.door_valves,
                        );
                        if new_lm_hash != self.cached_points[idx].door_lm_hash {
                            let pl_pos = self.point_lights[idx].pos;
                            let lm = self.lightmap.as_mut().unwrap();
                            sync_cached_point_light_doors(
                                pl_pos,
                                &mut self.cached_points[idx],
                                &self.gi.door_valves,
                                &self.static_luxels,
                                &mut self.lm_point_accum,
                                &mut self.lm_point_flags,
                                &mut self.lm_point_dirty,
                                &mut lm.luxels,
                                new_lm_hash,
                            );
                        }
                    }
                    let new_gi_hash = compute_door_gi_hash(
                        &self.cached_points[idx].affected_doors,
                        &self.gi.door_valves,
                    );
                    if self.gi_mode == GiMode::Hybrid
                        && (!self.cached_points[idx].gi_hybrid_valid
                            || new_gi_hash != self.cached_points[idx].door_gi_hash)
                        && gi_updates < MAX_GI_DOOR_UPDATES_PER_FRAME
                    {
                        let pl = self.point_lights[idx];
                        self.cached_points[idx].gi_hybrid_inject = sample_point_light_hybrid_bounce(
                            &pl,
                            render_tris,
                            world_bvh,
                            &self.bvh,
                            &self.gi.door_valves,
                            &self.gi.tri_albedo,
                            &self.graph,
                            &self.gi.node_grid,
                        );
                        self.cached_points[idx].door_gi_hash = new_gi_hash;
                        self.cached_points[idx].gi_hybrid_valid = true;
                        gi_updates += 1;
                    }
                }

                if !self.pending_bakes.is_empty() {
                    self.step_pending_point_bakes(render_tris, lm_w, lm_h);
                }
                return;
            }

            let is_append_only = self.point_lights.len() > self.cached_points.len()
                && self
                    .point_lights
                    .iter()
                    .zip(&self.cached_points)
                    .all(|(pl, c)| {
                        c.door_epoch == self.door_epoch
                            && PointLightBaseSig::from_light(pl) == c.base_sig
                    });

            if is_append_only {
                if self.lm_point_accum.is_empty() {
                    self.alloc_point_accum();
                }
                let prep_start = std::time::Instant::now();
                let start_idx = self.cached_points.len();
                for idx in start_idx..self.point_lights.len() {
                    let pl = self.point_lights[idx];
                    let base_sig = PointLightBaseSig::from_light(&pl);
                    let (entry, pending) = prepare_point_light_lm_bake(
                        idx,
                        &pl,
                        base_sig,
                        self.door_epoch,
                        render_tris,
                        world_bvh,
                        &self.bvh,
                        &self.gi.door_valves,
                        &self.gi.tri_albedo,
                        &self.graph,
                        &self.gi.node_grid,
                        self.gi_mode == GiMode::Hybrid,
                        &mut self.scratch_cands,
                        (cam_pos, cam_fwd),
                    );
                    self.cached_points.push(entry);
                    if let Some(job) = pending {
                        self.pending_bakes.push(job);
                    }
                }
                if prep_start.elapsed().as_secs_f64() * 1e3 < self.point_bake_budget_ms {
                    self.step_pending_point_bakes(render_tris, lm_w, lm_h);
                }
                self.refresh_point_light_states(cam_pos);
                return;
            }

            self.pending_bakes.clear();
            {
                let lm = self.lightmap.as_mut().unwrap();
                for &idx in &self.lm_point_dirty {
                    let i = idx as usize;
                    lm.luxels[i] = self.static_luxels[i];
                    self.lm_point_accum[i] = [0.0; 3];
                    self.lm_point_flags[i] = 0;
                }
            }
            self.lm_point_dirty.clear();

            if !self.point_lights.is_empty() && self.lm_point_accum.is_empty() {
                self.alloc_point_accum();
            }

            let mut old_cached = std::mem::take(&mut self.cached_points);
            let mut new_cached = Vec::with_capacity(self.point_lights.len());

            for idx in 0..self.point_lights.len() {
                let pl = self.point_lights[idx];
                let base_sig = PointLightBaseSig::from_light(&pl);
                if let Some(pos) = old_cached.iter().position(|c| {
                    !c.baking && c.door_epoch == self.door_epoch && c.base_sig == base_sig
                }) {
                    let mut reused = old_cached.swap_remove(pos);
                    let new_lm_hash =
                        compute_door_lm_hash(&reused.affected_doors, &self.gi.door_valves);
                    if new_lm_hash != reused.door_lm_hash {
                        for stream in &mut reused.door_streams {
                            if let Some(valve) = self.gi.door_valves.get(stream.valve_idx) {
                                for dl in &mut stream.luxels {
                                    dl.cur_vis = eval_door_luxel_1d(valve, dl.hit_h);
                                }
                                stream.last_open_t = valve.open_t;
                            }
                        }
                        for dl in &mut reused.door_luxels {
                            dl.cur_vis = door_valves_luxel_vis(
                                &reused.affected_doors,
                                &self.gi.door_valves,
                                pl.pos,
                                dl.pos,
                            );
                        }
                        reused.door_lm_hash = new_lm_hash;
                    }
                    let new_gi_hash =
                        compute_door_gi_hash(&reused.affected_doors, &self.gi.door_valves);
                    if self.gi_mode == GiMode::Hybrid
                        && (!reused.gi_hybrid_valid || new_gi_hash != reused.door_gi_hash)
                    {
                        reused.gi_hybrid_inject = sample_point_light_hybrid_bounce(
                            &pl,
                            render_tris,
                            world_bvh,
                            &self.bvh,
                            &self.gi.door_valves,
                            &self.gi.tri_albedo,
                            &self.graph,
                            &self.gi.node_grid,
                        );
                        reused.door_gi_hash = new_gi_hash;
                        reused.gi_hybrid_valid = true;
                    }
                    new_cached.push(reused);
                    continue;
                }

                let (entry, pending) = prepare_point_light_lm_bake(
                    idx,
                    &pl,
                    base_sig,
                    self.door_epoch,
                    render_tris,
                    world_bvh,
                    &self.bvh,
                    &self.gi.door_valves,
                    &self.gi.tri_albedo,
                    &self.graph,
                    &self.gi.node_grid,
                    self.gi_mode == GiMode::Hybrid,
                    &mut self.scratch_cands,
                    (cam_pos, cam_fwd),
                );
                new_cached.push(entry);
                if let Some(job) = pending {
                    self.pending_bakes.push(job);
                }
            }

            for entry in &new_cached {
                for &(idx_u32, rgb) in &entry.static_lm_deltas {
                    let i = idx_u32 as usize;
                    self.lm_point_accum[i][0] += rgb[0];
                    self.lm_point_accum[i][1] += rgb[1];
                    self.lm_point_accum[i][2] += rgb[2];
                    if self.lm_point_flags[i] == 0 {
                        self.lm_point_flags[i] = 1;
                        self.lm_point_dirty.push(idx_u32);
                    }
                }
                for stream in &entry.door_streams {
                    for dl in &stream.luxels {
                        if dl.cur_vis <= 1e-4 {
                            continue;
                        }
                        let i = dl.lm_idx as usize;
                        self.lm_point_accum[i][0] += dl.base_rgb[0] * dl.cur_vis;
                        self.lm_point_accum[i][1] += dl.base_rgb[1] * dl.cur_vis;
                        self.lm_point_accum[i][2] += dl.base_rgb[2] * dl.cur_vis;
                        if self.lm_point_flags[i] == 0 {
                            self.lm_point_flags[i] = 1;
                            self.lm_point_dirty.push(dl.lm_idx);
                        }
                    }
                }
                for dl in &entry.door_luxels {
                    if dl.cur_vis <= 1e-4 {
                        continue;
                    }
                    let i = dl.lm_idx as usize;
                    self.lm_point_accum[i][0] += dl.base_rgb[0] * dl.cur_vis;
                    self.lm_point_accum[i][1] += dl.base_rgb[1] * dl.cur_vis;
                    self.lm_point_accum[i][2] += dl.base_rgb[2] * dl.cur_vis;
                    if self.lm_point_flags[i] == 0 {
                        self.lm_point_flags[i] = 1;
                        self.lm_point_dirty.push(dl.lm_idx);
                    }
                }
            }

            {
                let lm = self.lightmap.as_mut().unwrap();
                for &idx in &self.lm_point_dirty {
                    let i = idx as usize;
                    lm.luxels[i] =
                        add_linear_to_packed_luxel(self.static_luxels[i], self.lm_point_accum[i]);
                }
            }

            self.cached_points = new_cached;
            if !self.pending_bakes.is_empty() {
                self.step_pending_point_bakes(render_tris, lm_w, lm_h);
            }
            self.refresh_point_light_states(cam_pos);
            return;
        }

        // Legacy per-vertex path (only when loading an older `.slvg` without `LMAP`).

        let unchanged = self.point_lights.len() == self.cached_points.len()
            && self
                .point_lights
                .iter()
                .zip(&self.cached_points)
                .all(|(pl, c)| {
                    c.door_epoch == self.door_epoch
                        && PointLightBaseSig::from_light(pl) == c.base_sig
                        && compute_door_gi_hash(&c.affected_doors, &self.gi.door_valves)
                            == c.door_lm_hash
                });
        if unchanged {
            return;
        }

        for &idx in &self.point_dirty_tris {
            let i = idx as usize;
            self.point_accum[i] = [[0.0; 3]; 3];
            self.point_base_u8[i] = self.static_u8[i];
            render_tris[i].vlight = self.static_u8[i];
            self.point_flags[i] = 0;
        }
        self.point_dirty_tris.clear();

        let mut old_cached = std::mem::take(&mut self.cached_points);
        let mut new_cached = Vec::with_capacity(self.point_lights.len());

        for pl in &self.point_lights {
            let base_sig = PointLightBaseSig::from_light(pl);
            if let Some(pos) = old_cached.iter().position(|c| {
                c.door_epoch == self.door_epoch
                    && c.base_sig == base_sig
                    && compute_door_gi_hash(&c.affected_doors, &self.gi.door_valves)
                        == c.door_lm_hash
            }) {
                new_cached.push(old_cached.swap_remove(pos));
                continue;
            }

            let mut affected_doors = Vec::new();
            for (vi, valve) in self.gi.door_valves.iter().enumerate() {
                if door_relevance_for_light(&self.bvh, pl, valve) {
                    affected_doors.push(vi);
                }
            }
            let door_lm_hash = compute_door_gi_hash(&affected_doors, &self.gi.door_valves);
            let nearby_doors =
                collect_affected_door_occluders(&affected_doors, &self.gi.door_valves);
            let mut deltas = Vec::new();
            if pl.range > 0.0 && pl.intensity > 1e-4 {
                let pl_range_sq = pl.range * pl.range;
                let pl_orig = [pl.pos.x, pl.pos.y, pl.pos.z];
                world_bvh.query_sphere(pl.pos, pl.range + 2.5, &mut self.scratch_cands);
                for &idx_u32 in &self.scratch_cands {
                    let tri_idx = idx_u32 as usize;
                    let tri = &render_tris[tri_idx];
                    if tri.tex_id == SKY_TEX {
                        continue;
                    }
                    let n = tri.normal();
                    if n.dot(pl.pos - tri.p0) <= 0.0 {
                        continue;
                    }
                    let verts = [tri.p0, tri.p1, tri.p2];
                    let centroid = (tri.p0 + tri.p1 + tri.p2) * (1.0 / 3.0);
                    let c_arr = [centroid.x, centroid.y, centroid.z];
                    let mut tri_rgb = [[0.0f32; 3]; 3];
                    let mut any = false;
                    for k in 0..3 {
                        let vp = verts[k];
                        let lx = pl.pos.x - vp.x;
                        let ly = pl.pos.y - vp.y;
                        let lz = pl.pos.z - vp.z;
                        let d2 = lx * lx + ly * ly + lz * lz;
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
                        let p_in = inset_toward([vp.x, vp.y, vp.z], c_arr, 0.04);
                        let sx = p_in[0] + n.x * 0.02 - pl.pos.x;
                        let sy = p_in[1] + n.y * 0.02 - pl.pos.y;
                        let sz = p_in[2] + n.z * 0.02 - pl.pos.z;
                        let sd2 = sx * sx + sy * sy + sz * sz;
                        let target_v = Vec3::new(
                            p_in[0] + n.x * 0.02,
                            p_in[1] + n.y * 0.02,
                            p_in[2] + n.z * 0.02,
                        );
                        let door_blocked = nearby_doors
                            .iter()
                            .any(|d| segment_intersects_aabb(pl.pos, target_v, d.min, d.max));
                        let visible = !door_blocked
                            && (sd2 <= 1e-4 || {
                                let sd = sd2.sqrt();
                                let inv_sd = 1.0 / sd;
                                let rdir = [sx * inv_sd, sy * inv_sd, sz * inv_sd];
                                let t_max = (sd - 0.01).max(1e-4);
                                !self.bvh.any_hit(pl_orig, rdir, 1e-4, t_max)
                            });
                        if visible {
                            tri_rgb[k] = [
                                pl.color[0] * strength,
                                pl.color[1] * strength,
                                pl.color[2] * strength,
                            ];
                            any = true;
                        }
                    }
                    if any {
                        deltas.push((idx_u32, tri_rgb));
                    }
                }
            }
            let anchor_node = self
                .gi
                .node_grid
                .query_nearest(&self.graph, pl.pos, 4.5)
                .map(|(nid, _)| nid);
            new_cached.push(CachedPointLight {
                base_sig,
                anchor_node,
                activity: PointLightActivity::Active,
                door_epoch: self.door_epoch,
                door_lm_hash,
                door_gi_hash: 0,
                gi_hybrid_valid: false,
                baking: false,
                affected_doors,
                tri_deltas: deltas,
                static_lm_deltas: Vec::new(),
                door_streams: Vec::new(),
                door_luxels: Vec::new(),
                gi_hybrid_inject: Vec::new(),
            });
        }

        for entry in &new_cached {
            for &(idx_u32, rgb3) in &entry.tri_deltas {
                let i = idx_u32 as usize;
                for (acc, rgb) in self.point_accum[i].iter_mut().zip(&rgb3) {
                    acc[0] += rgb[0];
                    acc[1] += rgb[1];
                    acc[2] += rgb[2];
                }
                if self.point_flags[i] == 0 {
                    self.point_flags[i] = 1;
                    self.point_dirty_tris.push(idx_u32);
                }
            }
        }

        for &idx in &self.point_dirty_tris {
            let i = idx as usize;
            let baked = &self.baked_tris[i];
            let mut base = [[0u8; 3]; 3];
            for k in 0..3 {
                if self.lightmap.is_some() {
                    let comp = soft_compress_rgb(self.point_accum[i][k], SOFT_THRESHOLD);
                    base[k] = [
                        quantize_light_u8(comp[0]),
                        quantize_light_u8(comp[1]),
                        quantize_light_u8(comp[2]),
                    ];
                } else {
                    let mut eval_bv = baked[k];
                    eval_bv.static_rgb[0] += self.point_accum[i][k][0];
                    eval_bv.static_rgb[1] += self.point_accum[i][k][1];
                    eval_bv.static_rgb[2] += self.point_accum[i][k][2];
                    base[k] = evaluate_vertex_rgb_u8(
                        &eval_bv,
                        &self.dyn_layer,
                        SOFT_THRESHOLD,
                        CONTACT_ALPHA,
                    );
                }
            }
            self.point_base_u8[i] = base;
            render_tris[i].vlight = base;
        }

        self.cached_points = new_cached;
        self.refresh_point_light_states(cam_pos);
    }
}

impl SceneLighting {
    /// Allocates the per-luxel point-light accumulation buffers.
    ///
    /// `vec![0; n]` maps zeroed pages lazily instead of writing every byte, so this costs
    /// almost nothing up front (an explicit `resize` took ~14 ms on a 3.5 M-luxel atlas and
    /// showed up as a hitch when the first light was dropped). Pages are faulted in only where
    /// lights actually touch the atlas.
    fn alloc_point_accum(&mut self) {
        let len = self.static_luxels.len();
        self.lm_point_accum = vec![[0.0f32; 3]; len];
        self.lm_point_flags = vec![0u8; len];
    }

    /// Sets the per-frame time budget (ms) for incremental point-light baking, clamped to
    /// `[0.25, POINT_BAKE_BUDGET_MS]`. The engine lowers it when the frame has little spare time.
    pub fn set_point_bake_budget_ms(&mut self, ms: f64) {
        self.point_bake_budget_ms = ms.clamp(0.25, POINT_BAKE_BUDGET_MS);
    }

    /// Advances queued dynamic point-light lightmap bakes within the per-frame budget.
    pub(super) fn step_pending_point_bakes(
        &mut self,
        render_tris: &[Tri],
        lm_w: usize,
        lm_h: usize,
    ) {
        let start = std::time::Instant::now();
        let budget = std::time::Duration::from_secs_f64(self.point_bake_budget_ms * 1e-3);
        let mut chunk_tris = POINT_BAKE_CHUNK_TRIS.min(16);

        while !self.pending_bakes.is_empty() {
            let chunk_start = std::time::Instant::now();
            let (light_idx, pl, static_batch, single_batch, multi_batch, processed, done) = {
                let job = &mut self.pending_bakes[0];
                let end = (job.cursor + chunk_tris).min(job.cands.len());
                let slice = &job.cands[job.cursor..end];
                let processed = slice.len();
                let (s_deltas, d1_deltas, dm_deltas) = bake_point_light_lm_chunk(
                    &job.pl,
                    render_tris,
                    slice,
                    &self.bvh,
                    &job.sweep_boxes,
                    &job.samples[..job.sample_count],
                    lm_w,
                    lm_h,
                    self.bake_pool.as_ref(),
                );
                job.cursor = end;
                (
                    job.light_idx,
                    job.pl,
                    s_deltas,
                    d1_deltas,
                    dm_deltas,
                    processed,
                    job.cursor >= job.cands.len(),
                )
            };

            let lm = self.lightmap.as_mut().unwrap();
            let entry = &mut self.cached_points[light_idx];

            entry.static_lm_deltas.reserve(static_batch.len());
            for (idx_u32, rgb) in static_batch {
                entry.static_lm_deltas.push((idx_u32, rgb));
                let i = idx_u32 as usize;
                self.lm_point_accum[i][0] += rgb[0];
                self.lm_point_accum[i][1] += rgb[1];
                self.lm_point_accum[i][2] += rgb[2];
                if self.lm_point_flags[i] == 0 {
                    self.lm_point_flags[i] = 1;
                    self.lm_point_dirty.push(idx_u32);
                }
                lm.luxels[i] =
                    add_linear_to_packed_luxel(self.static_luxels[i], self.lm_point_accum[i]);
            }

            for (vi, mut dl) in single_batch {
                if let Some(stream) = entry.door_streams.iter_mut().find(|s| s.valve_idx == vi) {
                    let vis = eval_door_luxel_1d(&self.gi.door_valves[vi], dl.hit_h);
                    dl.cur_vis = vis;
                    if vis > 1e-4 {
                        let i = dl.lm_idx as usize;
                        self.lm_point_accum[i][0] += dl.base_rgb[0] * vis;
                        self.lm_point_accum[i][1] += dl.base_rgb[1] * vis;
                        self.lm_point_accum[i][2] += dl.base_rgb[2] * vis;
                        if self.lm_point_flags[i] == 0 {
                            self.lm_point_flags[i] = 1;
                            self.lm_point_dirty.push(dl.lm_idx);
                        }
                        lm.luxels[i] = add_linear_to_packed_luxel(
                            self.static_luxels[i],
                            self.lm_point_accum[i],
                        );
                    }
                    stream.luxels.push(dl);
                }
            }

            entry.door_luxels.reserve(multi_batch.len());
            for mut dl in multi_batch {
                let vis = door_valves_luxel_vis(
                    &entry.affected_doors,
                    &self.gi.door_valves,
                    pl.pos,
                    dl.pos,
                );
                dl.cur_vis = vis;
                if vis > 1e-4 {
                    let i = dl.lm_idx as usize;
                    self.lm_point_accum[i][0] += dl.base_rgb[0] * vis;
                    self.lm_point_accum[i][1] += dl.base_rgb[1] * vis;
                    self.lm_point_accum[i][2] += dl.base_rgb[2] * vis;
                    if self.lm_point_flags[i] == 0 {
                        self.lm_point_flags[i] = 1;
                        self.lm_point_dirty.push(dl.lm_idx);
                    }
                    lm.luxels[i] =
                        add_linear_to_packed_luxel(self.static_luxels[i], self.lm_point_accum[i]);
                }
                entry.door_luxels.push(dl);
            }

            if done {
                entry.door_streams.retain(|s| !s.luxels.is_empty());
                for stream in &mut entry.door_streams {
                    stream
                        .luxels
                        .sort_unstable_by(|a, b| a.hit_h.total_cmp(&b.hit_h));
                    if let Some(valve) = self.gi.door_valves.get(stream.valve_idx) {
                        stream.last_open_t = valve.open_t;
                    }
                }
                entry.baking = false;
                self.pending_bakes.remove(0);
            }

            // Always finish at least one chunk (progress guarantee); then adapt the next chunk
            // size to the remaining budget so fast CPUs ramp up and slow CPUs avoid spikes.
            let last_chunk = chunk_start.elapsed();
            let elapsed = start.elapsed();
            if elapsed >= budget {
                break;
            }
            let remaining = budget - elapsed;
            let est_next = ((processed.max(1) as f64)
                * ((remaining.as_secs_f64() * 0.85) / last_chunk.as_secs_f64().max(1e-6)))
                as usize;
            if est_next < 16 {
                break;
            }
            chunk_tris = est_next.min(chunk_tris * 2).min(POINT_BAKE_CHUNK_TRIS);
        }
    }
}
