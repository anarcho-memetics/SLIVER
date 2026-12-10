//! Part of the lighting runtime (see `mod.rs`).

use super::*;

/// Reusable zero-allocation scratch buffers for reactive GI propagation and temporal smoothing.
pub(super) struct ReactiveGiState {
    pub(super) env: GraphEnv,
    pub(super) node_avg_albedo: Vec<[f32; 3]>,
    pub(super) node_grid: NodeGrid,
    pub(super) node_tri_map: NodeTriMap,
    pub(super) tri_albedo: Vec<[f32; 3]>,
    pub(super) door_valves: Vec<DoorValve>,
    pub(super) edge_valve: Vec<f32>,
    pub(super) node_near_door: Vec<u8>,
    pub(super) door_dirty: bool,
    pub(super) door_lm_dirty: bool,
    pub(super) active_door_face: Option<(usize, Vec3, Vec3)>,

    pub(super) inject_rgb: Vec<[f32; 3]>,
    pub(super) inject_stamp: Vec<u32>,
    pub(super) inject_list: Vec<u16>,

    pub(super) hop1_rgb: Vec<[f32; 3]>,
    pub(super) hop1_dir: Vec<[f32; 3]>,
    pub(super) hop1_stamp: Vec<u32>,
    pub(super) hop1_list: Vec<u16>,

    pub(super) target_rgb: Vec<[f32; 3]>,
    pub(super) target_stamp: Vec<u32>,
    pub(super) target_list: Vec<u16>,

    pub(super) smooth_r: Vec<f32>,
    pub(super) smooth_g: Vec<f32>,
    pub(super) smooth_b: Vec<f32>,
    pub(super) proj_r: Vec<f32>,
    pub(super) proj_g: Vec<f32>,
    pub(super) proj_b: Vec<f32>,
    pub(super) work_stamp: Vec<u32>,
    pub(super) work_nodes: Vec<u16>,
    pub(super) active_nodes: Vec<u16>,

    pub(super) tri_flags: Vec<u8>,
    pub(super) work_tris: Vec<u32>,
    pub(super) stamp: u32,
    pub(super) last_active_nodes: usize,
    pub(super) last_dirty_tris: usize,
    pub(super) converged: bool,
    pub(super) last_static_hash: u64,
    pub(super) reach_anchor: u16,
    pub(super) reach_epoch: u32,
    pub(super) reach_stamp: Vec<u32>,
    pub(super) reach_dist: Vec<f32>,
    pub(super) reach_queue: Vec<(u16, f32)>,
    pub(super) reach_dirty: bool,
}

impl ReactiveGiState {
    pub(super) fn new(
        graph: &LightGraph,
        env: GraphEnv,
        baked_tris: &[[BakedVertex; 3]],
        tri_albedo: Vec<[f32; 3]>,
    ) -> Self {
        let n = graph.num_nodes();
        let e = graph.num_edges();
        let t = baked_tris.len();
        let node_avg_albedo = env.compute_avg_albedos();
        let node_grid = NodeGrid::build(graph);
        let node_tri_map = NodeTriMap::build(n, baked_tris);
        Self {
            env,
            node_avg_albedo,
            node_grid,
            node_tri_map,
            tri_albedo,
            door_valves: Vec::new(),
            edge_valve: vec![1.0; e],
            node_near_door: vec![0; n],
            door_dirty: false,
            door_lm_dirty: false,
            active_door_face: None,
            inject_rgb: vec![[0.0; 3]; n],
            inject_stamp: vec![0; n],
            inject_list: Vec::with_capacity(n.min(128)),
            hop1_rgb: vec![[0.0; 3]; n],
            hop1_dir: vec![[0.0; 3]; n],
            hop1_stamp: vec![0; n],
            hop1_list: Vec::with_capacity(n.min(256)),
            target_rgb: vec![[0.0; 3]; n],
            target_stamp: vec![0; n],
            target_list: Vec::with_capacity(n.min(256)),
            smooth_r: vec![0.0; n],
            smooth_g: vec![0.0; n],
            smooth_b: vec![0.0; n],
            proj_r: vec![0.0; n],
            proj_g: vec![0.0; n],
            proj_b: vec![0.0; n],
            work_stamp: vec![0; n],
            work_nodes: Vec::with_capacity(n.min(256)),
            active_nodes: Vec::with_capacity(n.min(256)),
            tri_flags: vec![0; t],
            work_tris: Vec::with_capacity(t.min(1024)),
            stamp: 0,
            last_active_nodes: 0,
            last_dirty_tris: 0,
            converged: false,
            last_static_hash: u64::MAX,
            reach_anchor: u16::MAX,
            reach_epoch: 0,
            reach_stamp: vec![0; n],
            reach_dist: vec![f32::INFINITY; n],
            reach_queue: Vec::with_capacity(n.min(256)),
            reach_dirty: true,
        }
    }

    /// Recomputes shortest walking distances on `LightGraph` only when the player enters a new node
    /// or a door changes state, penalizing closed doorway edges.
    pub(super) fn update_reach_map(&mut self, graph: &LightGraph, cam_pos: Vec3) {
        let Some((anchor, _)) = self.node_grid.query_nearest(graph, cam_pos, 6.0) else {
            self.reach_anchor = u16::MAX;
            return;
        };
        if anchor == self.reach_anchor && self.reach_epoch != 0 && !self.reach_dirty {
            return;
        }
        self.reach_dirty = false;
        self.reach_anchor = anchor;
        self.reach_epoch = self.reach_epoch.wrapping_add(1);
        if self.reach_epoch == 0 {
            self.reach_stamp.fill(0);
            self.reach_epoch = 1;
        }
        let epoch = self.reach_epoch;
        let ai = usize::from(anchor);
        self.reach_stamp[ai] = epoch;
        self.reach_dist[ai] = 0.0;
        self.reach_queue.clear();
        self.reach_queue.push((anchor, 0.0));

        let mut head = 0usize;
        while head < self.reach_queue.len() {
            let (u, d) = self.reach_queue[head];
            head += 1;
            let ui = usize::from(u);
            if d > self.reach_dist[ui] + 1e-4 {
                continue;
            }
            for edge_idx in graph.edge_range(u) {
                let v = graph.edge_dst[edge_idx];
                let vi = usize::from(v);
                let door_pen = if self.edge_valve[edge_idx] < 0.05 {
                    CLOSED_DOOR_GRAPH_PENALTY
                } else {
                    0.0
                };
                let nd = d + graph.edge_len[edge_idx] + door_pen;
                if nd > MAX_REACH_GRAPH_DIST {
                    continue;
                }
                if self.reach_stamp[vi] != epoch || nd + 0.05 < self.reach_dist[vi] {
                    self.reach_stamp[vi] = epoch;
                    self.reach_dist[vi] = nd;
                    self.reach_queue.push((v, nd));
                }
            }
        }
    }

    #[inline]
    pub(super) fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.inject_stamp.fill(0);
            self.hop1_stamp.fill(0);
            self.target_stamp.fill(0);
            self.work_stamp.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    #[inline]
    pub(super) fn add_inject(&mut self, node: u16, rgb: [f32; 3], stamp: u32) {
        let i = usize::from(node);
        if i >= self.inject_rgb.len() {
            return;
        }
        if self.inject_stamp[i] != stamp {
            self.inject_stamp[i] = stamp;
            self.inject_rgb[i] = rgb;
            self.inject_list.push(node);
        } else {
            self.inject_rgb[i][0] += rgb[0];
            self.inject_rgb[i][1] += rgb[1];
            self.inject_rgb[i][2] += rgb[2];
        }
    }

    #[inline]
    pub(super) fn add_hop1(&mut self, node: u16, rgb: [f32; 3], dir: [f32; 3], stamp: u32) {
        let i = usize::from(node);
        let w = rgb[0].max(rgb[1]).max(rgb[2]);
        if self.hop1_stamp[i] != stamp {
            self.hop1_stamp[i] = stamp;
            self.hop1_rgb[i] = rgb;
            self.hop1_dir[i] = [dir[0] * w, dir[1] * w, dir[2] * w];
            self.hop1_list.push(node);
        } else {
            self.hop1_rgb[i][0] += rgb[0];
            self.hop1_rgb[i][1] += rgb[1];
            self.hop1_rgb[i][2] += rgb[2];
            self.hop1_dir[i][0] += dir[0] * w;
            self.hop1_dir[i][1] += dir[1] * w;
            self.hop1_dir[i][2] += dir[2] * w;
        }
    }

    #[inline]
    pub(super) fn add_target(&mut self, node: u16, rgb: [f32; 3], stamp: u32) {
        let i = usize::from(node);
        if self.target_stamp[i] != stamp {
            self.target_stamp[i] = stamp;
            self.target_rgb[i] = rgb;
            self.target_list.push(node);
        } else {
            self.target_rgb[i][0] += rgb[0];
            self.target_rgb[i][1] += rgb[1];
            self.target_rgb[i][2] += rgb[2];
        }
    }
}

impl SceneLighting {
    pub(super) fn compute_gi_static_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mode_id = match self.gi_mode {
            GiMode::Off => 0u64,
            GiMode::PureGraph => 1u64,
            GiMode::Hybrid => 2u64,
        };
        h ^= mode_id
            ^ (u64::from(self.door_epoch) << 8)
            ^ ((self.active_point_lights.len() as u64) << 32);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        for &idx_u16 in &self.active_point_lights {
            let idx = usize::from(idx_u16);
            let pl = &self.point_lights[idx];
            let sig = PointLightBaseSig::from_light(pl);
            h ^= u64::from(idx_u16);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            for word in [
                sig.pos[0],
                sig.pos[1],
                sig.pos[2],
                sig.color[0],
                sig.color[1],
                sig.color[2],
                sig.range,
                sig.intensity,
            ] {
                h ^= u64::from(word);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            if let Some(c) = self.cached_points.get(idx) {
                h ^= c.door_gi_hash ^ u64::from(c.gi_hybrid_valid);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}

impl SceneLighting {
    /// Updates reactive Global Illumination (`PureGraph` or `Hybrid`) on lightmapped scenes,
    /// writing colored indirect bounce into `tri.vlight` (sparse) and `dyn_layer` (entities).
    pub(super) fn update_reactive_gi(
        &mut self,
        render_tris: &mut [Tri],
        world_bvh: &sliver_math::Bvh,
        cam_pos: Vec3,
        cam_fwd: Vec3,
    ) -> usize {
        let n = self.graph.num_nodes();
        if n == 0 {
            return 0;
        }

        if self.gi_mode == GiMode::Off {
            if !self.gi.active_nodes.is_empty() {
                self.dyn_layer.reset_dirty();
                self.gi.work_tris.clear();
                for &nid in &self.gi.active_nodes {
                    let i = usize::from(nid);
                    self.gi.smooth_r[i] = 0.0;
                    self.gi.smooth_g[i] = 0.0;
                    self.gi.smooth_b[i] = 0.0;
                    self.gi.proj_r[i] = 0.0;
                    self.gi.proj_g[i] = 0.0;
                    self.gi.proj_b[i] = 0.0;
                    for &tri_idx in self.gi.node_tri_map.tris_for_node(usize::from(nid)) {
                        let ti = tri_idx as usize;
                        if self.gi.tri_flags[ti] == 0 {
                            self.gi.tri_flags[ti] = 1;
                            self.gi.work_tris.push(tri_idx);
                        }
                    }
                }
                for &tri_idx in &self.gi.work_tris {
                    let ti = tri_idx as usize;
                    render_tris[ti].vlight = [[0, 0, 0]; 3];
                    self.gi.tri_flags[ti] = 0;
                }
                self.gi.active_nodes.clear();
                self.gi.work_tris.clear();
                self.dyn_gi_epoch = self.dyn_gi_epoch.wrapping_add(1);
            }
            self.gi.converged = false;
            self.gi.last_static_hash = u64::MAX;
            self.gi.last_active_nodes = 0;
            self.gi.last_dirty_tris = 0;
            return 0;
        }

        let static_hash = if !self.flashlight_on {
            self.compute_gi_static_hash()
        } else {
            u64::MAX
        };
        if !self.flashlight_on
            && !self.gi.door_dirty
            && self.gi.converged
            && static_hash == self.gi.last_static_hash
        {
            self.gi.last_dirty_tris = 0;
            return self.gi.last_active_nodes;
        }

        self.dyn_layer.reset_dirty();
        let stamp = self.gi.next_stamp();
        self.gi.inject_list.clear();
        self.gi.hop1_list.clear();
        self.gi.target_list.clear();
        self.gi.work_nodes.clear();
        self.gi.work_tris.clear();

        // 1) Inject 1st-bounce colored energy (PureGraph: 0 BVH rays | Hybrid: exact BVH hits).
        match self.gi_mode {
            GiMode::PureGraph => {
                if self.flashlight_on {
                    inject_flashlight_pure_graph(
                        &self.graph,
                        &mut self.gi,
                        &self.flashlight_profile,
                        cam_pos,
                        cam_fwd,
                        stamp,
                    );
                }
                for &idx_u16 in &self.active_point_lights {
                    let pl = &self.point_lights[usize::from(idx_u16)];
                    inject_point_light_pure_graph(
                        &self.graph,
                        &mut self.dyn_layer,
                        &mut self.gi,
                        pl,
                        stamp,
                    );
                }
            }
            GiMode::Hybrid => {
                if self.flashlight_on {
                    inject_flashlight_hybrid(
                        &self.graph,
                        &mut self.gi,
                        render_tris,
                        world_bvh,
                        &self.bvh,
                        &self.flashlight_profile,
                        cam_pos,
                        cam_fwd,
                        stamp,
                    );
                }
                for &idx_u16 in &self.active_point_lights {
                    let idx = usize::from(idx_u16);
                    for &(nid, rgb) in &self.cached_points[idx].gi_hybrid_inject {
                        self.gi.add_inject(nid, rgb, stamp);
                    }
                }
            }
            GiMode::Off => unreachable!(),
        }

        // 2) Batched 2-hop propagation over LightGraph CSR (linear in active edges, zero heap allocs).
        let inject_len = self.gi.inject_list.len();
        for idx in 0..inject_len {
            let u = self.gi.inject_list[idx];
            let ui = usize::from(u);
            let e0 = self.gi.inject_rgb[ui];
            self.gi.add_target(u, e0, stamp);

            let range = self.graph.edge_range(u);
            for edge_idx in range {
                let v = self.graph.edge_dst[edge_idx];
                let vi = usize::from(v);
                let len = self.graph.edge_len[edge_idx];
                let ew = self.graph.edge_weight[edge_idx] * self.gi.edge_valve[edge_idx];
                if ew <= 1e-4 {
                    continue;
                }
                let transfer = (0.48 * ew) / (1.0 + 0.22 * len * len);
                let e1 = [e0[0] * transfer, e0[1] * transfer, e0[2] * transfer];
                if e1[0].max(e1[1]).max(e1[2]) > 0.006 {
                    let inv_len = if len > 1e-4 { 1.0 / len } else { 0.0 };
                    let dir_uv = [
                        (self.graph.pos_x[vi] - self.graph.pos_x[ui]) * inv_len,
                        (self.graph.pos_y[vi] - self.graph.pos_y[ui]) * inv_len,
                        (self.graph.pos_z[vi] - self.graph.pos_z[ui]) * inv_len,
                    ];
                    self.gi.add_hop1(v, e1, dir_uv, stamp);
                }
            }
        }

        let hop1_len = self.gi.hop1_list.len();
        for idx in 0..hop1_len {
            let v = self.gi.hop1_list[idx];
            let vi = usize::from(v);
            let e1 = self.gi.hop1_rgb[vi];
            self.gi.add_target(v, e1, stamp);

            let peak = e1[0].max(e1[1]).max(e1[2]);
            if peak <= 0.018 {
                continue;
            }
            let hd = self.gi.hop1_dir[vi];
            let hd_len = (hd[0] * hd[0] + hd[1] * hd[1] + hd[2] * hd[2]).sqrt();
            let in_dir = if hd_len > 1e-5 {
                let inv = 1.0 / hd_len;
                Some([hd[0] * inv, hd[1] * inv, hd[2] * inv])
            } else {
                None
            };
            let tint = self.gi.node_avg_albedo[vi];
            let range = self.graph.edge_range(v);
            for edge_idx in range {
                let w = self.graph.edge_dst[edge_idx];
                let wi = usize::from(w);
                let len = self.graph.edge_len[edge_idx];
                // Prevent hairpin U-turns around columns while keeping 90 deg corridor bounces.
                if let Some(d_in) = in_dir
                    && len > 1e-4
                {
                    let inv_len = 1.0 / len;
                    let turn = ((self.graph.pos_x[wi] - self.graph.pos_x[vi]) * d_in[0]
                        + (self.graph.pos_y[wi] - self.graph.pos_y[vi]) * d_in[1]
                        + (self.graph.pos_z[wi] - self.graph.pos_z[vi]) * d_in[2])
                        * inv_len;
                    if turn < -0.10 {
                        continue;
                    }
                }
                let ew = self.graph.edge_weight[edge_idx] * self.gi.edge_valve[edge_idx];
                if ew <= 1e-4 {
                    continue;
                }
                let transfer2 = (0.28 * ew) / (1.0 + 0.32 * len * len);
                let e2 = [
                    e1[0] * tint[0] * transfer2,
                    e1[1] * tint[1] * transfer2,
                    e1[2] * tint[2] * transfer2,
                ];
                if e2[0].max(e2[1]).max(e2[2]) > 0.006 {
                    self.gi.add_target(w, e2, stamp);
                }
            }
        }

        // 3) Temporal smoothing on union(previous active nodes, current target nodes).
        let prev_len = self.gi.active_nodes.len();
        for idx in 0..prev_len {
            let nid = self.gi.active_nodes[idx];
            let i = usize::from(nid);
            if self.gi.work_stamp[i] != stamp {
                self.gi.work_stamp[i] = stamp;
                self.gi.work_nodes.push(nid);
            }
        }
        let targ_len = self.gi.target_list.len();
        for idx in 0..targ_len {
            let nid = self.gi.target_list[idx];
            let i = usize::from(nid);
            if self.gi.work_stamp[i] != stamp {
                self.gi.work_stamp[i] = stamp;
                self.gi.work_nodes.push(nid);
            }
        }

        let mut any_node_changed = false;
        self.gi.active_nodes.clear();
        for &nid in &self.gi.work_nodes {
            let i = usize::from(nid);
            let tgt = if self.gi.target_stamp[i] == stamp {
                self.gi.target_rgb[i]
            } else {
                [0.0; 3]
            };
            let old_r = self.gi.smooth_r[i];
            let old_g = self.gi.smooth_g[i];
            let old_b = self.gi.smooth_b[i];
            let mut nr = old_r + (tgt[0] - old_r) * GI_SMOOTH_ALPHA;
            let mut ng = old_g + (tgt[1] - old_g) * GI_SMOOTH_ALPHA;
            let mut nb = old_b + (tgt[2] - old_b) * GI_SMOOTH_ALPHA;
            let snapped_zero = nr.max(ng).max(nb) < 0.004 && tgt[0].max(tgt[1]).max(tgt[2]) == 0.0;
            if snapped_zero {
                nr = 0.0;
                ng = 0.0;
                nb = 0.0;
            } else {
                self.gi.active_nodes.push(nid);
                self.dyn_layer.add_light_rgb(nid, nr, ng, nb);
            }
            self.gi.smooth_r[i] = nr;
            self.gi.smooth_g[i] = ng;
            self.gi.smooth_b[i] = nb;

            let proj_delta = (nr - self.gi.proj_r[i])
                .abs()
                .max((ng - self.gi.proj_g[i]).abs())
                .max((nb - self.gi.proj_b[i]).abs());
            let rem_delta = (tgt[0] - nr)
                .abs()
                .max((tgt[1] - ng).abs())
                .max((tgt[2] - nb).abs());
            if rem_delta > 1.5e-3 || proj_delta > 1.5e-3 {
                any_node_changed = true;
            }
            if proj_delta > 1.5e-3
                || (snapped_zero
                    && self.gi.proj_r[i]
                        .max(self.gi.proj_g[i])
                        .max(self.gi.proj_b[i])
                        > 0.0)
            {
                self.gi.proj_r[i] = nr;
                self.gi.proj_g[i] = ng;
                self.gi.proj_b[i] = nb;
                for &tri_idx in self.gi.node_tri_map.tris_for_node(i) {
                    let ti = tri_idx as usize;
                    if self.gi.tri_flags[ti] == 0 {
                        self.gi.tri_flags[ti] = 1;
                        self.gi.work_tris.push(tri_idx);
                    }
                }
            }
        }

        let had_door_dirty = std::mem::take(&mut self.gi.door_dirty);
        if any_node_changed {
            self.dyn_gi_epoch = self.dyn_gi_epoch.wrapping_add(1);
        }
        self.gi.converged = !self.flashlight_on && !had_door_dirty && !any_node_changed;
        self.gi.last_static_hash = if self.gi.converged {
            static_hash
        } else {
            u64::MAX
        };

        if had_door_dirty {
            for valve in &mut self.gi.door_valves {
                if !valve.dirty_gi {
                    continue;
                }
                valve.dirty_gi = false;
                for &nid_u16 in &valve.near_nodes {
                    let nid = usize::from(nid_u16);
                    if self.gi.smooth_r[nid] <= 1e-5
                        && self.gi.smooth_g[nid] <= 1e-5
                        && self.gi.smooth_b[nid] <= 1e-5
                    {
                        continue;
                    }
                    for &tri_idx in self.gi.node_tri_map.tris_for_node(nid) {
                        let ti = tri_idx as usize;
                        if self.gi.tri_flags[ti] == 0 {
                            self.gi.tri_flags[ti] = 1;
                            self.gi.work_tris.push(tri_idx);
                        }
                    }
                }
            }
        }

        // 4) Sparse normal-weighted Rule-4 projection onto touched world triangles (`tri.vlight`).
        let has_closed_doors = self.gi.door_valves.iter().any(|v| v.open_t < 0.99);
        let has_opening_doors = self
            .gi
            .door_valves
            .iter()
            .any(|v| v.open_t > 1e-3 && v.open_t < 0.99);
        for &tri_idx in &self.gi.work_tris {
            let ti = tri_idx as usize;
            self.gi.tri_flags[ti] = 0;
            let baked = &self.baked_tris[ti];
            let tri = &mut render_tris[ti];
            let n = tri.normal();
            let verts = [tri.p0, tri.p1, tri.p2];
            for (k, bv) in baked.iter().enumerate() {
                let vp = verts[k];
                let vp_sample = vp + n * 0.03;
                let mut rgb = [0.0f32; 3];
                for b_idx in 0..bv.binding.len() {
                    let nid = usize::from(bv.binding.nodes[b_idx]);
                    let nr = self.gi.smooth_r[nid];
                    let ng = self.gi.smooth_g[nid];
                    let nb = self.gi.smooth_b[nid];
                    if nr <= 1e-5 && ng <= 1e-5 && nb <= 1e-5 {
                        continue;
                    }
                    let dx = self.graph.pos_x[nid] - vp.x;
                    let dy = self.graph.pos_y[nid] - vp.y;
                    let dz = self.graph.pos_z[nid] - vp.z;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    let mut hemi = if d2 > 1e-6 {
                        let cos_t = (dx * n.x + dy * n.y + dz * n.z) / d2.sqrt();
                        ((cos_t - 0.04) * (1.0 / 0.96)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    if hemi <= 0.0 {
                        continue;
                    }
                    if n.y < -0.25 {
                        // Techo: caída angular más suave y menor intensidad general que el piso.
                        let vy = (-dy).max(0.0);
                        let up_fade = 1.0 / (1.0 + 0.28 * vy);
                        hemi = hemi * hemi * (0.58 * up_fade);
                    }
                    let mut door_trans = 1.0f32;
                    if has_closed_doors && self.gi.node_near_door[nid] != 0 {
                        let npos = Vec3::new(
                            self.graph.pos_x[nid],
                            self.graph.pos_y[nid],
                            self.graph.pos_z[nid],
                        );
                        door_trans =
                            door_valves_segment_trans(&self.gi.door_valves, npos, vp_sample);
                        if door_trans < 0.45 && has_opening_doors && n.y < -0.25 {
                            let floor_pt = Vec3::new(
                                0.5 * (npos.x + vp.x),
                                npos.y.min(vp.y) - 0.9,
                                0.5 * (npos.z + vp.z),
                            );
                            let floor_trans =
                                door_valves_segment_trans(&self.gi.door_valves, npos, floor_pt);
                            door_trans = door_trans.max(floor_trans * 0.45);
                        }
                        if door_trans <= 1e-4 {
                            continue;
                        }
                    }
                    let w = bv.binding.weights[b_idx] * hemi * door_trans;
                    rgb[0] += nr * w;
                    rgb[1] += ng * w;
                    rgb[2] += nb * w;
                }
                if rgb[0] <= 1e-4 && rgb[1] <= 1e-4 && rgb[2] <= 1e-4 {
                    tri.vlight[k] = [0, 0, 0];
                } else {
                    let comp = soft_compress_rgb(rgb, SOFT_THRESHOLD);
                    tri.vlight[k] = [
                        quantize_light_u8(comp[0]),
                        quantize_light_u8(comp[1]),
                        quantize_light_u8(comp[2]),
                    ];
                }
            }
        }

        self.gi.last_active_nodes = self.gi.active_nodes.len();
        self.gi.last_dirty_tris = self.gi.work_tris.len();
        self.gi.last_active_nodes
    }
}

#[inline]
pub(super) fn flashlight_bounce_rgb(
    prof: &LightProfile,
    dist: f32,
    albedo: [f32; 3],
    weight: f32,
) -> [f32; 3] {
    let inv_span = 1.0 / (1.0 - prof.f_range).max(1e-4);
    let raw = 1.0 / (1.0 + prof.falloff_k * dist * dist);
    let atten = ((raw - prof.f_range) * inv_span).clamp(0.0, 1.0);
    let s = prof.intensity * atten * GI_FLASHLIGHT_GAIN * weight;
    [
        prof.color[0] * albedo[0] * s,
        prof.color[1] * albedo[1] * s,
        prof.color[2] * albedo[2] * s,
    ]
}

#[inline]
pub(super) fn sample_env_albedo_along(env: &GraphEnv, node: usize, dir: Vec3) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    for (f, &axis) in CARDINAL_DIRS.iter().enumerate() {
        let align = dir.dot(axis);
        if align > 0.12 && env.face_dist[node][f] < ENV_OPEN_DIST {
            let w = align / (env.face_dist_m(node, f) + 0.35);
            let c = env.face_albedo_f32(node, f);
            sum[0] += c[0] * w;
            sum[1] += c[1] * w;
            sum[2] += c[2] * w;
            w_sum += w;
        }
    }
    if w_sum > 1e-5 {
        let inv = 1.0 / w_sum;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    } else {
        [0.45, 0.45, 0.45]
    }
}

/// Pure-graph wall check: returns `true` if `node`'s 6-face distance shows a wall closer than `target`.
#[inline]
pub(super) fn env_blocks_target(env: &GraphEnv, node: usize, npos: Vec3, target: Vec3) -> bool {
    let delta = target - npos;
    let dist = delta.len();
    if dist <= 0.25 {
        return false;
    }
    let dir = delta * (1.0 / dist);
    for (f, &axis) in CARDINAL_DIRS.iter().enumerate() {
        let align = dir.dot(axis);
        if align > 0.70 && env.face_dist[node][f] < ENV_OPEN_DIST {
            let fd = env.face_dist_m(node, f);
            if fd + 0.15 < dist * align {
                return true;
            }
        }
    }
    false
}

/// Pure-graph flashlight bounce injector (0 BVH raycasts): marches `NodeGrid` using
/// 6-face wall distances and graph topology (`has_edge`) to detect hits.
pub(super) fn inject_flashlight_pure_graph(
    graph: &LightGraph,
    gi: &mut ReactiveGiState,
    prof: &LightProfile,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    stamp: u32,
) {
    const STEP_M: f32 = 0.65;
    let mut prev_node: Option<u16> = None;
    let mut prev_d2 = f32::INFINITY;
    gi.node_grid
        .for_each_in_radius(graph, cam_pos, 3.2, |nid, d2| {
            if d2 >= prev_d2 {
                return;
            }
            let ni = usize::from(nid);
            let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            if !door_valves_block_segment(&gi.door_valves, cam_pos, npos) {
                prev_d2 = d2;
                prev_node = Some(nid);
            }
        });
    let mut prev_p = cam_pos;
    let mut t = 0.45f32;
    let mut beam_w = 1.0f32;
    let mut passed_door: Option<usize> = None;

    while t <= prof.range {
        let p = cam_pos + cam_fwd * t;
        let mut door_hit: Option<(usize, [f32; 3], f32)> = None;
        for (vi, v) in gi.door_valves.iter().enumerate() {
            if Some(vi) == passed_door || v.open_t >= 0.995 {
                continue;
            }
            if let Some((dt, _)) =
                ray_intersects_aabb(prev_p, cam_fwd, STEP_M, v.jamb_min, v.jamb_max)
            {
                let hit_p = prev_p + cam_fwd * dt;
                let hit_dist = (t - STEP_M + dt).max(0.25);
                let pass = door_ray_pass(v, hit_p, hit_dist, 0.35);
                door_hit = Some((vi, v.albedo, pass));
                break;
            }
        }
        if let Some((vi, alb, pass)) = door_hit {
            let block = 1.0 - pass;
            if let Some(pn) = prev_node
                && block > 0.01
            {
                let hit_t = (t - STEP_M * 0.5).max(0.4);
                gi.add_inject(
                    pn,
                    flashlight_bounce_rgb(prof, hit_t, alb, beam_w * block),
                    stamp,
                );
            }
            beam_w *= pass;
            passed_door = Some(vi);
            prev_node = None;
            if beam_w <= 0.02 {
                break;
            }
        }
        let Some((nid, _)) = gi.node_grid.query_nearest(graph, p, 2.8) else {
            if let Some(pn) = prev_node {
                let alb = sample_env_albedo_along(&gi.env, usize::from(pn), cam_fwd);
                gi.add_inject(pn, flashlight_bounce_rgb(prof, t, alb, beam_w), stamp);
            }
            break;
        };

        if let Some(pn) = prev_node
            && pn != nid
            && !graph.has_edge(pn, nid)
        {
            let hit_t = (t - STEP_M * 0.5).max(0.4);
            let alb = sample_env_albedo_along(&gi.env, usize::from(pn), cam_fwd);
            gi.add_inject(pn, flashlight_bounce_rgb(prof, hit_t, alb, beam_w), stamp);
            break;
        }

        let ni = usize::from(nid);
        let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
        let mut best_rem = f32::INFINITY;
        for (f, &axis) in CARDINAL_DIRS.iter().enumerate() {
            let dot_f = cam_fwd.dot(axis);
            if dot_f > 0.25 && gi.env.face_dist[ni][f] < ENV_OPEN_DIST {
                let fd = gi.env.face_dist_m(ni, f);
                let wall_along_f = (npos - p).dot(axis) + fd;
                let rem_ray = wall_along_f / dot_f;
                if (-0.9..=STEP_M * 0.85).contains(&rem_ray) {
                    best_rem = best_rem.min(rem_ray.max(0.0));
                }
            }
        }

        if best_rem.is_finite() {
            let hit_t = (t + best_rem).clamp(0.4, prof.range);
            let alb = sample_env_albedo_along(&gi.env, ni, cam_fwd);
            gi.add_inject(nid, flashlight_bounce_rgb(prof, hit_t, alb, beam_w), stamp);
            break;
        }

        prev_node = Some(nid);
        prev_p = p;
        t += STEP_M;
    }
}

/// Pure-graph point-light bounce injector (0 BVH raycasts): tiny stack BFS over `LightGraph`
/// edges reflecting light against nearby 6-face walls.
pub(super) fn inject_point_light_pure_graph(
    graph: &LightGraph,
    dyn_layer: &mut DynamicLayer,
    gi: &mut ReactiveGiState,
    pl: &DynamicPointLight,
    stamp: u32,
) {
    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
        return;
    }
    let search_r = pl.range.min(4.0);
    let mut best_clear: Option<(u16, f32)> = None;
    let mut best_any: Option<(u16, f32)> = None;
    gi.node_grid
        .for_each_in_radius(graph, pl.pos, search_r, |nid, d2| {
            if best_any.is_none_or(|(_, bd2)| d2 < bd2) {
                best_any = Some((nid, d2));
            }
            let ni = usize::from(nid);
            let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            if best_clear.is_none_or(|(_, bd2)| d2 < bd2)
                && !env_blocks_target(&gi.env, ni, npos, pl.pos)
                && !door_valves_block_segment(&gi.door_valves, pl.pos, npos)
            {
                best_clear = Some((nid, d2));
            }
        });
    let Some((anchor, d2)) = best_clear.or(best_any) else {
        return;
    };
    let init_dist = d2.sqrt();
    if init_dist >= pl.range {
        return;
    }

    const CAP: usize = 24;
    let mut queue = [(0u16, 0.0f32, 0.0f32, 0u8); CAP];
    let (mut head, mut tail) = (0usize, 1usize);
    queue[0] = (anchor, init_dist, 1.0, 0);
    dyn_layer.begin_bfs();
    dyn_layer.try_mark_visited(anchor);

    while head < tail {
        let (nid, dist, trans, depth) = queue[head];
        head += 1;

        let ni = usize::from(nid);
        let lin = (1.0 - dist / pl.range).clamp(0.0, 1.0);
        let direct = pl.intensity * (lin * lin) * trans;
        if direct > 0.01 {
            let npos = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            let delta = npos - pl.pos;
            let dl = delta.len();
            let to_node = if dl > 0.25 {
                delta * (1.0 / dl)
            } else {
                Vec3::ZERO
            };
            let mut bounce = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for (f, &axis) in CARDINAL_DIRS.iter().enumerate() {
                if gi.env.face_dist[ni][f] < ENV_OPEN_DIST {
                    let fd = gi.env.face_dist_m(ni, f);
                    if fd < 2.6 {
                        let prox = 1.0 - fd * (1.0 / 2.6);
                        let align = if dl > 0.25 {
                            to_node.dot(axis).max(0.18)
                        } else {
                            0.65
                        };
                        let w = prox * align;
                        let c = gi.env.face_albedo_f32(ni, f);
                        bounce[0] += c[0] * w;
                        bounce[1] += c[1] * w;
                        bounce[2] += c[2] * w;
                        w_sum += w;
                    }
                }
            }
            if w_sum > 1e-4 {
                let norm = (w_sum.min(1.5) / w_sum) * direct * GI_POINT_GAIN;
                gi.add_inject(
                    nid,
                    [
                        pl.color[0] * bounce[0] * norm,
                        pl.color[1] * bounce[1] * norm,
                        pl.color[2] * bounce[2] * norm,
                    ],
                    stamp,
                );
            }
        }

        if depth >= 2 || tail >= CAP {
            continue;
        }
        for edge_idx in graph.edge_range(nid) {
            if tail >= CAP {
                break;
            }
            let dst = graph.edge_dst[edge_idx];
            let next_dist = dist + graph.edge_len[edge_idx];
            let next_trans = trans * graph.edge_weight[edge_idx] * gi.edge_valve[edge_idx];
            if next_dist < pl.range && next_trans > 0.05 && dyn_layer.try_mark_visited(dst) {
                queue[tail] = (dst, next_dist, next_trans, depth + 1);
                tail += 1;
            }
        }
    }
}

/// Distributes a flashlight bounce hit smoothly across up to 3 nearest visible `LightGraph` nodes
/// (zero heap allocations) to eliminate discrete Voronoi cell popping as doors or the beam move.
pub(super) fn inject_flashlight_nodes(
    graph: &LightGraph,
    gi: &mut ReactiveGiState,
    bvh: &Bvh,
    hit_p: Vec3,
    normal: Vec3,
    rgb: [f32; 3],
    stamp: u32,
) {
    const MAX_R: f32 = 3.6;
    const INV_R: f32 = 1.0 / MAX_R;
    let orig = [hit_p.x, hit_p.y, hit_p.z];
    let mut best = [(u16::MAX, f32::INFINITY); 3];
    let mut count = 0usize;

    gi.node_grid
        .for_each_in_radius(graph, hit_p, MAX_R, |nid, d2| {
            if count == 3 && d2 >= best[2].1 {
                return;
            }
            let ni = usize::from(nid);
            let np = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            if (np - hit_p).dot(normal) < -0.02 {
                return;
            }
            if !bvh.has_line_of_sight(orig, [np.x, np.y, np.z])
                || door_valves_block_segment(&gi.door_valves, hit_p, np)
            {
                return;
            }
            let mut pos = count.min(2);
            if count < 3 {
                count += 1;
            }
            while pos > 0 && d2 < best[pos - 1].1 {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (nid, d2);
        });

    if count == 0 {
        return;
    }
    let mut weights = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    for k in 0..count {
        let u = (1.0 - best[k].1.sqrt() * INV_R).max(0.05);
        let w = u * u;
        weights[k] = w;
        w_sum += w;
    }
    let inv_w = 1.0 / w_sum;
    for k in 0..count {
        let s = weights[k] * inv_w;
        gi.add_inject(best[k].0, [rgb[0] * s, rgb[1] * s, rgb[2] * s], stamp);
    }
}

/// Hybrid flashlight bounce injector: 9 staggered BVH rays feeding the shared `LightGraph` propagator.
#[allow(clippy::too_many_arguments)]
pub(super) fn inject_flashlight_hybrid(
    graph: &LightGraph,
    gi: &mut ReactiveGiState,
    render_tris: &[Tri],
    world_bvh: &sliver_math::Bvh,
    bvh: &Bvh,
    prof: &LightProfile,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    stamp: u32,
) {
    let raw_r = cam_fwd.cross(Vec3::new(0.0, 1.0, 0.0));
    let right = if raw_r.len() > 1e-4 {
        raw_r.normalize()
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let up = right.cross(cam_fwd).normalize();
    // 9 staggered rays covering `[-0.32, +0.32]` vertically so overlapping cone apertures sweep smoothly.
    let rays = [
        (cam_fwd, 0.20f32),
        ((cam_fwd + right * 0.16 + up * 0.09).normalize(), 0.12),
        ((cam_fwd - right * 0.16 - up * 0.09).normalize(), 0.12),
        ((cam_fwd - right * 0.09 + up * 0.18).normalize(), 0.12),
        ((cam_fwd + right * 0.09 - up * 0.18).normalize(), 0.12),
        ((cam_fwd + right * 0.26 - up * 0.26).normalize(), 0.08),
        ((cam_fwd - right * 0.26 + up * 0.26).normalize(), 0.08),
        ((cam_fwd + right * 0.06 + up * 0.32).normalize(), 0.08),
        ((cam_fwd - right * 0.06 - up * 0.32).normalize(), 0.08),
    ];

    for (dir, weight) in rays {
        let mut world_hit: Option<(f32, Vec3, [f32; 3])> = None;

        if let Some((tri_idx, hit)) =
            raycast::raycast_bvh(world_bvh, render_tris, cam_pos, dir, prof.range)
        {
            let tri = &render_tris[tri_idx];
            if tri.tex_id != SKY_TEX
                && !tri.mat_flags.contains(MaterialFlags::TRANSLUCENT)
                && !tri.mat_flags.contains(MaterialFlags::ADDITIVE)
            {
                world_hit = Some((hit.t, tri.normal(), gi.tri_albedo[tri_idx]));
            }
        }

        let door_limit = world_hit.map_or(prof.range, |(t, _, _)| t);
        let mut door_hit: Option<(f32, Vec3, [f32; 3], f32)> = None;
        for valve in &gi.door_valves {
            if valve.open_t >= 0.995 {
                continue;
            }
            if let Some((dt, dn)) =
                ray_intersects_aabb(cam_pos, dir, door_limit, valve.jamb_min, valve.jamb_max)
                && door_hit.is_none_or(|(bt, _, _, _)| dt < bt)
            {
                let pass = door_ray_pass(valve, cam_pos + dir * dt, dt, 0.22);
                door_hit = Some((dt, dn, valve.albedo, pass));
            }
        }

        let mut rem_weight = weight;
        if let Some((dt, dn, dalb, pass)) = door_hit {
            let block = 1.0 - pass;
            if block > 0.01 {
                let ndl = (-dn.dot(dir)).clamp(0.15, 1.0);
                let hit_p = cam_pos + dir * dt + dn * 0.10;
                inject_flashlight_nodes(
                    graph,
                    gi,
                    bvh,
                    hit_p,
                    dn,
                    flashlight_bounce_rgb(prof, dt, dalb, weight * block * ndl),
                    stamp,
                );
            }
            rem_weight *= pass;
        }

        if rem_weight > 0.01
            && let Some((hit_t, n, alb)) = world_hit
        {
            let ndl = (-n.dot(dir)).clamp(0.15, 1.0);
            let hit_p = cam_pos + dir * hit_t + n * 0.10;
            inject_flashlight_nodes(
                graph,
                gi,
                bvh,
                hit_p,
                n,
                flashlight_bounce_rgb(prof, hit_t, alb, rem_weight * ndl),
                stamp,
            );
        }
    }
}

/// Precomputes 14 exact BVH wall-bounce injections for a stationary point light in `Hybrid` mode.
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_point_light_hybrid_bounce(
    pl: &DynamicPointLight,
    render_tris: &[Tri],
    world_bvh: &sliver_math::Bvh,
    bvh: &Bvh,
    valves: &[DoorValve],
    tri_albedo: &[[f32; 3]],
    graph: &LightGraph,
    node_grid: &NodeGrid,
) -> Vec<(u16, [f32; 3])> {
    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
        return Vec::new();
    }
    const D: f32 = 0.577_350_26;
    let dirs = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(D, D, D),
        Vec3::new(-D, D, D),
        Vec3::new(D, -D, D),
        Vec3::new(-D, -D, D),
        Vec3::new(D, D, -D),
        Vec3::new(-D, D, -D),
        Vec3::new(D, -D, -D),
        Vec3::new(-D, -D, -D),
    ];
    let mut acc: HashMap<u16, [f32; 3]> = HashMap::new();
    let ray_weight = 1.0 / (dirs.len() as f32 * 0.25);

    for dir in dirs {
        let mut best_hit: Option<(f32, Vec3, [f32; 3])> = None;

        if let Some((tri_idx, hit)) =
            raycast::raycast_bvh(world_bvh, render_tris, pl.pos, dir, pl.range)
        {
            let tri = &render_tris[tri_idx];
            if tri.tex_id != SKY_TEX
                && !tri.mat_flags.contains(MaterialFlags::TRANSLUCENT)
                && !tri.mat_flags.contains(MaterialFlags::ADDITIVE)
            {
                best_hit = Some((hit.t, tri.normal(), tri_albedo[tri_idx]));
            }
        }

        let door_limit = best_hit.map_or(pl.range, |(t, _, _)| t);
        for valve in valves {
            if valve.open_t >= 0.98 {
                continue;
            }
            if let Some((dt, dn)) =
                ray_intersects_aabb(pl.pos, dir, door_limit, valve.cur_min, valve.cur_max)
                && best_hit.is_none_or(|(bt, _, _)| dt < bt)
            {
                best_hit = Some((dt, dn, valve.albedo));
            }
        }

        if let Some((hit_t, n, alb)) = best_hit {
            let ndl = (-n.dot(dir)).clamp(0.15, 1.0);
            let lin = (1.0 - hit_t / pl.range).clamp(0.0, 1.0);
            let s = pl.intensity * (lin * lin) * ndl * GI_POINT_GAIN * ray_weight;
            if s <= 0.005 {
                continue;
            }
            let hit_p = pl.pos + dir * hit_t + n * 0.10;
            if let Some((nid, _)) =
                node_grid.query_nearest_visible(graph, bvh, valves, hit_p, Some(n), 3.2)
            {
                let entry = acc.entry(nid).or_insert([0.0; 3]);
                entry[0] += pl.color[0] * alb[0] * s;
                entry[1] += pl.color[1] * alb[1] * s;
                entry[2] += pl.color[2] * alb[2] * s;
            }
        }
    }
    let mut out: Vec<(u16, [f32; 3])> = acc.into_iter().collect();
    out.sort_unstable_by_key(|&(nid, _)| nid);
    out
}
