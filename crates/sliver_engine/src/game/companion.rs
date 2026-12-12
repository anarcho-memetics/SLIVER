//! AI companion: reuses `Walker` physics, line-of-sight vision, noise hearing,
//! breadcrumb corner-following, and delayed imitation of player actions.

use super::projectile::ProjectileKind;
use crate::controller::{WalkConfig, Walker};
use crate::entity::{DynamicMesh, Entity, EntityMotion, EntityWorld, Transform};
use crate::raycast;
use crate::scene::{MaterialFlags, Tri};
use sliver_baker::graph::LightGraph;
use sliver_math::{Bvh, Vec3};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

const MAX_BREADCRUMBS: usize = 16;
const BREADCRUMB_SPACING: f32 = 1.0;
const VISION_INTERVAL: f32 = 0.10;
const VISION_RANGE: f32 = 22.0;
const VISION_COS_HALF_FOV: f32 = 0.25; // ~150 deg cone
const FOLLOW_STOP_DIST: f32 = 2.4;
const FOLLOW_RESUME_DIST: f32 = 3.2;
const LOOK_AROUND_DUR: f32 = 3.6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompanionState {
    Follow,
    Search,
    Patrol,
    Idle,
}

impl CompanionState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Follow => "FOLLOW",
            Self::Search => "SEARCH",
            Self::Patrol => "PATROL",
            Self::Idle => "IDLE",
        }
    }
}

/// Reusable scratch buffers for zero-allocation A* and patrol BFS over `LightGraph`.
struct GraphNav {
    sim_time: f32,
    last_visited: Vec<f32>,
    g_score: Vec<f32>,
    parent: Vec<u16>,
    open_stamp: Vec<u32>,
    closed_stamp: Vec<u32>,
    stamp: u32,
    open_heap: BinaryHeap<Reverse<(u32, u16)>>,
    bfs_queue: VecDeque<u16>,
    /// Remaining node indices to visit (stored in reverse so `.pop()` gives the next waypoint).
    path: Vec<u16>,
    prev_node: Option<u16>,
    blocked_edges: Vec<(u16, u16, f32)>,
}

impl GraphNav {
    fn new() -> Self {
        Self {
            sim_time: 0.0,
            last_visited: Vec::new(),
            g_score: Vec::new(),
            parent: Vec::new(),
            open_stamp: Vec::new(),
            closed_stamp: Vec::new(),
            stamp: 0,
            open_heap: BinaryHeap::with_capacity(64),
            bfs_queue: VecDeque::with_capacity(64),
            path: Vec::with_capacity(32),
            prev_node: None,
            blocked_edges: Vec::with_capacity(16),
        }
    }

    fn reset(&mut self) {
        self.path.clear();
        self.prev_node = None;
        self.blocked_edges.clear();
        self.last_visited.fill(-1000.0);
    }

    fn ensure_size(&mut self, n: usize) {
        if self.last_visited.len() != n {
            self.last_visited.resize(n, -1000.0);
            self.g_score.resize(n, f32::INFINITY);
            self.parent.resize(n, u16::MAX);
            self.open_stamp.resize(n, 0);
            self.closed_stamp.resize(n, 0);
            self.stamp = 0;
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.open_stamp.fill(0);
            self.closed_stamp.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    fn tick_timers(&mut self, dt: f32) {
        self.sim_time += dt;
        self.blocked_edges.retain_mut(|e| {
            e.2 -= dt;
            e.2 > 0.0
        });
    }

    fn clear_path(&mut self) {
        self.path.clear();
    }

    fn is_blocked(&self, u: u16, v: u16) -> bool {
        self.blocked_edges.iter().any(|&(a, b, _)| a == u && b == v)
    }

    fn block_current_edge(&mut self, dur: f32) {
        if let (Some(u), Some(&v)) = (self.prev_node, self.path.last()) {
            if let Some(entry) = self.blocked_edges.iter_mut().find(|e| e.0 == u && e.1 == v) {
                entry.2 = dur;
            } else {
                if self.blocked_edges.len() >= 16 {
                    self.blocked_edges.remove(0);
                }
                self.blocked_edges.push((u, v, dur));
            }
        }
    }

    fn mark_visited_near(&mut self, graph: &LightGraph, pos: Vec3) {
        let n = graph.num_nodes();
        if n == 0 {
            return;
        }
        self.ensure_size(n);
        let Some(u) = nearest_graph_node(graph, pos) else {
            return;
        };
        let ui = usize::from(u);
        self.last_visited[ui] = self.sim_time;
        for ei in graph.edge_range(u) {
            let v = graph.edge_dst[ei];
            let vi = usize::from(v);
            let p = node_pos(graph, vi);
            if (p - pos).len() < 2.2 {
                self.last_visited[vi] = self.sim_time;
            }
        }
    }

    fn next_waypoint(&self, graph: &LightGraph) -> Option<Vec3> {
        self.path
            .last()
            .map(|&idx| node_pos(graph, usize::from(idx)))
    }

    fn advance_waypoint(&mut self) {
        if let Some(done) = self.path.pop() {
            self.prev_node = Some(done);
            if let Some(slot) = self.last_visited.get_mut(usize::from(done)) {
                *slot = self.sim_time;
            }
        }
    }

    /// Plans a shortest walkable path on `graph` from `from_pos` to `to_pos` via A*.
    fn plan_path(
        &mut self,
        graph: &LightGraph,
        from_pos: Vec3,
        to_pos: Vec3,
        bvh: &Bvh,
        tris: &[Tri],
    ) -> bool {
        self.path.clear();
        let n = graph.num_nodes();
        if n < 2 {
            return false;
        }
        self.ensure_size(n);
        let (Some(start), Some(goal)) = (
            nearest_visible_node(graph, from_pos, bvh, tris),
            nearest_visible_node(graph, to_pos, bvh, tris),
        ) else {
            return false;
        };
        self.prev_node = Some(start);
        if start == goal {
            return true;
        }

        let stamp = self.next_stamp();
        self.open_heap.clear();
        let si = usize::from(start);
        let gi = usize::from(goal);
        let goal_p = node_pos(graph, gi);

        self.g_score[si] = 0.0;
        self.parent[si] = u16::MAX;
        self.open_stamp[si] = stamp;
        let h0 = (node_pos(graph, si) - goal_p).len();
        self.open_heap
            .push(Reverse(((h0 * 256.0).min(u32::MAX as f32) as u32, start)));

        let mut found = false;
        while let Some(Reverse((_, u))) = self.open_heap.pop() {
            let ui = usize::from(u);
            if self.closed_stamp[ui] == stamp {
                continue;
            }
            if u == goal {
                found = true;
                break;
            }
            self.closed_stamp[ui] = stamp;
            let gu = self.g_score[ui];

            for ei in graph.edge_range(u) {
                let v = graph.edge_dst[ei];
                let vi = usize::from(v);
                if self.closed_stamp[vi] == stamp
                    || self.is_blocked(u, v)
                    || !is_walkable_edge(graph, u, v, ei)
                {
                    continue;
                }
                let ng = gu + graph.edge_len[ei];
                if self.open_stamp[vi] != stamp || ng < self.g_score[vi] {
                    self.open_stamp[vi] = stamp;
                    self.g_score[vi] = ng;
                    self.parent[vi] = u;
                    let h = (node_pos(graph, vi) - goal_p).len();
                    let f_key = ((ng + h) * 256.0).min(u32::MAX as f32) as u32;
                    self.open_heap.push(Reverse((f_key, v)));
                }
            }
        }

        if !found {
            return false;
        }
        self.reconstruct_path(start, goal);
        !self.path.is_empty()
    }

    /// Runs a walkable BFS from `from_pos`, picks the stalest reachable node, and builds the path.
    fn plan_patrol(&mut self, graph: &LightGraph, from_pos: Vec3, bvh: &Bvh, tris: &[Tri]) -> bool {
        self.path.clear();
        let n = graph.num_nodes();
        if n < 2 {
            return false;
        }
        self.ensure_size(n);
        let Some(start) = nearest_visible_node(graph, from_pos, bvh, tris) else {
            return false;
        };
        self.prev_node = Some(start);

        let stamp = self.next_stamp();
        self.bfs_queue.clear();
        let si = usize::from(start);
        self.open_stamp[si] = stamp;
        self.g_score[si] = 0.0;
        self.parent[si] = u16::MAX;
        self.bfs_queue.push_back(start);

        let mut best_far: Option<(u16, f32)> = None;
        let mut best_any: Option<(u16, f32)> = None;

        while let Some(u) = self.bfs_queue.pop_front() {
            let ui = usize::from(u);
            let du = self.g_score[ui];
            if u != start {
                let age = (self.sim_time - self.last_visited[ui]).min(120.0);
                // Prefer unvisited / oldest rooms, with mild preference for nearer ones to sweep cleanly.
                let score = age - 0.35 * du;
                if best_any.is_none_or(|(_, s)| score > s) {
                    best_any = Some((u, score));
                }
                if du >= 2.5 && best_far.is_none_or(|(_, s)| score > s) {
                    best_far = Some((u, score));
                }
            }

            for ei in graph.edge_range(u) {
                let v = graph.edge_dst[ei];
                let vi = usize::from(v);
                if self.open_stamp[vi] == stamp
                    || self.is_blocked(u, v)
                    || !is_walkable_edge(graph, u, v, ei)
                {
                    continue;
                }
                self.open_stamp[vi] = stamp;
                self.g_score[vi] = du + graph.edge_len[ei];
                self.parent[vi] = u;
                self.bfs_queue.push_back(v);
            }
        }

        let Some((goal, _)) = best_far.or(best_any) else {
            return false;
        };
        self.reconstruct_path(start, goal);
        !self.path.is_empty()
    }

    fn reconstruct_path(&mut self, start: u16, goal: u16) {
        self.path.clear();
        let mut cur = goal;
        let max_hops = self.parent.len();
        for _ in 0..max_hops {
            if cur == start || cur == u16::MAX {
                break;
            }
            self.path.push(cur);
            cur = self.parent[usize::from(cur)];
        }
    }
}

#[inline]
fn node_pos(graph: &LightGraph, idx: usize) -> Vec3 {
    Vec3::new(graph.pos_x[idx], graph.pos_y[idx], graph.pos_z[idx])
}

fn nearest_graph_node(graph: &LightGraph, pos: Vec3) -> Option<u16> {
    let n = graph.num_nodes();
    if n == 0 {
        return None;
    }
    let mut best = 0u16;
    let mut best_d2 = f32::INFINITY;
    for i in 0..n {
        let dx = graph.pos_x[i] - pos.x;
        let dy = (graph.pos_y[i] - pos.y) * 2.5;
        let dz = graph.pos_z[i] - pos.z;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best = i as u16;
        }
    }
    Some(best)
}

/// Prefers the closest graph node with clear line-of-sight from `pos`, avoiding nodes behind walls.
fn nearest_visible_node(graph: &LightGraph, pos: Vec3, bvh: &Bvh, tris: &[Tri]) -> Option<u16> {
    let n = graph.num_nodes();
    if n == 0 {
        return None;
    }
    let eye = pos + Vec3::new(0.0, 0.5, 0.0);
    let mut best_vis: Option<(u16, f32)> = None;
    let mut best_any = 0u16;
    let mut best_any_d2 = f32::INFINITY;

    for i in 0..n {
        let p = node_pos(graph, i);
        let dx = p.x - pos.x;
        let dy = (p.y - pos.y) * 2.5;
        let dz = p.z - pos.z;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < best_any_d2 {
            best_any_d2 = d2;
            best_any = i as u16;
        }
        if best_vis.is_some_and(|(_, bd2)| d2 >= bd2) {
            continue;
        }
        let to_n = p - eye;
        let dist = to_n.len();
        let clear = dist < 0.2
            || raycast::raycast_bvh(bvh, tris, eye, to_n * (1.0 / dist), dist - 0.1).is_none();
        if clear {
            best_vis = Some((i as u16, d2));
        }
    }
    Some(best_vis.map_or(best_any, |(id, _)| id))
}

#[inline]
fn is_walkable_edge(graph: &LightGraph, u: u16, v: u16, edge_idx: usize) -> bool {
    if graph.edge_weight[edge_idx] <= 0.0 {
        return false;
    }
    let ui = usize::from(u);
    let vi = usize::from(v);
    let dy = graph.pos_y[vi] - graph.pos_y[ui];
    if !(-2.6..=1.6).contains(&dy) {
        return false;
    }
    let dx = graph.pos_x[vi] - graph.pos_x[ui];
    let dz = graph.pos_z[vi] - graph.pos_z[ui];
    let dh = (dx * dx + dz * dz).sqrt();
    dy <= 0.45 || dy / dh.max(0.5) <= 0.95
}

pub struct Companion {
    pub active: bool,
    pub entity_id: usize,
    pub walker: Walker,
    pub state: CompanionState,
    pub yaw: f32,
    eye_height: f32,
    moving_to_follow: bool,
    vision_timer: f32,
    can_see_player: bool,
    breadcrumbs: Vec<Vec3>,
    search_target: Option<Vec3>,
    look_around_rem: f32,
    look_base_yaw: f32,
    stuck_timer: f32,
    last_progress_pos: Vec3,
    door_try_cooldown: f32,
    want_open_door: bool,
    path_dirty: bool,
    investigate_cooldown: f32,
    rng_state: u32,
    nav: GraphNav,
    // Delayed imitation
    pending_jump_rem: Option<f32>,
    pending_fire: Option<(f32, ProjectileKind, Vec3)>,
    ready_fire: Option<(ProjectileKind, Vec3, Vec3)>,
    // Reusable scratch for solid entity collision (doors, platforms)
    solid_tris: Vec<Tri>,
    solid_spans: Vec<(usize, usize, usize)>,
}

impl Companion {
    pub fn new(entity_id: usize, walk_cfg: WalkConfig, eye_height: f32, spawn_pos: Vec3) -> Self {
        let mut cfg = walk_cfg;
        cfg.max_speed *= 0.94;
        cfg.sprint_speed *= 0.96;
        Self {
            active: true,
            entity_id,
            walker: Walker::new(cfg, spawn_pos),
            state: CompanionState::Follow,
            yaw: 0.0,
            eye_height,
            moving_to_follow: false,
            vision_timer: 0.0,
            can_see_player: false,
            breadcrumbs: Vec::with_capacity(MAX_BREADCRUMBS),
            search_target: None,
            look_around_rem: 0.0,
            look_base_yaw: 0.0,
            stuck_timer: 0.0,
            last_progress_pos: spawn_pos,
            door_try_cooldown: 0.0,
            want_open_door: false,
            path_dirty: false,
            investigate_cooldown: 0.0,
            rng_state: 0x9E37_79B9,
            nav: GraphNav::new(),
            pending_jump_rem: None,
            pending_fire: None,
            ready_fire: None,
            solid_tris: Vec::with_capacity(64),
            solid_spans: Vec::with_capacity(8),
        }
    }

    pub fn reset_at(&mut self, pos: Vec3, face_pos: Vec3) {
        self.active = true;
        self.walker = Walker::new(self.walker.cfg, pos);
        self.state = CompanionState::Follow;
        self.yaw = yaw_for_dir(face_pos - pos);
        self.moving_to_follow = false;
        self.vision_timer = 0.0;
        self.can_see_player = true;
        self.breadcrumbs.clear();
        self.search_target = None;
        self.look_around_rem = 0.0;
        self.stuck_timer = 0.0;
        self.last_progress_pos = pos;
        self.door_try_cooldown = 0.0;
        self.want_open_door = false;
        self.path_dirty = false;
        self.investigate_cooldown = 0.0;
        self.nav.reset();
        self.pending_jump_rem = None;
        self.pending_fire = None;
        self.ready_fire = None;
    }

    #[inline]
    pub fn eye_pos(&self) -> Vec3 {
        let off = (self.eye_height - self.walker.cfg.radius).max(0.4);
        self.walker.pos + Vec3::new(0.0, off, 0.0)
    }

    #[inline]
    pub fn forward_dir(&self) -> Vec3 {
        dir_from_yaw(self.yaw)
    }

    #[inline]
    pub fn transform(&self) -> Transform {
        let foot_y = self.walker.pos.y - self.walker.cfg.radius;
        Transform {
            pos: Vec3::new(self.walker.pos.x, foot_y, self.walker.pos.z),
            yaw: self.yaw,
            pitch: 0.0,
            scale: 1.0,
        }
    }

    /// Notifies the companion of a sound emitted at `pos` with open-air `radius`.
    pub fn hear_noise(&mut self, pos: Vec3, radius: f32, bvh: &Bvh, tris: &[Tri]) {
        if !self.active || self.can_see_player || radius <= 0.0 {
            return;
        }
        let eye = self.eye_pos();
        let to_noise = pos - eye;
        let dist = to_noise.len();
        if dist > radius {
            return;
        }
        let effective_radius = if dist > 0.2 {
            let dir = to_noise * (1.0 / dist);
            let occluded = raycast::raycast_bvh(bvh, tris, eye, dir, dist - 0.15).is_some();
            if occluded { radius * 0.75 } else { radius }
        } else {
            radius
        };
        if dist <= effective_radius {
            self.set_search_target(pos);
        }
    }

    /// Reacts to a projectile flying through the companion's field of view.
    pub fn observe_projectile(&mut self, pos: Vec3, vel: Vec3, bvh: &Bvh, tris: &[Tri]) {
        if !self.active || self.can_see_player || self.investigate_cooldown > 0.0 {
            return;
        }
        if !self.check_line_of_sight(pos, bvh, tris) {
            return;
        }
        let speed = vel.len();
        let target = if speed > 1e-3 && self.next_f32() < 0.55 {
            self.estimate_origin(pos, vel * (1.0 / speed), bvh, tris)
        } else {
            self.jitter_xz(pos, 1.2)
        };
        self.set_search_target(target);
        self.investigate_cooldown = 0.45;
    }

    /// Reacts to a projectile impact (by sight or sound), stochastically choosing between
    /// checking the impact site or backtracking along `-incoming_dir` to find the shooter.
    pub fn observe_impact(&mut self, pos: Vec3, incoming_dir: Vec3, bvh: &Bvh, tris: &[Tri]) {
        if !self.active || self.can_see_player {
            return;
        }
        let seen = self.check_line_of_sight(pos, bvh, tris);
        let heard = if seen {
            true
        } else {
            let eye = self.eye_pos();
            let to_imp = pos - eye;
            let dist = to_imp.len();
            if dist > 16.0 {
                false
            } else if dist > 0.2 {
                let occluded =
                    raycast::raycast_bvh(bvh, tris, eye, to_imp * (1.0 / dist), dist - 0.15)
                        .is_some();
                dist <= if occluded { 12.0 } else { 16.0 }
            } else {
                true
            }
        };
        if !heard {
            return;
        }

        let backtrack_prob = if seen { 0.55 } else { 0.35 };
        let target = if incoming_dir.len() > 0.5 && self.next_f32() < backtrack_prob {
            self.estimate_origin(pos, incoming_dir.normalize(), bvh, tris)
        } else {
            self.jitter_xz(pos, 1.0)
        };
        self.set_search_target(target);
        self.investigate_cooldown = 0.45;
    }

    fn set_search_target(&mut self, pos: Vec3) {
        self.state = CompanionState::Search;
        self.search_target = Some(pos);
        self.breadcrumbs.clear();
        self.nav.clear_path();
        self.path_dirty = true;
        self.look_around_rem = 0.0;
        self.stuck_timer = 0.0;
        self.last_progress_pos = self.walker.pos;
    }

    /// Traces backward along `-dir` to guess where a shot originated, with slight stochastic spread.
    fn estimate_origin(&mut self, pos: Vec3, dir: Vec3, bvh: &Bvh, tris: &[Tri]) -> Vec3 {
        let back = Vec3::new(-dir.x, -dir.y, -dir.z);
        let max_back = 14.0;
        let hit_dist = raycast::raycast_bvh(bvh, tris, pos + back * 0.15, back, max_back)
            .map_or(max_back, |(_, hit)| (hit.t - 0.8).max(1.0));
        let frac = 0.55 + 0.35 * self.next_f32();
        self.jitter_xz(pos + back * (hit_dist * frac), 1.4)
    }

    fn jitter_xz(&mut self, pos: Vec3, radius: f32) -> Vec3 {
        let angle = self.next_f32() * std::f32::consts::TAU;
        let r = self.next_f32().sqrt() * radius;
        Vec3::new(pos.x + angle.cos() * r, pos.y, pos.z + angle.sin() * r)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x >> 8) as f32 * (1.0 / ((1u32 << 24) as f32))
    }

    /// Queues a delayed jump imitation if the companion currently sees the player.
    pub fn observe_player_jump(&mut self) {
        if self.active && self.state == CompanionState::Follow && self.can_see_player {
            self.pending_jump_rem = Some(0.28);
        }
    }

    /// Queues a delayed weapon imitation if the companion currently sees the player.
    pub fn observe_player_fire(&mut self, kind: ProjectileKind, aim_target: Vec3) {
        if self.active && self.state == CompanionState::Follow && self.can_see_player {
            self.pending_fire = Some((0.32, kind, aim_target));
        }
    }

    /// Takes a ready-to-spawn imitated projectile `(kind, origin, dir)` if its delay elapsed.
    pub fn take_ready_fire(&mut self) -> Option<(ProjectileKind, Vec3, Vec3)> {
        self.ready_fire.take()
    }

    /// Returns `true` if the companion tried to open a blocking door this tick.
    pub fn take_door_request(&mut self) -> bool {
        std::mem::take(&mut self.want_open_door)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        dt: f32,
        player_body_pos: Vec3,
        player_eye_pos: Vec3,
        player_sprinting: bool,
        bvh: &Bvh,
        tris: &[Tri],
        entities: &EntityWorld,
        graph: Option<&LightGraph>,
    ) {
        if !self.active {
            return;
        }
        self.nav.tick_timers(dt);
        self.door_try_cooldown = (self.door_try_cooldown - dt).max(0.0);
        self.investigate_cooldown = (self.investigate_cooldown - dt).max(0.0);

        // 1) Periodic line-of-sight vision check + graph visited tracking.
        self.vision_timer -= dt;
        if self.vision_timer <= 0.0 {
            self.vision_timer = VISION_INTERVAL;
            if let Some(g) = graph {
                self.nav.mark_visited_near(g, self.walker.pos);
            }
            let prev_seen = self.can_see_player;
            self.can_see_player = self.check_line_of_sight(player_eye_pos, bvh, tris);
            if self.can_see_player {
                self.state = CompanionState::Follow;
                self.search_target = Some(player_body_pos);
                self.nav.clear_path();
                self.path_dirty = false;
                self.look_around_rem = 0.0;
                self.record_breadcrumb(player_body_pos);
            } else if prev_seen && self.state == CompanionState::Follow {
                self.state = CompanionState::Search;
                self.search_target = Some(player_body_pos);
                self.path_dirty = true;
                self.look_around_rem = 0.0;
                self.stuck_timer = 0.0;
                self.last_progress_pos = self.walker.pos;
            }
        }

        // 2) Delayed imitation timers.
        let mut jump_now = false;
        if let Some(rem) = self.pending_jump_rem.as_mut() {
            *rem -= dt;
            if *rem <= 0.0 {
                jump_now = true;
                self.pending_jump_rem = None;
            }
        }
        let mut fire_now = None;
        if let Some((rem, kind, target)) = self.pending_fire.as_mut() {
            *rem -= dt;
            if *rem <= 0.0 {
                fire_now = Some((*kind, *target));
                self.pending_fire = None;
            }
        }
        if let Some((kind, target)) = fire_now {
            let muzzle = self.eye_pos() + dir_from_yaw(self.yaw) * 0.45;
            let to_t = target - muzzle;
            let dir = if to_t.len() > 0.5 {
                to_t.normalize()
            } else {
                dir_from_yaw(self.yaw)
            };
            self.ready_fire = Some((kind, muzzle, dir));
        }

        // 3) Steering per state.
        let mut wish = Vec3::ZERO;
        let mut sprint = false;
        let mut desired_yaw = self.yaw;

        match self.state {
            CompanionState::Follow => {
                let to_p = Vec3::new(
                    player_body_pos.x - self.walker.pos.x,
                    0.0,
                    player_body_pos.z - self.walker.pos.z,
                );
                let dist = to_p.len();
                if dist > 1e-3 {
                    desired_yaw = yaw_for_dir(to_p);
                }
                if dist > FOLLOW_RESUME_DIST {
                    self.moving_to_follow = true;
                } else if dist < FOLLOW_STOP_DIST {
                    self.moving_to_follow = false;
                }
                if self.moving_to_follow && dist > 1e-3 {
                    wish = to_p * (1.0 / dist);
                    sprint = player_sprinting || dist > 6.5;
                }
            }
            CompanionState::Search => {
                if self.look_around_rem > 0.0 {
                    self.look_around_rem -= dt;
                    let phase = (LOOK_AROUND_DUR - self.look_around_rem) * 2.4;
                    desired_yaw = self.look_base_yaw + phase.sin() * 1.15;
                    if self.look_around_rem <= 0.0 {
                        self.breadcrumbs.clear();
                        self.search_target = None;
                        if let Some(g) = graph
                            && self.nav.plan_patrol(g, self.walker.pos, bvh, tris)
                        {
                            self.state = CompanionState::Patrol;
                            self.stuck_timer = 0.0;
                            self.last_progress_pos = self.walker.pos;
                        } else {
                            self.state = CompanionState::Idle;
                        }
                    }
                } else {
                    if self.path_dirty {
                        self.path_dirty = false;
                        if self.breadcrumbs.is_empty()
                            && let (Some(g), Some(target)) = (graph, self.search_target)
                        {
                            self.nav.plan_path(g, self.walker.pos, target, bvh, tris);
                        }
                    }
                    let (goal, via_graph) = if let Some(&crumb) = self.breadcrumbs.first() {
                        (Some(crumb), false)
                    } else if let Some(wp) = graph.and_then(|g| self.nav.next_waypoint(g)) {
                        (Some(wp), true)
                    } else {
                        (self.search_target, false)
                    };
                    if let Some(goal) = goal {
                        let to_g =
                            Vec3::new(goal.x - self.walker.pos.x, 0.0, goal.z - self.walker.pos.z);
                        let dist = to_g.len();
                        let reach = if via_graph { 1.0 } else { 0.85 };
                        if dist < reach {
                            if !self.breadcrumbs.is_empty() {
                                self.breadcrumbs.remove(0);
                                if self.breadcrumbs.is_empty() {
                                    self.path_dirty = true;
                                }
                            } else if via_graph {
                                self.nav.advance_waypoint();
                            } else {
                                self.search_target = None;
                                self.look_around_rem = LOOK_AROUND_DUR;
                                self.look_base_yaw = self.yaw;
                            }
                        } else {
                            wish = to_g * (1.0 / dist);
                            desired_yaw = yaw_for_dir(to_g);
                            sprint = dist > 4.5 || via_graph;

                            self.stuck_timer += dt;
                            if self.stuck_timer >= 1.1 {
                                let moved = (self.walker.pos - self.last_progress_pos).len();
                                self.last_progress_pos = self.walker.pos;
                                self.stuck_timer = 0.0;
                                if moved < 0.25 {
                                    if self.door_try_cooldown <= 0.0 {
                                        self.want_open_door = true;
                                        self.door_try_cooldown = 2.5;
                                    } else if via_graph {
                                        self.nav.block_current_edge(15.0);
                                        self.nav.clear_path();
                                        self.path_dirty = true;
                                    } else {
                                        self.breadcrumbs.clear();
                                        self.search_target = None;
                                        self.look_around_rem = LOOK_AROUND_DUR * 0.6;
                                        self.look_base_yaw = self.yaw;
                                    }
                                }
                            }
                        }
                    } else {
                        self.look_around_rem = LOOK_AROUND_DUR;
                        self.look_base_yaw = self.yaw;
                    }
                }
            }
            CompanionState::Patrol => {
                if self.look_around_rem > 0.0 {
                    self.look_around_rem -= dt;
                    let phase = (LOOK_AROUND_DUR * 0.55 - self.look_around_rem) * 2.4;
                    desired_yaw = self.look_base_yaw + phase.sin() * 1.15;
                    if self.look_around_rem <= 0.0 {
                        if let Some(g) = graph
                            && self.nav.plan_patrol(g, self.walker.pos, bvh, tris)
                        {
                            self.stuck_timer = 0.0;
                            self.last_progress_pos = self.walker.pos;
                        } else {
                            self.state = CompanionState::Idle;
                        }
                    }
                } else if let Some(g) = graph {
                    if let Some(wp) = self.nav.next_waypoint(g) {
                        let to_g =
                            Vec3::new(wp.x - self.walker.pos.x, 0.0, wp.z - self.walker.pos.z);
                        let dist = to_g.len();
                        if dist < 1.0 {
                            self.nav.advance_waypoint();
                            if self.nav.next_waypoint(g).is_none() {
                                self.look_around_rem = LOOK_AROUND_DUR * 0.55;
                                self.look_base_yaw = self.yaw;
                            }
                        } else {
                            wish = to_g * (1.0 / dist);
                            desired_yaw = yaw_for_dir(to_g);

                            self.stuck_timer += dt;
                            if self.stuck_timer >= 1.1 {
                                let moved = (self.walker.pos - self.last_progress_pos).len();
                                self.last_progress_pos = self.walker.pos;
                                self.stuck_timer = 0.0;
                                if moved < 0.25 {
                                    if self.door_try_cooldown <= 0.0 {
                                        self.want_open_door = true;
                                        self.door_try_cooldown = 2.5;
                                    } else {
                                        self.nav.block_current_edge(15.0);
                                        if !self.nav.plan_patrol(g, self.walker.pos, bvh, tris) {
                                            self.look_around_rem = LOOK_AROUND_DUR * 0.55;
                                            self.look_base_yaw = self.yaw;
                                        }
                                    }
                                }
                            }
                        }
                    } else if !self.nav.plan_patrol(g, self.walker.pos, bvh, tris) {
                        self.state = CompanionState::Idle;
                    }
                } else {
                    self.state = CompanionState::Idle;
                }
            }
            CompanionState::Idle => {
                if let Some(g) = graph
                    && g.num_nodes() > 1
                    && self.nav.plan_patrol(g, self.walker.pos, bvh, tris)
                {
                    self.state = CompanionState::Patrol;
                    self.stuck_timer = 0.0;
                    self.last_progress_pos = self.walker.pos;
                }
            }
        }

        // Soft separation so the companion never stands inside the player.
        let away = Vec3::new(
            self.walker.pos.x - player_body_pos.x,
            0.0,
            self.walker.pos.z - player_body_pos.z,
        );
        let away_len = away.len();
        let min_sep = self.walker.cfg.radius * 2.2;
        if away_len > 1e-4 && away_len < min_sep {
            let push = away * (1.0 / away_len);
            wish = wish + push * ((min_sep - away_len) / min_sep);
            let wl = wish.len();
            if wl > 1.0 {
                wish = wish * (1.0 / wl);
            }
        }

        // Wall-slide nudge: if pushing into a wall contact, steer along its tangent.
        let wl = wish.len();
        if wl > 1e-4 {
            for c in &self.walker.contacts {
                if c.normal.y > self.walker.cfg.walkable_normal_y {
                    continue;
                }
                let nh = Vec3::new(c.normal.x, 0.0, c.normal.z);
                let nh_len = nh.len();
                if nh_len < 1e-4 {
                    continue;
                }
                let n = nh * (1.0 / nh_len);
                let into = wish.dot(n);
                if into < -0.15 {
                    let slide = wish - n * into + n * 0.20;
                    let sl = slide.len();
                    if sl > 1e-4 {
                        wish = slide * (1.0 / sl);
                    }
                    break;
                }
            }
        }

        self.yaw = turn_toward(self.yaw, desired_yaw, 6.5 * dt);
        self.walker.sprinting = sprint;

        entities.emit_solid_tris_near(
            self.walker.pos,
            self.walker.cfg.radius + 2.0,
            &mut self.solid_tris,
            &mut self.solid_spans,
        );
        self.walker
            .tick_bvh_with_extra(tris, bvh, &self.solid_tris, dt, wish, jump_now);
    }

    fn record_breadcrumb(&mut self, pos: Vec3) {
        if let Some(&last) = self.breadcrumbs.last()
            && (pos - last).len() < BREADCRUMB_SPACING
        {
            return;
        }
        if self.breadcrumbs.len() >= MAX_BREADCRUMBS {
            self.breadcrumbs.remove(0);
        }
        self.breadcrumbs.push(pos);
    }

    fn check_line_of_sight(&self, player_eye: Vec3, bvh: &Bvh, tris: &[Tri]) -> bool {
        let eye = self.eye_pos();
        let to_p = player_eye - eye;
        let dist = to_p.len();
        if dist > VISION_RANGE {
            return false;
        }
        if dist < 1e-3 {
            return true;
        }
        let dir = to_p * (1.0 / dist);
        if dist > 2.2 {
            let fwd = dir_from_yaw(self.yaw);
            let flat = Vec3::new(dir.x, 0.0, dir.z);
            let fl = flat.len();
            if fl > 1e-4 && fwd.dot(flat * (1.0 / fl)) < VISION_COS_HALF_FOV {
                return false;
            }
        }
        raycast::raycast_bvh(bvh, tris, eye, dir, dist - 0.15).is_none()
    }
}

/// Builds a simple readable bot mesh (feet at `y = 0`, facing local `-Z` with an unlit visor).
pub fn build_companion_mesh() -> DynamicMesh {
    let mut tris = Vec::with_capacity(36);
    push_box(
        &mut tris,
        Vec3::new(0.0, 0.55, 0.0),
        Vec3::new(0.24, 0.55, 0.18),
        [68, 170, 192],
        MaterialFlags::NONE,
    );
    push_box(
        &mut tris,
        Vec3::new(0.0, 1.28, 0.0),
        Vec3::new(0.17, 0.17, 0.17),
        [205, 214, 224],
        MaterialFlags::NONE,
    );
    // Bright front visor on -Z so look direction is unmistakable.
    push_box(
        &mut tris,
        Vec3::new(0.0, 1.30, -0.165),
        Vec3::new(0.13, 0.045, 0.025),
        [255, 200, 70],
        MaterialFlags::UNLIT,
    );
    DynamicMesh::from_tris(tris)
}

/// Spawns the companion entity in `entities` (feet-grounded, non-solid, casting shadow).
pub fn spawn_companion_entity(entities: &mut EntityWorld, pos: Vec3) -> usize {
    let mesh_id = entities.add_mesh(build_companion_mesh());
    entities.spawn(Entity::new(
        mesh_id,
        Transform::from_pos(pos),
        EntityMotion::Static,
        false,
    ))
}

fn push_box(out: &mut Vec<Tri>, center: Vec3, half: Vec3, color: [u8; 3], flags: MaterialFlags) {
    let mesh = DynamicMesh::box_mesh(half, color);
    for mut t in mesh.tris {
        t.p0 = t.p0 + center;
        t.p1 = t.p1 + center;
        t.p2 = t.p2 + center;
        t.mat_flags = flags;
        out.push(t);
    }
}

/// Returns the `Transform::yaw` that rotates local `-Z` toward `dir` in XZ.
#[inline]
fn yaw_for_dir(dir: Vec3) -> f32 {
    let probe_x = Vec3::new(0.0, 0.0, -1.0).rotate_y(1.0).x;
    if probe_x > 0.0 {
        dir.x.atan2(-dir.z)
    } else {
        (-dir.x).atan2(-dir.z)
    }
}

#[inline]
fn dir_from_yaw(yaw: f32) -> Vec3 {
    Vec3::new(0.0, 0.0, -1.0).rotate_y(yaw)
}

#[inline]
fn turn_toward(current: f32, target: f32, max_delta: f32) -> f32 {
    let mut diff = (target - current) % std::f32::consts::TAU;
    if diff > std::f32::consts::PI {
        diff -= std::f32::consts::TAU;
    } else if diff < -std::f32::consts::PI {
        diff += std::f32::consts::TAU;
    }
    current + diff.clamp(-max_delta, max_delta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::build_demo_room;

    const DT: f32 = 1.0 / 120.0;

    #[test]
    fn idle_companion_investigates_noise() {
        let tris = build_demo_room();
        let bvh = raycast::build_scene_bvh(&tris);
        let entities = EntityWorld::new();
        let cfg = WalkConfig::default();
        let mut comp = Companion::new(0, cfg, 1.5, Vec3::new(-3.0, cfg.radius, 3.0));
        comp.state = CompanionState::Idle;
        comp.can_see_player = false;
        comp.vision_timer = 10.0; // freeze vision so only hearing drives it

        let noise_pos = Vec3::new(3.0, 1.0, 3.0);
        comp.hear_noise(noise_pos, 12.0, &bvh, &tris);
        assert_eq!(comp.state, CompanionState::Search);

        let start_x = comp.walker.pos.x;
        for _ in 0..120 {
            comp.tick(
                DT,
                Vec3::new(0.0, cfg.radius, -8.0),
                Vec3::new(0.0, 1.5, -8.0),
                false,
                &bvh,
                &tris,
                &entities,
                None,
            );
        }
        assert!(
            comp.walker.pos.x > start_x + 1.0,
            "did not move toward noise: {} -> {}",
            start_x,
            comp.walker.pos.x
        );
    }

    #[test]
    fn follow_companion_imitates_jump_after_delay() {
        let tris = build_demo_room();
        let bvh = raycast::build_scene_bvh(&tris);
        let entities = EntityWorld::new();
        let cfg = WalkConfig::default();
        let mut comp = Companion::new(0, cfg, 1.5, Vec3::new(0.0, cfg.radius, 3.0));
        // Ground the companion first.
        for _ in 0..15 {
            comp.tick(
                DT,
                Vec3::new(0.0, cfg.radius, 0.0),
                Vec3::new(0.0, 1.5, 0.0),
                false,
                &bvh,
                &tris,
                &entities,
                None,
            );
        }
        assert!(comp.walker.grounded);
        comp.observe_player_jump();

        let mut jumped = false;
        for _ in 0..60 {
            comp.tick(
                DT,
                Vec3::new(0.0, cfg.radius, 0.0),
                Vec3::new(0.0, 1.5, 0.0),
                false,
                &bvh,
                &tris,
                &entities,
                None,
            );
            if comp.walker.just_jumped {
                jumped = true;
                break;
            }
        }
        assert!(jumped, "companion did not imitate jump");
    }

    #[test]
    fn patrol_navigates_light_graph_when_player_hidden() {
        use sliver_baker::graph::GraphBuilder;

        let tris = build_demo_room();
        let bvh = raycast::build_scene_bvh(&tris);
        let entities = EntityWorld::new();
        let cfg = WalkConfig::default();

        let mut gb = GraphBuilder::new();
        let n0 = gb.add_node([-3.0, 1.0, 3.0]);
        let n1 = gb.add_node([0.0, 1.0, 3.0]);
        let n2 = gb.add_node([3.0, 1.0, 3.0]);
        gb.add_undirected_edge(n0, n1, 1.0);
        gb.add_undirected_edge(n1, n2, 1.0);
        let graph = gb.build();

        let mut comp = Companion::new(0, cfg, 1.5, Vec3::new(-3.0, cfg.radius, 3.0));
        comp.state = CompanionState::Idle;
        comp.can_see_player = false;
        comp.vision_timer = 10.0;

        let start_x = comp.walker.pos.x;
        for _ in 0..180 {
            comp.tick(
                DT,
                Vec3::new(0.0, cfg.radius, -50.0),
                Vec3::new(0.0, 1.5, -50.0),
                false,
                &bvh,
                &tris,
                &entities,
                Some(&graph),
            );
        }
        assert_eq!(comp.state, CompanionState::Patrol);
        assert!(
            comp.walker.pos.x > start_x + 1.5,
            "did not patrol along graph: {} -> {}",
            start_x,
            comp.walker.pos.x
        );
    }
}
