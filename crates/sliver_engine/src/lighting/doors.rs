//! Part of the lighting runtime (see `mod.rs`).

use super::*;

/// Lightweight copyable door AABB passed into parallel luxel shadow passes.
#[derive(Clone, Copy)]
pub(super) struct DoorOccluder {
    pub(super) min: Vec3,
    pub(super) max: Vec3,
}

/// Pre-lit static luxel crossing a single door's sweep volume (1D O(log N) band update).
#[derive(Clone, Copy)]
pub(super) struct DoorLuxel1D {
    pub(super) lm_idx: u32,
    pub(super) base_rgb: [f32; 3],
    pub(super) hit_h: f32,
    pub(super) cur_vis: f32,
}

/// Sorted 1D luxel stream for one `(point_light, door_valve)` pair.
pub(super) struct DoorLuxelStream {
    pub(super) valve_idx: usize,
    pub(super) last_open_t: f32,
    pub(super) luxels: Vec<DoorLuxel1D>,
}

/// Sweep volume passed into static point-light luxel baking to classify single- vs multi-door rays.
#[derive(Clone, Copy)]
pub(super) struct DoorSweepProbe {
    pub(super) valve_idx: usize,
    pub(super) min: Vec3,
    pub(super) max: Vec3,
    pub(super) open_dir: Vec3,
}

/// Pre-lit static luxel whose ray from a point light crosses a moving door's sweep volume.
#[derive(Clone, Copy)]
pub(super) struct DoorLuxel {
    pub(super) lm_idx: u32,
    pub(super) pos: Vec3,
    pub(super) base_rgb: [f32; 3],
    pub(super) cur_vis: f32,
}

/// Dynamic light valve binding one `EntityMotion::Door` to the `LightGraph` edges crossing its jamb.
pub(super) struct DoorValve {
    pub(super) entity_idx: usize,
    pub(super) local_min: Vec3,
    pub(super) local_max: Vec3,
    pub(super) closed_min: Vec3,
    pub(super) closed_max: Vec3,
    pub(super) jamb_min: Vec3,
    pub(super) jamb_max: Vec3,
    pub(super) seal_pad: Vec3,
    pub(super) sweep_min: Vec3,
    pub(super) sweep_max: Vec3,
    pub(super) cur_min: Vec3,
    pub(super) cur_max: Vec3,
    pub(super) open_dir: Vec3,
    pub(super) open_travel: f32,
    pub(super) base_min: f32,
    pub(super) base_max: f32,
    pub(super) seal_along: f32,
    pub(super) open_t: f32,
    pub(super) dirty_gi: bool,
    pub(super) albedo: [f32; 3],
    pub(super) edges: Vec<u32>,
    pub(super) near_nodes: Vec<u16>,
}

impl SceneLighting {
    /// Maps every `EntityMotion::Door` in `entities` to the `LightGraph` edges crossing its closed doorway.
    pub fn bind_doors(&mut self, entities: &EntityWorld) {
        self.door_epoch = self.door_epoch.wrapping_add(1);
        self.gi.door_valves.clear();
        self.gi.edge_valve.fill(1.0);
        self.gi.node_near_door.fill(0);
        self.gi.reach_dirty = true;
        let n = self.graph.num_nodes();
        if n == 0 {
            return;
        }

        for (eid, ent) in entities.entities.iter().enumerate() {
            let EntityMotion::Door {
                closed_pos,
                open_pos,
                open_t,
                ..
            } = ent.motion
            else {
                continue;
            };
            let Some(mesh) = entities.meshes.get(ent.mesh_id) else {
                continue;
            };
            if mesh.tris.is_empty() {
                continue;
            }

            let (mut lmin, mut lmax) = (
                Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
                Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
            );
            let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
            for tri in &mesh.tris {
                for p in [tri.p0, tri.p1, tri.p2] {
                    lmin = Vec3::new(lmin.x.min(p.x), lmin.y.min(p.y), lmin.z.min(p.z));
                    lmax = Vec3::new(lmax.x.max(p.x), lmax.y.max(p.y), lmax.z.max(p.z));
                }
                sr += f32::from(tri.color[0]) * (1.0 / 255.0);
                sg += f32::from(tri.color[1]) * (1.0 / 255.0);
                sb += f32::from(tri.color[2]) * (1.0 / 255.0);
            }
            let inv_t = 1.0 / mesh.tris.len() as f32;
            let pad = Vec3::new(0.10, 0.04, 0.10);
            let jamb_min = closed_pos + lmin;
            let jamb_max = closed_pos + lmax;
            let closed_min = jamb_min - pad;
            let closed_max = jamb_max + pad;
            let jamb_size = jamb_max - jamb_min;
            let seal_pad = Vec3::new(
                if jamb_size.x <= jamb_size.y && jamb_size.x <= jamb_size.z {
                    0.0
                } else {
                    0.10
                },
                if jamb_size.y <= jamb_size.x && jamb_size.y <= jamb_size.z {
                    0.0
                } else {
                    0.04
                },
                if jamb_size.z <= jamb_size.x && jamb_size.z <= jamb_size.y {
                    0.0
                } else {
                    0.10
                },
            );
            let open_min = open_pos + lmin;
            let open_max = open_pos + lmax;
            let open_delta = open_pos - closed_pos;
            let open_travel = open_delta.len();
            let open_dir = if open_travel > 1e-4 {
                open_delta * (1.0 / open_travel)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let sweep_min = Vec3::new(
                jamb_min.x.min(open_min.x),
                jamb_min.y.min(open_min.y),
                jamb_min.z.min(open_min.z),
            ) - seal_pad;
            let sweep_max = Vec3::new(
                jamb_max.x.max(open_max.x),
                jamb_max.y.max(open_max.y),
                jamb_max.z.max(open_max.z),
            ) + seal_pad;
            let (base_min, base_max) = aabb_proj_range(jamb_min, jamb_max, open_dir);
            let seal_along = seal_pad.x * open_dir.x.abs()
                + seal_pad.y * open_dir.y.abs()
                + seal_pad.z * open_dir.z.abs();

            let mut edges = Vec::new();
            let mut near_nodes = Vec::new();
            for u in 0..n {
                let pu = Vec3::new(
                    self.graph.pos_x[u],
                    self.graph.pos_y[u],
                    self.graph.pos_z[u],
                );
                let near_r = self.graph.radius[u].max(6.0);
                if point_aabb_dist_sq(pu, closed_min, closed_max) <= near_r * near_r {
                    self.gi.node_near_door[u] = 1;
                    near_nodes.push(u as u16);
                }
                for edge_idx in self.graph.edge_range(u as u16) {
                    let v = usize::from(self.graph.edge_dst[edge_idx]);
                    let pv = Vec3::new(
                        self.graph.pos_x[v],
                        self.graph.pos_y[v],
                        self.graph.pos_z[v],
                    );
                    if segment_intersects_aabb(pu, pv, closed_min, closed_max) {
                        edges.push(edge_idx as u32);
                    }
                }
            }

            let smooth = open_t * open_t * (3.0 - 2.0 * open_t);
            let cur_pos = closed_pos + (open_pos - closed_pos) * smooth;
            for &ei in &edges {
                self.gi.edge_valve[ei as usize] *= smooth;
            }
            self.gi.door_valves.push(DoorValve {
                entity_idx: eid,
                local_min: lmin,
                local_max: lmax,
                closed_min,
                closed_max,
                jamb_min,
                jamb_max,
                seal_pad,
                sweep_min,
                sweep_max,
                cur_min: cur_pos + lmin,
                cur_max: cur_pos + lmax,
                open_dir,
                open_travel,
                base_min,
                base_max,
                seal_along,
                open_t,
                dirty_gi: false,
                albedo: [sr * inv_t, sg * inv_t, sb * inv_t],
                edges,
                near_nodes,
            });
        }
    }
}

impl SceneLighting {
    /// Updates `LightGraph` edge transmission and live door AABBs when any door moves (zero alloc).
    pub fn sync_door_valves(&mut self, entities: &EntityWorld) {
        let mut any_changed = false;
        for valve in &mut self.gi.door_valves {
            let Some(ent) = entities.entities.get(valve.entity_idx) else {
                continue;
            };
            if let EntityMotion::Door {
                closed_pos,
                open_pos,
                open_t,
                ..
            } = ent.motion
                && (open_t - valve.open_t).abs() > 1e-4
            {
                valve.open_t = open_t;
                let smooth = open_t * open_t * (3.0 - 2.0 * open_t);
                let cur_pos = closed_pos + (open_pos - closed_pos) * smooth;
                valve.cur_min = cur_pos + valve.local_min;
                valve.cur_max = cur_pos + valve.local_max;
                valve.dirty_gi = true;
                any_changed = true;
            }
        }
        if !any_changed {
            return;
        }
        self.gi.door_dirty = true;
        self.gi.door_lm_dirty = true;
        self.gi.reach_dirty = true;
        self.dyn_gi_epoch = self.dyn_gi_epoch.wrapping_add(1);
        for valve in &self.gi.door_valves {
            for &ei in &valve.edges {
                self.gi.edge_valve[ei as usize] = 1.0;
            }
        }
        for valve in &self.gi.door_valves {
            let t = valve.open_t;
            let smooth = t * t * (3.0 - 2.0 * t);
            for &ei in &valve.edges {
                self.gi.edge_valve[ei as usize] *= smooth;
            }
        }
    }
}

/// Continuous doorway transmission `[0.0, 1.0]` for `node -> vertex` bindings crossing a moving door leaf.
#[inline]
pub(super) fn door_valves_segment_trans(valves: &[DoorValve], a: Vec3, b: Vec3) -> f32 {
    let mut trans = 1.0f32;
    for v in valves {
        if v.open_t >= 0.99 {
            continue;
        }
        if v.open_t <= 1e-3 {
            if segment_enters_aabb(a, b, v.cur_min, v.cur_max) {
                return 0.0;
            }
            continue;
        }
        let open_gate = smoothstep01(v.open_t / 0.12);
        if let Some(t_mid) = segment_slab_mid(a, b, v.cur_min, v.cur_max) {
            let hit_p = a + (b - a) * t_mid;
            let edge_min = (if v.open_dir.x >= 0.0 {
                v.cur_min.x
            } else {
                v.cur_max.x
            }) * v.open_dir.x
                + (if v.open_dir.y >= 0.0 {
                    v.cur_min.y
                } else {
                    v.cur_max.y
                }) * v.open_dir.y
                + (if v.open_dir.z >= 0.0 {
                    v.cur_min.z
                } else {
                    v.cur_max.z
                }) * v.open_dir.z;
            let depth = (hit_p.dot(v.open_dir) - edge_min).max(0.0);
            let feather = (0.35f32).min(v.open_travel * 0.35).max(0.10);
            trans *= smoothstep01(1.0 - depth / feather) * open_gate;
        } else if open_gate < 1.0 && segment_enters_aabb(a, b, v.jamb_min, v.jamb_max) {
            trans *= open_gate;
        }
        if trans <= 1e-4 {
            return 0.0;
        }
    }
    trans
}

/// Continuous cone-aperture transmission `[0.0, 1.0]` across a moving doorway (`0.0` when closed).
#[inline]
pub(super) fn door_ray_pass(
    valve: &DoorValve,
    hit_p: Vec3,
    hit_dist: f32,
    cone_spread: f32,
) -> f32 {
    if valve.open_t <= 1e-3 {
        return 0.0;
    }
    if valve.open_t >= 0.995 {
        return 1.0;
    }
    let disp = smoothstep01(valve.open_t) * valve.open_travel;
    let lead = valve.base_min + disp;
    let door_top = (valve.base_min + valve.open_travel).min(valve.base_max);
    let hit_h = hit_p.dot(valve.open_dir);
    let cone_r = (hit_dist * cone_spread).clamp(0.32, 1.15);
    let lo = (hit_h - cone_r).max(valve.base_min);
    let hi = (hit_h + cone_r).min(door_top);
    if lo >= hi - 1e-4 {
        return 0.0;
    }
    ((lead.clamp(lo, hi) - lo) / (hi - lo)).clamp(0.0, 1.0)
}

#[inline]
pub(super) fn door_valves_block_segment(valves: &[DoorValve], a: Vec3, b: Vec3) -> bool {
    valves
        .iter()
        .any(|v| v.open_t < 0.98 && segment_intersects_aabb(a, b, v.cur_min, v.cur_max))
}

/// Checks static BVH line of sight from `pl_pos` to 5 inset points across a door's opening.
pub(super) fn light_sees_door_jamb(bvh: &Bvh, pl_pos: Vec3, valve: &DoorValve) -> bool {
    let center = (valve.jamb_min + valve.jamb_max) * 0.5;
    let half = (valve.jamb_max - valve.jamb_min) * 0.5;
    let orig = [pl_pos.x, pl_pos.y, pl_pos.z];
    let hy = half.y * 0.55;
    let lat = if half.x >= half.z {
        Vec3::new(half.x * 0.55, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, half.z * 0.55)
    };
    let probes = [
        center,
        center + lat + Vec3::new(0.0, hy, 0.0),
        center - lat + Vec3::new(0.0, hy, 0.0),
        center + lat - Vec3::new(0.0, hy, 0.0),
        center - lat - Vec3::new(0.0, hy, 0.0),
    ];
    probes
        .into_iter()
        .any(|p| bvh.has_line_of_sight(orig, [p.x, p.y, p.z]))
}

/// Returns `true` if `pl` reaches `valve`'s doorway with visible brightness and static LOS.
pub(super) fn door_relevance_for_light(
    bvh: &Bvh,
    pl: &DynamicPointLight,
    valve: &DoorValve,
) -> bool {
    const MIN_DOOR_EFF: f32 = 0.015;
    if pl.range <= 0.0 || pl.intensity <= 1e-4 {
        return false;
    }
    let d2 = point_aabb_dist_sq(pl.pos, valve.closed_min, valve.closed_max);
    let max_d = pl.range * 0.94;
    if d2 >= max_d * max_d {
        return false;
    }
    let dist = d2.sqrt();
    let lin = (1.0 - dist / pl.range).clamp(0.0, 1.0);
    let max_c = pl.color[0].max(pl.color[1]).max(pl.color[2]);
    let eff = pl.intensity * (lin * lin) * max_c;
    eff >= MIN_DOOR_EFF && light_sees_door_jamb(bvh, pl.pos, valve)
}

/// Exact per-frame hash of `open_t` for zero-cost `DoorLuxel` streaming updates.
pub(super) fn compute_door_lm_hash(affected: &[usize], valves: &[DoorValve]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &v_idx in affected {
        let Some(valve) = valves.get(v_idx) else {
            continue;
        };
        let token = ((valve.entity_idx as u64) << 32) | u64::from(valve.open_t.to_bits());
        hash ^= token;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Coarse 10-step hash of `open_t` for throttling point-light `Hybrid` GI bounce resampling.
pub(super) fn compute_door_gi_hash(affected: &[usize], valves: &[DoorValve]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &v_idx in affected {
        let Some(valve) = valves.get(v_idx) else {
            continue;
        };
        let q = if valve.open_t <= 0.005 {
            0u8
        } else if valve.open_t >= 0.995 {
            10u8
        } else {
            (smoothstep01(valve.open_t) * 10.0).round() as u8
        };
        let token = ((valve.entity_idx as u64) << 8) | u64::from(q);
        hash ^= token;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub(super) fn collect_affected_door_occluders(
    affected: &[usize],
    valves: &[DoorValve],
) -> Vec<DoorOccluder> {
    let mut out = Vec::new();
    for &v_idx in affected {
        if let Some(v) = valves.get(v_idx)
            && v.open_t < 0.995
        {
            out.push(DoorOccluder {
                min: v.cur_min,
                max: v.cur_max,
            });
        }
    }
    out
}

/// Exact 1D transmission `[0.0, 1.0]` for a pre-projected `DoorLuxel1D` along `v.open_dir`.
#[inline]
pub(super) fn eval_door_luxel_1d(v: &DoorValve, hit_h: f32) -> f32 {
    if v.open_t >= 0.995 {
        return 1.0;
    }
    if v.open_t <= 0.005 {
        return if hit_h >= v.base_min - v.seal_along && hit_h <= v.base_max + v.seal_along {
            0.0
        } else {
            1.0
        };
    }
    let disp = smoothstep01(v.open_t) * v.open_travel;
    let lead = v.base_min + disp;
    let trail = v.base_max + disp;
    let open_gate = smoothstep01(v.open_t / 0.08);
    if hit_h >= lead && hit_h <= trail {
        let depth = hit_h - lead;
        let feather = (0.24f32).min(v.open_travel * 0.35).max(0.08);
        smoothstep01(1.0 - depth / feather) * open_gate
    } else if hit_h < lead && hit_h >= v.base_min - v.seal_along {
        open_gate
    } else {
        1.0
    }
}

/// Returns the narrow slice `[lo, hi)` of sorted `luxels` whose 1D visibility can change between
/// `prev_t` and `valve.open_t`.
#[inline]
pub(super) fn door_stream_active_range(
    luxels: &[DoorLuxel1D],
    valve: &DoorValve,
    prev_t: f32,
) -> (usize, usize) {
    let cur_t = valve.open_t;
    let prev_disp = smoothstep01(prev_t) * valve.open_travel;
    let cur_disp = smoothstep01(cur_t) * valve.open_travel;
    let max_h = luxels.last().map_or(f32::NEG_INFINITY, |l| l.hit_h);
    let min_trail = (valve.base_max + prev_disp).min(valve.base_max + cur_disp);
    if prev_t < 0.995 && cur_t < 0.995 && max_h <= min_trail {
        let feather = (0.24f32).min(valve.open_travel * 0.35).max(0.08);
        let prev_lead = valve.base_min + prev_disp;
        let cur_lead = valve.base_min + cur_disp;
        let h_hi = prev_lead.max(cur_lead) + feather + 1e-3;
        let hi = luxels.partition_point(|l| l.hit_h <= h_hi);
        let lo = if prev_t >= 0.08 && cur_t >= 0.08 {
            let h_lo = prev_lead.min(cur_lead) - 1e-3;
            luxels.partition_point(|l| l.hit_h < h_lo)
        } else {
            0
        };
        (lo, hi)
    } else {
        (0, luxels.len())
    }
}

/// Continuous door transmission `[0.0, 1.0]` for a pre-lit `DoorLuxel`, with soft penumbra
/// along the moving leaf's leading edge and zero leakage when closed.
#[inline]
pub(super) fn door_valves_luxel_vis(
    affected: &[usize],
    valves: &[DoorValve],
    a: Vec3,
    b: Vec3,
) -> f32 {
    let mut vis = 1.0f32;
    for &vi in affected {
        let Some(v) = valves.get(vi) else {
            continue;
        };
        if v.open_t >= 0.995 {
            continue;
        }
        let closed_min = v.jamb_min - v.seal_pad;
        let closed_max = v.jamb_max + v.seal_pad;
        if v.open_t <= 0.005 {
            if segment_slab_mid(a, b, closed_min, closed_max).is_some() {
                return 0.0;
            }
            continue;
        }
        let lat_pad = Vec3::new(
            if v.open_dir.x.abs() < 0.5 {
                v.seal_pad.x
            } else {
                0.0
            },
            if v.open_dir.y.abs() < 0.5 {
                v.seal_pad.y
            } else {
                0.0
            },
            if v.open_dir.z.abs() < 0.5 {
                v.seal_pad.z
            } else {
                0.0
            },
        );
        let cur_min = v.cur_min - lat_pad;
        let cur_max = v.cur_max + lat_pad;
        let open_gate = smoothstep01(v.open_t / 0.08);
        if let Some(t_mid) = segment_slab_mid(a, b, cur_min, cur_max) {
            let hit_p = a + (b - a) * t_mid;
            let edge_min = (if v.open_dir.x >= 0.0 {
                cur_min.x
            } else {
                cur_max.x
            }) * v.open_dir.x
                + (if v.open_dir.y >= 0.0 {
                    cur_min.y
                } else {
                    cur_max.y
                }) * v.open_dir.y
                + (if v.open_dir.z >= 0.0 {
                    cur_min.z
                } else {
                    cur_max.z
                }) * v.open_dir.z;
            let depth = (hit_p.dot(v.open_dir) - edge_min).max(0.0);
            let feather = (0.24f32).min(v.open_travel * 0.35).max(0.08);
            vis *= smoothstep01(1.0 - depth / feather) * open_gate;
        } else if open_gate < 1.0 && segment_slab_mid(a, b, closed_min, closed_max).is_some() {
            vis *= open_gate;
        }
        if vis <= 1e-4 {
            return 0.0;
        }
    }
    vis
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sync_cached_point_light_doors(
    pl_pos: Vec3,
    c: &mut CachedPointLight,
    valves: &[DoorValve],
    static_luxels: &[u32],
    lm_point_accum: &mut [[f32; 3]],
    lm_point_flags: &mut [u8],
    lm_point_dirty: &mut Vec<u32>,
    lm_luxels: &mut [u32],
    new_lm_hash: u64,
) {
    for stream in &mut c.door_streams {
        let Some(valve) = valves.get(stream.valve_idx) else {
            continue;
        };
        if (valve.open_t - stream.last_open_t).abs() <= 1e-6 {
            continue;
        }
        let (lo, hi) = if c.baking {
            (0, stream.luxels.len())
        } else {
            door_stream_active_range(&stream.luxels, valve, stream.last_open_t)
        };
        for dl in &mut stream.luxels[lo..hi] {
            let new_vis = eval_door_luxel_1d(valve, dl.hit_h);
            let dv = new_vis - dl.cur_vis;
            if dv.abs() > 1e-4 {
                dl.cur_vis = new_vis;
                let i = dl.lm_idx as usize;
                let acc = &mut lm_point_accum[i];
                acc[0] = (acc[0] + dl.base_rgb[0] * dv).max(0.0);
                acc[1] = (acc[1] + dl.base_rgb[1] * dv).max(0.0);
                acc[2] = (acc[2] + dl.base_rgb[2] * dv).max(0.0);
                if acc[0] < 1e-6 {
                    acc[0] = 0.0;
                }
                if acc[1] < 1e-6 {
                    acc[1] = 0.0;
                }
                if acc[2] < 1e-6 {
                    acc[2] = 0.0;
                }
                if lm_point_flags[i] == 0 {
                    lm_point_flags[i] = 1;
                    lm_point_dirty.push(dl.lm_idx);
                }
                lm_luxels[i] = add_linear_to_packed_luxel(static_luxels[i], *acc);
            }
        }
        stream.last_open_t = valve.open_t;
    }

    for dl in &mut c.door_luxels {
        let new_vis = door_valves_luxel_vis(&c.affected_doors, valves, pl_pos, dl.pos);
        let dv = new_vis - dl.cur_vis;
        if dv.abs() > 1e-4 {
            dl.cur_vis = new_vis;
            let i = dl.lm_idx as usize;
            let acc = &mut lm_point_accum[i];
            acc[0] = (acc[0] + dl.base_rgb[0] * dv).max(0.0);
            acc[1] = (acc[1] + dl.base_rgb[1] * dv).max(0.0);
            acc[2] = (acc[2] + dl.base_rgb[2] * dv).max(0.0);
            if acc[0] < 1e-6 {
                acc[0] = 0.0;
            }
            if acc[1] < 1e-6 {
                acc[1] = 0.0;
            }
            if acc[2] < 1e-6 {
                acc[2] = 0.0;
            }
            if lm_point_flags[i] == 0 {
                lm_point_flags[i] = 1;
                lm_point_dirty.push(dl.lm_idx);
            }
            lm_luxels[i] = add_linear_to_packed_luxel(static_luxels[i], *acc);
        }
    }
    c.door_lm_hash = new_lm_hash;
}
