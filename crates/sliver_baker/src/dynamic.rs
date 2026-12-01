use crate::direct::{
    BakedVertex, attenuation_inv_sq, attenuation_linear, cone_factor, quantize_light_u8,
    soft_compress_channel,
};
use crate::graph::{DYN_LIGHT_SCALE, DynamicLayer, LightGraph};
use crate::ini::LightProfile;
use crate::raycast::{dot3, sub3};
use crate::weights::compute_dynamic_binding;

/// Hard stack capacity for the zero-allocation BFS ring buffer.
pub const BFS_QUEUE_CAPACITY: usize = 128;

/// Traversal budgets and Rule 5A occlusion floor.
#[derive(Debug, Clone, Copy)]
pub struct BfsConfig {
    pub max_visited: usize,
    pub max_depth: u8,
    /// Minimum transmission floor behind an occluded node (`T_min` in Rule 5A).
    pub min_transmission: f32,
}

impl Default for BfsConfig {
    fn default() -> Self {
        Self {
            max_visited: 64,
            max_depth: 8,
            min_transmission: 0.15,
        }
    }
}

/// Runtime spotlight source (e.g. player flashlight).
#[derive(Debug, Clone)]
pub struct Flashlight {
    pub origin: [f32; 3],
    /// Unit forward direction.
    pub dir: [f32; 3],
    pub anchor_node: u16,
    pub profile: LightProfile,
}

/// Short-range aesthetic dynamic light (Rule 1 linear falloff, no shadows).
#[derive(Debug, Clone, Copy)]
pub struct ProjectileLight {
    pub origin: [f32; 3],
    pub anchor_node: u16,
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
}

#[derive(Debug, Clone, Copy)]
struct BfsEntry {
    node: u16,
    dist: f32,
    trans: f32,
    depth: u8,
}

impl BfsEntry {
    const EMPTY: Self = Self {
        node: 0,
        dist: 0.0,
        trans: 0.0,
        depth: 0,
    };
}

/// Fixed-capacity stack ring buffer (zero heap allocations per frame).
struct RingQueue<const N: usize> {
    buf: [BfsEntry; N],
    head: usize,
    tail: usize,
    len: usize,
}

impl<const N: usize> RingQueue<N> {
    const fn new() -> Self {
        Self {
            buf: [BfsEntry::EMPTY; N],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, item: BfsEntry) -> bool {
        if self.len == N {
            return false;
        }
        self.buf[self.tail] = item;
        self.tail = (self.tail + 1) % N;
        self.len += 1;
        true
    }

    #[inline]
    fn pop(&mut self) -> Option<BfsEntry> {
        if self.len == 0 {
            return None;
        }
        let item = self.buf[self.head];
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(item)
    }
}

#[inline]
fn node_pos(graph: &LightGraph, node: u16) -> [f32; 3] {
    let idx = usize::from(node);
    [graph.pos_x[idx], graph.pos_y[idx], graph.pos_z[idx]]
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d).sqrt()
}

/// Rule 5: stamps an enemy's occlusion factor `block` (`[0, 1]`) onto its anchor
/// and direct neighbors using Rule 4 weights. Returns the updated `anchor_node`.
pub fn apply_enemy_occlusion(
    graph: &LightGraph,
    dyn_layer: &mut DynamicLayer,
    anchor: u16,
    pos: [f32; 3],
    block: f32,
) -> u16 {
    let (new_anchor, binding) = compute_dynamic_binding(graph, anchor, pos);
    for k in 0..binding.len() {
        dyn_layer.apply_occlusion(binding.nodes[k], binding.weights[k], block);
    }
    new_anchor
}

/// Propagates a directional spotlight through the graph with zero heap allocations.
///
/// Honors Rules 1, 2 (wider search cone preserving immediate anchor neighbors),
/// and 5A (full light at occluded node `A`, throttled outgoing edges `A -> B`).
/// Returns the number of visited nodes for HUD telemetry.
pub fn propagate_flashlight(
    graph: &LightGraph,
    dyn_layer: &mut DynamicLayer,
    light: &Flashlight,
    config: BfsConfig,
) -> usize {
    let n = graph.num_nodes();
    if n == 0 || usize::from(light.anchor_node) >= n {
        return 0;
    }
    let cap = config.max_visited.min(BFS_QUEUE_CAPACITY);
    if cap == 0 {
        return 0;
    }

    let init_dist = dist3(light.origin, node_pos(graph, light.anchor_node));
    if init_dist >= light.profile.range {
        return 0;
    }

    dyn_layer.begin_bfs();
    dyn_layer.try_mark_visited(light.anchor_node);

    let mut queue = RingQueue::<BFS_QUEUE_CAPACITY>::new();
    queue.push(BfsEntry {
        node: light.anchor_node,
        dist: init_dist,
        trans: 1.0,
        depth: 0,
    });
    let mut visited = 1usize;

    let t_min = config.min_transmission.clamp(0.0, 1.0);

    while let Some(cur) = queue.pop() {
        let pos = node_pos(graph, cur.node);
        let delta = sub3(pos, light.origin);
        let euclid_sq = dot3(delta, delta);

        let cone = if euclid_sq < 1e-6 {
            1.0
        } else {
            let inv = 1.0 / euclid_sq.sqrt();
            let to_node = [delta[0] * inv, delta[1] * inv, delta[2] * inv];
            cone_factor(light.dir, to_node, &light.profile)
        };

        let atten = attenuation_inv_sq(cur.dist * cur.dist, &light.profile);
        let strength = light.profile.intensity * atten * cone * cur.trans;
        if strength > 1e-4 {
            dyn_layer.add_light_rgb(
                cur.node,
                light.profile.color[0] * strength,
                light.profile.color[1] * strength,
                light.profile.color[2] * strength,
            );
        }

        if cur.depth >= config.max_depth || visited >= cap {
            continue;
        }

        // Rule 5A: node `cur.node` received full light; throttle outgoing propagation
        let node_pass = dyn_layer.t_free[usize::from(cur.node)].max(t_min);

        for edge_idx in graph.edge_range(cur.node) {
            if visited >= cap {
                break;
            }
            let dst = graph.edge_dst[edge_idx];
            let next_dist = cur.dist + graph.edge_len[edge_idx];
            if next_dist >= light.profile.range {
                continue;
            }

            let next_trans = cur.trans * graph.edge_weight[edge_idx] * node_pass;
            if next_trans <= 1e-4 {
                continue;
            }

            // Rule 2 early pruning: always keep immediate neighbors of anchor (`depth == 0`)
            if cur.depth >= 1 {
                let dst_pos = node_pos(graph, dst);
                let to_dst = sub3(dst_pos, light.origin);
                let len_sq = dot3(to_dst, to_dst);
                if len_sq > 1e-6 {
                    let inv = 1.0 / len_sq.sqrt();
                    let align = dot3(
                        light.dir,
                        [to_dst[0] * inv, to_dst[1] * inv, to_dst[2] * inv],
                    );
                    if align < light.profile.cos_search {
                        continue;
                    }
                }
            }

            if dyn_layer.try_mark_visited(dst)
                && queue.push(BfsEntry {
                    node: dst,
                    dist: next_dist,
                    trans: next_trans,
                    depth: cur.depth + 1,
                })
            {
                visited += 1;
            }
        }
    }

    visited
}

/// Propagates a short-range omnidirectional projectile light (Rule 1 linear falloff).
/// Zero heap allocations; returns the number of visited nodes.
pub fn propagate_projectile(
    graph: &LightGraph,
    dyn_layer: &mut DynamicLayer,
    proj: &ProjectileLight,
    config: BfsConfig,
) -> usize {
    let n = graph.num_nodes();
    if n == 0 || usize::from(proj.anchor_node) >= n || proj.range <= 0.0 {
        return 0;
    }
    let cap = config.max_visited.min(BFS_QUEUE_CAPACITY);
    if cap == 0 {
        return 0;
    }

    let init_dist = dist3(proj.origin, node_pos(graph, proj.anchor_node));
    if init_dist >= proj.range {
        return 0;
    }

    dyn_layer.begin_bfs();
    dyn_layer.try_mark_visited(proj.anchor_node);

    let mut queue = RingQueue::<BFS_QUEUE_CAPACITY>::new();
    queue.push(BfsEntry {
        node: proj.anchor_node,
        dist: init_dist,
        trans: 1.0,
        depth: 0,
    });
    let mut visited = 1usize;

    let t_min = config.min_transmission.clamp(0.0, 1.0);

    while let Some(cur) = queue.pop() {
        let atten = attenuation_linear(cur.dist, proj.range);
        let strength = proj.intensity * atten * cur.trans;
        if strength > 1e-4 {
            dyn_layer.add_light_rgb(
                cur.node,
                proj.color[0] * strength,
                proj.color[1] * strength,
                proj.color[2] * strength,
            );
        }

        if cur.depth >= config.max_depth || visited >= cap {
            continue;
        }

        let node_pass = dyn_layer.t_free[usize::from(cur.node)].max(t_min);

        for edge_idx in graph.edge_range(cur.node) {
            if visited >= cap {
                break;
            }
            let dst = graph.edge_dst[edge_idx];
            let next_dist = cur.dist + graph.edge_len[edge_idx];
            if next_dist >= proj.range {
                continue;
            }

            let next_trans = cur.trans * graph.edge_weight[edge_idx] * node_pass;
            if next_trans <= 1e-4 {
                continue;
            }

            if dyn_layer.try_mark_visited(dst)
                && queue.push(BfsEntry {
                    node: dst,
                    dist: next_dist,
                    trans: next_trans,
                    depth: cur.depth + 1,
                })
            {
                visited += 1;
            }
        }
    }

    visited
}

/// Evaluates final per-vertex Gouraud RGB (`0..=255`) for Variant 7A.
///
/// Combines baked static lighting, Rule 4 dynamic graph sampling (`8.8` quantized),
/// Rule 5B floor contact shadow (upward-facing vertices only), and Rule 3A soft compression.
#[inline]
pub fn evaluate_vertex_rgb_u8(
    vertex: &BakedVertex,
    dyn_layer: &DynamicLayer,
    soft_threshold: f32,
    contact_alpha: f32,
) -> [u8; 3] {
    const INV_DYN_SCALE: f32 = 1.0 / DYN_LIGHT_SCALE;

    let mut dyn_r = 0.0f32;
    let mut dyn_g = 0.0f32;
    let mut dyn_b = 0.0f32;
    let mut t_free_avg = 0.0f32;

    let count = vertex.binding.len();
    for k in 0..count {
        let idx = usize::from(vertex.binding.nodes[k]);
        let w = vertex.binding.weights[k];
        dyn_r += f32::from(dyn_layer.l_dyn_r[idx]) * INV_DYN_SCALE * w;
        dyn_g += f32::from(dyn_layer.l_dyn_g[idx]) * INV_DYN_SCALE * w;
        dyn_b += f32::from(dyn_layer.l_dyn_b[idx]) * INV_DYN_SCALE * w;
        t_free_avg += dyn_layer.t_free[idx] * w;
    }

    // Rule 5B: contact shadow applies only to upward-facing floor/step vertices
    let contact_mult = if vertex.upward_facing && count > 0 {
        let blocked = (1.0 - t_free_avg).clamp(0.0, 1.0);
        (1.0 - contact_alpha.clamp(0.0, 1.0) * blocked).max(0.0)
    } else {
        1.0
    };

    let raw_r = (vertex.static_rgb[0] + dyn_r) * contact_mult;
    let raw_g = (vertex.static_rgb[1] + dyn_g) * contact_mult;
    let raw_b = (vertex.static_rgb[2] + dyn_b) * contact_mult;

    [
        quantize_light_u8(soft_compress_channel(raw_r, soft_threshold)),
        quantize_light_u8(soft_compress_channel(raw_g, soft_threshold)),
        quantize_light_u8(soft_compress_channel(raw_b, soft_threshold)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;
    use crate::weights::VertexBinding;

    fn flashlight_profile() -> LightProfile {
        let range = 10.0f32;
        let falloff_k = 0.25f32;
        LightProfile {
            range,
            falloff_k,
            f_range: 1.0 / (1.0 + falloff_k * range * range),
            cos_outer: 45.0f32.to_radians().cos(),
            cos_inner: 30.0f32.to_radians().cos(),
            cos_search: 60.0f32.to_radians().cos(),
            color: [1.0, 0.9, 0.8],
            intensity: 0.8,
        }
    }

    #[test]
    fn flashlight_respects_cone_and_max_visited_cap() {
        let mut gb = GraphBuilder::new();
        let center = gb.add_node([0.0, 1.0, 0.0]);
        let front1 = gb.add_node([0.0, 1.0, 2.0]);
        let front2 = gb.add_node([0.0, 1.0, 4.0]);
        let back1 = gb.add_node([0.0, 1.0, -2.0]);
        let back2 = gb.add_node([0.0, 1.0, -4.0]);
        gb.add_undirected_edge(center, front1, 1.0);
        gb.add_undirected_edge(front1, front2, 1.0);
        gb.add_undirected_edge(center, back1, 1.0);
        gb.add_undirected_edge(back1, back2, 1.0);

        let graph = gb.build();
        let mut dyn_layer = DynamicLayer::new(graph.num_nodes());

        let fl = Flashlight {
            origin: [0.0, 1.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            anchor_node: center,
            profile: flashlight_profile(),
        };

        let visited = propagate_flashlight(&graph, &mut dyn_layer, &fl, BfsConfig::default());
        assert!(visited <= 4, "back2 should be pruned by search cone");
        assert!(dyn_layer.l_dyn_r[usize::from(front1)] > 0);
        assert!(dyn_layer.l_dyn_r[usize::from(front2)] > 0);
        assert_eq!(dyn_layer.l_dyn_r[usize::from(back1)], 0);
        assert_eq!(dyn_layer.l_dyn_r[usize::from(back2)], 0);

        // Verify hard cap on max_visited
        dyn_layer.reset_dirty();
        let capped = propagate_flashlight(
            &graph,
            &mut dyn_layer,
            &fl,
            BfsConfig {
                max_visited: 2,
                ..BfsConfig::default()
            },
        );
        assert_eq!(capped, 2);
    }

    #[test]
    fn enemy_occlusion_lights_front_but_throttles_behind() {
        let mut gb = GraphBuilder::new();
        let n0 = gb.add_node([0.0, 1.0, 0.0]);
        let n1 = gb.add_node([0.0, 1.0, 2.0]);
        let n2 = gb.add_node([0.0, 1.0, 4.0]);
        gb.add_undirected_edge(n0, n1, 1.0);
        gb.add_undirected_edge(n1, n2, 1.0);
        let graph = gb.build();

        let fl = Flashlight {
            origin: [0.0, 1.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            anchor_node: n0,
            profile: flashlight_profile(),
        };

        // Baseline without enemy
        let mut clear = DynamicLayer::new(graph.num_nodes());
        propagate_flashlight(&graph, &mut clear, &fl, BfsConfig::default());

        // With enemy standing directly on n1 (blocking 80%)
        let mut occluded = DynamicLayer::new(graph.num_nodes());
        let new_anchor = apply_enemy_occlusion(&graph, &mut occluded, n1, [0.0, 1.0, 2.0], 0.8);
        assert_eq!(new_anchor, n1);
        propagate_flashlight(&graph, &mut occluded, &fl, BfsConfig::default());

        // Rule 5A: n1 still gets full frontal light; n2 behind the enemy is darkened
        assert_eq!(
            occluded.l_dyn_r[usize::from(n1)],
            clear.l_dyn_r[usize::from(n1)]
        );
        assert!(occluded.l_dyn_r[usize::from(n2)] < clear.l_dyn_r[usize::from(n2)]);
    }

    #[test]
    fn contact_shadow_applies_only_to_upward_facing_vertices() {
        let mut dyn_layer = DynamicLayer::new(2);
        dyn_layer.apply_occlusion(0, 1.0, 0.8);

        let mut binding = VertexBinding::EMPTY;
        binding.nodes[0] = 0;
        binding.weights[0] = 1.0;
        binding.count = 1;

        let floor_v = BakedVertex {
            static_rgb: [0.6, 0.6, 0.6],
            binding,
            upward_facing: true,
        };
        let wall_v = BakedVertex {
            static_rgb: [0.6, 0.6, 0.6],
            binding,
            upward_facing: false,
        };

        let floor_rgb = evaluate_vertex_rgb_u8(&floor_v, &dyn_layer, 0.75, 0.45);
        let wall_rgb = evaluate_vertex_rgb_u8(&wall_v, &dyn_layer, 0.75, 0.45);

        assert!(floor_rgb[0] < wall_rgb[0]);
        assert_eq!(wall_rgb[0], quantize_light_u8(0.6));
    }

    #[test]
    fn projectile_linear_falloff_stops_at_range() {
        let mut gb = GraphBuilder::new();
        let n0 = gb.add_node([0.0, 1.0, 0.0]);
        let n1 = gb.add_node([2.0, 1.0, 0.0]);
        let n2 = gb.add_node([5.0, 1.0, 0.0]);
        gb.add_undirected_edge(n0, n1, 1.0);
        gb.add_undirected_edge(n1, n2, 1.0);
        let graph = gb.build();
        let mut dyn_layer = DynamicLayer::new(graph.num_nodes());

        let proj = ProjectileLight {
            origin: [0.0, 1.0, 0.0],
            anchor_node: n0,
            range: 4.0,
            color: [0.2, 0.8, 1.0],
            intensity: 0.7,
        };

        propagate_projectile(&graph, &mut dyn_layer, &proj, BfsConfig::default());
        assert!(dyn_layer.l_dyn_b[usize::from(n0)] > dyn_layer.l_dyn_b[usize::from(n1)]);
        assert!(dyn_layer.l_dyn_b[usize::from(n1)] > 0);
        assert_eq!(dyn_layer.l_dyn_b[usize::from(n2)], 0);
    }

    #[test]
    fn reset_dirty_leaves_no_ghost_light_across_frames() {
        let mut gb = GraphBuilder::new();
        let n0 = gb.add_node([0.0, 1.0, 0.0]);
        let n1 = gb.add_node([0.0, 1.0, 2.0]);
        let n2 = gb.add_node([0.0, 1.0, -2.0]);
        gb.add_undirected_edge(n0, n1, 1.0);
        gb.add_undirected_edge(n0, n2, 1.0);
        let graph = gb.build();
        let mut dyn_layer = DynamicLayer::new(graph.num_nodes());

        let fl_north = Flashlight {
            origin: [0.0, 1.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            anchor_node: n0,
            profile: flashlight_profile(),
        };
        propagate_flashlight(&graph, &mut dyn_layer, &fl_north, BfsConfig::default());
        assert!(dyn_layer.l_dyn_r[usize::from(n1)] > 0);

        // Next frame: reset dirty nodes and aim south
        dyn_layer.reset_dirty();
        let fl_south = Flashlight {
            dir: [0.0, 0.0, -1.0],
            ..fl_north
        };
        propagate_flashlight(&graph, &mut dyn_layer, &fl_south, BfsConfig::default());

        assert_eq!(dyn_layer.l_dyn_r[usize::from(n1)], 0);
        assert!(dyn_layer.l_dyn_r[usize::from(n2)] > 0);
    }
}
