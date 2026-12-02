use crate::graph::LightGraph;
use crate::raycast::Bvh;

/// Rule 4 singularity guard (`d^2 + WEIGHT_EPSILON`).
pub const WEIGHT_EPSILON: f32 = 0.05;

/// Default normal offset (in meters) used to avoid self-intersection on wall vertices.
pub const DEFAULT_RAY_BIAS: f32 = 1e-3;

/// Up to 4 graph node bindings per vertex (fixed-size, zero heap allocation).
pub const MAX_VERTEX_NODES: usize = 4;

/// Precomputed Rule 4 spatial binding for a static vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexBinding {
    pub nodes: [u16; MAX_VERTEX_NODES],
    pub weights: [f32; MAX_VERTEX_NODES],
    pub count: u8,
}

impl VertexBinding {
    pub const EMPTY: Self = Self {
        nodes: [0; MAX_VERTEX_NODES],
        weights: [0.0; MAX_VERTEX_NODES],
        count: 0,
    };

    #[inline]
    pub fn len(&self) -> usize {
        usize::from(self.count)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Samples an RGB SoA layer using the stored normalized weights.
    #[inline]
    pub fn sample_rgb(&self, r: &[f32], g: &[f32], b: &[f32]) -> [f32; 3] {
        let mut out = [0.0f32; 3];
        for k in 0..self.len() {
            let idx = usize::from(self.nodes[k]);
            let w = self.weights[k];
            out[0] += r[idx] * w;
            out[1] += g[idx] * w;
            out[2] += b[idx] * w;
        }
        out
    }

    /// Interpolates and renormalizes dominant light direction `D` (Rule 6A).
    #[inline]
    pub fn sample_dominant_dir(&self, graph: &LightGraph) -> [f32; 3] {
        let mut d = [0.0f32; 3];
        for k in 0..self.len() {
            let idx = usize::from(self.nodes[k]);
            let w = self.weights[k];
            d[0] += graph.dir_x[idx] * w;
            d[1] += graph.dir_y[idx] * w;
            d[2] += graph.dir_z[idx] * w;
        }
        let len_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if len_sq > 1e-12 {
            let inv = 1.0 / len_sq.sqrt();
            [d[0] * inv, d[1] * inv, d[2] * inv]
        } else {
            [0.0, -1.0, 0.0]
        }
    }
}

/// Evaluates raw Rule 4 weight `p_i = max(0, 1 - d^2 / R^2) / (d^2 + eps)`.
#[inline]
pub fn raw_node_weight(dist_sq: f32, radius: f32) -> f32 {
    let r_sq = radius * radius;
    if r_sq <= 0.0 || dist_sq >= r_sq {
        return 0.0;
    }
    (1.0 - dist_sq / r_sq) / (dist_sq + WEIGHT_EPSILON)
}

const TOP_K_BUF: usize = MAX_VERTEX_NODES + 1;

struct TopKWeights {
    nodes: [u16; TOP_K_BUF],
    values: [f32; TOP_K_BUF],
    count: usize,
}

impl TopKWeights {
    const fn new() -> Self {
        Self {
            nodes: [0; TOP_K_BUF],
            values: [0.0; TOP_K_BUF],
            count: 0,
        }
    }

    #[inline]
    fn can_enter(&self, val: f32) -> bool {
        self.count < TOP_K_BUF || val > self.values[TOP_K_BUF - 1]
    }

    #[inline]
    fn push(&mut self, node: u16, val: f32) {
        let mut pos = self.count;
        while pos > 0 && val > self.values[pos - 1] {
            if pos < TOP_K_BUF {
                self.nodes[pos] = self.nodes[pos - 1];
                self.values[pos] = self.values[pos - 1];
            }
            pos -= 1;
        }
        if pos < TOP_K_BUF {
            self.nodes[pos] = node;
            self.values[pos] = val;
            if self.count < TOP_K_BUF {
                self.count += 1;
            }
        }
    }

    /// Finalizes up to `MAX_VERTEX_NODES` normalized weights.
    ///
    /// Subtracting the `(MAX_VERTEX_NODES + 1)`-th weight `p_cut` guarantees `C^0`
    /// continuity across rank swaps when more than `MAX_VERTEX_NODES` nodes overlap.
    fn into_binding(self) -> VertexBinding {
        if self.count == 0 {
            return VertexBinding::EMPTY;
        }

        let kept = self.count.min(MAX_VERTEX_NODES);
        let p_cut = if self.count > MAX_VERTEX_NODES {
            self.values[MAX_VERTEX_NODES]
        } else {
            0.0
        };

        let mut shifted = [0.0f32; MAX_VERTEX_NODES];
        let mut sum = 0.0f32;
        for (slot, &raw) in shifted.iter_mut().zip(&self.values[..kept]) {
            let s = (raw - p_cut).max(0.0);
            *slot = s;
            sum += s;
        }

        let mut nodes = [0u16; MAX_VERTEX_NODES];
        nodes[..kept].copy_from_slice(&self.nodes[..kept]);

        let mut weights = [0.0f32; MAX_VERTEX_NODES];
        if sum > 1e-12 {
            let inv_sum = 1.0 / sum;
            for (dst, &s) in weights.iter_mut().zip(&shifted[..kept]) {
                *dst = s * inv_sum;
            }
        } else {
            // Degenerate tie where all top (K + 1) nodes have identical raw weight
            let raw_sum: f32 = self.values[..kept].iter().sum();
            let inv_sum = 1.0 / raw_sum;
            for (dst, &raw) in weights.iter_mut().zip(&self.values[..kept]) {
                *dst = raw * inv_sum;
            }
        }

        let mut final_count = kept;
        while final_count > 1 && weights[final_count - 1] <= 0.0 {
            final_count -= 1;
        }

        VertexBinding {
            nodes,
            weights,
            count: final_count as u8,
        }
    }
}

/// Computes visibility-masked Rule 4 weights for a point with surface normal.
///
/// Nodes occluded by `bvh` are excluded (0% cross-wall leakage). Only nodes within
/// their adaptive radius `R_i` that can enter the top-(K + 1) set trigger a raycast.
pub fn compute_vertex_binding(
    graph: &LightGraph,
    bvh: &Bvh,
    pos: [f32; 3],
    normal: [f32; 3],
    ray_bias: f32,
) -> VertexBinding {
    let ray_origin = [
        pos[0] + normal[0] * ray_bias,
        pos[1] + normal[1] * ray_bias,
        pos[2] + normal[2] * ray_bias,
    ];

    let mut top = TopKWeights::new();

    for (idx, (((&nx, &ny), &nz), &radius)) in graph
        .pos_x
        .iter()
        .zip(&graph.pos_y)
        .zip(&graph.pos_z)
        .zip(&graph.radius)
        .enumerate()
    {
        let dx = pos[0] - nx;
        let dy = pos[1] - ny;
        let dz = pos[2] - nz;
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let p = raw_node_weight(dist_sq, radius);
        if p <= 0.0 || !top.can_enter(p) {
            continue;
        }

        if !bvh.has_line_of_sight(ray_origin, [nx, ny, nz]) {
            continue;
        }
        if -(dx * normal[0] + dy * normal[1] + dz * normal[2]) < -0.05 {
            continue;
        }

        top.push(idx as u16, p);
    }

    top.into_binding()
}

/// Evaluates Rule 4 weights for a dynamic entity using only `anchor` and its direct neighbors.
///
/// Inherits graph connectivity without raycasting and returns `(updated_anchor, binding)`.
pub fn compute_dynamic_binding(
    graph: &LightGraph,
    anchor: u16,
    pos: [f32; 3],
) -> (u16, VertexBinding) {
    let mut top = TopKWeights::new();

    let mut eval_node = |node: u16| {
        let idx = usize::from(node);
        let dx = pos[0] - graph.pos_x[idx];
        let dy = pos[1] - graph.pos_y[idx];
        let dz = pos[2] - graph.pos_z[idx];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let p = raw_node_weight(dist_sq, graph.radius[idx]);
        if p > 0.0 {
            top.push(node, p);
        }
    };

    eval_node(anchor);
    for edge_idx in graph.edge_range(anchor) {
        eval_node(graph.edge_dst[edge_idx]);
    }

    let binding = top.into_binding();
    if binding.is_empty() {
        let mut fallback = VertexBinding::EMPTY;
        fallback.nodes[0] = anchor;
        fallback.weights[0] = 1.0;
        fallback.count = 1;
        return (anchor, fallback);
    }

    (binding.nodes[0], binding)
}

/// Offline coverage validator (Rule 4 acceptance criterion).
///
/// Returns the indices of all `(pos, normal)` samples where `sum(p_i) == 0`
/// so the map compiler can insert extra nodes before final bake.
pub fn validate_coverage(
    graph: &LightGraph,
    bvh: &Bvh,
    samples: &[([f32; 3], [f32; 3])],
    ray_bias: f32,
) -> Vec<usize> {
    let mut uncovered = Vec::new();
    for (idx, &(pos, normal)) in samples.iter().enumerate() {
        let binding = compute_vertex_binding(graph, bvh, pos, normal, ray_bias);
        if binding.is_empty() {
            uncovered.push(idx);
        }
    }
    uncovered
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;
    use crate::raycast::Triangle;

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 32) as u32 as f32) / (u32::MAX as f32)
        }
    }

    #[test]
    fn zero_cross_wall_light_leakage_across_thin_wall() {
        // Thin wall on plane x = 0 separating Room A (x < 0) and Room B (x > 0)
        let wall = vec![
            Triangle::new([0.0, 0.0, -5.0], [0.0, 4.0, -5.0], [0.0, 4.0, 5.0]),
            Triangle::new([0.0, 0.0, -5.0], [0.0, 4.0, 5.0], [0.0, 0.0, 5.0]),
        ];
        let bvh = Bvh::build(wall);

        let mut b = GraphBuilder::new();
        let room_a_near = b.add_node([-1.0, 1.0, 0.0]);
        let room_a_far = b.add_node([-3.0, 1.0, 0.0]);
        let room_b_near = b.add_node([1.0, 1.0, 0.0]);
        let room_b_far = b.add_node([3.0, 1.0, 0.0]);
        b.add_undirected_edge(room_a_near, room_a_far, 1.0);
        b.add_undirected_edge(room_b_near, room_b_far, 1.0);
        let graph = b.build();

        // Check samples 15 cm, 40 cm, and 80 cm from the wall inside Room B
        for &x in &[0.15f32, 0.40, 0.80] {
            let binding = compute_vertex_binding(
                &graph,
                &bvh,
                [x, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                DEFAULT_RAY_BIAS,
            );
            assert!(!binding.is_empty());
            for k in 0..binding.len() {
                let nid = binding.nodes[k];
                assert!(
                    nid == room_b_near || nid == room_b_far,
                    "cross-wall leakage detected at x={x}: bound to node {nid}"
                );
            }
        }
    }

    #[test]
    fn weight_smoothness_is_within_threshold_on_jittered_grid() {
        // 5x5 irregular grid (2.0 m spacing with +/- 0.45 m jitter), 8-connected
        let mut rng = Lcg::new(0xA11C_E004);
        let mut b = GraphBuilder::new();
        let side = 5usize;
        let mut grid_ids = vec![vec![0u16; side]; side];

        for (gx, row) in grid_ids.iter_mut().enumerate() {
            for (gz, slot) in row.iter_mut().enumerate() {
                let jx = (rng.next_f32() * 2.0 - 1.0) * 0.45;
                let jz = (rng.next_f32() * 2.0 - 1.0) * 0.45;
                *slot = b.add_node([gx as f32 * 2.0 + jx, 0.0, gz as f32 * 2.0 + jz]);
            }
        }
        for gx in 0..side {
            for gz in 0..side {
                let a = grid_ids[gx][gz];
                if gx + 1 < side {
                    b.add_undirected_edge(a, grid_ids[gx + 1][gz], 1.0);
                }
                if gz + 1 < side {
                    b.add_undirected_edge(a, grid_ids[gx][gz + 1], 1.0);
                }
                if gx + 1 < side && gz + 1 < side {
                    b.add_undirected_edge(a, grid_ids[gx + 1][gz + 1], 1.0);
                }
                if gx + 1 < side && gz > 0 {
                    b.add_undirected_edge(a, grid_ids[gx + 1][gz - 1], 1.0);
                }
            }
        }

        let graph = b.build();
        let empty_bvh = Bvh::build(Vec::new());
        let n = graph.num_nodes();

        let expand = |binding: &VertexBinding| -> Vec<f32> {
            let mut full = vec![0.0f32; n];
            for k in 0..binding.len() {
                full[usize::from(binding.nodes[k])] = binding.weights[k];
            }
            full
        };

        // Walk diagonally across the interior in 5 mm (0.005 m) steps
        let steps = 600usize;
        let step_m = 0.005f32;
        let dir = [
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
        ];
        let start = [2.2f32, 0.0, 2.3];

        let mut prev = expand(&compute_vertex_binding(
            &graph,
            &empty_bvh,
            start,
            [0.0, 1.0, 0.0],
            DEFAULT_RAY_BIAS,
        ));

        let mut max_jump = 0.0f32;
        for s in 1..=steps {
            let dist = s as f32 * step_m;
            let p = [start[0] + dir[0] * dist, 0.0, start[2] + dir[2] * dist];
            let binding =
                compute_vertex_binding(&graph, &empty_bvh, p, [0.0, 1.0, 0.0], DEFAULT_RAY_BIAS);
            assert!(!binding.is_empty(), "coverage gap along interior walk");
            let cur = expand(&binding);
            for (a, b) in prev.iter().zip(&cur) {
                max_jump = max_jump.max((a - b).abs());
            }
            prev = cur;
        }

        assert!(
            max_jump <= 0.02,
            "max weight jump per 5 mm was {max_jump:.5} (> 0.02)"
        );
    }

    #[test]
    fn coverage_validator_flags_uncovered_points() {
        let mut b = GraphBuilder::new();
        let n0 = b.add_node([0.0, 0.0, 0.0]);
        let n1 = b.add_node([2.0, 0.0, 0.0]);
        b.add_undirected_edge(n0, n1, 1.0);
        let graph = b.build();
        let bvh = Bvh::build(Vec::new());

        let samples = [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),  // covered
            ([50.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // far outside every radius
        ];
        let uncovered = validate_coverage(&graph, &bvh, &samples, DEFAULT_RAY_BIAS);
        assert_eq!(uncovered, vec![1]);
    }
}
