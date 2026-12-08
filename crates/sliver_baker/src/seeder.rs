//! Automatic `LightGraph` seeder for untouched WAD maps (e.g. E1M1) and generic 3D levels.
//!
//! Places nodes above walkable surfaces, connects visible neighbors via `Bvh`, estimates
//! doorway/corridor transmission (`w_ij`) using lateral clearance probes, and closes any
//! Rule 4 blind spots using `validate_coverage`.

use std::collections::HashSet;

use crate::direct::VertexInput;
use crate::graph::{GraphBuilder, LightGraph};
use crate::raycast::{Bvh, dot3, sub3};
use crate::weights::validate_coverage;

const MAX_GRAPH_NODES: usize = u16::MAX as usize;

const HORIZ_CARDINALS: [[f32; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
];
const ALL_CARDINALS: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
];

/// Automatic graph seeding and connectivity parameters.
#[derive(Debug, Clone, Copy)]
pub struct SeedConfig {
    /// Height above upward-facing floor vertices where nodes are placed (default `1.1 m`).
    pub eye_offset: f32,
    /// Minimum visible spacing between auto-seeded nodes (default `2.2 m`).
    pub min_spacing: f32,
    /// Maximum edge length when connecting neighbors (default `4.5 m`).
    pub max_edge_dist: f32,
    /// Maximum nearest visible neighbors connected per node (default `10`).
    pub max_neighbors: usize,
    /// Normal ray bias to avoid self-intersection (default `0.02 m`).
    pub ray_bias: f32,
    /// Lateral offset in XZ to probe doorway width for `w_ij` estimation (default `0.45 m`).
    pub doorway_probe_offset: f32,
    /// Maximum `validate_coverage` patch passes to close blind spots (default `2`).
    pub max_patch_passes: usize,
    /// Horizontal wall proximity threshold that triggers denser adaptive seeding (`0.0` disables).
    pub adaptive_wall_dist: f32,
    /// Finer node spacing used near walls, corners, and narrow passages (default `1.2 m`).
    pub adaptive_min_spacing: f32,
}

impl Default for SeedConfig {
    fn default() -> Self {
        Self {
            eye_offset: 1.1,
            min_spacing: 2.2,
            max_edge_dist: 4.5,
            max_neighbors: 10,
            ray_bias: 0.02,
            doorway_probe_offset: 0.45,
            max_patch_passes: 2,
            adaptive_wall_dist: 1.6,
            adaptive_min_spacing: 1.2,
        }
    }
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn near_wall_horiz(bvh: &Bvh, p: [f32; 3], max_dist: f32) -> bool {
    HORIZ_CARDINALS
        .iter()
        .any(|&d| bvh.any_hit(p, d, 1e-4, max_dist))
}

#[inline]
fn has_clearance(bvh: &Bvh, p: [f32; 3], clearance: f32) -> bool {
    !ALL_CARDINALS
        .iter()
        .any(|&d| bvh.any_hit(p, d, 1e-4, clearance))
}

fn has_visible_nearby_node(
    cand: [f32; 3],
    nodes: &[[f32; 3]],
    bvh: &Bvh,
    min_spacing_sq: f32,
) -> bool {
    for &existing in nodes {
        if dist_sq(cand, existing) < min_spacing_sq && bvh.has_line_of_sight(cand, existing) {
            return true;
        }
    }
    false
}

/// Estimates edge transmission `w_ij` (`0.40`, `0.70`, or `1.0`) by probing two lateral
/// parallel rays around segment `a -> b` to distinguish open rooms from narrow doorways.
fn estimate_edge_transmission(bvh: &Bvh, a: [f32; 3], b: [f32; 3], probe_offset: f32) -> f32 {
    let dx = b[0] - a[0];
    let dz = b[2] - a[2];
    let horiz_len = (dx * dx + dz * dz).sqrt();
    if horiz_len < 1e-4 || probe_offset <= 0.0 {
        return 1.0;
    }

    let px = (-dz / horiz_len) * probe_offset;
    let pz = (dx / horiz_len) * probe_offset;

    let mut clear_sides = 0u8;
    for sign in [-1.0f32, 1.0f32] {
        let a_side = [a[0] + px * sign, a[1], a[2] + pz * sign];
        let b_side = [b[0] + px * sign, b[1], b[2] + pz * sign];
        if bvh.has_line_of_sight(a, a_side)
            && bvh.has_line_of_sight(a_side, b_side)
            && bvh.has_line_of_sight(b_side, b)
        {
            clear_sides += 1;
        }
    }

    match clear_sides {
        2 => 1.0,
        1 => 0.70,
        _ => 0.40,
    }
}

fn build_connected_graph(nodes: &[[f32; 3]], bvh: &Bvh, config: SeedConfig) -> LightGraph {
    let mut gb = GraphBuilder::new();
    for &pos in nodes {
        gb.add_node(pos);
    }

    let max_dist_sq = config.max_edge_dist * config.max_edge_dist;
    let mut added_edges: HashSet<(u16, u16)> = HashSet::new();
    let mut candidates: Vec<(usize, f32)> = Vec::new();

    for (i, &pos_i) in nodes.iter().enumerate() {
        candidates.clear();
        for (j, &pos_j) in nodes.iter().enumerate() {
            if i == j {
                continue;
            }
            let d2 = dist_sq(pos_i, pos_j);
            if d2 <= max_dist_sq && bvh.has_line_of_sight(pos_i, pos_j) {
                candidates.push((j, d2));
            }
        }

        candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
        for &(j, _) in candidates.iter().take(config.max_neighbors) {
            let (u, v) = if i < j {
                (i as u16, j as u16)
            } else {
                (j as u16, i as u16)
            };
            if added_edges.insert((u, v)) {
                let w = estimate_edge_transmission(
                    bvh,
                    nodes[usize::from(u)],
                    nodes[usize::from(v)],
                    config.doorway_probe_offset,
                );
                gb.add_undirected_edge(u, v, w);
            }
        }
    }

    gb.build()
}

/// Generates a visibility-checked `LightGraph` from scene vertices and optional priority seeds
/// (such as player start, lamp coordinates, or manual editor nodes).
pub fn seed_light_graph(
    bvh: &Bvh,
    vertices: &[VertexInput],
    priority_points: &[[f32; 3]],
    config: SeedConfig,
) -> LightGraph {
    let mut nodes: Vec<[f32; 3]> = Vec::new();
    let priority_spacing_sq = (config.min_spacing * 0.5) * (config.min_spacing * 0.5);
    let min_spacing_sq = config.min_spacing * config.min_spacing;

    // 1. Seed priority points first (manual nodes, lamps, player start)
    for &pt in priority_points {
        if nodes.len() >= MAX_GRAPH_NODES {
            break;
        }
        if !has_visible_nearby_node(pt, &nodes, bvh, priority_spacing_sq) {
            nodes.push(pt);
        }
    }

    // 2. Seed walkable upward-facing floor samples
    for v in vertices {
        if nodes.len() >= MAX_GRAPH_NODES {
            break;
        }
        if v.normal[1] < 0.7 {
            continue;
        }

        let floor_origin = [
            v.pos[0] + v.normal[0] * config.ray_bias,
            v.pos[1] + v.normal[1] * config.ray_bias,
            v.pos[2] + v.normal[2] * config.ray_bias,
        ];
        let high = [v.pos[0], v.pos[1] + config.eye_offset, v.pos[2]];
        let low = [v.pos[0], v.pos[1] + config.eye_offset * 0.4, v.pos[2]];

        let cand = if bvh.has_line_of_sight(floor_origin, high) {
            high
        } else if bvh.has_line_of_sight(floor_origin, low) {
            low
        } else {
            continue;
        };

        if !has_visible_nearby_node(cand, &nodes, bvh, min_spacing_sq) {
            nodes.push(cand);
        }
    }

    // 2.5. Adaptive wall/corner/corridor refinement: densify only near nearby geometry.
    if config.adaptive_wall_dist > 0.0 && config.adaptive_min_spacing > 0.0 {
        let adapt_sq = config.adaptive_min_spacing * config.adaptive_min_spacing;
        let step = config.adaptive_min_spacing;
        let diag = step * std::f32::consts::FRAC_1_SQRT_2;
        let offsets = [
            [step, 0.0, 0.0],
            [-step, 0.0, 0.0],
            [0.0, 0.0, step],
            [0.0, 0.0, -step],
            [diag, 0.0, diag],
            [-diag, 0.0, diag],
            [diag, 0.0, -diag],
            [-diag, 0.0, -diag],
        ];
        let coarse_count = nodes.len();
        let probe_outer = config.adaptive_wall_dist * 1.65;

        for i in 0..coarse_count {
            if nodes.len() >= MAX_GRAPH_NODES {
                break;
            }
            let base = nodes[i];
            if !near_wall_horiz(bvh, base, probe_outer) {
                continue;
            }
            for off in offsets {
                if nodes.len() >= MAX_GRAPH_NODES {
                    break;
                }
                let cand = [base[0] + off[0], base[1] + off[1], base[2] + off[2]];
                if bvh.has_line_of_sight(base, cand)
                    && has_clearance(bvh, cand, 0.30)
                    && near_wall_horiz(bvh, cand, config.adaptive_wall_dist)
                    && !has_visible_nearby_node(cand, &nodes, bvh, adapt_sq)
                {
                    nodes.push(cand);
                }
            }
        }

        for v in vertices {
            if nodes.len() >= MAX_GRAPH_NODES {
                break;
            }
            if v.normal[1] < 0.7 {
                continue;
            }
            let floor_origin = [
                v.pos[0] + v.normal[0] * config.ray_bias,
                v.pos[1] + v.normal[1] * config.ray_bias,
                v.pos[2] + v.normal[2] * config.ray_bias,
            ];
            let high = [v.pos[0], v.pos[1] + config.eye_offset, v.pos[2]];
            let low = [v.pos[0], v.pos[1] + config.eye_offset * 0.4, v.pos[2]];
            let cand = if bvh.has_line_of_sight(floor_origin, high) {
                high
            } else if bvh.has_line_of_sight(floor_origin, low) {
                low
            } else {
                continue;
            };
            if has_clearance(bvh, cand, 0.30)
                && near_wall_horiz(bvh, cand, config.adaptive_wall_dist)
                && !has_visible_nearby_node(cand, &nodes, bvh, adapt_sq)
            {
                nodes.push(cand);
            }
        }
    }

    let mut graph = build_connected_graph(&nodes, bvh, config);
    if vertices.is_empty() || config.max_patch_passes == 0 {
        return graph;
    }

    // 3. Rule 4 coverage closure: insert patch nodes for any uncovered vertices
    let samples: Vec<([f32; 3], [f32; 3])> = vertices.iter().map(|v| (v.pos, v.normal)).collect();
    let patch_spacing_sq = (config.min_spacing * 0.45) * (config.min_spacing * 0.45);

    for _ in 0..config.max_patch_passes {
        let uncovered = validate_coverage(&graph, bvh, &samples, config.ray_bias);
        if uncovered.is_empty() {
            break;
        }

        let prev_len = nodes.len();
        for idx in uncovered {
            if nodes.len() >= MAX_GRAPH_NODES {
                break;
            }
            let (pos, normal) = samples[idx];
            let cand = [
                pos[0] + normal[0] * 0.35,
                pos[1] + normal[1] * 0.35,
                pos[2] + normal[2] * 0.35,
            ];
            let origin = [
                pos[0] + normal[0] * config.ray_bias,
                pos[1] + normal[1] * config.ray_bias,
                pos[2] + normal[2] * config.ray_bias,
            ];
            if bvh.has_line_of_sight(origin, cand)
                && !has_visible_nearby_node(cand, &nodes, bvh, patch_spacing_sq)
            {
                nodes.push(cand);
            }
        }

        if nodes.len() == prev_len {
            break;
        }
        graph = build_connected_graph(&nodes, bvh, config);
    }

    graph
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeder_covers_open_hallway_with_zero_uncovered_vertices() {
        let bvh = Bvh::build(Vec::new());
        let mut vertices = Vec::new();
        for ix in 0..=8 {
            for iz in 0..=4 {
                vertices.push(VertexInput {
                    pos: [ix as f32 * 1.5, 0.0, iz as f32 * 1.5],
                    normal: [0.0, 1.0, 0.0],
                });
            }
        }

        let cfg = SeedConfig::default();
        let graph = seed_light_graph(&bvh, &vertices, &[[0.0, 1.1, 0.0]], cfg);

        assert!(graph.num_nodes() >= 6);
        let samples: Vec<([f32; 3], [f32; 3])> =
            vertices.iter().map(|v| (v.pos, v.normal)).collect();
        let uncovered = validate_coverage(&graph, &bvh, &samples, cfg.ray_bias);
        assert!(
            uncovered.is_empty(),
            "expected full coverage, {} vertices remained uncovered",
            uncovered.len()
        );
    }

    #[test]
    fn seeder_respects_max_neighbors_and_deduplicates_priority_points() {
        let bvh = Bvh::build(Vec::new());
        let priority = [
            [0.0, 1.0, 0.0],
            [0.2, 1.0, 0.0], // closer than half min_spacing -> deduplicated
            [3.0, 1.0, 0.0],
        ];

        let cfg = SeedConfig {
            min_spacing: 2.0,
            max_edge_dist: 4.0,
            ..SeedConfig::default()
        };
        let graph = seed_light_graph(&bvh, &[], &priority, cfg);

        assert_eq!(graph.num_nodes(), 2);
        assert_eq!(graph.edge_range(0).len(), 1);
        assert!((graph.edge_weight[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn adaptive_seeding_densifies_near_walls_without_bloating_open_space() {
        use crate::raycast::Triangle;

        // Wall along z = 0 spanning x in [0, 8], y in [0, 4].
        let wall = vec![
            Triangle::new([0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 4.0, 0.0]),
            Triangle::new([0.0, 0.0, 0.0], [8.0, 4.0, 0.0], [0.0, 4.0, 0.0]),
        ];
        let bvh = Bvh::build(wall);
        let mut vertices = Vec::new();
        for ix in 0..=8 {
            for iz in 1..=8 {
                vertices.push(VertexInput {
                    pos: [ix as f32, 0.0, iz as f32],
                    normal: [0.0, 1.0, 0.0],
                });
            }
        }

        let coarse = seed_light_graph(
            &bvh,
            &vertices,
            &[[4.0, 1.1, 4.0]],
            SeedConfig {
                adaptive_wall_dist: 0.0,
                ..SeedConfig::default()
            },
        );
        let adaptive = seed_light_graph(&bvh, &vertices, &[[4.0, 1.1, 4.0]], SeedConfig::default());
        assert!(adaptive.num_nodes() > coarse.num_nodes());
    }
}
