use crate::graph::LightGraph;

/// Rule 3B (corrected): bakes `passes` indirect bounces distributing energy at the emitter (`1 / N_j`).
///
/// For each pass `k`:
///   `emitted_j = E^(k-1)_j * tint_j * reflectivity`
///   `E^(k)_i   = sum_{j -> i} (w_{j->i} * emitted_j / N_j)`
///
/// Writes `L_fixed = E^(0) + E^(1) + ... + E^(passes)` into `graph`.
pub fn bake_bounces(
    graph: &mut LightGraph,
    direct: &[[f32; 3]],
    tints: &[[f32; 3]],
    reflectivity: f32,
    passes: usize,
) {
    let n = graph.num_nodes();
    assert_eq!(direct.len(), n, "direct.len() must match num_nodes");
    assert_eq!(tints.len(), n, "tints.len() must match num_nodes");

    let r = reflectivity.clamp(0.0, 1.0);

    // Pass 0: direct lighting
    for (i, d) in direct.iter().enumerate() {
        graph.l_fixed_r[i] = d[0];
        graph.l_fixed_g[i] = d[1];
        graph.l_fixed_b[i] = d[2];
    }

    let mut e_prev: Vec<[f32; 3]> = direct.to_vec();
    let mut e_next: Vec<[f32; 3]> = vec![[0.0; 3]; n];

    for _ in 0..passes {
        e_next.fill([0.0; 3]);

        // Scatter from each emitter j to its N_j outgoing neighbors
        for j in 0..n {
            let deg = graph.degree(j as u16);
            if deg == 0 {
                continue;
            }
            let inv_deg = 1.0 / (deg as f32);
            let t = tints[j];
            let share_r = e_prev[j][0] * t[0].clamp(0.0, 1.0) * r * inv_deg;
            let share_g = e_prev[j][1] * t[1].clamp(0.0, 1.0) * r * inv_deg;
            let share_b = e_prev[j][2] * t[2].clamp(0.0, 1.0) * r * inv_deg;

            let range = graph.edge_range(j as u16);
            for edge_idx in range {
                let dst = usize::from(graph.edge_dst[edge_idx]);
                let w = graph.edge_weight[edge_idx];
                e_next[dst][0] += share_r * w;
                e_next[dst][1] += share_g * w;
                e_next[dst][2] += share_b * w;
            }
        }

        for (i, next) in e_next.iter().enumerate() {
            graph.l_fixed_r[i] += next[0];
            graph.l_fixed_g[i] += next[1];
            graph.l_fixed_b[i] += next[2];
        }

        std::mem::swap(&mut e_prev, &mut e_next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;

    /// Deterministic LCG (zero external dependencies).
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }

        fn next_f32(&mut self) -> f32 {
            (self.next_u32() as f32) / (u32::MAX as f32)
        }
    }

    fn total_energy(graph: &LightGraph) -> [f32; 3] {
        [
            graph.l_fixed_r.iter().sum(),
            graph.l_fixed_g.iter().sum(),
            graph.l_fixed_b.iter().sum(),
        ]
    }

    #[test]
    fn emitter_distribution_conserves_energy_on_variable_density_graphs() {
        let mut rng = Lcg::new(0x5117_E801);
        let r = 0.5f32;
        let theoretical_limit = 1.0 + r + r * r; // 1.75

        for _trial in 0..100 {
            let mut b = GraphBuilder::new();
            // Dense cluster (12 nodes) + sparse corridor (6 nodes)
            let total_nodes = 18usize;
            for i in 0..total_nodes {
                let x = if i < 12 {
                    rng.next_f32() * 2.0
                } else {
                    3.0 + (i - 12) as f32 * 3.0
                };
                let z = rng.next_f32() * 2.0;
                b.add_node([x, 1.0, z]);
            }

            // Dense random connections inside the cluster
            for i in 0..12u16 {
                for j in (i + 1)..12u16 {
                    if rng.next_f32() < 0.45 {
                        let w = 0.25 + rng.next_f32() * 0.75;
                        b.add_undirected_edge(i, j, w);
                    }
                }
            }
            // Narrow doorway bridge + low-degree corridor chain
            b.add_undirected_edge(0, 12, 0.35);
            for i in 12..17u16 {
                b.add_undirected_edge(i, i + 1, 1.0);
            }

            let mut graph = b.build();
            let mut direct = vec![[0.0f32; 3]; total_nodes];
            let mut tints = vec![[1.0f32; 3]; total_nodes];

            let mut direct_sum = [0.0f32; 3];
            for i in 0..total_nodes {
                for c in 0..3 {
                    let v = if rng.next_f32() < 0.3 {
                        rng.next_f32() * 0.8
                    } else {
                        0.0
                    };
                    direct[i][c] = v;
                    direct_sum[c] += v;
                    tints[i][c] = 0.2 + rng.next_f32() * 0.8;
                }
            }

            bake_bounces(&mut graph, &direct, &tints, r, 2);
            let final_sum = total_energy(&graph);

            for c in 0..3 {
                assert!(
                    final_sum[c] <= direct_sum[c] * theoretical_limit + 1e-4,
                    "energy exceeded on channel {c}: {} > {}",
                    final_sum[c],
                    direct_sum[c] * theoretical_limit
                );
            }
        }
    }

    #[test]
    fn exact_unity_gain_with_full_tint_and_weights() {
        // Degree-4 hub connected to 4 degree-1 leaves (where 1/N_i exploded to 2x)
        let mut b = GraphBuilder::new();
        let center = b.add_node([0.0, 0.0, 0.0]);
        for k in 0..4 {
            let leaf = b.add_node([k as f32 + 1.0, 0.0, 0.0]);
            b.add_undirected_edge(center, leaf, 1.0);
        }

        let mut graph = b.build();
        let direct = vec![[1.0, 1.0, 1.0], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]];
        let tints = vec![[1.0; 3]; 5];
        let r = 0.5;

        bake_bounces(&mut graph, &direct, &tints, r, 2);
        let sum = total_energy(&graph);
        assert!((sum[0] - 1.75).abs() < 1e-6);
    }

    #[test]
    fn color_bleeding_respects_surface_tint() {
        let mut b = GraphBuilder::new();
        let red_wall = b.add_node([0.0, 0.0, 0.0]);
        let floor = b.add_node([1.0, 0.0, 0.0]);
        b.add_undirected_edge(red_wall, floor, 1.0);

        let mut graph = b.build();
        let direct = vec![[0.8, 0.8, 0.8], [0.0, 0.0, 0.0]];
        let tints = vec![[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]];

        bake_bounces(&mut graph, &direct, &tints, 0.5, 1);
        assert!((graph.l_fixed_r[1] - 0.4).abs() < 1e-6);
        assert_eq!(graph.l_fixed_g[1], 0.0);
        assert_eq!(graph.l_fixed_b[1], 0.0);
    }
}
