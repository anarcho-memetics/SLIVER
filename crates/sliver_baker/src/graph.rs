use std::ops::Range;

/// 8.8 fixed-point scale for dynamic light stored in `u16` (`256 == 1.0`).
pub const DYN_LIGHT_SCALE: f32 = 256.0;

/// SoA node graph with CSR (`u16`) adjacency lists.
/// Stores only the offline-baked static layer (immutable at runtime).
#[derive(Debug, Clone, PartialEq)]
pub struct LightGraph {
    // Node positions
    pub pos_x: Vec<f32>,
    pub pos_y: Vec<f32>,
    pub pos_z: Vec<f32>,

    // Adaptive influence radius: 1.15 * longest incident edge
    pub radius: Vec<f32>,

    // Baked static light (direct + bounces)
    pub l_fixed_r: Vec<f32>,
    pub l_fixed_g: Vec<f32>,
    pub l_fixed_b: Vec<f32>,

    // Dominant light direction and scalar intensity (for Rule 6)
    pub dir_x: Vec<f32>,
    pub dir_y: Vec<f32>,
    pub dir_z: Vec<f32>,
    pub l_dir: Vec<f32>,

    // Edges in CSR (Compressed Sparse Row) layout
    pub row_offsets: Vec<u32>,
    pub edge_dst: Vec<u16>,
    pub edge_len: Vec<f32>,
    pub edge_weight: Vec<f32>,
}

impl LightGraph {
    pub fn num_nodes(&self) -> usize {
        self.pos_x.len()
    }

    pub fn num_edges(&self) -> usize {
        self.edge_dst.len()
    }

    #[inline]
    pub fn edge_range(&self, node: u16) -> Range<usize> {
        let idx = usize::from(node);
        let start = self.row_offsets[idx] as usize;
        let end = self.row_offsets[idx + 1] as usize;
        start..end
    }

    #[inline]
    pub fn degree(&self, node: u16) -> usize {
        let range = self.edge_range(node);
        range.end - range.start
    }

    #[inline]
    pub fn has_edge(&self, a: u16, b: u16) -> bool {
        self.edge_dst[self.edge_range(a)].contains(&b)
    }

    /// Returns `true` if `a == b`, they share a direct edge, or they share a common neighbor.
    #[inline]
    pub fn shares_neighbor_or_edge(&self, a: u16, b: u16) -> bool {
        if a == b {
            return true;
        }
        let ra = &self.edge_dst[self.edge_range(a)];
        if ra.contains(&b) {
            return true;
        }
        let rb = &self.edge_dst[self.edge_range(b)];
        ra.iter().any(|na| rb.contains(na))
    }

    /// Validates SoA and CSR structural invariants.
    pub fn validate(&self) -> Result<(), &'static str> {
        let n = self.num_nodes();
        let e = self.num_edges();

        if n > usize::from(u16::MAX) {
            return Err("node count exceeds u16::MAX");
        }

        let same_node_len = self.pos_y.len() == n
            && self.pos_z.len() == n
            && self.radius.len() == n
            && self.l_fixed_r.len() == n
            && self.l_fixed_g.len() == n
            && self.l_fixed_b.len() == n
            && self.dir_x.len() == n
            && self.dir_y.len() == n
            && self.dir_z.len() == n
            && self.l_dir.len() == n;
        if !same_node_len {
            return Err("inconsistent node SoA array lengths");
        }

        if self.row_offsets.len() != n + 1 {
            return Err("row_offsets length must equal num_nodes + 1");
        }
        if self.edge_len.len() != e || self.edge_weight.len() != e {
            return Err("inconsistent edge SoA array lengths");
        }
        if self.row_offsets[0] != 0 {
            return Err("row_offsets[0] must be 0");
        }
        for pair in self.row_offsets.windows(2) {
            if pair[1] < pair[0] {
                return Err("row_offsets must be monotonically non-decreasing");
            }
        }
        if self.row_offsets[n] as usize != e {
            return Err("final row_offsets entry does not match num_edges");
        }
        for &dst in &self.edge_dst {
            if usize::from(dst) >= n {
                return Err("edge destination index out of bounds");
            }
        }
        Ok(())
    }
}

/// Offline graph builder before compacting into CSR.
#[derive(Debug, Default)]
pub struct GraphBuilder {
    positions: Vec<[f32; 3]>,
    adj: Vec<Vec<(u16, f32, f32)>>,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, pos: [f32; 3]) -> u16 {
        let idx = self.positions.len();
        assert!(
            idx < usize::from(u16::MAX),
            "graph exceeds maximum u16 node count"
        );
        self.positions.push(pos);
        self.adj.push(Vec::new());
        idx as u16
    }

    pub fn add_directed_edge(&mut self, src: u16, dst: u16, len: f32, weight: f32) {
        let w = weight.clamp(0.0, 1.0);
        self.adj[usize::from(src)].push((dst, len.max(0.0), w));
    }

    /// Connects both directions using Euclidean distance between node positions.
    pub fn add_undirected_edge(&mut self, a: u16, b: u16, weight: f32) {
        let pa = self.positions[usize::from(a)];
        let pb = self.positions[usize::from(b)];
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let dz = pb[2] - pa[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        self.add_directed_edge(a, b, len, weight);
        self.add_directed_edge(b, a, len, weight);
    }

    pub fn build(self) -> LightGraph {
        let n = self.positions.len();
        let mut pos_x = Vec::with_capacity(n);
        let mut pos_y = Vec::with_capacity(n);
        let mut pos_z = Vec::with_capacity(n);
        for p in &self.positions {
            pos_x.push(p[0]);
            pos_y.push(p[1]);
            pos_z.push(p[2]);
        }

        let total_edges: usize = self.adj.iter().map(Vec::len).sum();
        let mut row_offsets = Vec::with_capacity(n + 1);
        let mut edge_dst = Vec::with_capacity(total_edges);
        let mut edge_len = Vec::with_capacity(total_edges);
        let mut edge_weight = Vec::with_capacity(total_edges);
        let mut radius = Vec::with_capacity(n);

        row_offsets.push(0u32);
        for edges in self.adj {
            let mut max_len = 0.0f32;
            for (dst, len, weight) in edges {
                if len > max_len {
                    max_len = len;
                }
                edge_dst.push(dst);
                edge_len.push(len);
                edge_weight.push(weight);
            }
            // Adaptive influence radius from Rule 4 (1.0 fallback for isolated nodes)
            radius.push(if max_len > 0.0 { 1.15 * max_len } else { 1.0 });
            row_offsets.push(edge_dst.len() as u32);
        }

        LightGraph {
            pos_x,
            pos_y,
            pos_z,
            radius,
            l_fixed_r: vec![0.0; n],
            l_fixed_g: vec![0.0; n],
            l_fixed_b: vec![0.0; n],
            dir_x: vec![0.0; n],
            dir_y: vec![-1.0; n],
            dir_z: vec![0.0; n],
            l_dir: vec![0.0; n],
            row_offsets,
            edge_dst,
            edge_len,
            edge_weight,
        }
    }
}

/// Per-frame transient layer: zero allocations, resets only touched nodes.
#[derive(Debug, Clone)]
pub struct DynamicLayer {
    pub l_dyn_r: Vec<u16>,
    pub l_dyn_g: Vec<u16>,
    pub l_dyn_b: Vec<u16>,
    pub t_free: Vec<f32>,

    visit_stamp: Vec<u32>,
    current_visit_stamp: u32,

    dirty_stamp: Vec<u32>,
    current_dirty_stamp: u32,
    dirty_nodes: Vec<u16>,
}

impl DynamicLayer {
    pub fn new(num_nodes: usize) -> Self {
        Self {
            l_dyn_r: vec![0; num_nodes],
            l_dyn_g: vec![0; num_nodes],
            l_dyn_b: vec![0; num_nodes],
            t_free: vec![1.0; num_nodes],
            visit_stamp: vec![0; num_nodes],
            current_visit_stamp: 0,
            dirty_stamp: vec![0; num_nodes],
            current_dirty_stamp: 1,
            dirty_nodes: Vec::with_capacity(num_nodes.min(256)),
        }
    }

    /// Starts a new BFS in O(1) without clearing `visit_stamp`.
    pub fn begin_bfs(&mut self) {
        if self.current_visit_stamp == u32::MAX {
            self.visit_stamp.fill(0);
            self.current_visit_stamp = 1;
        } else {
            self.current_visit_stamp += 1;
        }
    }

    /// Returns `true` if `node` has not been visited in the current BFS.
    #[inline]
    pub fn try_mark_visited(&mut self, node: u16) -> bool {
        let idx = usize::from(node);
        if self.visit_stamp[idx] == self.current_visit_stamp {
            return false;
        }
        self.visit_stamp[idx] = self.current_visit_stamp;
        true
    }

    #[inline]
    fn mark_dirty(&mut self, node: u16) {
        let idx = usize::from(node);
        if self.dirty_stamp[idx] != self.current_dirty_stamp {
            self.dirty_stamp[idx] = self.current_dirty_stamp;
            self.dirty_nodes.push(node);
        }
    }

    /// Accumulates 8.8 quantized dynamic RGB light (`u16`, saturating).
    pub fn add_light_rgb(&mut self, node: u16, r: f32, g: f32, b: f32) {
        self.mark_dirty(node);
        let idx = usize::from(node);
        let qr = (r.max(0.0) * DYN_LIGHT_SCALE)
            .round()
            .min(f32::from(u16::MAX)) as u16;
        let qg = (g.max(0.0) * DYN_LIGHT_SCALE)
            .round()
            .min(f32::from(u16::MAX)) as u16;
        let qb = (b.max(0.0) * DYN_LIGHT_SCALE)
            .round()
            .min(f32::from(u16::MAX)) as u16;
        self.l_dyn_r[idx] = self.l_dyn_r[idx].saturating_add(qr);
        self.l_dyn_g[idx] = self.l_dyn_g[idx].saturating_add(qg);
        self.l_dyn_b[idx] = self.l_dyn_b[idx].saturating_add(qb);
    }

    /// Rule 5: applies multiplicative enemy occlusion to a node.
    pub fn apply_occlusion(&mut self, node: u16, weight: f32, block: f32) {
        self.mark_dirty(node);
        let idx = usize::from(node);
        let factor = (1.0 - weight.clamp(0.0, 1.0) * block.clamp(0.0, 1.0)).max(0.0);
        self.t_free[idx] *= factor;
    }

    /// Resets only the nodes modified during the previous frame.
    pub fn reset_dirty(&mut self) {
        for &node in &self.dirty_nodes {
            let idx = usize::from(node);
            self.l_dyn_r[idx] = 0;
            self.l_dyn_g[idx] = 0;
            self.l_dyn_b[idx] = 0;
            self.t_free[idx] = 1.0;
        }
        self.dirty_nodes.clear();

        if self.current_dirty_stamp == u32::MAX {
            self.dirty_stamp.fill(0);
            self.current_dirty_stamp = 1;
        } else {
            self.current_dirty_stamp += 1;
        }
    }

    pub fn dirty_count(&self) -> usize {
        self.dirty_nodes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_layer_resets_only_touched_nodes() {
        let mut dyn_layer = DynamicLayer::new(8);
        dyn_layer.add_light_rgb(2, 0.5, 0.25, 0.0);
        dyn_layer.apply_occlusion(2, 0.7, 0.6);
        dyn_layer.apply_occlusion(5, 0.3, 0.6);

        assert_eq!(dyn_layer.dirty_count(), 2);
        assert_eq!(dyn_layer.l_dyn_r[2], 128);
        assert!((dyn_layer.t_free[2] - 0.58).abs() < 1e-6);

        dyn_layer.reset_dirty();
        assert_eq!(dyn_layer.dirty_count(), 0);
        assert_eq!(dyn_layer.l_dyn_r[2], 0);
        assert_eq!(dyn_layer.t_free[2], 1.0);
        assert_eq!(dyn_layer.t_free[5], 1.0);
    }

    #[test]
    fn bfs_stamps_avoid_clearing_array() {
        let mut dyn_layer = DynamicLayer::new(4);
        dyn_layer.begin_bfs();
        assert!(dyn_layer.try_mark_visited(1));
        assert!(!dyn_layer.try_mark_visited(1));

        dyn_layer.begin_bfs();
        assert!(dyn_layer.try_mark_visited(1));
    }
}
