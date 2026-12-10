//! Part of the lighting runtime (see `mod.rs`).

use super::*;

/// Uniform 3D CSR spatial grid for O(1) `LightGraph` node lookups regardless of graph density.
pub(super) struct NodeGrid {
    pub(super) min: Vec3,
    pub(super) inv_cell: f32,
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) nz: usize,
    pub(super) cell_offsets: Vec<u32>,
    pub(super) cell_nodes: Vec<u16>,
}

impl NodeGrid {
    pub(super) fn build(graph: &LightGraph) -> Self {
        let n = graph.num_nodes();
        if n == 0 {
            return Self {
                min: Vec3::ZERO,
                inv_cell: 0.5,
                nx: 1,
                ny: 1,
                nz: 1,
                cell_offsets: vec![0, 0],
                cell_nodes: Vec::new(),
            };
        }

        let (mut min_x, mut min_y, mut min_z) = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let (mut max_x, mut max_y, mut max_z) =
            (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for i in 0..n {
            min_x = min_x.min(graph.pos_x[i]);
            min_y = min_y.min(graph.pos_y[i]);
            min_z = min_z.min(graph.pos_z[i]);
            max_x = max_x.max(graph.pos_x[i]);
            max_y = max_y.max(graph.pos_y[i]);
            max_z = max_z.max(graph.pos_z[i]);
        }
        let min = Vec3::new(min_x - 0.1, min_y - 0.1, min_z - 0.1);
        let span_x = (max_x - min_x + 0.2).max(1.0);
        let span_y = (max_y - min_y + 0.2).max(1.0);
        let span_z = (max_z - min_z + 0.2).max(1.0);

        let mut cell_size = 2.0f32;
        let (nx, ny, nz) = loop {
            let gx = ((span_x / cell_size).ceil() as usize).max(1);
            let gy = ((span_y / cell_size).ceil() as usize).max(1);
            let gz = ((span_z / cell_size).ceil() as usize).max(1);
            if gx.saturating_mul(gy).saturating_mul(gz) <= 65_536 {
                break (gx, gy, gz);
            }
            cell_size *= 1.35;
        };
        let inv_cell = 1.0 / cell_size;
        let total_cells = nx * ny * nz;

        let mut counts = vec![0u32; total_cells];
        let cell_of = |px: f32, py: f32, pz: f32| -> usize {
            let cx =
                (((px - min.x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let cy =
                (((py - min.y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let cz =
                (((pz - min.z) * inv_cell).floor() as isize).clamp(0, nz as isize - 1) as usize;
            (cz * ny + cy) * nx + cx
        };

        for i in 0..n {
            counts[cell_of(graph.pos_x[i], graph.pos_y[i], graph.pos_z[i])] += 1;
        }

        let mut cell_offsets = Vec::with_capacity(total_cells + 1);
        let mut acc = 0u32;
        cell_offsets.push(0);
        for &c in &counts {
            acc += c;
            cell_offsets.push(acc);
        }

        let mut write_pos = cell_offsets[..total_cells].to_vec();
        let mut cell_nodes = vec![0u16; n];
        for i in 0..n {
            let c = cell_of(graph.pos_x[i], graph.pos_y[i], graph.pos_z[i]);
            let slot = write_pos[c] as usize;
            cell_nodes[slot] = i as u16;
            write_pos[c] += 1;
        }

        Self {
            min,
            inv_cell,
            nx,
            ny,
            nz,
            cell_offsets,
            cell_nodes,
        }
    }

    #[inline]
    pub(super) fn for_each_in_radius<F: FnMut(u16, f32)>(
        &self,
        graph: &LightGraph,
        pos: Vec3,
        radius: f32,
        mut f: F,
    ) {
        if self.cell_nodes.is_empty() || radius <= 0.0 {
            return;
        }
        let r2 = radius * radius;
        let x0 = (((pos.x - radius - self.min.x) * self.inv_cell).floor() as isize).max(0);
        let x1 = (((pos.x + radius - self.min.x) * self.inv_cell).floor() as isize)
            .min(self.nx as isize - 1);
        let y0 = (((pos.y - radius - self.min.y) * self.inv_cell).floor() as isize).max(0);
        let y1 = (((pos.y + radius - self.min.y) * self.inv_cell).floor() as isize)
            .min(self.ny as isize - 1);
        let z0 = (((pos.z - radius - self.min.z) * self.inv_cell).floor() as isize).max(0);
        let z1 = (((pos.z + radius - self.min.z) * self.inv_cell).floor() as isize)
            .min(self.nz as isize - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }

        for cz in z0..=z1 {
            let z_base = (cz as usize) * self.ny;
            for cy in y0..=y1 {
                let row_base = (z_base + cy as usize) * self.nx;
                for cx in x0..=x1 {
                    let cell = row_base + cx as usize;
                    let start = self.cell_offsets[cell] as usize;
                    let end = self.cell_offsets[cell + 1] as usize;
                    for &nid in &self.cell_nodes[start..end] {
                        let d2 = node_dist_sq(graph, nid, pos);
                        if d2 <= r2 {
                            f(nid, d2);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn query_nearest(
        &self,
        graph: &LightGraph,
        pos: Vec3,
        max_radius: f32,
    ) -> Option<(u16, f32)> {
        let mut best: Option<(u16, f32)> = None;
        self.for_each_in_radius(graph, pos, max_radius, |nid, d2| {
            if best.is_none_or(|(_, bd2)| d2 < bd2) {
                best = Some((nid, d2));
            }
        });
        best
    }

    /// Nearest node with unobstructed line of sight (static BVH + closed doors) and on the positive side of `normal`.
    #[inline]
    pub(super) fn query_nearest_visible(
        &self,
        graph: &LightGraph,
        bvh: &Bvh,
        valves: &[DoorValve],
        pos: Vec3,
        normal: Option<Vec3>,
        max_radius: f32,
    ) -> Option<(u16, f32)> {
        let mut best: Option<(u16, f32)> = None;
        let orig = [pos.x, pos.y, pos.z];
        self.for_each_in_radius(graph, pos, max_radius, |nid, d2| {
            if best.is_some_and(|(_, bd2)| d2 >= bd2) {
                return;
            }
            let ni = usize::from(nid);
            let np = Vec3::new(graph.pos_x[ni], graph.pos_y[ni], graph.pos_z[ni]);
            if let Some(n) = normal
                && (np - pos).dot(n) < -0.02
            {
                return;
            }
            if bvh.has_line_of_sight(orig, [np.x, np.y, np.z])
                && !door_valves_block_segment(valves, pos, np)
            {
                best = Some((nid, d2));
            }
        });
        best
    }
}

/// CSR inverse index mapping each `LightGraph` node to the static triangles bound to it.
pub(super) struct NodeTriMap {
    pub(super) offsets: Vec<u32>,
    pub(super) tris: Vec<u32>,
}

impl NodeTriMap {
    pub(super) fn build(num_nodes: usize, baked_tris: &[[BakedVertex; 3]]) -> Self {
        if num_nodes == 0 {
            return Self {
                offsets: vec![0],
                tris: Vec::new(),
            };
        }
        let mut counts = vec![0u32; num_nodes];
        let mut unique = [0u16; 12];
        for tri in baked_tris {
            let mut ulen = 0usize;
            for bv in tri {
                for k in 0..bv.binding.len() {
                    let nid = bv.binding.nodes[k];
                    if usize::from(nid) < num_nodes && !unique[..ulen].contains(&nid) {
                        unique[ulen] = nid;
                        ulen += 1;
                    }
                }
            }
            for &nid in &unique[..ulen] {
                counts[usize::from(nid)] += 1;
            }
        }

        let mut offsets = Vec::with_capacity(num_nodes + 1);
        let mut acc = 0u32;
        offsets.push(0);
        for &c in &counts {
            acc += c;
            offsets.push(acc);
        }
        let mut write_pos = offsets[..num_nodes].to_vec();
        let mut tris = vec![0u32; acc as usize];

        for (tri_idx, tri) in baked_tris.iter().enumerate() {
            let mut ulen = 0usize;
            for bv in tri {
                for k in 0..bv.binding.len() {
                    let nid = bv.binding.nodes[k];
                    if usize::from(nid) < num_nodes && !unique[..ulen].contains(&nid) {
                        unique[ulen] = nid;
                        ulen += 1;
                    }
                }
            }
            for &nid in &unique[..ulen] {
                let ni = usize::from(nid);
                tris[write_pos[ni] as usize] = tri_idx as u32;
                write_pos[ni] += 1;
            }
        }

        Self { offsets, tris }
    }

    #[inline]
    pub(super) fn tris_for_node(&self, node: usize) -> &[u32] {
        let start = self.offsets[node] as usize;
        let end = self.offsets[node + 1] as usize;
        &self.tris[start..end]
    }
}

#[inline]
pub(super) fn node_dist_sq(graph: &LightGraph, node: u16, p: Vec3) -> f32 {
    let idx = usize::from(node);
    let dx = p.x - graph.pos_x[idx];
    let dy = p.y - graph.pos_y[idx];
    let dz = p.z - graph.pos_z[idx];
    dx * dx + dy * dy + dz * dz
}

pub(super) fn find_nearest_node(graph: &LightGraph, p: Vec3) -> u16 {
    let mut best = 0u16;
    let mut best_d2 = f32::INFINITY;
    for i in 0..graph.num_nodes() {
        let d2 = node_dist_sq(graph, i as u16, p);
        if d2 < best_d2 {
            best_d2 = d2;
            best = i as u16;
        }
    }
    best
}

#[cfg(test)]
#[inline]
pub(super) fn has_node_los(graph: &LightGraph, bvh: &Bvh, node: u16, pos: Vec3, d2: f32) -> bool {
    if d2 < 1e-6 {
        return true;
    }
    let idx = usize::from(node);
    let dist = d2.sqrt();
    let inv = 1.0 / dist;
    let orig = [pos.x, pos.y, pos.z];
    let dir = [
        (graph.pos_x[idx] - pos.x) * inv,
        (graph.pos_y[idx] - pos.y) * inv,
        (graph.pos_z[idx] - pos.z) * inv,
    ];
    let t_max = (dist - 0.01).max(1e-4);
    !bvh.any_hit(orig, dir, 1e-4, t_max)
}

/// O(degree) incremental anchor tracking with full-scan fallback on teleport/spawn.
#[cfg(test)]
pub(super) fn find_visible_anchor_opt(
    graph: &LightGraph,
    bvh: &Bvh,
    pos: Vec3,
    hint: Option<u16>,
) -> Option<u16> {
    let n = graph.num_nodes();
    if n == 0 {
        return None;
    }

    if let Some(start) = hint
        && usize::from(start) < n
    {
        let mut cur = start;
        let cur_d2 = node_dist_sq(graph, cur, pos);
        let mut best_vis = if has_node_los(graph, bvh, cur, pos, cur_d2) {
            Some((cur, cur_d2))
        } else {
            None
        };

        // Greedy hill-climb over CSR neighbors toward the closest visible node.
        for _ in 0..8 {
            let mut improved = None;
            let range = graph.edge_range(cur);
            for &nb in &graph.edge_dst[range] {
                let d2 = node_dist_sq(graph, nb, pos);
                if best_vis.is_some_and(|(_, bd2)| d2 >= bd2) {
                    continue;
                }
                if has_node_los(graph, bvh, nb, pos, d2) {
                    best_vis = Some((nb, d2));
                    improved = Some(nb);
                }
            }
            if let Some(next) = improved {
                cur = next;
            } else {
                break;
            }
        }

        if let Some((node, d2)) = best_vis {
            let accept_r = graph.radius[usize::from(node)].max(3.5);
            if d2 <= accept_r * accept_r {
                return Some(node);
            }
        }
    }

    // Full-scan fallback (first frame, teleport, or occluded local neighborhood).
    let mut best_vis = None;
    let mut best_vis_d2 = f32::INFINITY;

    for i in 0..n {
        let idx = i as u16;
        let d2 = node_dist_sq(graph, idx, pos);
        if d2 >= best_vis_d2 {
            continue;
        }
        if has_node_los(graph, bvh, idx, pos, d2) {
            best_vis = Some(idx);
            best_vis_d2 = d2;
        }
    }
    best_vis
}

#[cfg(test)]
pub(super) fn find_visible_anchor(
    graph: &LightGraph,
    bvh: &Bvh,
    pos: Vec3,
    hint: Option<u16>,
) -> u16 {
    find_visible_anchor_opt(graph, bvh, pos, hint).unwrap_or_else(|| find_nearest_node(graph, pos))
}
