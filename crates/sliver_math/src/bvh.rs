use crate::aabb::{safe_inv_dir, Aabb};
use crate::frustum::{Frustum, FrustumHit};
use crate::vec3::Vec3;

/// Default leaf capacity balancing frustum culling throughput and raycast granularity.
const DEFAULT_LEAF_SIZE: usize = 6;
/// Maximum tree depth so a fixed 64-entry stack can never overflow during traversal.
const MAX_DEPTH: usize = 60;
/// Number of SAH buckets evaluated per axis.
const NUM_BINS: usize = 12;

/// Flat 32-byte BVH node (two nodes per 64-byte cache line).
/// Stored in DFS pre-order so the left child of an internal node `i` is always `i + 1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BvhNode {
    pub min: [f32; 3],
    /// If `count == 0`: right child node index. If `count > 0`: first offset into `prim_indices`.
    pub right_or_first: u32,
    pub max: [f32; 3],
    /// `0` for an internal branch; `> 0` for a leaf containing that many primitives.
    pub count: u32,
}

impl BvhNode {
    #[inline(always)]
    pub fn is_leaf(&self) -> bool {
        self.count > 0
    }

    #[inline(always)]
    pub fn aabb(&self) -> Aabb {
        Aabb::new(Vec3::from_array(self.min), Vec3::from_array(self.max))
    }
}

/// Geometry-agnostic Bounding Volume Hierarchy.
/// All queries are iterative, safe, and perform zero heap allocations per call.
#[derive(Clone, Debug, Default)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    prim_indices: Vec<u32>,
}

impl Bvh {
    /// Builds a BVH with the default leaf size.
    pub fn build(bounds: &[Aabb]) -> Self {
        Self::build_with_leaf_size(bounds, DEFAULT_LEAF_SIZE)
    }

    /// Builds a BVH with an explicit maximum number of primitives per leaf.
    pub fn build_with_leaf_size(bounds: &[Aabb], max_leaf_size: usize) -> Self {
        if bounds.is_empty() {
            return Self::default();
        }
        assert!(
            bounds.len() <= u32::MAX as usize,
            "primitive count exceeds u32 index limit"
        );

        let max_leaf = max_leaf_size.max(1);
        let mut prim_indices: Vec<u32> = (0..bounds.len() as u32).collect();
        let centroids: Vec<Vec3> = bounds.iter().map(Aabb::center).collect();
        let mut nodes = Vec::with_capacity(bounds.len().saturating_mul(2));

        let len = prim_indices.len();
        build_node(
            &mut nodes,
            &mut prim_indices,
            bounds,
            &centroids,
            0,
            len,
            0,
            max_leaf,
        );

        Self {
            nodes,
            prim_indices,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline(always)]
    pub fn nodes(&self) -> &[BvhNode] {
        &self.nodes
    }

    #[inline(always)]
    pub fn prim_indices(&self) -> &[u32] {
        &self.prim_indices
    }

    #[inline(always)]
    pub fn root_bounds(&self) -> Option<Aabb> {
        self.nodes.first().map(BvhNode::aabb)
    }

    /// Clears `out` and appends primitive indices potentially visible inside `frustum`.
    /// Uses plane masking and early whole-subtree acceptance.
    pub fn query_frustum(&self, frustum: &Frustum, out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }

        let mut stack = [(0u32, 0u8); 64];
        stack[0] = (0, frustum.initial_mask);
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (idx, mask) = stack[sp];
            let node = &self.nodes[idx as usize];

            let next_mask = if mask == 0 {
                0
            } else {
                match frustum.test_aabb_masked(node.aabb(), mask) {
                    (FrustumHit::Outside, _) => continue,
                    (FrustumHit::Inside, _) => 0,
                    (FrustumHit::Partial, m) => m,
                }
            };

            if node.is_leaf() {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                out.extend_from_slice(&self.prim_indices[start..end]);
            } else {
                stack[sp] = (node.right_or_first, next_mask);
                stack[sp + 1] = (idx + 1, next_mask);
                sp += 2;
            }
        }
    }

    /// Clears `out`, appends coalesced `[start, end)` leaf ranges into `prim_indices()`
    /// potentially visible inside `frustum`, and returns the total candidate primitive count.
    pub fn query_frustum_ranges(&self, frustum: &Frustum, out: &mut Vec<(u32, u32)>) -> usize {
        out.clear();
        if self.nodes.is_empty() {
            return 0;
        }

        let mut total = 0usize;
        let mut stack = [(0u32, 0u8); 64];
        stack[0] = (0, frustum.initial_mask);
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (idx, mask) = stack[sp];
            let node = &self.nodes[idx as usize];

            let next_mask = if mask == 0 {
                0
            } else {
                match frustum.test_aabb_masked(node.aabb(), mask) {
                    (FrustumHit::Outside, _) => continue,
                    (FrustumHit::Inside, _) => 0,
                    (FrustumHit::Partial, m) => m,
                }
            };

            if node.is_leaf() {
                let start = node.right_or_first;
                let end = start + node.count;
                total += node.count as usize;
                if let Some(last) = out.last_mut() {
                    if last.1 == start {
                        last.1 = end;
                        continue;
                    }
                }
                out.push((start, end));
            } else {
                stack[sp] = (node.right_or_first, next_mask);
                stack[sp + 1] = (idx + 1, next_mask);
                sp += 2;
            }
        }
        total
    }

    /// Visits each leaf slice `&[u32]` potentially visible inside `frustum` with zero allocations.
    pub fn query_frustum_leaves<F>(&self, frustum: &Frustum, mut on_leaf: F)
    where
        F: FnMut(&[u32]),
    {
        if self.nodes.is_empty() {
            return;
        }

        let mut stack = [(0u32, 0u8); 64];
        stack[0] = (0, frustum.initial_mask);
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (idx, mask) = stack[sp];
            let node = &self.nodes[idx as usize];

            let next_mask = if mask == 0 {
                0
            } else {
                match frustum.test_aabb_masked(node.aabb(), mask) {
                    (FrustumHit::Outside, _) => continue,
                    (FrustumHit::Inside, _) => 0,
                    (FrustumHit::Partial, m) => m,
                }
            };

            if node.is_leaf() {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                on_leaf(&self.prim_indices[start..end]);
            } else {
                stack[sp] = (node.right_or_first, next_mask);
                stack[sp + 1] = (idx + 1, next_mask);
                sp += 2;
            }
        }
    }

    /// Clears `out` and appends primitive indices whose bounds intersect `(center, radius)`.
    pub fn query_sphere(&self, center: Vec3, radius: f32, out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() || radius < 0.0 {
            return;
        }

        let mut stack = [0u32; 64];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let node = &self.nodes[idx as usize];
            if !node.aabb().intersects_sphere(center, radius) {
                continue;
            }
            if node.is_leaf() {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                out.extend_from_slice(&self.prim_indices[start..end]);
            } else {
                stack[sp] = node.right_or_first;
                stack[sp + 1] = idx + 1;
                sp += 2;
            }
        }
    }

    /// Clears `out` and appends primitive indices whose bounds intersect `query_box`.
    pub fn query_aabb(&self, query_box: Aabb, out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() || query_box.is_empty() {
            return;
        }

        let mut stack = [0u32; 64];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let node = &self.nodes[idx as usize];
            if !node.aabb().intersects_aabb(query_box) {
                continue;
            }
            if node.is_leaf() {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                out.extend_from_slice(&self.prim_indices[start..end]);
            } else {
                stack[sp] = node.right_or_first;
                stack[sp + 1] = idx + 1;
                sp += 2;
            }
        }
    }

    /// Returns `true` if `test_leaf(start, end)` returns `true` for any leaf hit on `(t_min, t_max)`.
    /// Lets callers storing primitives in `prim_indices()` order scan leaves sequentially in L1.
    pub fn any_hit_leaf<F>(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
        mut test_leaf: F,
    ) -> bool
    where
        F: FnMut(usize, usize) -> bool,
    {
        if self.nodes.is_empty() || t_max <= t_min {
            return false;
        }
        let inv_dir = safe_inv_dir(dir);
        if self.nodes[0]
            .aabb()
            .intersects_ray_inv_fast(origin, inv_dir, t_min, t_max)
            .is_none()
        {
            return false;
        }

        let mut stack = [0u32; 64];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let node = &self.nodes[idx as usize];

            if node.is_leaf() {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                if test_leaf(start, end) {
                    return true;
                }
            } else {
                let left = idx + 1;
                let right = node.right_or_first;
                let hit_l = self.nodes[left as usize]
                    .aabb()
                    .intersects_ray_inv_fast(origin, inv_dir, t_min, t_max);
                let hit_r = self.nodes[right as usize]
                    .aabb()
                    .intersects_ray_inv_fast(origin, inv_dir, t_min, t_max);

                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            stack[sp] = right;
                            stack[sp + 1] = left;
                        } else {
                            stack[sp] = left;
                            stack[sp + 1] = right;
                        }
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = left;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = right;
                        sp += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        false
    }

    /// Returns `true` if any primitive blocks the ray on `(t_min, t_max)`.
    /// Visits the closer child first to terminate occlusion queries early.
    pub fn any_hit<F>(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
        mut test_prim: F,
    ) -> bool
    where
        F: FnMut(u32) -> bool,
    {
        self.any_hit_leaf(origin, dir, t_min, t_max, |start, end| {
            for &prim_idx in &self.prim_indices[start..end] {
                if test_prim(prim_idx) {
                    return true;
                }
            }
            false
        })
    }

    /// Finds the closest hit on `(t_min, t_max)` passing leaf slice bounds `(start, end, best_t)`.
    /// `test_leaf` should return `Some((slot, t, payload))` with `t > t_min && t < best_t`.
    pub fn closest_hit_leaf<T, F>(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
        mut test_leaf: F,
    ) -> Option<(usize, f32, T)>
    where
        F: FnMut(usize, usize, f32) -> Option<(usize, f32, T)>,
    {
        if self.nodes.is_empty() || t_max <= t_min {
            return None;
        }
        let inv_dir = safe_inv_dir(dir);
        let t_root = self.nodes[0]
            .aabb()
            .intersects_ray_inv_fast(origin, inv_dir, t_min, t_max)?;

        let mut stack = [(0u32, 0.0f32); 64];
        stack[0] = (0, t_root);
        let mut sp = 1usize;

        let mut best_t = t_max;
        let mut best: Option<(usize, f32, T)> = None;

        while sp > 0 {
            sp -= 1;
            let (idx, t_enter) = stack[sp];
            if t_enter >= best_t {
                continue;
            }
            let node = &self.nodes[idx as usize];

            if node.is_leaf() {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                if let Some((slot, t, payload)) = test_leaf(start, end, best_t) {
                    if t > t_min && t < best_t {
                        best_t = t;
                        best = Some((slot, t, payload));
                    }
                }
            } else {
                let left = idx + 1;
                let right = node.right_or_first;
                let hit_l = self.nodes[left as usize]
                    .aabb()
                    .intersects_ray_inv_fast(origin, inv_dir, t_min, best_t);
                let hit_r = self.nodes[right as usize]
                    .aabb()
                    .intersects_ray_inv_fast(origin, inv_dir, t_min, best_t);

                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            stack[sp] = (right, tr);
                            stack[sp + 1] = (left, tl);
                        } else {
                            stack[sp] = (left, tl);
                            stack[sp + 1] = (right, tr);
                        }
                        sp += 2;
                    }
                    (Some(tl), None) => {
                        stack[sp] = (left, tl);
                        sp += 1;
                    }
                    (None, Some(tr)) => {
                        stack[sp] = (right, tr);
                        sp += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Finds the closest hit along the ray on `(t_min, t_max)`.
    /// `test_prim(prim_idx, t_limit)` should return `Some((t, payload))` only when `t < t_limit`.
    pub fn closest_hit<T, F>(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
        mut test_prim: F,
    ) -> Option<(u32, f32, T)>
    where
        F: FnMut(u32, f32) -> Option<(f32, T)>,
    {
        self.closest_hit_leaf(origin, dir, t_min, t_max, |start, end, mut limit| {
            let mut best: Option<(usize, f32, T)> = None;
            for (offset, &prim_idx) in self.prim_indices[start..end].iter().enumerate() {
                if let Some((t, payload)) = test_prim(prim_idx, limit) {
                    if t > t_min && t < limit {
                        limit = t;
                        best = Some((start + offset, t, payload));
                    }
                }
            }
            best
        })
        .map(|(slot, t, payload)| (self.prim_indices[slot], t, payload))
    }

    /// Traverses the BVH front-to-back relative to `origin`, culled against `frustum`.
    /// For internal nodes calls `visitor(bounds, None)`: returning `false` prunes the subtree
    /// (hook designed for Phase 1.3 Hi-Z occlusion).
    /// For leaves calls `visitor(bounds, Some(leaf_indices))`.
    pub fn traverse_front_to_back<F>(&self, origin: Vec3, frustum: &Frustum, mut visitor: F)
    where
        F: FnMut(Aabb, Option<&[u32]>) -> bool,
    {
        if self.nodes.is_empty() {
            return;
        }

        let mut stack = [(0u32, 0u8); 64];
        stack[0] = (0, frustum.initial_mask);
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (idx, mask) = stack[sp];
            let node = &self.nodes[idx as usize];
            let bounds = node.aabb();

            let next_mask = if mask == 0 {
                0
            } else {
                match frustum.test_aabb_masked(bounds, mask) {
                    (FrustumHit::Outside, _) => continue,
                    (FrustumHit::Inside, _) => 0,
                    (FrustumHit::Partial, m) => m,
                }
            };

            if node.is_leaf() {
                let start = node.right_or_first as usize;
                let end = start + node.count as usize;
                let _ = visitor(bounds, Some(&self.prim_indices[start..end]));
            } else {
                if !visitor(bounds, None) {
                    continue;
                }
                let left = idx + 1;
                let right = node.right_or_first;
                let dl = self.nodes[left as usize]
                    .aabb()
                    .distance_sq_to_point(origin);
                let dr = self.nodes[right as usize]
                    .aabb()
                    .distance_sq_to_point(origin);
                if dl <= dr {
                    stack[sp] = (right, next_mask);
                    stack[sp + 1] = (left, next_mask);
                } else {
                    stack[sp] = (left, next_mask);
                    stack[sp + 1] = (right, next_mask);
                }
                sp += 2;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SahBin {
    bounds: Aabb,
    count: u32,
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    nodes: &mut Vec<BvhNode>,
    prim_indices: &mut [u32],
    bounds: &[Aabb],
    centroids: &[Vec3],
    start: usize,
    end: usize,
    depth: usize,
    max_leaf: usize,
) -> usize {
    let count = end - start;
    let mut node_bounds = Aabb::EMPTY;
    let mut centroid_bounds = Aabb::EMPTY;
    for &prim_idx in &prim_indices[start..end] {
        node_bounds.expand_aabb(bounds[prim_idx as usize]);
        centroid_bounds.expand_point(centroids[prim_idx as usize]);
    }

    let node_idx = nodes.len();
    nodes.push(BvhNode {
        min: node_bounds.min.to_array(),
        right_or_first: start as u32,
        max: node_bounds.max.to_array(),
        count: count as u32,
    });

    if count <= max_leaf || depth >= MAX_DEPTH {
        return node_idx;
    }

    // Evaluate binned SAH across all three axes.
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split = 0.0f32;
    let mut widest_axis = 0usize;
    let mut max_ext = 0.0f32;

    for axis in 0..3 {
        let min_c = centroid_bounds.min.axis(axis);
        let ext_c = centroid_bounds.max.axis(axis) - min_c;
        if ext_c > max_ext {
            max_ext = ext_c;
            widest_axis = axis;
        }
        if ext_c < 1e-6 {
            continue;
        }

        let mut bins = [SahBin {
            bounds: Aabb::EMPTY,
            count: 0,
        }; NUM_BINS];
        let scale = (NUM_BINS as f32) / ext_c;

        for &prim_idx in &prim_indices[start..end] {
            let c = centroids[prim_idx as usize].axis(axis);
            let mut b = ((c - min_c) * scale) as usize;
            if b >= NUM_BINS {
                b = NUM_BINS - 1;
            }
            bins[b].count += 1;
            bins[b].bounds.expand_aabb(bounds[prim_idx as usize]);
        }

        let mut left_area = [0.0f32; NUM_BINS - 1];
        let mut left_count = [0u32; NUM_BINS - 1];
        let mut accum_box = Aabb::EMPTY;
        let mut accum_count = 0u32;
        for k in 0..(NUM_BINS - 1) {
            if bins[k].count > 0 {
                accum_box.expand_aabb(bins[k].bounds);
                accum_count += bins[k].count;
            }
            left_area[k] = accum_box.surface_area();
            left_count[k] = accum_count;
        }

        let mut right_box = Aabb::EMPTY;
        let mut right_count = 0u32;
        let step = ext_c / (NUM_BINS as f32);
        for k in (1..NUM_BINS).rev() {
            if bins[k].count > 0 {
                right_box.expand_aabb(bins[k].bounds);
                right_count += bins[k].count;
            }
            let lc = left_count[k - 1];
            if lc > 0 && right_count > 0 {
                let cost = left_area[k - 1] * (lc as f32)
                    + right_box.surface_area() * (right_count as f32);
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = min_c + (k as f32) * step;
                }
            }
        }
    }

    let mid = if best_cost.is_finite() {
        let mut i = start;
        let mut j = end;
        while i < j {
            if centroids[prim_indices[i] as usize].axis(best_axis) < best_split {
                i += 1;
            } else {
                j -= 1;
                prim_indices.swap(i, j);
            }
        }
        if i == start || i == end {
            median_partition(prim_indices, centroids, start, end, best_axis)
        } else {
            i
        }
    } else if max_ext >= 1e-6 {
        median_partition(prim_indices, centroids, start, end, widest_axis)
    } else {
        start + count / 2
    };

    let left_idx = build_node(
        nodes,
        prim_indices,
        bounds,
        centroids,
        start,
        mid,
        depth + 1,
        max_leaf,
    );
    debug_assert_eq!(left_idx, node_idx + 1);

    let right_idx = build_node(
        nodes,
        prim_indices,
        bounds,
        centroids,
        mid,
        end,
        depth + 1,
        max_leaf,
    );

    nodes[node_idx].right_or_first = right_idx as u32;
    nodes[node_idx].count = 0;
    node_idx
}

fn median_partition(
    prim_indices: &mut [u32],
    centroids: &[Vec3],
    start: usize,
    end: usize,
    axis: usize,
) -> usize {
    let mid = start + (end - start) / 2;
    prim_indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        centroids[a as usize]
            .axis(axis)
            .total_cmp(&centroids[b as usize].axis(axis))
    });
    mid
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ray::ray_triangle;

    #[test]
    fn bvh_node_is_exactly_32_bytes() {
        assert_eq!(core::mem::size_of::<BvhNode>(), 32);
    }

    #[test]
    fn frustum_and_sphere_queries_match_linear_scan() {
        let mut boxes = Vec::new();
        for x in -4..=4 {
            for z in -10..=2 {
                let p = Vec3::new(x as f32 * 3.0, 0.0, z as f32 * 3.0);
                boxes.push(Aabb::new(
                    p - Vec3::new(0.5, 0.5, 0.5),
                    p + Vec3::new(0.5, 0.5, 0.5),
                ));
            }
        }
        let bvh = Bvh::build(&boxes);

        let width = 640.0;
        let height = 360.0;
        let focal = (height * 0.5) / (60.0_f32.to_radians() * 0.5).tan();
        let frustum = Frustum::from_camera(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            width,
            height,
            focal,
            0.1,
            Some(25.0),
        );

        let mut visible = Vec::new();
        bvh.query_frustum(&frustum, &mut visible);
        visible.sort_unstable();

        // Every box visible in a linear scan must be returned (zero false negatives).
        for (i, &b) in boxes.iter().enumerate() {
            if frustum.test_aabb(b) != FrustumHit::Outside {
                assert!(
                    visible.binary_search(&(i as u32)).is_ok(),
                    "missing visible primitive {i}"
                );
            }
        }
        assert!(visible.len() < boxes.len());

        // Compare sphere query against exact linear scan.
        let center = Vec3::new(0.0, 0.0, -6.0);
        let radius = 4.2;
        let mut in_sphere = Vec::new();
        bvh.query_sphere(center, radius, &mut in_sphere);
        in_sphere.sort_unstable();

        for (i, &b) in boxes.iter().enumerate() {
            if b.intersects_sphere(center, radius) {
                assert!(
                    in_sphere.binary_search(&(i as u32)).is_ok(),
                    "missing primitive {i} in sphere query"
                );
            }
        }
    }

    #[test]
    fn closest_hit_and_any_hit_against_triangles() {
        let tris = [
            (
                Vec3::new(-2.0, -2.0, -4.0),
                Vec3::new(2.0, -2.0, -4.0),
                Vec3::new(0.0, 2.0, -4.0),
            ),
            (
                Vec3::new(-2.0, -2.0, -10.0),
                Vec3::new(2.0, -2.0, -10.0),
                Vec3::new(0.0, 2.0, -10.0),
            ),
        ];
        let boxes: Vec<Aabb> = tris
            .iter()
            .map(|&(a, b, c)| Aabb::from_triangle(a, b, c))
            .collect();
        let bvh = Bvh::build_with_leaf_size(&boxes, 1);

        let origin = Vec3::ZERO;
        let dir = Vec3::new(0.0, 0.0, -1.0);

        let (idx, t, _) = bvh
            .closest_hit(origin, dir, 1e-6, 100.0, |i, limit| {
                let (a, b, c) = tris[i as usize];
                ray_triangle(origin, dir, a, b, c, limit).map(|h| (h.t, h))
            })
            .expect("should hit the closer triangle");
        assert_eq!(idx, 0);
        assert!((t - 4.0).abs() < 1e-4);

        assert!(bvh.any_hit(origin, dir, 1e-6, 5.0, |i| {
            let (a, b, c) = tris[i as usize];
            ray_triangle(origin, dir, a, b, c, 5.0).is_some()
        }));
        assert!(!bvh.any_hit(origin, dir, 1e-6, 3.5, |i| {
            let (a, b, c) = tris[i as usize];
            ray_triangle(origin, dir, a, b, c, 3.5).is_some()
        }));
    }

    #[test]
    fn front_to_back_traversal_visits_closer_node_first() {
        let boxes = vec![
            Aabb::new(Vec3::new(-0.5, -0.5, -20.0), Vec3::new(0.5, 0.5, -19.0)),
            Aabb::new(Vec3::new(-0.5, -0.5, -3.0), Vec3::new(0.5, 0.5, -2.0)),
        ];
        let bvh = Bvh::build_with_leaf_size(&boxes, 1);
        let focal = 180.0 / (30.0_f32.to_radians()).tan();
        let frustum = Frustum::from_camera(
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            640.0,
            360.0,
            focal,
            0.1,
            Some(50.0),
        );

        let mut order = Vec::new();
        bvh.traverse_front_to_back(Vec3::ZERO, &frustum, |_bounds, leaf| {
            if let Some(indices) = leaf {
                order.extend_from_slice(indices);
            }
            true
        });
        assert_eq!(order, vec![1, 0]);
    }

    #[test]
    fn frustum_ranges_match_query_frustum_in_exact_order() {
        let mut boxes = Vec::new();
        for x in -4..=4 {
            for z in -10..=2 {
                let p = Vec3::new(x as f32 * 3.0, 0.0, z as f32 * 3.0);
                boxes.push(Aabb::new(
                    p - Vec3::new(0.5, 0.5, 0.5),
                    p + Vec3::new(0.5, 0.5, 0.5),
                ));
            }
        }
        let bvh = Bvh::build(&boxes);
        let focal = 180.0 / (30.0_f32.to_radians()).tan();
        let frustum = Frustum::from_camera(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            640.0,
            360.0,
            focal,
            0.1,
            Some(25.0),
        );

        let mut flat = Vec::new();
        bvh.query_frustum(&frustum, &mut flat);

        let mut ranges = Vec::new();
        let count = bvh.query_frustum_ranges(&frustum, &mut ranges);
        assert_eq!(count, flat.len());

        let mut expanded = Vec::with_capacity(count);
        for (s, e) in ranges {
            expanded.extend_from_slice(&bvh.prim_indices()[s as usize..e as usize]);
        }
        assert_eq!(expanded, flat);
    }
}
