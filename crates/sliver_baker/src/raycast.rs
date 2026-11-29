/// Triangle in world space used for offline visibility queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
}

impl Triangle {
    pub const fn new(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> Self {
        Self { v0, v1, v2 }
    }

    #[inline]
    pub fn aabb(&self) -> Aabb {
        Aabb {
            min: [
                self.v0[0].min(self.v1[0]).min(self.v2[0]),
                self.v0[1].min(self.v1[1]).min(self.v2[1]),
                self.v0[2].min(self.v1[2]).min(self.v2[2]),
            ],
            max: [
                self.v0[0].max(self.v1[0]).max(self.v2[0]),
                self.v0[1].max(self.v1[1]).max(self.v2[1]),
                self.v0[2].max(self.v1[2]).max(self.v2[2]),
            ],
        }
    }

    #[inline]
    pub fn centroid(&self) -> [f32; 3] {
        const THIRD: f32 = 1.0 / 3.0;
        [
            (self.v0[0] + self.v1[0] + self.v2[0]) * THIRD,
            (self.v0[1] + self.v1[1] + self.v2[1]) * THIRD,
            (self.v0[2] + self.v1[2] + self.v2[2]) * THIRD,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    pub fn expand_point(&mut self, p: [f32; 3]) {
        self.min[0] = self.min[0].min(p[0]);
        self.min[1] = self.min[1].min(p[1]);
        self.min[2] = self.min[2].min(p[2]);
        self.max[0] = self.max[0].max(p[0]);
        self.max[1] = self.max[1].max(p[1]);
        self.max[2] = self.max[2].max(p[2]);
    }

    #[inline]
    pub fn expand_aabb(&mut self, other: &Self) {
        self.expand_point(other.min);
        self.expand_point(other.max);
    }

    /// NaN-safe slab test against a ray segment `[t_min, t_max]`.
    #[inline]
    pub fn intersects_ray(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        mut t_min: f32,
        mut t_max: f32,
    ) -> bool {
        for axis in 0..3 {
            let d = dir[axis];
            if d.abs() < 1e-12 {
                if origin[axis] < self.min[axis] || origin[axis] > self.max[axis] {
                    return false;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut t0 = (self.min[axis] - origin[axis]) * inv_d;
                let mut t1 = (self.max[axis] - origin[axis]) * inv_d;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                t_min = t_min.max(t0);
                t_max = t_max.min(t1);
                if t_max < t_min {
                    return false;
                }
            }
        }
        true
    }
}

/// Double-sided Moller-Trumbore intersection. Works with unnormalized `dir`.
#[inline]
pub fn ray_triangle(
    origin: [f32; 3],
    dir: [f32; 3],
    tri: &Triangle,
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let e1 = sub3(tri.v1, tri.v0);
    let e2 = sub3(tri.v2, tri.v0);
    let p = cross3(dir, e2);
    let det = dot3(e1, p);
    if det.abs() < 1e-12 {
        return None;
    }

    let inv_det = 1.0 / det;
    let tvec = sub3(origin, tri.v0);
    let u = dot3(tvec, p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }

    let q = cross3(tvec, e1);
    let v = dot3(dir, q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }

    let t = dot3(e2, q) * inv_det;
    if t > t_min && t < t_max {
        Some(t)
    } else {
        None
    }
}

#[derive(Debug, Clone)]
enum NodeKind {
    Leaf { start: usize, count: usize },
    Branch { left: usize, right: usize },
}

#[derive(Debug, Clone)]
struct BvhNode {
    bounds: Aabb,
    kind: NodeKind,
}

/// Flat binary BVH for offline shadow and visibility raycasting.
#[derive(Debug, Clone)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    tris: Vec<Triangle>,
}

const MAX_LEAF_TRIS: usize = 4;
const MAX_BVH_DEPTH: usize = 60;

impl Bvh {
    pub fn build(mut tris: Vec<Triangle>) -> Self {
        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris,
            };
        }
        let mut nodes = Vec::with_capacity(tris.len().saturating_mul(2));
        let len = tris.len();
        build_node(&mut nodes, &mut tris, 0, len, 0);
        Self { nodes, tris }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns `true` if any triangle blocks the ray on `(t_min, t_max)`.
    pub fn any_hit(&self, origin: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let mut stack = [0usize; 64];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if !node.bounds.intersects_ray(origin, dir, t_min, t_max) {
                continue;
            }
            match node.kind {
                NodeKind::Leaf { start, count } => {
                    for tri in &self.tris[start..start + count] {
                        if ray_triangle(origin, dir, tri, t_min, t_max).is_some() {
                            return true;
                        }
                    }
                }
                NodeKind::Branch { left, right } => {
                    stack[sp] = left;
                    stack[sp + 1] = right;
                    sp += 2;
                }
            }
        }
        false
    }

    /// Returns `true` when segment `a -> b` has an unobstructed line of sight.
    #[inline]
    pub fn has_line_of_sight(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        let dir = sub3(b, a);
        if dot3(dir, dir) < 1e-12 {
            return true;
        }
        !self.any_hit(a, dir, 1e-4, 1.0 - 1e-4)
    }
}

fn build_node(
    nodes: &mut Vec<BvhNode>,
    tris: &mut [Triangle],
    start: usize,
    end: usize,
    depth: usize,
) -> usize {
    let count = end - start;
    let mut bounds = Aabb::EMPTY;
    let mut centroid_bounds = Aabb::EMPTY;
    for tri in &tris[start..end] {
        bounds.expand_aabb(&tri.aabb());
        centroid_bounds.expand_point(tri.centroid());
    }

    let node_idx = nodes.len();
    nodes.push(BvhNode {
        bounds,
        kind: NodeKind::Leaf { start, count },
    });

    if count <= MAX_LEAF_TRIS || depth >= MAX_BVH_DEPTH {
        return node_idx;
    }

    let ext = sub3(centroid_bounds.max, centroid_bounds.min);
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };

    let mid = if ext[axis] < 1e-6 {
        start + count / 2
    } else {
        let split_pos = 0.5 * (centroid_bounds.min[axis] + centroid_bounds.max[axis]);
        let mut i = start;
        let mut j = end;
        while i < j {
            if tris[i].centroid()[axis] < split_pos {
                i += 1;
            } else {
                j -= 1;
                tris.swap(i, j);
            }
        }
        if i == start || i == end {
            let fallback = start + count / 2;
            tris[start..end].select_nth_unstable_by(fallback - start, |a, b| {
                a.centroid()[axis].total_cmp(&b.centroid()[axis])
            });
            fallback
        } else {
            i
        }
    };

    let left = build_node(nodes, tris, start, mid, depth + 1);
    let right = build_node(nodes, tris, mid, end, depth + 1);
    nodes[node_idx].kind = NodeKind::Branch { left, right };
    node_idx
}

#[inline]
pub(crate) fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall_quad_at_x0() -> Vec<Triangle> {
        vec![
            Triangle::new([0.0, 0.0, -5.0], [0.0, 4.0, -5.0], [0.0, 4.0, 5.0]),
            Triangle::new([0.0, 0.0, -5.0], [0.0, 4.0, 5.0], [0.0, 0.0, 5.0]),
        ]
    }

    #[test]
    fn bvh_blocks_cross_wall_sight_and_passes_same_side() {
        let bvh = Bvh::build(wall_quad_at_x0());
        assert!(!bvh.has_line_of_sight([-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]));
        assert!(bvh.has_line_of_sight([0.15, 1.0, 0.0], [1.0, 1.0, 0.0]));
        assert!(bvh.has_line_of_sight([-1.0, 1.0, 0.0], [-0.15, 1.0, 0.0]));
        // Above the wall should remain unobstructed
        assert!(bvh.has_line_of_sight([-1.0, 5.0, 0.0], [1.0, 5.0, 0.0]));
    }
}
