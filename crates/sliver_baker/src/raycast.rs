use sliver_math::{Vec3, ray_triangle_range};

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
    pub fn intersects_ray(&self, origin: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32) -> bool {
        sliver_math::Aabb::new(Vec3::from_array(self.min), Vec3::from_array(self.max))
            .intersects_ray(
                Vec3::from_array(origin),
                Vec3::from_array(dir),
                t_min,
                t_max,
            )
            .is_some()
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
    ray_triangle_range(
        Vec3::from_array(origin),
        Vec3::from_array(dir),
        Vec3::from_array(tri.v0),
        Vec3::from_array(tri.v1),
        Vec3::from_array(tri.v2),
        t_min,
        t_max,
    )
    .map(|h| h.t)
}

/// Flat binary BVH for offline shadow and visibility raycasting.
#[derive(Debug, Clone)]
pub struct Bvh {
    inner: sliver_math::Bvh,
    ordered_tris: Vec<Triangle>,
}

const MAX_LEAF_TRIS: usize = 4;

impl Bvh {
    pub fn build(tris: Vec<Triangle>) -> Self {
        let bounds: Vec<sliver_math::Aabb> = tris
            .iter()
            .map(|t| {
                sliver_math::Aabb::from_triangle(
                    Vec3::from_array(t.v0),
                    Vec3::from_array(t.v1),
                    Vec3::from_array(t.v2),
                )
            })
            .collect();
        let inner = sliver_math::Bvh::build_with_leaf_size(&bounds, MAX_LEAF_TRIS);
        let ordered_tris = inner
            .prim_indices()
            .iter()
            .map(|&idx| tris[idx as usize])
            .collect();
        Self {
            inner,
            ordered_tris,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns `true` if any triangle blocks the ray on `(t_min, t_max)`.
    pub fn any_hit(&self, origin: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32) -> bool {
        let o = Vec3::from_array(origin);
        let d = Vec3::from_array(dir);
        self.inner.any_hit_leaf(o, d, t_min, t_max, |start, end| {
            for tri in &self.ordered_tris[start..end] {
                if ray_triangle_range(
                    o,
                    d,
                    Vec3::from_array(tri.v0),
                    Vec3::from_array(tri.v1),
                    Vec3::from_array(tri.v2),
                    t_min,
                    t_max,
                )
                .is_some()
                {
                    return true;
                }
            }
            false
        })
    }

    /// Returns the nearest hit `(triangle_index, distance)` in `[t_min, t_max]`, if any.
    pub fn closest_hit_tri(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<(usize, f32)> {
        let o = Vec3::from_array(origin);
        let d = Vec3::from_array(dir);
        let (slot, t, _) =
            self.inner
                .closest_hit_leaf(o, d, t_min, t_max, |start, end, mut limit| {
                    let mut best: Option<(usize, f32, ())> = None;
                    for (offset, tri) in self.ordered_tris[start..end].iter().enumerate() {
                        if let Some(hit) = ray_triangle_range(
                            o,
                            d,
                            Vec3::from_array(tri.v0),
                            Vec3::from_array(tri.v1),
                            Vec3::from_array(tri.v2),
                            t_min,
                            limit,
                        ) {
                            if hit.t < limit {
                                limit = hit.t;
                                best = Some((start + offset, hit.t, ()));
                            }
                        }
                    }
                    best
                })?;
        Some((self.inner.prim_indices()[slot] as usize, t))
    }

    /// Returns the nearest hit distance `t` in `[t_min, t_max]`, if any.
    pub fn closest_hit(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<f32> {
        self.closest_hit_tri(origin, dir, t_min, t_max)
            .map(|(_, t)| t)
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

#[inline]
pub(crate) fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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

    #[test]
    fn bvh_closest_hit_returns_nearest_plane() {
        let mut tris = wall_quad_at_x0();
        tris.push(Triangle::new(
            [3.0, 0.0, -5.0],
            [3.0, 4.0, -5.0],
            [3.0, 4.0, 5.0],
        ));
        tris.push(Triangle::new(
            [3.0, 0.0, -5.0],
            [3.0, 4.0, 5.0],
            [3.0, 0.0, 5.0],
        ));
        let bvh = Bvh::build(tris);
        let t = bvh.closest_hit([-2.0, 1.0, 0.0], [1.0, 0.0, 0.0], 1e-4, 100.0);
        assert!((t.unwrap() - 2.0).abs() < 1e-4);
        assert!(
            bvh.closest_hit([-2.0, 1.0, 0.0], [-1.0, 0.0, 0.0], 1e-4, 100.0)
                .is_none()
        );
    }
}
