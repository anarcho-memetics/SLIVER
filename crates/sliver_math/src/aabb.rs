use crate::vec3::Vec3;

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    /// Empty neutral box for incremental expansion.
    pub const EMPTY: Self = Self {
        min: Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
        max: Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
    };

    #[inline(always)]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    #[inline(always)]
    pub const fn from_point(p: Vec3) -> Self {
        Self { min: p, max: p }
    }

    #[inline(always)]
    pub fn from_triangle(p0: Vec3, p1: Vec3, p2: Vec3) -> Self {
        Self {
            min: p0.min_comp(p1).min_comp(p2),
            max: p0.max_comp(p1).max_comp(p2),
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    #[inline(always)]
    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min_comp(p);
        self.max = self.max.max_comp(p);
    }

    #[inline(always)]
    pub fn expand_aabb(&mut self, other: Self) {
        self.min = self.min.min_comp(other.min);
        self.max = self.max.max_comp(other.max);
    }

    #[inline(always)]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min_comp(other.min),
            max: self.max.max_comp(other.max),
        }
    }

    #[inline(always)]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline(always)]
    pub fn extent(&self) -> Vec3 {
        self.max - self.min
    }

    /// Surface area for SAH cost evaluation. Returns `0.0` for an empty box.
    #[inline(always)]
    pub fn surface_area(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let e = self.extent();
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    /// Squared distance from `p` to the closest point on the box (`0.0` if inside).
    #[inline(always)]
    pub fn distance_sq_to_point(&self, p: Vec3) -> f32 {
        let dx = (self.min.x - p.x).max(0.0).max(p.x - self.max.x);
        let dy = (self.min.y - p.y).max(0.0).max(p.y - self.max.y);
        let dz = (self.min.z - p.z).max(0.0).max(p.z - self.max.z);
        dx * dx + dy * dy + dz * dz
    }

    #[inline(always)]
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        radius >= 0.0 && self.distance_sq_to_point(center) <= radius * radius
    }

    #[inline(always)]
    pub fn intersects_aabb(&self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// NaN-safe slab test using a precomputed `inv_dir` from [`safe_inv_dir`].
    /// Returns the entry parameter `t_enter` when the ray hits within `[t_min, t_max]`.
    #[inline(always)]
    pub fn intersects_ray_inv(
        &self,
        origin: Vec3,
        inv_dir: Vec3,
        t_min: f32,
        t_max: f32,
    ) -> Option<f32> {
        if self.is_empty() {
            return None;
        }
        self.intersects_ray_inv_fast(origin, inv_dir, t_min, t_max)
    }

    /// Internal variant without the empty-box check (for valid BVH nodes).
    #[inline(always)]
    pub(crate) fn intersects_ray_inv_fast(
        &self,
        origin: Vec3,
        inv_dir: Vec3,
        mut t_min: f32,
        mut t_max: f32,
    ) -> Option<f32> {
        if !intersect_axis(
            origin.x, inv_dir.x, self.min.x, self.max.x, &mut t_min, &mut t_max,
        ) {
            return None;
        }
        if !intersect_axis(
            origin.y, inv_dir.y, self.min.y, self.max.y, &mut t_min, &mut t_max,
        ) {
            return None;
        }
        if !intersect_axis(
            origin.z, inv_dir.z, self.min.z, self.max.z, &mut t_min, &mut t_max,
        ) {
            return None;
        }
        Some(t_min)
    }

    /// Direct ray slab test without precomputing the inverse direction.
    #[inline(always)]
    pub fn intersects_ray(&self, origin: Vec3, dir: Vec3, t_min: f32, t_max: f32) -> Option<f32> {
        self.intersects_ray_inv(origin, safe_inv_dir(dir), t_min, t_max)
    }
}

/// Precomputes the component-wise reciprocal of `dir`.
/// Near-parallel axes yield `f32::INFINITY` to avoid divisions and NaNs during traversal.
#[inline(always)]
pub fn safe_inv_dir(dir: Vec3) -> Vec3 {
    const EPS: f32 = 1e-20;
    Vec3::new(
        if dir.x.abs() >= EPS {
            1.0 / dir.x
        } else {
            f32::INFINITY
        },
        if dir.y.abs() >= EPS {
            1.0 / dir.y
        } else {
            f32::INFINITY
        },
        if dir.z.abs() >= EPS {
            1.0 / dir.z
        } else {
            f32::INFINITY
        },
    )
}

#[inline(always)]
fn intersect_axis(
    o: f32,
    inv_d: f32,
    min_b: f32,
    max_b: f32,
    t_min: &mut f32,
    t_max: &mut f32,
) -> bool {
    if inv_d.is_finite() {
        let t0 = (min_b - o) * inv_d;
        let t1 = (max_b - o) * inv_d;
        let (t_lo, t_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        *t_min = (*t_min).max(t_lo);
        *t_max = (*t_max).min(t_hi);
        *t_min <= *t_max
    } else {
        o >= min_b && o <= max_b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_box_misses_ray_and_sphere() {
        assert!(Aabb::EMPTY.is_empty());
        assert_eq!(Aabb::EMPTY.surface_area(), 0.0);
        assert!(Aabb::EMPTY
            .intersects_ray(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), 0.0, 100.0)
            .is_none());
        assert!(!Aabb::EMPTY.intersects_sphere(Vec3::ZERO, 10.0));
    }

    #[test]
    fn parallel_ray_on_zero_thickness_wall_has_no_nan() {
        // Wall aligned to x = 0 (zero X thickness), ray running parallel on the same plane.
        let wall = Aabb::new(Vec3::new(0.0, 0.0, -5.0), Vec3::new(0.0, 4.0, 5.0));
        let enter = wall
            .intersects_ray(
                Vec3::new(0.0, 2.0, -10.0),
                Vec3::new(0.0, 0.0, 1.0),
                0.0,
                100.0,
            )
            .expect("should hit wall at z = -5");
        assert!((enter - 5.0).abs() < 1e-5);

        // Parallel ray outside the X plane must cleanly miss.
        assert!(wall
            .intersects_ray(
                Vec3::new(0.1, 2.0, -10.0),
                Vec3::new(0.0, 0.0, 1.0),
                0.0,
                100.0
            )
            .is_none());
    }

    #[test]
    fn sphere_and_aabb_overlaps() {
        let b = Aabb::new(Vec3::new(1.0, 1.0, 1.0), Vec3::new(3.0, 3.0, 3.0));
        assert!(b.intersects_sphere(Vec3::new(0.5, 2.0, 2.0), 0.51));
        assert!(!b.intersects_sphere(Vec3::new(0.5, 2.0, 2.0), 0.49));
        assert!(b.intersects_aabb(Aabb::new(
            Vec3::new(2.5, 2.5, 2.5),
            Vec3::new(4.0, 4.0, 4.0)
        )));
        assert!(!b.intersects_aabb(Aabb::new(
            Vec3::new(3.1, 1.0, 1.0),
            Vec3::new(4.0, 3.0, 3.0)
        )));
    }
}
