use crate::aabb::Aabb;
use crate::vec3::Vec3;

/// World-space plane with an inward-pointing unit normal:
/// `normal.dot(p) + d >= 0` means `p` lies on the visible side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub normal: Vec3,
    pub d: f32,
}

impl Plane {
    #[inline(always)]
    pub const fn new(normal: Vec3, d: f32) -> Self {
        Self { normal, d }
    }

    #[inline(always)]
    pub fn from_normal_point(normal: Vec3, point: Vec3) -> Self {
        let n = normal.normalize();
        Self {
            normal: n,
            d: -n.dot(point),
        }
    }

    #[inline(always)]
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        self.normal.dot(point) + self.d
    }
}

/// Classification of an AABB against the view frustum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrustumHit {
    /// Completely outside at least one active plane.
    Outside,
    /// Straddles one or more active planes; requires descending further into the BVH.
    Partial,
    /// Completely inside all active planes.
    Inside,
}

/// Six-plane view volume (near, left, right, bottom, top, and optional far).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frustum {
    pub planes: [Plane; 6],
    /// Bitmask of active planes (`0b0011_1111` with far plane, `0b0001_1111` without).
    pub initial_mask: u8,
}

impl Frustum {
    /// Builds a frustum directly from the camera's orthonormal basis (`right`, `up`, `forward`)
    /// and pixel projection parameters (`width`, `height`, `focal`) matching the rasterizer.
    #[allow(clippy::too_many_arguments)]
    pub fn from_camera(
        pos: Vec3,
        right: Vec3,
        up: Vec3,
        forward: Vec3,
        width: f32,
        height: f32,
        focal: f32,
        near: f32,
        far: Option<f32>,
    ) -> Self {
        let tx = (width * 0.5) / focal;
        let ty = (height * 0.5) / focal;

        let near_p = Plane::new(forward, -(forward.dot(pos) + near));
        let left_p = Plane::from_normal_point(right + forward * tx, pos);
        let right_p = Plane::from_normal_point(forward * tx - right, pos);
        let bottom_p = Plane::from_normal_point(up + forward * ty, pos);
        let top_p = Plane::from_normal_point(forward * ty - up, pos);

        let (far_p, initial_mask) = match far {
            Some(f) if f.is_finite() => (Plane::new(-forward, forward.dot(pos) + f), 0b0011_1111),
            _ => (Plane::new(Vec3::ZERO, 1.0), 0b0001_1111),
        };

        Self {
            planes: [near_p, left_p, right_p, bottom_p, top_p, far_p],
            initial_mask,
        }
    }

    /// Tests an AABB only against the planes enabled in `mask`.
    /// Clears the bit of each plane that the box is already completely inside.
    #[inline]
    pub fn test_aabb_masked(&self, bounds: Aabb, mask: u8) -> (FrustumHit, u8) {
        let mut next_mask = mask & self.initial_mask;
        for i in 0..6 {
            let bit = 1u8 << i;
            if (next_mask & bit) == 0 {
                continue;
            }
            let plane = self.planes[i];
            let n = plane.normal;

            // Positive vertex (p-vertex): if behind the plane, the entire box is outside.
            let px = if n.x >= 0.0 {
                bounds.max.x
            } else {
                bounds.min.x
            };
            let py = if n.y >= 0.0 {
                bounds.max.y
            } else {
                bounds.min.y
            };
            let pz = if n.z >= 0.0 {
                bounds.max.z
            } else {
                bounds.min.z
            };
            if n.x * px + n.y * py + n.z * pz + plane.d < 0.0 {
                return (FrustumHit::Outside, 0);
            }

            // Negative vertex (n-vertex): if inside, the whole subtree satisfies this plane.
            let nx = if n.x >= 0.0 {
                bounds.min.x
            } else {
                bounds.max.x
            };
            let ny = if n.y >= 0.0 {
                bounds.min.y
            } else {
                bounds.max.y
            };
            let nz = if n.z >= 0.0 {
                bounds.min.z
            } else {
                bounds.max.z
            };
            if n.x * nx + n.y * ny + n.z * nz + plane.d >= 0.0 {
                next_mask &= !bit;
            }
        }

        if next_mask == 0 {
            (FrustumHit::Inside, 0)
        } else {
            (FrustumHit::Partial, next_mask)
        }
    }

    #[inline]
    pub fn test_aabb(&self, bounds: Aabb) -> FrustumHit {
        self.test_aabb_masked(bounds, self.initial_mask).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_frustum(far: Option<f32>) -> Frustum {
        let width = 640.0;
        let height = 360.0;
        let fov_y = 60.0_f32.to_radians();
        let focal = (height * 0.5) / (fov_y * 0.5).tan();
        Frustum::from_camera(
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            width,
            height,
            focal,
            0.1,
            far,
        )
    }

    #[test]
    fn classifies_inside_outside_and_partial_boxes() {
        let f = test_frustum(Some(50.0));

        // Fully in front of the camera and centered.
        let inside = Aabb::new(Vec3::new(-1.0, -1.0, -12.0), Vec3::new(1.0, 1.0, -8.0));
        assert_eq!(f.test_aabb(inside), FrustumHit::Inside);

        // Behind the camera (+Z).
        let behind = Aabb::new(Vec3::new(-1.0, -1.0, 1.0), Vec3::new(1.0, 1.0, 5.0));
        assert_eq!(f.test_aabb(behind), FrustumHit::Outside);

        // Far to the right outside the view cone.
        let right = Aabb::new(Vec3::new(20.0, -1.0, -5.0), Vec3::new(25.0, 1.0, -3.0));
        assert_eq!(f.test_aabb(right), FrustumHit::Outside);

        // Beyond the far plane.
        let beyond = Aabb::new(Vec3::new(-1.0, -1.0, -60.0), Vec3::new(1.0, 1.0, -55.0));
        assert_eq!(f.test_aabb(beyond), FrustumHit::Outside);

        // Straddling the near plane.
        let straddle = Aabb::new(Vec3::new(-0.5, -0.5, -1.0), Vec3::new(0.5, 0.5, 0.5));
        assert_eq!(f.test_aabb(straddle), FrustumHit::Partial);
    }

    #[test]
    fn without_far_plane_keeps_distant_boxes() {
        let f = test_frustum(None);
        let very_far = Aabb::new(Vec3::new(-1.0, -1.0, -5000.0), Vec3::new(1.0, 1.0, -4990.0));
        assert_eq!(f.test_aabb(very_far), FrustumHit::Inside);
    }
}
