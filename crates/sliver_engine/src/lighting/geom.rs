//! Part of the lighting runtime (see `mod.rs`).

use super::*;

/// Squared Euclidean distance from point `p` to AABB `[min, max]` (`0.0` when inside).
#[inline]
pub(super) fn point_aabb_dist_sq(p: Vec3, min: Vec3, max: Vec3) -> f32 {
    let dx = (min.x - p.x).max(0.0).max(p.x - max.x);
    let dy = (min.y - p.y).max(0.0).max(p.y - max.y);
    let dz = (min.z - p.z).max(0.0).max(p.z - max.z);
    dx * dx + dy * dy + dz * dz
}

#[inline]
pub(super) fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Returns `true` if segment `a -> b` enters the interior of `[min, max]` before reaching `b`,
/// blocking vertices inside or behind the door slab while keeping the front jamb face lit.
#[inline]
pub(super) fn segment_enters_aabb(a: Vec3, b: Vec3, min: Vec3, max: Vec3) -> bool {
    let d = b - a;
    let (mut tmin, mut tmax) = (0.0f32, 1.0f32);
    for (orig, dir, lo, hi) in [
        (a.x, d.x, min.x, max.x),
        (a.y, d.y, min.y, max.y),
        (a.z, d.z, min.z, max.z),
    ] {
        if dir.abs() < 1e-6 {
            if orig < lo || orig > hi {
                return false;
            }
        } else {
            let inv = 1.0 / dir;
            let mut t0 = (lo - orig) * inv;
            let mut t1 = (hi - orig) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
    }
    tmin < 1.0 - 1e-4 && tmax > 1e-4
}

/// Slab test returning the segment midpoint `t_mid` inside `[min, max]` if segment `a -> b`
/// enters strictly before `b` and exits strictly after `a`.
#[inline]
pub(super) fn segment_slab_mid(a: Vec3, b: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let d = b - a;
    let (mut tmin, mut tmax) = (0.0f32, 1.0f32);
    for (orig, dir, lo, hi) in [
        (a.x, d.x, min.x, max.x),
        (a.y, d.y, min.y, max.y),
        (a.z, d.z, min.z, max.z),
    ] {
        if dir.abs() < 1e-6 {
            if orig < lo || orig > hi {
                return None;
            }
        } else {
            let inv = 1.0 / dir;
            let mut t0 = (lo - orig) * inv;
            let mut t1 = (hi - orig) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    (tmin < 1.0 - 1e-4 && tmax > 1e-4).then_some(0.5 * (tmin + tmax))
}

/// Projects AABB `[min, max]` onto unit axis `dir`, returning `(min_proj, max_proj)`.
#[inline]
pub(super) fn aabb_proj_range(min: Vec3, max: Vec3, dir: Vec3) -> (f32, f32) {
    let pmin = (if dir.x >= 0.0 { min.x } else { max.x }) * dir.x
        + (if dir.y >= 0.0 { min.y } else { max.y }) * dir.y
        + (if dir.z >= 0.0 { min.z } else { max.z }) * dir.z;
    let pmax = (if dir.x >= 0.0 { max.x } else { min.x }) * dir.x
        + (if dir.y >= 0.0 { max.y } else { min.y }) * dir.y
        + (if dir.z >= 0.0 { max.z } else { min.z }) * dir.z;
    (pmin, pmax)
}

/// Slab test for segment `a -> b` against an axis-aligned box `[min, max]`.
#[inline]
pub(super) fn segment_intersects_aabb(a: Vec3, b: Vec3, min: Vec3, max: Vec3) -> bool {
    let d = b - a;
    let (mut tmin, mut tmax) = (0.0f32, 1.0f32);
    for (orig, dir, lo, hi) in [
        (a.x, d.x, min.x, max.x),
        (a.y, d.y, min.y, max.y),
        (a.z, d.z, min.z, max.z),
    ] {
        if dir.abs() < 1e-6 {
            if orig < lo || orig > hi {
                return false;
            }
        } else {
            let inv = 1.0 / dir;
            let mut t0 = (lo - orig) * inv;
            let mut t1 = (hi - orig) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
    }
    true
}

/// Ray-vs-AABB intersection returning `(hit_t, outward_normal)` within `(1e-4, max_t]`.
#[inline]
pub(super) fn ray_intersects_aabb(
    orig: Vec3,
    dir: Vec3,
    max_t: f32,
    min: Vec3,
    max: Vec3,
) -> Option<(f32, Vec3)> {
    let (mut tmin, mut tmax) = (1e-4f32, max_t);
    let mut hit_normal = Vec3::ZERO;
    for (axis, (o, d, lo, hi)) in [
        (0usize, (orig.x, dir.x, min.x, max.x)),
        (1, (orig.y, dir.y, min.y, max.y)),
        (2, (orig.z, dir.z, min.z, max.z)),
    ] {
        if d.abs() < 1e-6 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let (t0, t1, sign) = if inv >= 0.0 {
                ((lo - o) * inv, (hi - o) * inv, -1.0f32)
            } else {
                ((hi - o) * inv, (lo - o) * inv, 1.0f32)
            };
            if t0 > tmin {
                tmin = t0;
                hit_normal = match axis {
                    0 => Vec3::new(sign, 0.0, 0.0),
                    1 => Vec3::new(0.0, sign, 0.0),
                    _ => Vec3::new(0.0, 0.0, sign),
                };
            }
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    (hit_normal.dot(hit_normal) > 0.5).then_some((tmin, hit_normal))
}
