//! Part of the rasterizer (see `mod.rs`).

use super::*;

#[inline(always)]
pub(super) fn fast_floor_i64(x: f32) -> i64 {
    let i = x as i64;
    i - ((x < i as f32) as i64)
}

#[inline(always)]
pub(super) fn fast_floor_nonneg_i64(x: f32) -> i64 {
    x.max(0.0) as i64
}

#[inline(always)]
pub(super) fn fast_round_i64(x: f32) -> i64 {
    if x >= 0.0 {
        (x + 0.5) as i64
    } else {
        (x - 0.5) as i64
    }
}

/// Fast `floor(log2(sqrt(rho2)))` using IEEE-754 exponent bits (zero transcendental calls).
#[inline(always)]
pub(super) fn mip_from_rho2(rho2: f32) -> usize {
    if rho2 <= 1.0 || !rho2.is_finite() {
        return 0;
    }
    let exp = ((rho2.to_bits() >> 23) & 0xFF) as i32 - 127;
    (exp >> 1).max(0) as usize
}

#[inline(always)]
pub(super) fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

#[inline(always)]
pub(super) fn vlight_to_f32(rgb: [u8; 3]) -> [f32; 3] {
    [
        (rgb[0] as u32 + (rgb[0] as u32 >> 7)) as f32,
        (rgb[1] as u32 + (rgb[1] as u32 >> 7)) as f32,
        (rgb[2] as u32 + (rgb[2] as u32 >> 7)) as f32,
    ]
}

#[inline(always)]
pub(super) fn intersect_near(a: ClipVert, b: ClipVert, near: f32) -> ClipVert {
    let t = (near - a.pos.z) / (b.pos.z - a.pos.z);
    let mut pos = a.pos.lerp(b.pos, t);
    pos.z = near;
    let uv = [
        a.uv[0] + (b.uv[0] - a.uv[0]) * t,
        a.uv[1] + (b.uv[1] - a.uv[1]) * t,
    ];
    let lm_uv = [
        a.lm_uv[0] + (b.lm_uv[0] - a.lm_uv[0]) * t,
        a.lm_uv[1] + (b.lm_uv[1] - a.lm_uv[1]) * t,
    ];
    let rgb = [
        a.rgb[0] + (b.rgb[0] - a.rgb[0]) * t,
        a.rgb[1] + (b.rgb[1] - a.rgb[1]) * t,
        a.rgb[2] + (b.rgb[2] - a.rgb[2]) * t,
    ];
    ClipVert {
        pos,
        uv,
        lm_uv,
        rgb,
    }
}

/// Clips a view-space triangle against the near plane (z = near), interpolating UVs.
pub(super) fn clip_near(
    v0: ClipVert,
    v1: ClipVert,
    v2: ClipVert,
    near: f32,
) -> ([(ClipVert, ClipVert, ClipVert); 2], usize) {
    let i0 = v0.pos.z >= near;
    let i1 = v1.pos.z >= near;
    let i2 = v2.pos.z >= near;
    let inside = i0 as usize + i1 as usize + i2 as usize;

    let z = ClipVert {
        pos: Vec3::ZERO,
        uv: [0.0, 0.0],
        lm_uv: [-1.0, -1.0],
        rgb: [0.0; 3],
    };
    let dummy = (z, z, z);
    match inside {
        0 => ([dummy, dummy], 0),
        3 => ([(v0, v1, v2), dummy], 1),
        1 => {
            let (a, b, c) = if i0 {
                (v0, v1, v2)
            } else if i1 {
                (v1, v2, v0)
            } else {
                (v2, v0, v1)
            };
            let ab = intersect_near(a, b, near);
            let ac = intersect_near(a, c, near);
            ([(a, ab, ac), dummy], 1)
        }
        _ => {
            // Two vertices inside: rotate so `c` is the clipped vertex
            let (a, b, c) = if !i2 {
                (v0, v1, v2)
            } else if !i0 {
                (v1, v2, v0)
            } else {
                (v2, v0, v1)
            };
            let bc = intersect_near(b, c, near);
            let ac = intersect_near(a, c, near);
            ([(a, b, bc), (a, bc, ac)], 2)
        }
    }
}

#[inline(always)]
pub(super) fn scale_rgb(c: [u8; 3], k: f32) -> [u8; 3] {
    [
        (c[0] as f32 * k).clamp(0.0, 255.0) as u8,
        (c[1] as f32 * k).clamp(0.0, 255.0) as u8,
        (c[2] as f32 * k).clamp(0.0, 255.0) as u8,
    ]
}

/// Scales a packed 0x00RRGGBB color by `shade256` in 0..=256 using integer arithmetic.
#[inline(always)]
pub(super) fn scale_packed(c: u32, shade256: u32) -> u32 {
    let rb = (((c & 0x00FF_00FF) * shade256) >> 8) & 0x00FF_00FF;
    let g = (((c & 0x0000_FF00) * shade256) >> 8) & 0x0000_FF00;
    rb | g
}

/// Blends two packed 0x00RRGGBB colors with t256 in 0..=256 using integer arithmetic.
#[inline(always)]
pub(super) fn lerp_packed(a: u32, b: u32, t256: u32) -> u32 {
    let inv = 256 - t256;
    let rb = (((a & 0x00FF_00FF) * inv + (b & 0x00FF_00FF) * t256) >> 8) & 0x00FF_00FF;
    let g = (((a & 0x0000_FF00) * inv + (b & 0x0000_FF00) * t256) >> 8) & 0x0000_FF00;
    rb | g
}

/// Saturating additive blend of `src * (alpha256 / 256)` onto `dst` (`0x00RRGGBB`).
#[inline(always)]
pub(super) fn add_packed_scaled(dst: u32, src: u32, alpha256: u32) -> u32 {
    let r = (((dst >> 16) & 0xFF) + ((((src >> 16) & 0xFF) * alpha256) >> 8)).min(255);
    let g = (((dst >> 8) & 0xFF) + ((((src >> 8) & 0xFF) * alpha256) >> 8)).min(255);
    let b = ((dst & 0xFF) + (((src & 0xFF) * alpha256) >> 8)).min(255);
    (r << 16) | (g << 8) | b
}

#[inline(always)]
pub(super) fn pack_rgb(r: u8, g: u8, b: u8) -> u32 {
    ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}
