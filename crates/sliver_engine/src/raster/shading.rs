//! Part of the rasterizer (see `mod.rs`).

use super::*;

/// Evaluates Blinn-Phong + grazing Fresnel specular intensity in `0.0..=256.0` for one pixel.
#[inline(always)]
pub(super) fn eval_blinn_phong(px: f32, py: f32, nv: [f32; 3], sp: SpecParams) -> f32 {
    const SPEC_GAIN: f32 = 1.15;

    let rx = (px - sp.cx) * sp.inv_focal;
    let ry = (sp.cy - py) * sp.inv_focal;
    let inv_r = 1.0 / (rx * rx + ry * ry + 1.0).sqrt();
    let vx = -rx * inv_r;
    let vy = -ry * inv_r;
    let vz = -inv_r;

    let hx = sp.l_view[0] + vx;
    let hy = sp.l_view[1] + vy;
    let hz = sp.l_view[2] + vz;
    let h_len2 = hx * hx + hy * hy + hz * hz;
    if h_len2 <= 1e-8 {
        return 0.0;
    }
    let ndh = (nv[0] * hx + nv[1] * hy + nv[2] * hz) / h_len2.sqrt();
    if ndh <= 0.0 {
        return 0.0;
    }

    let s2 = ndh * ndh;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let s16 = s8 * s8;

    let ndv = (nv[0] * vx + nv[1] * vy + nv[2] * vz).clamp(0.0, 1.0);
    let one_m = 1.0 - ndv;
    let fresnel = 0.30 + 0.70 * (one_m * one_m * one_m);

    (s16 * fresnel * SPEC_GAIN * 256.0).min(256.0)
}

#[inline(always)]
pub(super) fn add_specular_packed(lit: u32, spec256: u32, lr: u32, lg: u32, lb: u32) -> u32 {
    if spec256 == 0 {
        return lit;
    }
    let r = ((lit >> 16) & 0xFF) + ((spec256 * ((lr * lr) >> 8)) >> 8);
    let g = ((lit >> 8) & 0xFF) + ((spec256 * ((lg * lg) >> 8)) >> 8);
    let b = (lit & 0xFF) + ((spec256 * ((lb * lb) >> 8)) >> 8);
    (r.min(255) << 16) | (g.min(255) << 8) | b.min(255)
}

/// Bilinear lookup into a power-of-two lightmap atlas using `16.16` luxel coordinates.
#[inline(always)]
pub(super) fn sample_lightmap_bilinear(
    lm: LightmapView<'_>,
    u_fp: i64,
    v_fp: i64,
) -> (u32, u32, u32) {
    let su = u_fp - 32768;
    let sv = v_fp - 32768;
    let x0 = (su >> 16).clamp(0, lm.max_x as i64) as usize;
    let y0 = (sv >> 16).clamp(0, lm.max_y as i64) as usize;
    let x1 = (x0 + 1).min(lm.max_x);
    let y1 = (y0 + 1).min(lm.max_y);
    let fx = ((su >> 8) & 0xFF) as u32;
    let fy = ((sv >> 8) & 0xFF) as u32;
    let row0 = y0 << lm.w_shift;
    let row1 = y1 << lm.w_shift;
    let c0 = lerp_packed(lm.luxels[row0 + x0], lm.luxels[row0 + x1], fx);
    let c1 = lerp_packed(lm.luxels[row1 + x0], lm.luxels[row1 + x1], fx);
    let c = lerp_packed(c0, c1, fy);
    let r = ((c >> 16) & 0xFF) + ((c >> 23) & 1);
    let g = ((c >> 8) & 0xFF) + ((c >> 15) & 1);
    let b = (c & 0xFF) + ((c >> 7) & 1);
    (r, g, b)
}

/// Bilinear lookup into a `16x16` shadow decal mask (`16.16` coordinates in `[0, 16]`), returning `0..=256`.
#[inline(always)]
pub(super) fn sample_shadow_mask_bilinear(mask: &[u8; 256], u_fp: i64, v_fp: i64) -> u32 {
    let su = (u_fp - 32768).clamp(0, 15 << 16);
    let sv = (v_fp - 32768).clamp(0, 15 << 16);
    let x0 = (su >> 16) as usize;
    let y0 = (sv >> 16) as usize;
    let x1 = (x0 + 1).min(15);
    let y1 = (y0 + 1).min(15);
    let fx = ((su >> 8) & 0xFF) as u32;
    let fy = ((sv >> 8) & 0xFF) as u32;
    let r0 = y0 << 4;
    let r1 = y1 << 4;
    let top = (u32::from(mask[r0 + x0]) * (256 - fx) + u32::from(mask[r0 + x1]) * fx) >> 8;
    let bot = (u32::from(mask[r1 + x0]) * (256 - fx) + u32::from(mask[r1 + x1]) * fx) >> 8;
    let v = (top * (256 - fy) + bot * fy) >> 8;
    v + (v >> 7)
}

#[inline(always)]
pub(super) fn add_rgb256(a: (u32, u32, u32), b: (u32, u32, u32)) -> (u32, u32, u32) {
    (
        (a.0 + b.0).min(256),
        (a.1 + b.1).min(256),
        (a.2 + b.2).min(256),
    )
}

#[inline(always)]
pub(super) fn soft_compress_256(raw: f32) -> u32 {
    const THRESH: f32 = 0.85;
    const M: f32 = 1.0 - THRESH;
    let comp = if raw <= THRESH {
        raw
    } else {
        let x = raw - THRESH;
        THRESH + M * (x / (x + M))
    };
    (comp.clamp(0.0, 1.0) * 256.0) as u32
}

#[inline(always)]
pub(super) fn point_aabb_dist_sq_v(p: Vec3, min: Vec3, max: Vec3) -> f32 {
    let dx = (min.x - p.x).max(0.0).max(p.x - max.x);
    let dy = (min.y - p.y).max(0.0).max(p.y - max.y);
    let dz = (min.z - p.z).max(0.0).max(p.z - max.z);
    dx * dx + dy * dy + dz * dz
}

#[inline(always)]
pub(super) fn eval_flashlight_linear(
    rx: f32,
    ry: f32,
    z: f32,
    nv: [f32; 3],
    fl: FlashlightParams,
) -> (f32, f32, f32) {
    let r2_unit = rx * rx + ry * ry + 1.0;
    let d2 = z * z * r2_unit;
    if d2 >= fl.range_sq {
        return (0.0, 0.0, 0.0);
    }

    let cdz = z + 1.5;
    let cd2 = d2 + 3.0 * z + 2.25;
    if fl.cos_outer > 0.0 && cdz * cdz <= fl.cos_outer_sq * cd2 {
        return (0.0, 0.0, 0.0);
    }

    let ndl_unnorm = -(nv[0] * rx + nv[1] * ry + nv[2]);
    if ndl_unnorm <= 0.0 {
        return (0.0, 0.0, 0.0);
    }

    let align = cdz / cd2.sqrt();
    if align <= fl.cos_outer {
        return (0.0, 0.0, 0.0);
    }
    let ndl = ndl_unnorm / r2_unit.sqrt();
    let t = ((align - fl.cos_outer) * fl.inv_cone_span).clamp(0.0, 1.0);
    let cone = t * t * (3.0 - 2.0 * t);
    let raw_atten = 1.0 / (1.0 + fl.falloff_k * d2);
    let atten = ((raw_atten - fl.f_range) * fl.inv_range_span).clamp(0.0, 1.0);
    let facing = ndl.min(1.0).sqrt();
    let spot = fl.intensity * atten * cone * facing;
    if spot <= 0.002 {
        return (0.0, 0.0, 0.0);
    }
    (fl.color[0] * spot, fl.color[1] * spot, fl.color[2] * spot)
}

/// Evaluates the camera-mounted spotlight in view space at span endpoint `(px, py, z)`.
#[inline(always)]
pub(super) fn eval_flashlight_view(
    px: f32,
    py: f32,
    z: f32,
    nv: [f32; 3],
    fl: FlashlightParams,
) -> (u32, u32, u32) {
    let rx = (px - fl.cx) * fl.inv_focal;
    let ry = (fl.cy - py) * fl.inv_focal;
    let (r, g, b) = eval_flashlight_linear(rx, ry, z, nv, fl);
    if r <= 0.0 && g <= 0.0 && b <= 0.0 {
        return (0, 0, 0);
    }
    (
        soft_compress_256(r),
        soft_compress_256(g),
        soft_compress_256(b),
    )
}

/// Evaluates the flashlight and/or active dynamic point lights in view space at a 16 px span endpoint.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn eval_span_dynamic_lights(
    px: f32,
    py: f32,
    z: f32,
    nv: [f32; 3],
    use_fl: bool,
    pl_mask: u32,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) -> (u32, u32, u32) {
    if pl_mask == 0 {
        return if use_fl {
            eval_flashlight_view(px, py, z, nv, fl)
        } else {
            (0, 0, 0)
        };
    }

    let rx = (px - pls.cx) * pls.inv_focal;
    let ry = (pls.cy - py) * pls.inv_focal;
    let vx = rx * z;
    let vy = ry * z;

    let (mut rr, mut rg, mut rb) = if use_fl {
        eval_flashlight_linear(rx, ry, z, nv, fl)
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut mask = pl_mask;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let pl = &pls.lights[idx];
        let dx = pl.pos[0] - vx;
        let dy = pl.pos[1] - vy;
        let dz = pl.pos[2] - z;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 >= pl.range_sq {
            continue;
        }
        let (ndl, dist) = if d2 > 1e-8 {
            let dist = d2.sqrt();
            ((nv[0] * dx + nv[1] * dy + nv[2] * dz) / dist, dist)
        } else {
            (1.0, 0.0)
        };
        if ndl <= 0.0 {
            continue;
        }
        let mut vis = 1.0_f32;
        if pl.shadow_idx != u8::MAX && dist > 0.15 {
            // Light-to-point vector in view space is (-dx, -dy, -dz); rotate to world space.
            let wx = -(pls.right[0] * dx + pls.up[0] * dy + pls.forward[0] * dz);
            let wy = -(pls.right[1] * dx + pls.up[1] * dy + pls.forward[1] * dz);
            let wz = -(pls.right[2] * dx + pls.up[2] * dy + pls.forward[2] * dz);
            let bias = 0.15 + (0.04 + 0.28 * (1.0 - ndl)) * dist;
            vis = sample_shadow_cube_vis(
                &pls.shadows[pl.shadow_idx as usize],
                wx,
                wy,
                wz,
                dist,
                bias,
            );
            if vis <= 0.0 {
                continue;
            }
        }
        let lin = (1.0 - dist * pl.inv_range).max(0.0);
        let s = (lin * lin) * ndl * vis;
        rr += pl.color_int[0] * s;
        rg += pl.color_int[1] * s;
        rb += pl.color_int[2] * s;
    }

    if rr <= 1e-4 && rg <= 1e-4 && rb <= 1e-4 {
        return (0, 0, 0);
    }
    (
        soft_compress_256(rr),
        soft_compress_256(rg),
        soft_compress_256(rb),
    )
}

/// Bilinear 2x2 PCF lookup into the omnidirectional shadow cubemap, returning `0.0..=1.0`.
#[inline(always)]
fn sample_shadow_cube_vis(
    cube: &[f32; SHADOW_CUBE_TEXELS],
    wx: f32,
    wy: f32,
    wz: f32,
    dist: f32,
    bias: f32,
) -> f32 {
    let ax = wx.abs();
    let ay = wy.abs();
    let az = wz.abs();
    let (face, u, v) = if ax >= ay && ax >= az {
        let inv = 1.0 / ax.max(1e-6);
        if wx >= 0.0 {
            (0usize, -wz * inv, -wy * inv)
        } else {
            (1usize, wz * inv, -wy * inv)
        }
    } else if ay >= az {
        let inv = 1.0 / ay.max(1e-6);
        if wy >= 0.0 {
            (2usize, wx * inv, wz * inv)
        } else {
            (3usize, wx * inv, -wz * inv)
        }
    } else {
        let inv = 1.0 / az.max(1e-6);
        if wz >= 0.0 {
            (4usize, wx * inv, -wy * inv)
        } else {
            (5usize, -wx * inv, -wy * inv)
        }
    };

    let max_i = (SHADOW_CUBE_RES - 1) as f32;
    let fx = ((u * 0.5 + 0.5) * SHADOW_CUBE_RES as f32 - 0.5).clamp(0.0, max_i);
    let fy = ((v * 0.5 + 0.5) * SHADOW_CUBE_RES as f32 - 0.5).clamp(0.0, max_i);
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = (x0 + 1).min(SHADOW_CUBE_RES - 1);
    let y1 = (y0 + 1).min(SHADOW_CUBE_RES - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let base = face * (SHADOW_CUBE_RES * SHADOW_CUBE_RES);
    let r0 = base + y0 * SHADOW_CUBE_RES;
    let r1 = base + y1 * SHADOW_CUBE_RES;
    let thresh = dist - bias;
    let v00 = ((cube[r0 + x0] - thresh) * 2.5 + 0.5).clamp(0.0, 1.0);
    let v10 = ((cube[r0 + x1] - thresh) * 2.5 + 0.5).clamp(0.0, 1.0);
    let v01 = ((cube[r1 + x0] - thresh) * 2.5 + 0.5).clamp(0.0, 1.0);
    let v11 = ((cube[r1 + x1] - thresh) * 2.5 + 0.5).clamp(0.0, 1.0);

    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    top + (bot - top) * ty
}
