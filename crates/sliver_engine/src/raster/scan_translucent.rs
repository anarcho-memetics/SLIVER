//! Part of the rasterizer (see `mod.rs`).

use super::*;

/// Back-to-front translucent (`BlendMode::Translucent`) and additive (`BlendMode::Additive`)
/// scanline rasterizer with read-only Z-testing against `band.inv_z`.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_translucent(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    tex: Option<&Texture>,
    lm: Option<LightmapView<'_>>,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) {
    let is_additive = tri.blend == BlendMode::Additive;
    let use_lm = tri.use_lightmap && lm.is_some();
    let has_dyn_span = tri.use_flashlight || tri.pl_mask != 0;
    let use_span_fl = use_lm || has_dyn_span;
    let use_gouraud = tri.use_gouraud;
    let use_spec = tri.use_specular;
    let need_fog = tri.need_fog;
    let shade256 = u32::from(tri.shade256);
    let solid_packed = tri.solid_packed;
    let op256 = u32::from(tri.opacity256);
    let (pow2, tw, tw_i32, th_i32, tex_has_alpha) = match tex {
        Some(t) => (
            t.pow2.is_some(),
            t.width,
            t.width as i32,
            t.height as i32,
            t.has_alpha,
        ),
        None => (false, 0, 0, 0, false),
    };

    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) else {
            continue;
        };

        let mut light_step = if use_gouraud {
            make_scanline_light_stepper(tri, g, dy, x_start, x_end)
        } else {
            LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
        };
        let local_row = (y - band.y0) * band.width;
        let off = (x_start - tri.min_x as usize) as f32;
        let mut iz = tri.iz_base + tri.diz_dy * dy + tri.diz_dx * off;
        let mut uz = if tex.is_some() {
            tri.uz_base + tri.duz_dy * dy + tri.duz_dx * off
        } else {
            0.0
        };
        let mut vz = if tex.is_some() {
            tri.vz_base + tri.dvz_dy * dy + tri.dvz_dx * off
        } else {
            0.0
        };
        let mut z0 = 1.0 / iz.max(1e-7);
        let mut u0 = uz * z0;
        let mut v0 = vz * z0;
        let mut lmuz = if use_lm {
            tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off
        } else {
            0.0
        };
        let mut lmvz = if use_lm {
            tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off
        } else {
            0.0
        };
        let py = y as f32 + 0.5;
        let mut lm_rgb0 = if use_span_fl {
            let base = if use_lm {
                sample_lightmap_bilinear(
                    lm.unwrap(),
                    fast_floor_i64(lmuz * z0 * 65536.0),
                    fast_floor_i64(lmvz * z0 * 65536.0),
                )
            } else {
                (0, 0, 0)
            };
            if has_dyn_span {
                add_rgb256(
                    base,
                    eval_span_dynamic_lights(
                        x_start as f32 + 0.5,
                        py,
                        z0,
                        tri.nv,
                        tri.use_flashlight,
                        tri.pl_mask,
                        fl,
                        pls,
                    ),
                )
            } else {
                base
            }
        } else {
            (0, 0, 0)
        };
        let mut spec0 = if use_spec {
            eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
        } else {
            0.0
        };

        let mut x = x_start;
        let total_end = x_end + 1;
        while x < total_end {
            let remaining = total_end - x;
            let chunk = remaining.min(SPAN_SIZE);
            let end_x = x + chunk;

            let (du, dv, z1_span, next_state) = if remaining > SPAN_SIZE {
                let iz_n = iz + tri.diz_dx * (SPAN_SIZE as f32);
                let uz_n = uz + tri.duz_dx * (SPAN_SIZE as f32);
                let vz_n = vz + tri.dvz_dx * (SPAN_SIZE as f32);
                let z1 = 1.0 / iz_n.max(1e-7);
                let u1 = uz_n * z1;
                let v1 = vz_n * z1;
                (
                    (u1 - u0) * INV_SPAN_SIZE,
                    (v1 - v0) * INV_SPAN_SIZE,
                    z1,
                    Some((iz_n, uz_n, vz_n, z1, u1, v1)),
                )
            } else if chunk > 1 {
                let steps = (chunk - 1) as f32;
                let z1 = 1.0 / (iz + tri.diz_dx * steps).max(1e-7);
                let u1 = (uz + tri.duz_dx * steps) * z1;
                let v1 = (vz + tri.dvz_dx * steps) * z1;
                let inv_s = 1.0 / steps;
                ((u1 - u0) * inv_s, (v1 - v0) * inv_s, z1, None)
            } else {
                (0.0, 0.0, z0, None)
            };

            let mut next_lm = None;
            let mut lm_step = if use_span_fl {
                let (lm_rgb1, span_steps) = if remaining > SPAN_SIZE {
                    let (lmuz_n, lmvz_n, base1) = if use_lm {
                        let ln = lmuz + tri.dlmuz_dx * (SPAN_SIZE as f32);
                        let vn = lmvz + tri.dlmvz_dx * (SPAN_SIZE as f32);
                        let b1 = sample_lightmap_bilinear(
                            lm.unwrap(),
                            fast_floor_i64(ln * z1_span * 65536.0),
                            fast_floor_i64(vn * z1_span * 65536.0),
                        );
                        (ln, vn, b1)
                    } else {
                        (0.0, 0.0, (0, 0, 0))
                    };
                    let rgb1 = if has_dyn_span {
                        add_rgb256(
                            base1,
                            eval_span_dynamic_lights(
                                end_x as f32 + 0.5,
                                py,
                                z1_span,
                                tri.nv,
                                tri.use_flashlight,
                                tri.pl_mask,
                                fl,
                                pls,
                            ),
                        )
                    } else {
                        base1
                    };
                    next_lm = Some((lmuz_n, lmvz_n, rgb1));
                    (rgb1, SPAN_SIZE as i32)
                } else if chunk > 1 {
                    let base1 = if use_lm {
                        let steps = (chunk - 1) as f32;
                        let lmu1 = (lmuz + tri.dlmuz_dx * steps) * z1_span;
                        let lmv1 = (lmvz + tri.dlmvz_dx * steps) * z1_span;
                        sample_lightmap_bilinear(
                            lm.unwrap(),
                            fast_floor_i64(lmu1 * 65536.0),
                            fast_floor_i64(lmv1 * 65536.0),
                        )
                    } else {
                        (0, 0, 0)
                    };
                    let rgb1 = if has_dyn_span {
                        add_rgb256(
                            base1,
                            eval_span_dynamic_lights(
                                (end_x - 1) as f32 + 0.5,
                                py,
                                z1_span,
                                tri.nv,
                                tri.use_flashlight,
                                tri.pl_mask,
                                fl,
                                pls,
                            ),
                        )
                    } else {
                        base1
                    };
                    (rgb1, (chunk - 1) as i32)
                } else {
                    (lm_rgb0, 0)
                };
                LightStepper16::new(
                    RgbLightFp16 {
                        r: (lm_rgb0.0 as i32) << 16,
                        g: (lm_rgb0.1 as i32) << 16,
                        b: (lm_rgb0.2 as i32) << 16,
                    },
                    RgbLightFp16 {
                        r: (lm_rgb1.0 as i32) << 16,
                        g: (lm_rgb1.1 as i32) << 16,
                        b: (lm_rgb1.2 as i32) << 16,
                    },
                    span_steps,
                )
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };

            let (mut spec_fp, dspec_fp, next_spec) = if use_spec {
                let (dspec, next_s) = if remaining > SPAN_SIZE {
                    let s1 = eval_blinn_phong(end_x as f32 + 0.5, py, tri.nv, spec);
                    ((s1 - spec0) * INV_SPAN_SIZE, Some(s1))
                } else if chunk > 1 {
                    let s1 = eval_blinn_phong((end_x - 1) as f32 + 0.5, py, tri.nv, spec);
                    ((s1 - spec0) / ((chunk - 1) as f32), None)
                } else {
                    (0.0, None)
                };
                ((spec0 * 65536.0) as i32, (dspec * 65536.0) as i32, next_s)
            } else {
                (0, 0, None)
            };

            let (pixels, w_mask, h_mask, w_shift, uv_shift) = match tex {
                Some(t) if pow2 => {
                    let du_dy = (tri.duz_dy - u0 * tri.diz_dy) * z0;
                    let dv_dy = (tri.dvz_dy - v0 * tri.diz_dy) * z0;
                    let rho2 = (du * du + dv * dv).max(du_dy * du_dy + dv_dy * dv_dy);
                    let (px, wm, hm, ws, actual_mip) = t.pow2_mip(mip_from_rho2(rho2));
                    (px, wm, hm, ws, 16 + actual_mip)
                }
                Some(t) => (t.pixels.as_slice(), 0, 0, 0, 16),
                None => (&[][..], 0, 0, 0, 16),
            };
            let px_mask = pixels.len().wrapping_sub(1);
            let mut u_fp = fast_floor_i64(u0 * 65536.0);
            let mut v_fp = fast_floor_i64(v0 * 65536.0);
            let du_fp = fast_round_i64(du * 65536.0);
            let dv_fp = fast_round_i64(dv * 65536.0);
            let mut cur_iz = iz;

            let inv_z_slice = &band.inv_z[local_row + x..local_row + end_x];
            let color_slice = &mut band.color[local_row + x..local_row + end_x];
            for (&iz_cell, col_cell) in inv_z_slice.iter().zip(color_slice.iter_mut()) {
                let (lr, lg, lb) = if use_gouraud {
                    light_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                let (mr, mg, mb) = if use_span_fl {
                    lm_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                if cur_iz > iz_cell {
                    let (base_col, alpha256) = if tex.is_some() {
                        let texel = if pow2 {
                            let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                            let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                            pixels[((ty << w_shift) | tx) & px_mask]
                        } else {
                            let tx = ((u_fp >> 16) as i32).rem_euclid(tw_i32) as usize;
                            let ty = ((v_fp >> 16) as i32).rem_euclid(th_i32) as usize;
                            pixels[ty * tw + tx]
                        };
                        let a256 = if tex_has_alpha {
                            let ta = (texel >> 24) + ((texel >> 31) & 1);
                            (op256 * ta) >> 8
                        } else {
                            op256
                        };
                        (texel & 0x00FF_FFFF, a256)
                    } else {
                        (solid_packed, op256)
                    };

                    if alpha256 > 0 {
                        let lit = if use_span_fl || use_gouraud {
                            let (fr, fg, fb) = if use_span_fl {
                                if use_gouraud {
                                    ((mr + lr).min(256), (mg + lg).min(256), (mb + lb).min(256))
                                } else {
                                    (mr, mg, mb)
                                }
                            } else {
                                (lr, lg, lb)
                            };
                            let m = modulate_xrgb8888(base_col, fr, fg, fb);
                            if use_spec {
                                let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                add_specular_packed(m, s256, fr, fg, fb)
                            } else {
                                m
                            }
                        } else if tex.is_some() {
                            let m = scale_packed(base_col, shade256);
                            if use_spec {
                                let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                add_specular_packed(m, s256, shade256, shade256, shade256)
                            } else {
                                m
                            }
                        } else if use_spec {
                            let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                            add_specular_packed(base_col, s256, 256, 256, 256)
                        } else {
                            base_col
                        };

                        if is_additive {
                            let eff_a = if need_fog && cur_iz < fog.iz_near {
                                if cur_iz <= fog.iz_far {
                                    0
                                } else {
                                    let t256 = (((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32)
                                        .min(256);
                                    (alpha256 * (256 - t256)) >> 8
                                }
                            } else {
                                alpha256
                            };
                            if eff_a > 0 {
                                *col_cell = add_packed_scaled(*col_cell, lit, eff_a);
                            }
                        } else {
                            let src = if need_fog && cur_iz < fog.iz_near {
                                if cur_iz <= fog.iz_far {
                                    fog.packed
                                } else {
                                    let t256 = (((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32)
                                        .min(256);
                                    lerp_packed(lit, fog.packed, t256)
                                }
                            } else {
                                lit
                            };
                            *col_cell = lerp_packed(*col_cell, src, alpha256);
                        }
                    }
                }
                cur_iz += tri.diz_dx;
                u_fp = u_fp.wrapping_add(du_fp);
                v_fp = v_fp.wrapping_add(dv_fp);
                if use_spec {
                    spec_fp = spec_fp.wrapping_add(dspec_fp);
                }
            }

            if let Some((iz_n, uz_n, vz_n, z1, u1, v1)) = next_state {
                iz = iz_n;
                uz = uz_n;
                vz = vz_n;
                z0 = z1;
                u0 = u1;
                v0 = v1;
            }
            if let Some((lmuz_n, lmvz_n, rgb1)) = next_lm {
                lmuz = lmuz_n;
                lmvz = lmvz_n;
                lm_rgb0 = rgb1;
            }
            if let Some(s1) = next_spec {
                spec0 = s1;
            }
            x = end_x;
        }
    }
}
