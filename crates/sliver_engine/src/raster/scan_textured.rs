//! Part of the rasterizer (see `mod.rs`).

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_textured<
    const POW2: bool,
    const FOG: bool,
    const GOURAUD: bool,
    const SPEC: bool,
    const LIGHTMAP: bool,
>(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    tex: &Texture,
    lm: Option<LightmapView<'_>>,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) {
    let shade256 = u32::from(tri.shade256);
    let has_dyn_span = tri.use_flashlight || tri.pl_mask != 0;
    let use_span_fl = LIGHTMAP || has_dyn_span;
    let per_px_gouraud = GOURAUD && !LIGHTMAP;
    let fold_gouraud = GOURAUD && LIGHTMAP;
    let tw = tex.width;
    let tw_i32 = tex.width as i32;
    let th_i32 = tex.height as i32;

    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let local_row = (y - band.y0) * band.width;
            let off = (x_start - tri.min_x as usize) as f32;
            let mut iz = tri.iz_base + tri.diz_dy * dy + tri.diz_dx * off;

            if x_start == x_end {
                let px_idx = local_row + x_start;
                if iz > band.inv_z[px_idx] {
                    band.inv_z[px_idx] = iz;
                    if FOG && iz <= fog.iz_far {
                        band.color[px_idx] = fog.packed;
                    } else {
                        let z0 = 1.0 / iz.max(1e-7);
                        let u0 = (tri.uz_base + tri.duz_dy * dy + tri.duz_dx * off) * z0;
                        let v0 = (tri.vz_base + tri.dvz_dy * dy + tri.dvz_dx * off) * z0;
                        let texel = if POW2 {
                            let du_dy = (tri.duz_dy - u0 * tri.diz_dy) * z0;
                            let dv_dy = (tri.dvz_dy - v0 * tri.diz_dy) * z0;
                            let rho2 = du_dy * du_dy + dv_dy * dv_dy;
                            let (pixels, w_mask, h_mask, w_shift, actual_mip) =
                                tex.pow2_mip(mip_from_rho2(rho2));
                            let px_mask = pixels.len().wrapping_sub(1);
                            assert!(pixels.len().is_power_of_two());
                            let uv_shift = 16 + actual_mip;
                            let tx = ((fast_floor_i64(u0 * 65536.0) >> uv_shift) as usize) & w_mask;
                            let ty = ((fast_floor_i64(v0 * 65536.0) >> uv_shift) as usize) & h_mask;
                            pixels[((ty << w_shift) | tx) & px_mask]
                        } else {
                            let tx = ((fast_floor_i64(u0 * 65536.0) >> 16) as i32)
                                .rem_euclid(tw_i32) as usize;
                            let ty = ((fast_floor_i64(v0 * 65536.0) >> 16) as i32)
                                .rem_euclid(th_i32) as usize;
                            tex.pixels[ty * tw + tx]
                        };
                        let py = y as f32 + 0.5;
                        let lit = if use_span_fl || GOURAUD {
                            let mut base = if LIGHTMAP {
                                let lmuz = tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off;
                                let lmvz = tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off;
                                sample_lightmap_bilinear(
                                    lm.unwrap(),
                                    fast_floor_nonneg_i64(lmuz * z0 * 65536.0),
                                    fast_floor_nonneg_i64(lmvz * z0 * 65536.0),
                                )
                            } else {
                                (0, 0, 0)
                            };
                            if GOURAUD {
                                let gr = (((g.r_base + g.dr_dy * dy + g.dr_dx * off)
                                    .clamp(0.0, 256.0)
                                    * 65536.0) as i32
                                    >> 16) as u32;
                                let gg = (((g.g_base + g.dg_dy * dy + g.dg_dx * off)
                                    .clamp(0.0, 256.0)
                                    * 65536.0) as i32
                                    >> 16) as u32;
                                let gb = (((g.b_base + g.db_dy * dy + g.db_dx * off)
                                    .clamp(0.0, 256.0)
                                    * 65536.0) as i32
                                    >> 16) as u32;
                                base = add_rgb256(base, (gr, gg, gb));
                            }
                            let (fr, fg, fb) = if has_dyn_span {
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
                            };
                            let m = modulate_xrgb8888(texel, fr, fg, fb);
                            if SPEC {
                                let s256 =
                                    ((eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
                                        * 65536.0) as i32
                                        >> 16)
                                        .clamp(0, 256) as u32;
                                add_specular_packed(m, s256, fr, fg, fb)
                            } else {
                                m
                            }
                        } else {
                            let m = scale_packed(texel, shade256);
                            if SPEC {
                                let s256 =
                                    ((eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
                                        * 65536.0) as i32
                                        >> 16)
                                        .clamp(0, 256) as u32;
                                add_specular_packed(m, s256, shade256, shade256, shade256)
                            } else {
                                m
                            }
                        };
                        band.color[px_idx] = if FOG && iz < fog.iz_near {
                            let t256 = ((fog.iz_near - iz) * fog.inv_iz_span) as u32;
                            lerp_packed(lit, fog.packed, t256.min(256))
                        } else {
                            lit
                        };
                    }
                    band.hiz.mark_row_dirty(y - band.y0, x_start, x_start);
                }
                continue;
            }

            let mut light_step = if per_px_gouraud {
                make_scanline_light_stepper(tri, g, dy, x_start, x_end)
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };
            let (r_row, g_row, b_row) = if fold_gouraud {
                (
                    g.r_base + g.dr_dy * dy,
                    g.g_base + g.dg_dy * dy,
                    g.b_base + g.db_dy * dy,
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            let mut uz = tri.uz_base + tri.duz_dy * dy + tri.duz_dx * off;
            let mut vz = tri.vz_base + tri.dvz_dy * dy + tri.dvz_dx * off;
            let mut lmuz = if LIGHTMAP {
                tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off
            } else {
                0.0
            };
            let mut lmvz = if LIGHTMAP {
                tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off
            } else {
                0.0
            };
            let py = y as f32 + 0.5;

            let mut z0 = 0.0f32;
            let mut u0 = 0.0f32;
            let mut v0 = 0.0f32;
            let mut lm_rgb0 = (0u32, 0u32, 0u32);
            let mut spec0 = 0.0f32;
            let mut start_valid = false;

            let mut x = x_start;
            let total_end = x_end + 1;
            let mut dirty_x0 = usize::MAX;
            let mut dirty_x1 = 0usize;
            while x < total_end {
                let remaining = total_end - x;
                let chunk = remaining.min(SPAN_SIZE);
                let end_x = x + chunk;

                let mut iz_arr = [0.0f32; SPAN_SIZE];
                let mut full_z_pass = false;
                if POW2 && chunk == SPAN_SIZE {
                    let inv_z_16: &mut [f32; SPAN_SIZE] = (&mut band.inv_z
                        [local_row + x..local_row + end_x])
                        .try_into()
                        .unwrap();
                    let mut pass_count = 0u32;
                    for i in 0..SPAN_SIZE {
                        let z = iz + tri.diz_dx * (i as f32);
                        iz_arr[i] = z;
                        pass_count += u32::from(z > inv_z_16[i]);
                    }
                    if pass_count == 0 {
                        band.stats.span_skip += 1;
                        if per_px_gouraud {
                            light_step.advance(SPAN_SIZE as i32);
                        }
                        if remaining > SPAN_SIZE {
                            let step_n = SPAN_SIZE as f32;
                            iz += tri.diz_dx * step_n;
                            uz += tri.duz_dx * step_n;
                            vz += tri.dvz_dx * step_n;
                            if LIGHTMAP {
                                lmuz += tri.dlmuz_dx * step_n;
                                lmvz += tri.dlmvz_dx * step_n;
                            }
                            start_valid = false;
                        }
                        x = end_x;
                        continue;
                    }
                    if pass_count == SPAN_SIZE as u32 {
                        if FOG && iz_arr[0].max(iz_arr[SPAN_SIZE - 1]) <= fog.iz_far {
                            inv_z_16.copy_from_slice(&iz_arr);
                            band.color[local_row + x..local_row + end_x].fill(fog.packed);
                            dirty_x0 = dirty_x0.min(x);
                            dirty_x1 = dirty_x1.max(end_x - 1);
                            band.stats.span_full += 1;
                            if per_px_gouraud {
                                light_step.advance(SPAN_SIZE as i32);
                            }
                            if remaining > SPAN_SIZE {
                                let step_n = SPAN_SIZE as f32;
                                iz += tri.diz_dx * step_n;
                                uz += tri.duz_dx * step_n;
                                vz += tri.dvz_dx * step_n;
                                if LIGHTMAP {
                                    lmuz += tri.dlmuz_dx * step_n;
                                    lmvz += tri.dlmvz_dx * step_n;
                                }
                                start_valid = false;
                            }
                            x = end_x;
                            continue;
                        }
                        full_z_pass = true;
                    }
                } else {
                    let iz_last = iz + tri.diz_dx * ((chunk - 1) as f32);
                    let span_max_iz = iz.max(iz_last) * (1.0 + 1e-4) + 1e-6;
                    if band.inv_z[local_row + x..local_row + end_x]
                        .iter()
                        .all(|&zb| span_max_iz <= zb)
                    {
                        band.stats.span_skip += 1;
                        if per_px_gouraud {
                            light_step.advance(chunk as i32);
                        }
                        if remaining > SPAN_SIZE {
                            let step_n = SPAN_SIZE as f32;
                            iz += tri.diz_dx * step_n;
                            uz += tri.duz_dx * step_n;
                            vz += tri.dvz_dx * step_n;
                            if LIGHTMAP {
                                lmuz += tri.dlmuz_dx * step_n;
                                lmvz += tri.dlmvz_dx * step_n;
                            }
                            start_valid = false;
                        }
                        x = end_x;
                        continue;
                    }
                }

                if !start_valid {
                    z0 = 1.0 / iz.max(1e-7);
                    u0 = uz * z0;
                    v0 = vz * z0;
                    if use_span_fl {
                        let mut base = if LIGHTMAP {
                            sample_lightmap_bilinear(
                                lm.unwrap(),
                                fast_floor_nonneg_i64(lmuz * z0 * 65536.0),
                                fast_floor_nonneg_i64(lmvz * z0 * 65536.0),
                            )
                        } else {
                            (0, 0, 0)
                        };
                        if fold_gouraud {
                            let off_x = (x - tri.min_x as usize) as f32;
                            let gi = (
                                (r_row + g.dr_dx * off_x).clamp(0.0, 256.0) as u32,
                                (g_row + g.dg_dx * off_x).clamp(0.0, 256.0) as u32,
                                (b_row + g.db_dx * off_x).clamp(0.0, 256.0) as u32,
                            );
                            base = add_rgb256(base, gi);
                        }
                        lm_rgb0 = if has_dyn_span {
                            add_rgb256(
                                base,
                                eval_span_dynamic_lights(
                                    x as f32 + 0.5,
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
                        };
                    }
                    if SPEC {
                        spec0 = eval_blinn_phong(x as f32 + 0.5, py, tri.nv, spec);
                    }
                    start_valid = true;
                }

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
                    let iz_e = iz + tri.diz_dx * steps;
                    let uz_e = uz + tri.duz_dx * steps;
                    let vz_e = vz + tri.dvz_dx * steps;
                    let z1 = 1.0 / iz_e.max(1e-7);
                    let u1 = uz_e * z1;
                    let v1 = vz_e * z1;
                    let inv_s = INV_STEPS[chunk - 1];
                    ((u1 - u0) * inv_s, (v1 - v0) * inv_s, z1, None)
                } else {
                    (0.0, 0.0, z0, None)
                };

                const SHORT_LIGHT_SPAN: usize = 8;
                let flat_span_light =
                    use_span_fl && !per_px_gouraud && remaining <= SHORT_LIGHT_SPAN;

                let mut next_lm = None;
                let mut lm_step = if use_span_fl && !flat_span_light {
                    let (lm_rgb1, span_steps) = if remaining > SPAN_SIZE {
                        let (lmuz_n, lmvz_n, mut base1) = if LIGHTMAP {
                            let ln = lmuz + tri.dlmuz_dx * (SPAN_SIZE as f32);
                            let vn = lmvz + tri.dlmvz_dx * (SPAN_SIZE as f32);
                            let b1 = sample_lightmap_bilinear(
                                lm.unwrap(),
                                fast_floor_nonneg_i64(ln * z1_span * 65536.0),
                                fast_floor_nonneg_i64(vn * z1_span * 65536.0),
                            );
                            (ln, vn, b1)
                        } else {
                            (0.0, 0.0, (0, 0, 0))
                        };
                        if fold_gouraud {
                            let off_x = (end_x - tri.min_x as usize) as f32;
                            let gi = (
                                (r_row + g.dr_dx * off_x).clamp(0.0, 256.0) as u32,
                                (g_row + g.dg_dx * off_x).clamp(0.0, 256.0) as u32,
                                (b_row + g.db_dx * off_x).clamp(0.0, 256.0) as u32,
                            );
                            base1 = add_rgb256(base1, gi);
                        }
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
                        (rgb1, SPAN_SIZE)
                    } else if chunk > 1 {
                        let mut base1 = if LIGHTMAP {
                            let steps = (chunk - 1) as f32;
                            let lmu1 = (lmuz + tri.dlmuz_dx * steps) * z1_span;
                            let lmv1 = (lmvz + tri.dlmvz_dx * steps) * z1_span;
                            sample_lightmap_bilinear(
                                lm.unwrap(),
                                fast_floor_nonneg_i64(lmu1 * 65536.0),
                                fast_floor_nonneg_i64(lmv1 * 65536.0),
                            )
                        } else {
                            (0, 0, 0)
                        };
                        if fold_gouraud {
                            let off_x = (end_x - 1 - tri.min_x as usize) as f32;
                            let gi = (
                                (r_row + g.dr_dx * off_x).clamp(0.0, 256.0) as u32,
                                (g_row + g.dg_dx * off_x).clamp(0.0, 256.0) as u32,
                                (b_row + g.db_dx * off_x).clamp(0.0, 256.0) as u32,
                            );
                            base1 = add_rgb256(base1, gi);
                        }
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
                        (rgb1, chunk - 1)
                    } else {
                        (lm_rgb0, 0)
                    };
                    LightStepper16::new_span_rgb256(lm_rgb0, lm_rgb1, span_steps)
                } else {
                    LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
                };

                let (mut spec_fp, dspec_fp, next_spec) = if SPEC {
                    let (dspec, next_s) = if remaining > SPAN_SIZE {
                        let s1 = eval_blinn_phong(end_x as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) * INV_SPAN_SIZE, Some(s1))
                    } else if chunk > SHORT_LIGHT_SPAN {
                        let s1 = eval_blinn_phong((end_x - 1) as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) * INV_STEPS[chunk - 1], None)
                    } else {
                        (0.0, None)
                    };
                    ((spec0 * 65536.0) as i32, (dspec * 65536.0) as i32, next_s)
                } else {
                    (0, 0, None)
                };

                let (pixels, w_mask, h_mask, w_shift, uv_shift) = if POW2 {
                    let du_dy = (tri.duz_dy - u0 * tri.diz_dy) * z0;
                    let dv_dy = (tri.dvz_dy - v0 * tri.diz_dy) * z0;
                    let rho2 = (du * du + dv * dv).max(du_dy * du_dy + dv_dy * dv_dy);
                    let mip = mip_from_rho2(rho2);
                    let (px, wm, hm, ws, actual_mip) = tex.pow2_mip(mip);
                    (px, wm, hm, ws, 16 + actual_mip)
                } else {
                    (tex.pixels.as_slice(), 0, 0, 0, 16)
                };

                let px_mask = pixels.len().wrapping_sub(1);
                if POW2 {
                    assert!(pixels.len().is_power_of_two());
                }
                let mut u_fp = fast_floor_i64(u0 * 65536.0);
                let mut v_fp = fast_floor_i64(v0 * 65536.0);
                let du_fp = fast_round_i64(du * 65536.0);
                let dv_fp = fast_round_i64(dv * 65536.0);

                if POW2 && full_z_pass {
                    let inv_z_16: &mut [f32; SPAN_SIZE] = (&mut band.inv_z
                        [local_row + x..local_row + end_x])
                        .try_into()
                        .unwrap();
                    let color_16: &mut [u32; SPAN_SIZE] = (&mut band.color
                        [local_row + x..local_row + end_x])
                        .try_into()
                        .unwrap();
                    inv_z_16.copy_from_slice(&iz_arr);
                    dirty_x0 = dirty_x0.min(x);
                    dirty_x1 = dirty_x1.max(end_x - 1);
                    band.stats.span_full += 1;

                    let mut texels = [0u32; SPAN_SIZE];
                    for slot in &mut texels {
                        let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                        let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                        *slot = pixels[((ty << w_shift) | tx) & px_mask];
                        u_fp = u_fp.wrapping_add(du_fp);
                        v_fp = v_fp.wrapping_add(dv_fp);
                    }

                    let mut fr_arr = [0u32; SPAN_SIZE];
                    let mut fg_arr = [0u32; SPAN_SIZE];
                    let mut fb_arr = [0u32; SPAN_SIZE];
                    if use_span_fl && per_px_gouraud {
                        for i in 0..SPAN_SIZE {
                            let (lr, lg, lb) = light_step.next_rgb();
                            let (mr, mg, mb) = lm_step.next_rgb();
                            fr_arr[i] = (mr + lr).min(256);
                            fg_arr[i] = (mg + lg).min(256);
                            fb_arr[i] = (mb + lb).min(256);
                        }
                    } else if use_span_fl {
                        for i in 0..SPAN_SIZE {
                            let (mr, mg, mb) = lm_step.next_rgb();
                            fr_arr[i] = mr;
                            fg_arr[i] = mg;
                            fb_arr[i] = mb;
                        }
                    } else if per_px_gouraud {
                        for i in 0..SPAN_SIZE {
                            let (lr, lg, lb) = light_step.next_rgb();
                            fr_arr[i] = lr;
                            fg_arr[i] = lg;
                            fb_arr[i] = lb;
                        }
                    }

                    if use_span_fl || per_px_gouraud {
                        for i in 0..SPAN_SIZE {
                            color_16[i] =
                                modulate_xrgb8888(texels[i], fr_arr[i], fg_arr[i], fb_arr[i]);
                        }
                    } else {
                        for (dst, &texel) in color_16.iter_mut().zip(texels.iter()) {
                            *dst = scale_packed(texel, shade256);
                        }
                    }

                    if SPEC {
                        let spec_end =
                            spec_fp.wrapping_add(dspec_fp.wrapping_mul((SPAN_SIZE - 1) as i32));
                        if spec_fp >= 65536 || spec_end >= 65536 {
                            let mut s_fp = spec_fp;
                            if use_span_fl || per_px_gouraud {
                                for i in 0..SPAN_SIZE {
                                    let s256 = (s_fp >> 16).clamp(0, 256) as u32;
                                    color_16[i] = add_specular_packed(
                                        color_16[i],
                                        s256,
                                        fr_arr[i],
                                        fg_arr[i],
                                        fb_arr[i],
                                    );
                                    s_fp = s_fp.wrapping_add(dspec_fp);
                                }
                            } else {
                                for dst in color_16.iter_mut() {
                                    let s256 = (s_fp >> 16).clamp(0, 256) as u32;
                                    *dst = add_specular_packed(
                                        *dst, s256, shade256, shade256, shade256,
                                    );
                                    s_fp = s_fp.wrapping_add(dspec_fp);
                                }
                            }
                        }
                    }

                    if FOG && iz_arr[0].min(iz_arr[SPAN_SIZE - 1]) < fog.iz_near {
                        let fog_packed = fog.packed;
                        let iz_near = fog.iz_near;
                        let inv_iz_span = fog.inv_iz_span;
                        for (dst, &cur_iz) in color_16.iter_mut().zip(iz_arr.iter()) {
                            let t256 = ((iz_near - cur_iz) * inv_iz_span).clamp(0.0, 256.0) as u32;
                            *dst = lerp_packed(*dst, fog_packed, t256);
                        }
                    }
                } else {
                    band.stats.span_part += 1;
                    let inv_z_slice = &mut band.inv_z[local_row + x..local_row + end_x];
                    let color_slice = &mut band.color[local_row + x..local_row + end_x];
                    let mut cur_iz = iz;
                    let mut span_wrote = false;

                    if flat_span_light {
                        let (fr, fg, fb) = lm_rgb0;
                        let s256 = if SPEC {
                            (spec_fp >> 16).clamp(0, 256) as u32
                        } else {
                            0
                        };
                        for (iz_cell, col_cell) in
                            inv_z_slice.iter_mut().zip(color_slice.iter_mut())
                        {
                            if cur_iz > *iz_cell {
                                *iz_cell = cur_iz;
                                span_wrote = true;
                                if FOG && cur_iz <= fog.iz_far {
                                    *col_cell = fog.packed;
                                } else {
                                    let texel = if POW2 {
                                        let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                                        let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                                        pixels[((ty << w_shift) | tx) & px_mask]
                                    } else {
                                        let tx = ((u_fp >> 16) as i32).rem_euclid(tw_i32) as usize;
                                        let ty = ((v_fp >> 16) as i32).rem_euclid(th_i32) as usize;
                                        pixels[ty * tw + tx]
                                    };
                                    let m = modulate_xrgb8888(texel, fr, fg, fb);
                                    let lit = if SPEC {
                                        add_specular_packed(m, s256, fr, fg, fb)
                                    } else {
                                        m
                                    };
                                    *col_cell = if FOG && cur_iz < fog.iz_near {
                                        let t256 =
                                            ((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32;
                                        lerp_packed(lit, fog.packed, t256.min(256))
                                    } else {
                                        lit
                                    };
                                }
                            }
                            cur_iz += tri.diz_dx;
                            u_fp = u_fp.wrapping_add(du_fp);
                            v_fp = v_fp.wrapping_add(dv_fp);
                        }
                    } else {
                        for (iz_cell, col_cell) in
                            inv_z_slice.iter_mut().zip(color_slice.iter_mut())
                        {
                            let (lr, lg, lb) = if per_px_gouraud {
                                light_step.next_rgb()
                            } else {
                                (0, 0, 0)
                            };
                            let (mr, mg, mb) = if use_span_fl {
                                lm_step.next_rgb()
                            } else {
                                (0, 0, 0)
                            };
                            if cur_iz > *iz_cell {
                                *iz_cell = cur_iz;
                                span_wrote = true;
                                if FOG && cur_iz <= fog.iz_far {
                                    *col_cell = fog.packed;
                                } else {
                                    let texel = if POW2 {
                                        let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                                        let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                                        pixels[((ty << w_shift) | tx) & px_mask]
                                    } else {
                                        let tx = ((u_fp >> 16) as i32).rem_euclid(tw_i32) as usize;
                                        let ty = ((v_fp >> 16) as i32).rem_euclid(th_i32) as usize;
                                        pixels[ty * tw + tx]
                                    };
                                    let lit = if use_span_fl || per_px_gouraud {
                                        let (fr, fg, fb) = if use_span_fl {
                                            if per_px_gouraud {
                                                (
                                                    (mr + lr).min(256),
                                                    (mg + lg).min(256),
                                                    (mb + lb).min(256),
                                                )
                                            } else {
                                                (mr, mg, mb)
                                            }
                                        } else {
                                            (lr, lg, lb)
                                        };
                                        let m = modulate_xrgb8888(texel, fr, fg, fb);
                                        if SPEC {
                                            let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                            add_specular_packed(m, s256, fr, fg, fb)
                                        } else {
                                            m
                                        }
                                    } else {
                                        let m = scale_packed(texel, shade256);
                                        if SPEC {
                                            let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                            add_specular_packed(
                                                m, s256, shade256, shade256, shade256,
                                            )
                                        } else {
                                            m
                                        }
                                    };
                                    *col_cell = if FOG && cur_iz < fog.iz_near {
                                        let t256 =
                                            ((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32;
                                        lerp_packed(lit, fog.packed, t256.min(256))
                                    } else {
                                        lit
                                    };
                                }
                            }
                            cur_iz += tri.diz_dx;
                            u_fp = u_fp.wrapping_add(du_fp);
                            v_fp = v_fp.wrapping_add(dv_fp);
                            if SPEC {
                                spec_fp = spec_fp.wrapping_add(dspec_fp);
                            }
                        }
                    }
                    if span_wrote {
                        dirty_x0 = dirty_x0.min(x);
                        dirty_x1 = dirty_x1.max(end_x - 1);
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
            if dirty_x0 <= dirty_x1 {
                band.hiz.mark_row_dirty(y - band.y0, dirty_x0, dirty_x1);
            }
        }
    }
}

/// Alpha-tested cutout (`BlendMode::Masked`) scanline rasterizer for grates, fences, and foliage.
/// Writes color and `inv_z` only where texel alpha >= 128 so Hi-Z stays conservative.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_textured_masked(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    tex: &Texture,
    lm: Option<LightmapView<'_>>,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) {
    let pow2 = tex.pow2.is_some();
    let use_lm = tri.use_lightmap && lm.is_some();
    let has_dyn_span = tri.use_flashlight || tri.pl_mask != 0;
    let use_span_fl = use_lm || has_dyn_span;
    let use_gouraud = tri.use_gouraud;
    let use_spec = tri.use_specular;
    let need_fog = tri.need_fog;
    let shade256 = u32::from(tri.shade256);
    let tw = tex.width;
    let tw_i32 = tex.width as i32;
    let th_i32 = tex.height as i32;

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
        let mut uz = tri.uz_base + tri.duz_dy * dy + tri.duz_dx * off;
        let mut vz = tri.vz_base + tri.dvz_dy * dy + tri.dvz_dx * off;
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
        let mut wrote = false;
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

            let (pixels, w_mask, h_mask, w_shift, uv_shift) = if pow2 {
                let du_dy = (tri.duz_dy - u0 * tri.diz_dy) * z0;
                let dv_dy = (tri.dvz_dy - v0 * tri.diz_dy) * z0;
                let rho2 = (du * du + dv * dv).max(du_dy * du_dy + dv_dy * dv_dy);
                let (px, wm, hm, ws, actual_mip) = tex.pow2_mip(mip_from_rho2(rho2));
                (px, wm, hm, ws, 16 + actual_mip)
            } else {
                (tex.pixels.as_slice(), 0, 0, 0, 16)
            };
            let px_mask = pixels.len().wrapping_sub(1);
            let mut u_fp = fast_floor_i64(u0 * 65536.0);
            let mut v_fp = fast_floor_i64(v0 * 65536.0);
            let du_fp = fast_round_i64(du * 65536.0);
            let dv_fp = fast_round_i64(dv * 65536.0);
            let mut cur_iz = iz;

            let inv_z_slice = &mut band.inv_z[local_row + x..local_row + end_x];
            let color_slice = &mut band.color[local_row + x..local_row + end_x];
            for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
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
                if cur_iz > *iz_cell {
                    let texel = if pow2 {
                        let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                        let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                        pixels[((ty << w_shift) | tx) & px_mask]
                    } else {
                        let tx = ((u_fp >> 16) as i32).rem_euclid(tw_i32) as usize;
                        let ty = ((v_fp >> 16) as i32).rem_euclid(th_i32) as usize;
                        pixels[ty * tw + tx]
                    };
                    if (texel >> 24) >= 128 {
                        *iz_cell = cur_iz;
                        wrote = true;
                        if need_fog && cur_iz <= fog.iz_far {
                            *col_cell = fog.packed;
                        } else {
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
                                let m = modulate_xrgb8888(texel, fr, fg, fb);
                                if use_spec {
                                    let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                    add_specular_packed(m, s256, fr, fg, fb)
                                } else {
                                    m
                                }
                            } else {
                                let m = scale_packed(texel, shade256);
                                if use_spec {
                                    let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                    add_specular_packed(m, s256, shade256, shade256, shade256)
                                } else {
                                    m
                                }
                            };
                            *col_cell = if need_fog && cur_iz < fog.iz_near {
                                let t256 = ((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32;
                                lerp_packed(lit, fog.packed, t256.min(256))
                            } else {
                                lit
                            };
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
        if wrote {
            band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
        }
    }
}
