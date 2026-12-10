//! Part of the rasterizer (see `mod.rs`).

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_solid<const FOG: bool, const GOURAUD: bool, const SPEC: bool>(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) {
    let solid_packed = tri.solid_packed;
    let use_fl = tri.use_flashlight || tri.pl_mask != 0;

    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let mut light_step = if GOURAUD {
                make_scanline_light_stepper(tri, g, dy, x_start, x_end)
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };
            let iz_row = tri.iz_base + tri.diz_dy * dy;
            let local_row = (y - band.y0) * band.width;
            let inv_z_slice = &mut band.inv_z[local_row + x_start..=local_row + x_end];
            let color_slice = &mut band.color[local_row + x_start..=local_row + x_end];
            let mut iz = iz_row + tri.diz_dx * ((x_start - tri.min_x as usize) as f32);
            let mut wrote = false;
            let py = y as f32 + 0.5;
            let mut spec0 = if SPEC {
                eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
            } else {
                0.0
            };
            let mut spec_fp = 0i32;
            let mut dspec_fp = 0i32;
            let mut spec_rem = 0usize;
            let mut fl_rgb0 = if use_fl {
                let z0 = 1.0 / iz.max(1e-7);
                eval_span_dynamic_lights(
                    x_start as f32 + 0.5,
                    py,
                    z0,
                    tri.nv,
                    tri.use_flashlight,
                    tri.pl_mask,
                    fl,
                    pls,
                )
            } else {
                (0, 0, 0)
            };
            let mut fl_step = LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0);
            let mut fl_rem = 0usize;
            let total_end = x_end + 1;
            let mut px_x = x_start;

            for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
                if SPEC && spec_rem == 0 {
                    let remaining = total_end - px_x;
                    let chunk = remaining.min(SPAN_SIZE);
                    let (dspec, next_s) = if remaining > SPAN_SIZE {
                        let s1 =
                            eval_blinn_phong((px_x + SPAN_SIZE) as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) * INV_SPAN_SIZE, s1)
                    } else if chunk > 1 {
                        let s1 =
                            eval_blinn_phong((px_x + chunk - 1) as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) / ((chunk - 1) as f32), s1)
                    } else {
                        (0.0, spec0)
                    };
                    spec_fp = (spec0 * 65536.0) as i32;
                    dspec_fp = (dspec * 65536.0) as i32;
                    spec0 = next_s;
                    spec_rem = chunk;
                }
                if use_fl && fl_rem == 0 {
                    let remaining = total_end - px_x;
                    let chunk = remaining.min(SPAN_SIZE);
                    let (fl_rgb1, span_steps) = if remaining > SPAN_SIZE {
                        let z1 = 1.0 / (iz + tri.diz_dx * (SPAN_SIZE as f32)).max(1e-7);
                        let rgb1 = eval_span_dynamic_lights(
                            (px_x + SPAN_SIZE) as f32 + 0.5,
                            py,
                            z1,
                            tri.nv,
                            tri.use_flashlight,
                            tri.pl_mask,
                            fl,
                            pls,
                        );
                        (rgb1, SPAN_SIZE as i32)
                    } else if chunk > 1 {
                        let steps = (chunk - 1) as f32;
                        let z1 = 1.0 / (iz + tri.diz_dx * steps).max(1e-7);
                        let rgb1 = eval_span_dynamic_lights(
                            (px_x + chunk - 1) as f32 + 0.5,
                            py,
                            z1,
                            tri.nv,
                            tri.use_flashlight,
                            tri.pl_mask,
                            fl,
                            pls,
                        );
                        (rgb1, (chunk - 1) as i32)
                    } else {
                        (fl_rgb0, 0)
                    };
                    fl_step = LightStepper16::new(
                        RgbLightFp16 {
                            r: (fl_rgb0.0 as i32) << 16,
                            g: (fl_rgb0.1 as i32) << 16,
                            b: (fl_rgb0.2 as i32) << 16,
                        },
                        RgbLightFp16 {
                            r: (fl_rgb1.0 as i32) << 16,
                            g: (fl_rgb1.1 as i32) << 16,
                            b: (fl_rgb1.2 as i32) << 16,
                        },
                        span_steps,
                    );
                    fl_rgb0 = fl_rgb1;
                    fl_rem = chunk;
                }
                let (lr, lg, lb) = if GOURAUD {
                    light_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                let (mr, mg, mb) = if use_fl {
                    fl_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                if iz > *iz_cell {
                    *iz_cell = iz;
                    wrote = true;
                    let base = if GOURAUD || use_fl {
                        let (fr, fg, fb) = if GOURAUD {
                            if use_fl {
                                ((lr + mr).min(256), (lg + mg).min(256), (lb + mb).min(256))
                            } else {
                                (lr, lg, lb)
                            }
                        } else {
                            (mr, mg, mb)
                        };
                        let m = modulate_xrgb8888(solid_packed, fr, fg, fb);
                        if SPEC {
                            let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                            add_specular_packed(m, s256, fr, fg, fb)
                        } else {
                            m
                        }
                    } else if SPEC {
                        let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                        add_specular_packed(solid_packed, s256, 256, 256, 256)
                    } else {
                        solid_packed
                    };
                    *col_cell = if FOG {
                        if iz >= fog.iz_near {
                            base
                        } else if iz <= fog.iz_far {
                            fog.packed
                        } else {
                            let t256 = ((fog.iz_near - iz) * fog.inv_iz_span) as u32;
                            lerp_packed(base, fog.packed, t256.min(256))
                        }
                    } else {
                        base
                    };
                }
                iz += tri.diz_dx;
                if SPEC {
                    spec_fp = spec_fp.wrapping_add(dspec_fp);
                    spec_rem -= 1;
                }
                if use_fl {
                    fl_rem -= 1;
                }
                if SPEC || use_fl {
                    px_x += 1;
                }
            }
            if wrote {
                band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_solid_lm<const FOG: bool, const GOURAUD: bool, const SPEC: bool>(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    lm: LightmapView<'_>,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
) {
    let solid_packed = tri.solid_packed;
    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let mut light_step = if GOURAUD {
                make_scanline_light_stepper(tri, g, dy, x_start, x_end)
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };
            let local_row = (y - band.y0) * band.width;
            let off = (x_start - tri.min_x as usize) as f32;
            let mut iz = tri.iz_base + tri.diz_dy * dy + tri.diz_dx * off;
            let mut lmuz = tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off;
            let mut lmvz = tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off;
            let z0 = 1.0 / iz.max(1e-7);
            let py = y as f32 + 0.5;
            let base_rgb0 = sample_lightmap_bilinear(
                lm,
                fast_floor_i64(lmuz * z0 * 65536.0),
                fast_floor_i64(lmvz * z0 * 65536.0),
            );
            let mut lm_rgb0 = if tri.use_flashlight {
                add_rgb256(
                    base_rgb0,
                    eval_flashlight_view(x_start as f32 + 0.5, py, z0, tri.nv, fl),
                )
            } else {
                base_rgb0
            };
            let mut spec0 = if SPEC {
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
                let mut next_lm = None;
                let (lm_rgb1, span_steps) = if remaining > SPAN_SIZE {
                    let iz_n = iz + tri.diz_dx * (SPAN_SIZE as f32);
                    let lmuz_n = lmuz + tri.dlmuz_dx * (SPAN_SIZE as f32);
                    let lmvz_n = lmvz + tri.dlmvz_dx * (SPAN_SIZE as f32);
                    let z1 = 1.0 / iz_n.max(1e-7);
                    let base1 = sample_lightmap_bilinear(
                        lm,
                        fast_floor_i64(lmuz_n * z1 * 65536.0),
                        fast_floor_i64(lmvz_n * z1 * 65536.0),
                    );
                    let rgb1 = if tri.use_flashlight {
                        add_rgb256(
                            base1,
                            eval_flashlight_view(end_x as f32 + 0.5, py, z1, tri.nv, fl),
                        )
                    } else {
                        base1
                    };
                    next_lm = Some((iz_n, lmuz_n, lmvz_n, rgb1));
                    (rgb1, SPAN_SIZE as i32)
                } else if chunk > 1 {
                    let steps = (chunk - 1) as f32;
                    let z1 = 1.0 / (iz + tri.diz_dx * steps).max(1e-7);
                    let lmu1 = (lmuz + tri.dlmuz_dx * steps) * z1;
                    let lmv1 = (lmvz + tri.dlmvz_dx * steps) * z1;
                    let base1 = sample_lightmap_bilinear(
                        lm,
                        fast_floor_i64(lmu1 * 65536.0),
                        fast_floor_i64(lmv1 * 65536.0),
                    );
                    let rgb1 = if tri.use_flashlight {
                        add_rgb256(
                            base1,
                            eval_flashlight_view((end_x - 1) as f32 + 0.5, py, z1, tri.nv, fl),
                        )
                    } else {
                        base1
                    };
                    (rgb1, (chunk - 1) as i32)
                } else {
                    (lm_rgb0, 0)
                };
                let mut lm_step = LightStepper16::new(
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
                );
                let (mut spec_fp, dspec_fp, next_spec) = if SPEC {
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

                let inv_z_slice = &mut band.inv_z[local_row + x..local_row + end_x];
                let color_slice = &mut band.color[local_row + x..local_row + end_x];
                let mut cur_iz = iz;

                for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
                    let (lr, lg, lb) = if GOURAUD {
                        light_step.next_rgb()
                    } else {
                        (0, 0, 0)
                    };
                    let (mr, mg, mb) = lm_step.next_rgb();
                    if cur_iz > *iz_cell {
                        *iz_cell = cur_iz;
                        wrote = true;
                        if FOG && cur_iz <= fog.iz_far {
                            *col_cell = fog.packed;
                        } else {
                            let (fr, fg, fb) = if GOURAUD {
                                ((mr + lr).min(256), (mg + lg).min(256), (mb + lb).min(256))
                            } else {
                                (mr, mg, mb)
                            };
                            let m = modulate_xrgb8888(solid_packed, fr, fg, fb);
                            let lit = if SPEC {
                                let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                add_specular_packed(m, s256, fr, fg, fb)
                            } else {
                                m
                            };
                            *col_cell = if FOG && cur_iz < fog.iz_near {
                                let t256 = ((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32;
                                lerp_packed(lit, fog.packed, t256.min(256))
                            } else {
                                lit
                            };
                        }
                    }
                    cur_iz += tri.diz_dx;
                    if SPEC {
                        spec_fp = spec_fp.wrapping_add(dspec_fp);
                    }
                }
                if let Some((iz_n, lmuz_n, lmvz_n, rgb1)) = next_lm {
                    iz = iz_n;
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
}
