//! Part of the rasterizer (see `mod.rs`).

use super::*;

#[inline(always)]
pub(super) fn scanline_x_range(
    tri: &ProjectedTri,
    e0_row: f32,
    e1_row: f32,
    e2_row: f32,
) -> Option<(usize, usize)> {
    let mut t_min = 0.0_f32;
    let mut t_max = (tri.max_x - tri.min_x) as f32;

    for (e, inv_dx) in [
        (e0_row, tri.inv_dx0),
        (e1_row, tri.inv_dx1),
        (e2_row, tri.inv_dx2),
    ] {
        if inv_dx > 0.0 {
            let t = -e * inv_dx;
            if t > t_min {
                t_min = t;
            }
        } else if inv_dx < 0.0 {
            let t = -e * inv_dx;
            if t < t_max {
                t_max = t;
            }
        } else if e < 0.0 {
            return None;
        }
    }

    if t_min > t_max {
        return None;
    }
    let x0_i = t_min as usize;
    let x0 = x0_i + ((t_min > x0_i as f32) as usize);
    let x1 = t_max as usize;
    let base_x = tri.min_x as usize;
    (x0 <= x1).then_some((base_x + x0, base_x + x1))
}

pub(super) fn rasterize_band<const USE_HIZ: bool>(
    band: &mut Band<'_>,
    tri_indices: &[u32],
    ctx: RasterCtx<'_>,
) {
    let band_rows = band.color.len() / band.width;
    if band_rows == 0 {
        return;
    }
    let band_y0 = band.y0;
    let band_y1 = band_y0 + band_rows - 1;

    for &tri_idx in tri_indices {
        let ti = tri_idx as usize;
        let (y0, y1) = if USE_HIZ {
            let b = ctx.projected_bounds[ti];
            let y0 = (b.min_y as usize).max(band_y0);
            let y1 = (b.max_y as usize).min(band_y1);
            if band.hiz.is_occluded(
                band.inv_z,
                band.width,
                band_rows,
                b.min_x as usize,
                b.max_x as usize,
                y0 - band_y0,
                y1 - band_y0,
                b.max_iz,
            ) {
                band.stats.hiz_cull += 1;
                continue;
            }
            (y0, y1)
        } else {
            let tri = &ctx.projected[ti];
            (
                (tri.min_y as usize).max(band_y0),
                (tri.max_y as usize).min(band_y1),
            )
        };
        let tri = &ctx.projected[ti];
        let g = if tri.use_gouraud {
            &ctx.gouraud[tri.gouraud_idx as usize]
        } else {
            &GouraudGrads::ZERO
        };

        if tri.tex_id == SKY_TEX {
            if let Some(backdrop) = ctx.sky_backdrop {
                scan_sky_backdrop(band, y0, y1, tri, backdrop);
            } else {
                let tex = &ctx.textures[ctx.sky_lut.tex_id as usize];
                scan_sky(band, y0, y1, tri, tex, ctx.sky_lut);
            }
        } else if tri.tex_id != NO_TEX {
            let tex = &ctx.textures[tri.tex_id as usize];
            if tri.blend == BlendMode::Masked {
                scan_textured_masked(
                    band,
                    y0,
                    y1,
                    tri,
                    g,
                    tex,
                    ctx.lightmap,
                    ctx.fog,
                    ctx.spec,
                    ctx.flashlight,
                    ctx.point_lights,
                );
            } else if tri.use_lightmap {
                dispatch_textured::<true>(band, y0, y1, tri, g, tex, ctx);
            } else {
                dispatch_textured::<false>(band, y0, y1, tri, g, tex, ctx);
            }
        } else if tri.use_lightmap {
            dispatch_solid_lm(band, y0, y1, tri, g, ctx);
        } else {
            macro_rules! call_solid {
                ($f:literal, $g:literal, $s:literal) => {
                    scan_solid::<$f, $g, $s>(
                        band,
                        y0,
                        y1,
                        tri,
                        g,
                        ctx.fog,
                        ctx.spec,
                        ctx.flashlight,
                        ctx.point_lights,
                    )
                };
            }
            match (tri.need_fog, tri.use_gouraud, tri.use_specular) {
                (true, true, true) => call_solid!(true, true, true),
                (false, true, true) => call_solid!(false, true, true),
                (true, false, true) => call_solid!(true, false, true),
                (false, false, true) => call_solid!(false, false, true),
                (true, true, false) => call_solid!(true, true, false),
                (false, true, false) => call_solid!(false, true, false),
                (true, false, false) => call_solid!(true, false, false),
                (false, false, false) => call_solid!(false, false, false),
            }
        }
    }
}

pub(super) fn rasterize_translucent_band<const USE_HIZ: bool>(
    band: &mut Band<'_>,
    tri_indices: &[u32],
    ctx: RasterCtx<'_>,
) {
    let band_rows = band.color.len() / band.width;
    if band_rows == 0 {
        return;
    }
    let band_y0 = band.y0;
    let band_y1 = band_y0 + band_rows - 1;

    for &tri_idx in tri_indices {
        let tri = &ctx.trans_projected[tri_idx as usize];
        let y0 = (tri.min_y as usize).max(band_y0);
        let y1 = (tri.max_y as usize).min(band_y1);

        if USE_HIZ
            && band.hiz.is_occluded(
                band.inv_z,
                band.width,
                band_rows,
                tri.min_x as usize,
                tri.max_x as usize,
                y0 - band_y0,
                y1 - band_y0,
                tri.max_iz,
            )
        {
            continue;
        }

        let g = if tri.use_gouraud {
            &ctx.trans_gouraud[tri.gouraud_idx as usize]
        } else {
            &GouraudGrads::ZERO
        };
        let tex = (tri.tex_id != NO_TEX).then(|| &ctx.textures[tri.tex_id as usize]);
        scan_translucent(
            band,
            y0,
            y1,
            tri,
            g,
            tex,
            ctx.lightmap,
            ctx.fog,
            ctx.spec,
            ctx.flashlight,
            ctx.point_lights,
        );
    }
}

#[inline(always)]
pub(super) fn dispatch_textured<const LIGHTMAP: bool>(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    tex: &Texture,
    ctx: RasterCtx<'_>,
) {
    macro_rules! call {
        ($p:literal, $f:literal, $g:literal, $s:literal) => {
            scan_textured::<$p, $f, $g, $s, LIGHTMAP>(
                band,
                y0,
                y1,
                tri,
                g,
                tex,
                ctx.lightmap,
                ctx.fog,
                ctx.spec,
                ctx.flashlight,
                ctx.point_lights,
            )
        };
    }
    match (
        tex.pow2.is_some(),
        tri.need_fog,
        tri.use_gouraud,
        tri.use_specular,
    ) {
        (true, true, true, true) => call!(true, true, true, true),
        (true, false, true, true) => call!(true, false, true, true),
        (false, true, true, true) => call!(false, true, true, true),
        (false, false, true, true) => call!(false, false, true, true),
        (true, true, false, true) => call!(true, true, false, true),
        (true, false, false, true) => call!(true, false, false, true),
        (false, true, false, true) => call!(false, true, false, true),
        (false, false, false, true) => call!(false, false, false, true),
        (true, true, true, false) => call!(true, true, true, false),
        (true, false, true, false) => call!(true, false, true, false),
        (false, true, true, false) => call!(false, true, true, false),
        (false, false, true, false) => call!(false, false, true, false),
        (true, true, false, false) => call!(true, true, false, false),
        (true, false, false, false) => call!(true, false, false, false),
        (false, true, false, false) => call!(false, true, false, false),
        (false, false, false, false) => call!(false, false, false, false),
    }
}

#[inline(always)]
pub(super) fn dispatch_solid_lm(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    ctx: RasterCtx<'_>,
) {
    let lm = ctx.lightmap.unwrap();
    macro_rules! call {
        ($f:literal, $g:literal, $s:literal) => {
            scan_solid_lm::<$f, $g, $s>(band, y0, y1, tri, g, lm, ctx.fog, ctx.spec, ctx.flashlight)
        };
    }
    match (tri.need_fog, tri.use_gouraud, tri.use_specular) {
        (true, true, true) => call!(true, true, true),
        (false, true, true) => call!(false, true, true),
        (true, false, true) => call!(true, false, true),
        (false, false, true) => call!(false, false, true),
        (true, true, false) => call!(true, true, false),
        (false, true, false) => call!(false, true, false),
        (true, false, false) => call!(true, false, false),
        (false, false, false) => call!(false, false, false),
    }
}

/// Computes the exact covered horizontal pixel range `[x_start, x_end]` for one scanline
/// by intersecting the three linear half-spaces `e_i + dx_i * t >= 0`.
#[inline(always)]
pub(super) fn make_scanline_light_stepper(
    tri: &ProjectedTri,
    g: &GouraudGrads,
    dy: f32,
    x_start: usize,
    x_end: usize,
) -> LightStepper16 {
    let off0 = (x_start - tri.min_x as usize) as f32;
    let off1 = (x_end - tri.min_x as usize) as f32;
    let r_row = g.r_base + g.dr_dy * dy;
    let g_row = g.g_base + g.dg_dy * dy;
    let b_row = g.b_base + g.db_dy * dy;

    let start = RgbLightFp16 {
        r: ((r_row + g.dr_dx * off0).clamp(0.0, 256.0) * 65536.0) as i32,
        g: ((g_row + g.dg_dx * off0).clamp(0.0, 256.0) * 65536.0) as i32,
        b: ((b_row + g.db_dx * off0).clamp(0.0, 256.0) * 65536.0) as i32,
    };
    let end = RgbLightFp16 {
        r: ((r_row + g.dr_dx * off1).clamp(0.0, 256.0) * 65536.0) as i32,
        g: ((g_row + g.dg_dx * off1).clamp(0.0, 256.0) * 65536.0) as i32,
        b: ((b_row + g.db_dx * off1).clamp(0.0, 256.0) * 65536.0) as i32,
    };
    LightStepper16::new(start, end, (x_end - x_start) as i32)
}
