//! Part of the rasterizer (see `mod.rs`).

use super::*;

pub(super) fn avg_rows_color(tex: &Texture, y_start: usize, y_end: usize) -> u32 {
    let mut r_sum = 0u64;
    let mut g_sum = 0u64;
    let mut b_sum = 0u64;
    let mut count = 0u64;
    for y in y_start..y_end {
        let off = y * tex.width;
        for &c in &tex.pixels[off..off + tex.width] {
            r_sum += ((c >> 16) & 0xFF) as u64;
            g_sum += ((c >> 8) & 0xFF) as u64;
            b_sum += (c & 0xFF) as u64;
            count += 1;
        }
    }
    if count == 0 {
        return 0;
    }
    let half = count / 2;
    (((r_sum + half) / count) as u32) << 16
        | (((g_sum + half) / count) as u32) << 8
        | (((b_sum + half) / count) as u32)
}

pub(super) fn build_sky_lut(
    lut: &mut SkyLut,
    sky_tex_id: u16,
    tex: &Texture,
    cam: &Camera,
    ctx: &ProjCtx,
) {
    lut.tex_id = sky_tex_id;
    lut.u_cols.clear();
    lut.u_cols.reserve(ctx.width);
    lut.v_rows.clear();
    lut.v_rows.reserve(ctx.height);

    let inv_focal = 1.0 / ctx.focal;
    let tw = tex.width as i32;

    // Classic Doom maps 1024 sky texels to 360 deg (4x wrap for 256-wide, 2x for 512, 1x for 1024).
    let u_scale = 1024.0 / std::f32::consts::TAU;
    for x in 0..ctx.width {
        let angle_x = cam.yaw + ((x as f32 + 0.5 - ctx.cx) * inv_focal).atan();
        let u = (angle_x * u_scale).floor() as i32;
        lut.u_cols.push(u.rem_euclid(tw) as usize);
    }

    // Horizon at ~100/128 of texture height with classic 4:3 aspect (~136 texels/rad).
    // Fade the top/bottom edges into their average cap color so mouselook never stretches row 0.
    let th_f = tex.height as f32;
    let horizon_v = th_f * (100.0 / 128.0);
    let v_scale = th_f * (136.0 / 128.0);
    let max_v = tex.height - 1;
    let max_v_i = max_v as i32;
    let max_v_f = max_v as f32;

    let cap_rows = (tex.height / 32).clamp(1, 4).min(tex.height);
    let top_cap = avg_rows_color(tex, 0, cap_rows);
    let bot_cap = avg_rows_color(tex, tex.height - cap_rows, tex.height);
    let top_fade = (th_f * 0.22).max(1.0);
    let bot_fade = (th_f * 0.08).max(1.0);

    for y in 0..ctx.height {
        let elev = cam.pitch + ((ctx.cy - (y as f32 + 0.5)) * inv_focal).atan();
        let v_f = horizon_v - elev * v_scale;
        let row = if v_f <= 0.0 {
            SkyRow {
                tex_y: 0,
                cap_color: top_cap,
                fade256: 256,
            }
        } else if v_f < top_fade {
            let t = 1.0 - v_f / top_fade;
            let smooth = t * t * (3.0 - 2.0 * t);
            SkyRow {
                tex_y: (v_f.floor() as i32).clamp(0, max_v_i) as usize,
                cap_color: top_cap,
                fade256: (smooth * 256.0).round().clamp(0.0, 256.0) as u32,
            }
        } else if v_f >= max_v_f {
            SkyRow {
                tex_y: max_v,
                cap_color: bot_cap,
                fade256: 256,
            }
        } else if v_f > max_v_f - bot_fade {
            let t = 1.0 - (max_v_f - v_f) / bot_fade;
            let smooth = t * t * (3.0 - 2.0 * t);
            SkyRow {
                tex_y: (v_f.floor() as i32).clamp(0, max_v_i) as usize,
                cap_color: bot_cap,
                fade256: (smooth * 256.0).round().clamp(0.0, 256.0) as u32,
            }
        } else {
            SkyRow {
                tex_y: (v_f.floor() as i32).clamp(0, max_v_i) as usize,
                cap_color: 0,
                fade256: 0,
            }
        };
        lut.v_rows.push(row);
    }
}

pub(super) fn scan_sky_backdrop(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    backdrop: &[u32],
) {
    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let iz_row = tri.iz_base + tri.diz_dy * dy;
            let local_row = (y - band.y0) * band.width;
            let full_row = y * band.width;
            let inv_z_slice = &mut band.inv_z[local_row + x_start..=local_row + x_end];
            let color_slice = &mut band.color[local_row + x_start..=local_row + x_end];
            let bg_slice = &backdrop[full_row + x_start..=full_row + x_end];
            let mut iz = iz_row + tri.diz_dx * ((x_start - tri.min_x as usize) as f32);
            let mut wrote = false;
            for ((iz_cell, col_cell), &bg) in inv_z_slice
                .iter_mut()
                .zip(color_slice.iter_mut())
                .zip(bg_slice.iter())
            {
                if iz > *iz_cell {
                    *iz_cell = iz;
                    *col_cell = bg;
                    wrote = true;
                }
                iz += tri.diz_dx;
            }
            if wrote {
                band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
            }
        }
    }
}

pub(super) fn scan_sky(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    tex: &Texture,
    sky_lut: &SkyLut,
) {
    let tw = tex.width;
    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let iz_row = tri.iz_base + tri.diz_dy * dy;
            let local_row = (y - band.y0) * band.width;
            let inv_z_slice = &mut band.inv_z[local_row + x_start..=local_row + x_end];
            let color_slice = &mut band.color[local_row + x_start..=local_row + x_end];
            let sky_row = sky_lut.v_rows[y];
            let mut iz = iz_row + tri.diz_dx * ((x_start - tri.min_x as usize) as f32);
            let mut wrote = false;

            if sky_row.fade256 >= 256 {
                let cap = sky_row.cap_color;
                for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
                    if iz > *iz_cell {
                        *iz_cell = iz;
                        *col_cell = cap;
                        wrote = true;
                    }
                    iz += tri.diz_dx;
                }
            } else {
                let u_slice = &sky_lut.u_cols[x_start..=x_end];
                let row_off = sky_row.tex_y * tw;
                let row_pixels = &tex.pixels[row_off..row_off + tw];
                if sky_row.fade256 == 0 {
                    for ((iz_cell, col_cell), &tx) in inv_z_slice
                        .iter_mut()
                        .zip(color_slice.iter_mut())
                        .zip(u_slice.iter())
                    {
                        if iz > *iz_cell {
                            *iz_cell = iz;
                            *col_cell = row_pixels[tx];
                            wrote = true;
                        }
                        iz += tri.diz_dx;
                    }
                } else {
                    let cap = sky_row.cap_color;
                    let fade = sky_row.fade256;
                    for ((iz_cell, col_cell), &tx) in inv_z_slice
                        .iter_mut()
                        .zip(color_slice.iter_mut())
                        .zip(u_slice.iter())
                    {
                        if iz > *iz_cell {
                            *iz_cell = iz;
                            *col_cell = lerp_packed(row_pixels[tx], cap, fade);
                            wrote = true;
                        }
                        iz += tri.diz_dx;
                    }
                }
            }
            if wrote {
                band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
            }
        }
    }
}
