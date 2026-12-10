//! Part of the rasterizer (see `mod.rs`).

use super::*;

impl Framebuffer {
    /// Renders multiplicative shadow decals using read-only depth-band testing against `inv_z`.
    /// Must be called after static world geometry and before dynamic entity meshes (`extra_tris`).
    pub fn draw_shadow_decals(&mut self, decals: &[ShadowDecal], cam: &Camera, cfg: &RenderConfig) {
        if decals.is_empty() || self.width == 0 || self.height == 0 || cfg.debug_slivers {
            return;
        }
        let (right, up, forward) = cam.basis();
        let wf = self.width as f32;
        let hf = self.height as f32;
        let focal = (hf * 0.5) / (cam.fov_y_rad * 0.5).tan();
        let cx = wf * 0.5;
        let cy = hf * 0.5;
        let fog_span = (cfg.fog_end - cfg.fog_start).max(1e-4);

        for decal in decals {
            if decal.opacity <= 0.005 || decal.normal.dot(cam.pos - decal.corners[0]) <= 0.0 {
                continue;
            }
            let center = (decal.corners[0] + decal.corners[2]) * 0.5;
            let mut opacity = decal.opacity.clamp(0.0, 1.0);
            if cfg.fog_enabled {
                let d = (center - cam.pos).len();
                let fog_t = ((d - cfg.fog_start) / fog_span).clamp(0.0, 1.0);
                opacity *= 1.0 - fog_t;
                if opacity <= 0.005 {
                    continue;
                }
            }
            let op256 = (opacity * 256.0).round() as u32;
            if op256 == 0 {
                continue;
            }

            let mut verts = [ClipVert {
                pos: Vec3::ZERO,
                uv: [0.0, 0.0],
                lm_uv: [-1.0, -1.0],
                rgb: [0.0; 3],
            }; 4];
            for (k, vert) in verts.iter_mut().enumerate() {
                vert.pos = cam.world_to_view(decal.corners[k], right, up, forward);
                vert.uv = decal.uvs[k];
            }

            for (i0, i1, i2) in [(0usize, 1usize, 2usize), (0, 2, 3)] {
                let (clipped, count) = clip_near(verts[i0], verts[i1], verts[i2], cam.near);
                for c in &clipped[..count] {
                    self.rasterize_shadow_decal_tri(
                        c.0,
                        c.1,
                        c.2,
                        cx,
                        cy,
                        focal,
                        op256,
                        decal.back_tol,
                        &decal.mask,
                    );
                }
            }
        }
    }
}

impl Framebuffer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rasterize_shadow_decal_tri(
        &mut self,
        v0: ClipVert,
        v1: ClipVert,
        v2: ClipVert,
        cx: f32,
        cy: f32,
        focal: f32,
        op256: u32,
        back_tol: f32,
        mask: &[u8; 256],
    ) {
        let iz0 = 1.0 / v0.pos.z;
        let iz1 = 1.0 / v1.pos.z;
        let iz2 = 1.0 / v2.pos.z;

        let sx0 = cx + v0.pos.x * iz0 * focal;
        let sy0 = cy - v0.pos.y * iz0 * focal;
        let sx1 = cx + v1.pos.x * iz1 * focal;
        let sy1 = cy - v1.pos.y * iz1 * focal;
        let sx2 = cx + v2.pos.x * iz2 * focal;
        let sy2 = cy - v2.pos.y * iz2 * focal;

        let area = edge(sx0, sy0, sx1, sy1, sx2, sy2);
        if area <= 0.0 {
            return;
        }
        let wf = self.width as f32;
        let hf = self.height as f32;
        let min_xf = sx0.min(sx1).min(sx2);
        let max_xf = sx0.max(sx1).max(sx2);
        let min_yf = sy0.min(sy1).min(sy2);
        let max_yf = sy0.max(sy1).max(sy2);
        if max_xf < 0.0 || min_xf >= wf || max_yf < 0.0 || min_yf >= hf {
            return;
        }
        let min_x = min_xf.max(0.0) as usize;
        let max_xf_c = max_xf.min((self.width - 1) as f32);
        let max_x_i = max_xf_c as usize;
        let max_x = (max_x_i + ((max_xf_c > max_x_i as f32) as usize)).min(self.width - 1);
        let min_y = min_yf.max(0.0) as usize;
        let max_yf_c = max_yf.min((self.height - 1) as f32);
        let max_y_i = max_yf_c as usize;
        let max_y = (max_y_i + ((max_yf_c > max_y_i as f32) as usize)).min(self.height - 1);
        if min_x > max_x || min_y > max_y {
            return;
        }

        let start_px = min_x as f32 + 0.5;
        let start_py = min_y as f32 + 0.5;
        let e0_base = edge(sx1, sy1, sx2, sy2, start_px, start_py);
        let e1_base = edge(sx2, sy2, sx0, sy0, start_px, start_py);
        let e2_base = edge(sx0, sy0, sx1, sy1, start_px, start_py);

        let dx0 = sy2 - sy1;
        let dy0 = sx1 - sx2;
        let dx1 = sy0 - sy2;
        let dy1 = sx2 - sx0;
        let dx2 = sy1 - sy0;
        let dy2 = sx0 - sx1;
        let inv_dx0 = if dx0.abs() > 1e-7 { 1.0 / dx0 } else { 0.0 };
        let inv_dx1 = if dx1.abs() > 1e-7 { 1.0 / dx1 } else { 0.0 };
        let inv_dx2 = if dx2.abs() > 1e-7 { 1.0 / dx2 } else { 0.0 };

        let inv_area = 1.0 / area;
        let iz_base = (e0_base * iz0 + e1_base * iz1 + e2_base * iz2) * inv_area;
        let diz_dx = (dx0 * iz0 + dx1 * iz1 + dx2 * iz2) * inv_area;
        let diz_dy = (dy0 * iz0 + dy1 * iz1 + dy2 * iz2) * inv_area;

        let u0_iz = v0.uv[0] * iz0;
        let u1_iz = v1.uv[0] * iz1;
        let u2_iz = v2.uv[0] * iz2;
        let uz_base = (e0_base * u0_iz + e1_base * u1_iz + e2_base * u2_iz) * inv_area;
        let duz_dx = (dx0 * u0_iz + dx1 * u1_iz + dx2 * u2_iz) * inv_area;
        let duz_dy = (dy0 * u0_iz + dy1 * u1_iz + dy2 * u2_iz) * inv_area;

        let v0_iz = v0.uv[1] * iz0;
        let v1_iz = v1.uv[1] * iz1;
        let v2_iz = v2.uv[1] * iz2;
        let vz_base = (e0_base * v0_iz + e1_base * v1_iz + e2_base * v2_iz) * inv_area;
        let dvz_dx = (dx0 * v0_iz + dx1 * v1_iz + dx2 * v2_iz) * inv_area;
        let dvz_dy = (dy0 * v0_iz + dy1 * v1_iz + dy2 * v2_iz) * inv_area;

        let span_x_limit = (max_x - min_x) as f32;
        for y in min_y..=max_y {
            let dy = (y - min_y) as f32;
            let mut t_min = 0.0_f32;
            let mut t_max = span_x_limit;
            let mut valid = true;
            for (e, dx, inv_dx) in [
                (e0_base + dy0 * dy, dx0, inv_dx0),
                (e1_base + dy1 * dy, dx1, inv_dx1),
                (e2_base + dy2 * dy, dx2, inv_dx2),
            ] {
                if dx > 0.0 && inv_dx != 0.0 {
                    t_min = t_min.max(-e * inv_dx);
                } else if dx < 0.0 && inv_dx != 0.0 {
                    t_max = t_max.min(-e * inv_dx);
                } else if e < 0.0 {
                    valid = false;
                    break;
                }
            }
            if !valid || t_min > t_max {
                continue;
            }
            let x0_i = t_min as usize;
            let x_start = min_x + x0_i + ((t_min > x0_i as f32) as usize);
            let x_end = min_x + (t_max as usize);
            if x_start > x_end {
                continue;
            }

            let off = (x_start - min_x) as f32;
            let mut iz = iz_base + diz_dy * dy + diz_dx * off;
            let mut uz = uz_base + duz_dy * dy + duz_dx * off;
            let mut vz = vz_base + dvz_dy * dy + dvz_dx * off;
            let z0 = 1.0 / iz.max(1e-7);
            let mut u0 = uz * z0;
            let mut v0 = vz * z0;

            let row_off = y * self.width;
            let mut x = x_start;
            let total_end = x_end + 1;
            while x < total_end {
                let remaining = total_end - x;
                let chunk = remaining.min(SPAN_SIZE);
                let end_x = x + chunk;
                let (du, dv, next_state) = if remaining > SPAN_SIZE {
                    let iz_n = iz + diz_dx * (SPAN_SIZE as f32);
                    let uz_n = uz + duz_dx * (SPAN_SIZE as f32);
                    let vz_n = vz + dvz_dx * (SPAN_SIZE as f32);
                    let z1 = 1.0 / iz_n.max(1e-7);
                    let u1 = uz_n * z1;
                    let v1 = vz_n * z1;
                    (
                        (u1 - u0) * INV_SPAN_SIZE,
                        (v1 - v0) * INV_SPAN_SIZE,
                        Some((iz_n, uz_n, vz_n, u1, v1)),
                    )
                } else if chunk > 1 {
                    let steps = (chunk - 1) as f32;
                    let z1 = 1.0 / (iz + diz_dx * steps).max(1e-7);
                    let u1 = (uz + duz_dx * steps) * z1;
                    let v1 = (vz + dvz_dx * steps) * z1;
                    let inv_s = 1.0 / steps;
                    ((u1 - u0) * inv_s, (v1 - v0) * inv_s, None)
                } else {
                    (0.0, 0.0, None)
                };

                let mut u_fp = fast_floor_i64(u0 * 65536.0);
                let mut v_fp = fast_floor_i64(v0 * 65536.0);
                let du_fp = fast_round_i64(du * 65536.0);
                let dv_fp = fast_round_i64(dv * 65536.0);
                let mut cur_iz = iz;

                let inv_z_slice = &self.inv_z[row_off + x..row_off + end_x];
                let color_slice = &mut self.color[row_off + x..row_off + end_x];
                for (&iz_buf, col_cell) in inv_z_slice.iter().zip(color_slice.iter_mut()) {
                    if iz_buf > 0.0
                        && cur_iz > iz_buf
                        && iz_buf * (1.0 + back_tol * cur_iz) >= cur_iz
                    {
                        let m256 = sample_shadow_mask_bilinear(mask, u_fp, v_fp);
                        if m256 > 0 {
                            let dark = (m256 * op256) >> 8;
                            *col_cell = scale_packed(*col_cell, 256 - dark);
                        }
                    }
                    cur_iz += diz_dx;
                    u_fp = u_fp.wrapping_add(du_fp);
                    v_fp = v_fp.wrapping_add(dv_fp);
                }

                if let Some((iz_n, uz_n, vz_n, u1, v1)) = next_state {
                    iz = iz_n;
                    uz = uz_n;
                    vz = vz_n;
                    u0 = u1;
                    v0 = v1;
                }
                x = end_x;
            }
        }
    }
}
