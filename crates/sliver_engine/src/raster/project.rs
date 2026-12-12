//! Part of the rasterizer (see `mod.rs`).

use super::*;

pub(super) struct Phase1Scratch {
    pub(super) proj: Vec<ProjectedTri>,
    pub(super) trans: Vec<ProjectedTri>,
    pub(super) gouraud: Vec<GouraudGrads>,
    pub(super) trans_gouraud: Vec<GouraudGrads>,
}

#[derive(Default)]
pub(super) struct StereoPhase1Scratch {
    pub(super) proj_l: Vec<ProjectedTri>,
    pub(super) trans_l: Vec<ProjectedTri>,
    pub(super) gouraud_l: Vec<GouraudGrads>,
    pub(super) trans_gouraud_l: Vec<GouraudGrads>,
    pub(super) proj_r: Vec<ProjectedTri>,
    pub(super) trans_r: Vec<ProjectedTri>,
    pub(super) gouraud_r: Vec<GouraudGrads>,
    pub(super) trans_gouraud_r: Vec<GouraudGrads>,
}

/// Keeps only the transient world lights (bits of `mask`) that can reach a front-facing triangle:
/// the light must be in front of the plane, within range of it and within range of its AABB.
#[inline]
fn filter_world_light_mask(
    mask: u32,
    lights: &[PointLightSpec],
    n: Vec3,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
) -> u32 {
    let tmin = Vec3::new(
        p0.x.min(p1.x).min(p2.x),
        p0.y.min(p1.y).min(p2.y),
        p0.z.min(p1.z).min(p2.z),
    );
    let tmax = Vec3::new(
        p0.x.max(p1.x).max(p2.x),
        p0.y.max(p1.y).max(p2.y),
        p0.z.max(p1.z).max(p2.z),
    );
    let mut m = mask;
    let mut filtered = 0u32;
    while m != 0 {
        let bit = m.trailing_zeros() as usize;
        m &= m - 1;
        let Some(pl) = lights.get(bit) else {
            continue;
        };
        let plane_d = n.dot(pl.pos - p0);
        if plane_d > 0.0
            && plane_d < pl.range
            && point_aabb_dist_sq_v(pl.pos, tmin, tmax) < pl.range * pl.range
        {
            filtered |= 1u32 << bit;
        }
    }
    filtered
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_cached_tri_into(
    slot: usize,
    cache: &BvhTriCache,
    tris: &[Tri],
    p1: &Phase1Ctx<'_>,
    projected_vec: &mut Vec<ProjectedTri>,
    trans_projected_vec: &mut Vec<ProjectedTri>,
    gouraud_vec: &mut Vec<GouraudGrads>,
    trans_gouraud_vec: &mut Vec<GouraudGrads>,
    has_sky: &mut bool,
    any_lit: &mut bool,
) {
    let hot = &cache.hot[slot];
    let tri_idx = hot.orig_idx as usize;
    if let Some(row) = p1.pvs_row
        && !PvsData::is_tri_visible(row, tri_idx)
    {
        return;
    }

    if hot.raw_n.dot(p1.cam.pos - hot.p0) <= 0.0 {
        return;
    }

    let vp0 = p1.cam.world_to_view(hot.p0, p1.right, p1.up, p1.forward);
    let vp1 = p1.cam.world_to_view(hot.p1, p1.right, p1.up, p1.forward);
    let vp2 = p1.cam.world_to_view(hot.p2, p1.right, p1.up, p1.forward);

    let near = p1.cam.near;
    let i0 = vp0.z >= near;
    let i1 = vp1.z >= near;
    let i2 = vp2.z >= near;
    if !i0 && !i1 && !i2 {
        return;
    }

    let fast_geom = if i0 && i1 && i2 {
        match project_screen_geom(vp0, vp1, vp2, &p1.pctx) {
            Some(g) => Some(g),
            None => return,
        }
    } else {
        None
    };

    let cold = &cache.cold[slot];
    let is_sky_tri = cold.tex_id == SKY_TEX && !p1.cfg.debug_slivers;
    let tex_id = if is_sky_tri {
        if p1.use_sky_backdrop || p1.active_sky_tex.is_some() {
            SKY_TEX
        } else {
            NO_TEX
        }
    } else if p1.cfg.textures_enabled
        && !p1.cfg.debug_slivers
        && cold.tex_id != NO_TEX
        && (cold.tex_id as usize) < p1.textures.len()
    {
        cold.tex_id
    } else {
        NO_TEX
    };

    let blend = if is_sky_tri || p1.cfg.debug_slivers {
        BlendMode::Opaque
    } else if cold.mat_flags.contains(MaterialFlags::ADDITIVE) {
        BlendMode::Additive
    } else if cold.mat_flags.contains(MaterialFlags::TRANSLUCENT) || cold.opacity < 255 {
        BlendMode::Translucent
    } else if cold.mat_flags.contains(MaterialFlags::MASKED)
        && tex_id != NO_TEX
        && p1.textures[tex_id as usize].has_alpha
    {
        BlendMode::Masked
    } else {
        BlendMode::Opaque
    };
    let is_unlit = !p1.cfg.debug_slivers
        && (cold.mat_flags.contains(MaterialFlags::UNLIT) || blend == BlendMode::Additive);
    let opacity256 = u32::from(cold.opacity) + (u32::from(cold.opacity) >> 7);
    if matches!(blend, BlendMode::Translucent | BlendMode::Additive) && opacity256 == 0 {
        return;
    }

    let need_vlight = p1.cfg.vertex_lighting && !p1.cfg.debug_slivers && !is_sky_tri && !is_unlit;
    let vlight = if need_vlight {
        tris[tri_idx].vlight
    } else {
        [[0, 0, 0]; 3]
    };
    let has_vlight = vlight != [[0, 0, 0]; 3];
    let use_lightmap = need_vlight && p1.has_lightmap && cold.lm_uv[0][0] >= 0.0;
    let use_gouraud = if use_lightmap {
        has_vlight
    } else {
        need_vlight
    };
    let use_specular = p1.cfg.specular_enabled
        && !p1.cfg.debug_slivers
        && !is_sky_tri
        && !is_unlit
        && cold.upward_spec;
    let use_flashlight = (use_lightmap || use_gouraud) && p1.flashlight_enabled;
    let mut pl_mask = if !use_lightmap && use_gouraud && p1.pl_count > 0 {
        let all_bits = if p1.pl_count == 32 {
            u32::MAX
        } else {
            (1u32 << p1.pl_count) - 1
        };
        let raw_mask = p1
            .tri_light_masks
            .and_then(|m| m.get(tri_idx).copied())
            .unwrap_or(all_bits);
        raw_mask & all_bits
    } else if use_lightmap {
        p1.world_light_mask
    } else {
        0
    };
    let n = cold.normal;
    if pl_mask != 0 {
        let tmin = Vec3::new(
            hot.p0.x.min(hot.p1.x).min(hot.p2.x),
            hot.p0.y.min(hot.p1.y).min(hot.p2.y),
            hot.p0.z.min(hot.p1.z).min(hot.p2.z),
        );
        let tmax = Vec3::new(
            hot.p0.x.max(hot.p1.x).max(hot.p2.x),
            hot.p0.y.max(hot.p1.y).max(hot.p2.y),
            hot.p0.z.max(hot.p1.z).max(hot.p2.z),
        );
        let mut m = pl_mask;
        let mut filtered = 0u32;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            let pl = &p1.point_lights[bit];
            let plane_d = n.dot(pl.pos - hot.p0);
            if plane_d > 0.0
                && plane_d < pl.range
                && point_aabb_dist_sq_v(pl.pos, tmin, tmax) < pl.range * pl.range
            {
                filtered |= 1u32 << bit;
            }
        }
        pl_mask = filtered;
    }
    let nv = if use_specular || use_flashlight || pl_mask != 0 {
        [n.dot(p1.right), n.dot(p1.up), n.dot(p1.forward)]
    } else {
        [0.0; 3]
    };
    let (shade256, solid_packed) = if tex_id == SKY_TEX {
        (256, 0)
    } else if is_sky_tri || is_unlit {
        (256, pack_rgb(cold.color[0], cold.color[1], cold.color[2]))
    } else if use_gouraud || use_lightmap {
        let solid = if tex_id == NO_TEX {
            pack_rgb(cold.color[0], cold.color[1], cold.color[2])
        } else {
            0
        };
        (256, solid)
    } else if tex_id != NO_TEX {
        let ndotl = n.dot(p1.cfg.light_dir).max(0.0);
        let light_norm = (cold.light as f32) / 255.0;
        let sector_scale = 0.22 + 0.78 * light_norm;
        let dir_shade = (0.74 + 0.08 * (n.y * 0.5 + 0.5) + 0.18 * ndotl).min(1.0);
        let s256 = ((sector_scale * dir_shade * 256.0).round() as u32).clamp(0, 256);
        (s256, 0)
    } else {
        let ndotl = n.dot(p1.cfg.light_dir).max(0.0);
        let hemi = 0.40 + 0.12 * (n.y * 0.5 + 0.5);
        let shade = (hemi + 0.48 * ndotl).min(1.0);
        let lit = if p1.cfg.debug_slivers {
            if cold.is_sliver {
                scale_rgb([250, 42, 68], 0.65 + 0.35 * ndotl)
            } else {
                scale_rgb([112, 128, 146], shade)
            }
        } else {
            scale_rgb(cold.color, shade)
        };
        (256, pack_rgb(lit[0], lit[1], lit[2]))
    };

    let (du_scroll, dv_scroll) = if cold.mat_flags.contains(MaterialFlags::SCROLL_UV)
        && !p1.cfg.debug_slivers
        && cold.tex_id != NO_TEX
        && cold.tex_id != SKY_TEX
        && (cold.tex_id as usize) < p1.textures.len()
    {
        let t = &p1.textures[cold.tex_id as usize];
        let [sx, sy] = if cold.scroll_uv == [0, 0] {
            [8i8, 0i8]
        } else {
            cold.scroll_uv
        };
        let su = (f32::from(sx) * (1.0 / 32.0) * p1.time_sec).rem_euclid(1.0) * t.width as f32;
        let sv = (f32::from(sy) * (1.0 / 32.0) * p1.time_sec).rem_euclid(1.0) * t.height as f32;
        (su, sv)
    } else {
        (0.0, 0.0)
    };

    let uvs = if du_scroll != 0.0 || dv_scroll != 0.0 {
        [
            [cold.uv0[0] + du_scroll, cold.uv0[1] + dv_scroll],
            [cold.uv1[0] + du_scroll, cold.uv1[1] + dv_scroll],
            [cold.uv2[0] + du_scroll, cold.uv2[1] + dv_scroll],
        ]
    } else {
        [cold.uv0, cold.uv1, cold.uv2]
    };
    let rgbs = if use_gouraud && has_vlight {
        [
            vlight_to_f32(vlight[0]),
            vlight_to_f32(vlight[1]),
            vlight_to_f32(vlight[2]),
        ]
    } else {
        [[0.0; 3]; 3]
    };

    let style = TriStyle {
        tex_id,
        shade256,
        solid_packed,
        allow_fog: !is_sky_tri,
        use_gouraud,
        use_lightmap,
        use_specular,
        use_flashlight,
        pl_mask,
        blend,
        opacity256,
        nv,
    };

    let (target_proj, target_gouraud) =
        if matches!(blend, BlendMode::Translucent | BlendMode::Additive) {
            (trans_projected_vec, trans_gouraud_vec)
        } else {
            (projected_vec, gouraud_vec)
        };

    if let Some(geom) = fast_geom {
        let proj = finish_project_tri(
            geom,
            [vp0.z, vp1.z, vp2.z],
            uvs,
            cold.lm_uv,
            rgbs,
            &p1.pctx,
            style,
            target_gouraud,
        );
        if tex_id == SKY_TEX {
            *has_sky = true;
        }
        if !is_unlit {
            *any_lit = true;
        }
        target_proj.push(proj);
    } else {
        let v0 = ClipVert {
            pos: vp0,
            uv: uvs[0],
            lm_uv: cold.lm_uv[0],
            rgb: rgbs[0],
        };
        let v1 = ClipVert {
            pos: vp1,
            uv: uvs[1],
            lm_uv: cold.lm_uv[1],
            rgb: rgbs[1],
        };
        let v2 = ClipVert {
            pos: vp2,
            uv: uvs[2],
            lm_uv: cold.lm_uv[2],
            rgb: rgbs[2],
        };
        let (clipped, count) = clip_near(v0, v1, v2, near);
        for c in &clipped[..count] {
            if let Some(proj) = project_tri(c.0, c.1, c.2, &p1.pctx, style, target_gouraud) {
                if tex_id == SKY_TEX {
                    *has_sky = true;
                }
                if !is_unlit {
                    *any_lit = true;
                }
                target_proj.push(proj);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_tri_into(
    tri_idx: usize,
    tri: &Tri,
    p1: &Phase1Ctx<'_>,
    projected_vec: &mut Vec<ProjectedTri>,
    trans_projected_vec: &mut Vec<ProjectedTri>,
    gouraud_vec: &mut Vec<GouraudGrads>,
    trans_gouraud_vec: &mut Vec<GouraudGrads>,
    has_sky: &mut bool,
    any_lit: &mut bool,
) {
    if let Some(row) = p1.pvs_row
        && !PvsData::is_tri_visible(row, tri_idx)
    {
        return;
    }

    let raw_n = (tri.p1 - tri.p0).cross(tri.p2 - tri.p0);
    // World-space backface culling (sign only — avoids sqrt/div on culled & lightmapped tris)
    if raw_n.dot(p1.cam.pos - tri.p0) <= 0.0 {
        return;
    }

    let vp0 = p1.cam.world_to_view(tri.p0, p1.right, p1.up, p1.forward);
    let vp1 = p1.cam.world_to_view(tri.p1, p1.right, p1.up, p1.forward);
    let vp2 = p1.cam.world_to_view(tri.p2, p1.right, p1.up, p1.forward);

    let near = p1.cam.near;
    let i0 = vp0.z >= near;
    let i1 = vp1.z >= near;
    let i2 = vp2.z >= near;
    if !i0 && !i1 && !i2 {
        return;
    }

    // Fast path (~99% of tris): project and reject offscreen/subpixel triangles before touching
    // UVs, lightmap UVs, vlight, material flags, textures, or normal normalization.
    let fast_geom = if i0 && i1 && i2 {
        match project_screen_geom(vp0, vp1, vp2, &p1.pctx) {
            Some(g) => Some(g),
            None => return,
        }
    } else {
        None
    };

    let is_sky_tri = tri.tex_id == SKY_TEX && !p1.cfg.debug_slivers;
    let tex_id = if is_sky_tri {
        if p1.use_sky_backdrop || p1.active_sky_tex.is_some() {
            SKY_TEX
        } else {
            NO_TEX
        }
    } else if p1.cfg.textures_enabled
        && !p1.cfg.debug_slivers
        && tri.tex_id != NO_TEX
        && (tri.tex_id as usize) < p1.textures.len()
    {
        tri.tex_id
    } else {
        NO_TEX
    };

    let blend = if is_sky_tri || p1.cfg.debug_slivers {
        BlendMode::Opaque
    } else if tri.mat_flags.contains(MaterialFlags::ADDITIVE) {
        BlendMode::Additive
    } else if tri.mat_flags.contains(MaterialFlags::TRANSLUCENT) || tri.opacity < 255 {
        BlendMode::Translucent
    } else if tri.mat_flags.contains(MaterialFlags::MASKED)
        && tex_id != NO_TEX
        && p1.textures[tex_id as usize].has_alpha
    {
        BlendMode::Masked
    } else {
        BlendMode::Opaque
    };
    let is_unlit = !p1.cfg.debug_slivers
        && (tri.mat_flags.contains(MaterialFlags::UNLIT) || blend == BlendMode::Additive);
    let opacity256 = u32::from(tri.opacity) + (u32::from(tri.opacity) >> 7);
    if matches!(blend, BlendMode::Translucent | BlendMode::Additive) && opacity256 == 0 {
        return;
    }

    let has_vlight = tri.vlight != [[0, 0, 0]; 3];
    let use_lightmap = p1.cfg.vertex_lighting
        && !p1.cfg.debug_slivers
        && !is_sky_tri
        && !is_unlit
        && p1.has_lightmap
        && tri.lm_uv[0][0] >= 0.0;
    let use_gouraud = if use_lightmap {
        // Only pay per-pixel Gouraud when dynamic light actually touches this triangle.
        has_vlight
    } else {
        p1.cfg.vertex_lighting && !p1.cfg.debug_slivers && !is_sky_tri && !is_unlit
    };
    let raw_len2 = raw_n.dot(raw_n);
    let use_specular = p1.cfg.specular_enabled
        && !p1.cfg.debug_slivers
        && !is_sky_tri
        && !is_unlit
        && raw_n.y > 0.0
        && raw_n.y * raw_n.y > 0.49 * raw_len2;
    let use_flashlight = (use_lightmap || use_gouraud) && p1.flashlight_enabled;
    let mut pl_mask = if !use_lightmap && use_gouraud && p1.pl_count > 0 {
        let raw_mask = p1
            .tri_light_masks
            .and_then(|m| m.get(tri_idx).copied())
            .unwrap_or(if p1.pl_count == 32 {
                u32::MAX
            } else {
                (1u32 << p1.pl_count) - 1
            });
        let all_bits = if p1.pl_count == 32 {
            u32::MAX
        } else {
            (1u32 << p1.pl_count) - 1
        };
        raw_mask & all_bits
    } else if use_lightmap {
        p1.world_light_mask
    } else {
        0
    };
    let need_flat_shade =
        tex_id != SKY_TEX && !is_sky_tri && !is_unlit && !use_gouraud && !use_lightmap;
    let n = if (use_specular || use_flashlight || pl_mask != 0 || need_flat_shade) && raw_len2 > 0.0
    {
        raw_n * (1.0 / raw_len2.sqrt())
    } else {
        Vec3::ZERO
    };
    if pl_mask != 0 {
        let tmin = Vec3::new(
            tri.p0.x.min(tri.p1.x).min(tri.p2.x),
            tri.p0.y.min(tri.p1.y).min(tri.p2.y),
            tri.p0.z.min(tri.p1.z).min(tri.p2.z),
        );
        let tmax = Vec3::new(
            tri.p0.x.max(tri.p1.x).max(tri.p2.x),
            tri.p0.y.max(tri.p1.y).max(tri.p2.y),
            tri.p0.z.max(tri.p1.z).max(tri.p2.z),
        );
        let mut m = pl_mask;
        let mut filtered = 0u32;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            let pl = &p1.point_lights[bit];
            let plane_d = n.dot(pl.pos - tri.p0);
            if plane_d > 0.0
                && plane_d < pl.range
                && point_aabb_dist_sq_v(pl.pos, tmin, tmax) < pl.range * pl.range
            {
                filtered |= 1u32 << bit;
            }
        }
        pl_mask = filtered;
    }
    let nv = if use_specular || use_flashlight || pl_mask != 0 {
        [n.dot(p1.right), n.dot(p1.up), n.dot(p1.forward)]
    } else {
        [0.0; 3]
    };
    let (shade256, solid_packed) = if tex_id == SKY_TEX {
        (256, 0)
    } else if is_sky_tri || is_unlit {
        (256, pack_rgb(tri.color[0], tri.color[1], tri.color[2]))
    } else if use_gouraud || use_lightmap {
        let solid = if tex_id == NO_TEX {
            pack_rgb(tri.color[0], tri.color[1], tri.color[2])
        } else {
            0
        };
        (256, solid)
    } else if tex_id != NO_TEX {
        let ndotl = n.dot(p1.cfg.light_dir).max(0.0);
        let light_norm = (tri.light as f32) / 255.0;
        let sector_scale = 0.22 + 0.78 * light_norm;
        let dir_shade = (0.74 + 0.08 * (n.y * 0.5 + 0.5) + 0.18 * ndotl).min(1.0);
        let s256 = ((sector_scale * dir_shade * 256.0).round() as u32).clamp(0, 256);
        (s256, 0)
    } else {
        let ndotl = n.dot(p1.cfg.light_dir).max(0.0);
        // Hemispherical ambient + directional diffuse shading
        let hemi = 0.40 + 0.12 * (n.y * 0.5 + 0.5);
        let shade = (hemi + 0.48 * ndotl).min(1.0);
        let lit = if p1.cfg.debug_slivers {
            if tri.is_sliver {
                scale_rgb([250, 42, 68], 0.65 + 0.35 * ndotl)
            } else {
                scale_rgb([112, 128, 146], shade)
            }
        } else {
            scale_rgb(tri.color, shade)
        };
        (256, pack_rgb(lit[0], lit[1], lit[2]))
    };

    let (du_scroll, dv_scroll) = if tri.mat_flags.contains(MaterialFlags::SCROLL_UV)
        && !p1.cfg.debug_slivers
        && tri.tex_id != NO_TEX
        && tri.tex_id != SKY_TEX
        && (tri.tex_id as usize) < p1.textures.len()
    {
        let t = &p1.textures[tri.tex_id as usize];
        let [sx, sy] = if tri.scroll_uv == [0, 0] {
            [8i8, 0i8]
        } else {
            tri.scroll_uv
        };
        let su = (f32::from(sx) * (1.0 / 32.0) * p1.time_sec).rem_euclid(1.0) * t.width as f32;
        let sv = (f32::from(sy) * (1.0 / 32.0) * p1.time_sec).rem_euclid(1.0) * t.height as f32;
        (su, sv)
    } else {
        (0.0, 0.0)
    };

    let uvs = if du_scroll != 0.0 || dv_scroll != 0.0 {
        [
            [tri.uv0[0] + du_scroll, tri.uv0[1] + dv_scroll],
            [tri.uv1[0] + du_scroll, tri.uv1[1] + dv_scroll],
            [tri.uv2[0] + du_scroll, tri.uv2[1] + dv_scroll],
        ]
    } else {
        [tri.uv0, tri.uv1, tri.uv2]
    };
    let rgbs = if use_gouraud && has_vlight {
        [
            vlight_to_f32(tri.vlight[0]),
            vlight_to_f32(tri.vlight[1]),
            vlight_to_f32(tri.vlight[2]),
        ]
    } else {
        [[0.0; 3]; 3]
    };

    let style = TriStyle {
        tex_id,
        shade256,
        solid_packed,
        allow_fog: !is_sky_tri,
        use_gouraud,
        use_lightmap,
        use_specular,
        use_flashlight,
        pl_mask,
        blend,
        opacity256,
        nv,
    };

    let (target_proj, target_gouraud) =
        if matches!(blend, BlendMode::Translucent | BlendMode::Additive) {
            (trans_projected_vec, trans_gouraud_vec)
        } else {
            (projected_vec, gouraud_vec)
        };

    if let Some(geom) = fast_geom {
        let proj = finish_project_tri(
            geom,
            [vp0.z, vp1.z, vp2.z],
            uvs,
            tri.lm_uv,
            rgbs,
            &p1.pctx,
            style,
            target_gouraud,
        );
        if tex_id == SKY_TEX {
            *has_sky = true;
        }
        if !is_unlit {
            *any_lit = true;
        }
        target_proj.push(proj);
    } else {
        let v0 = ClipVert {
            pos: vp0,
            uv: uvs[0],
            lm_uv: tri.lm_uv[0],
            rgb: rgbs[0],
        };
        let v1 = ClipVert {
            pos: vp1,
            uv: uvs[1],
            lm_uv: tri.lm_uv[1],
            rgb: rgbs[1],
        };
        let v2 = ClipVert {
            pos: vp2,
            uv: uvs[2],
            lm_uv: tri.lm_uv[2],
            rgb: rgbs[2],
        };
        let (clipped, count) = clip_near(v0, v1, v2, near);
        for c in &clipped[..count] {
            if let Some(proj) = project_tri(c.0, c.1, c.2, &p1.pctx, style, target_gouraud) {
                if tex_id == SKY_TEX {
                    *has_sky = true;
                }
                if !is_unlit {
                    *any_lit = true;
                }
                target_proj.push(proj);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_cached_tri_stereo_into(
    slot: usize,
    cache: &BvhTriCache,
    tris: &[Tri],
    p1: &Phase1Ctx<'_>,
    pvs_r: Option<&[u64]>,
    half_ipd: f32,
    proj_l: &mut Vec<ProjectedTri>,
    trans_l: &mut Vec<ProjectedTri>,
    gouraud_l: &mut Vec<GouraudGrads>,
    trans_gouraud_l: &mut Vec<GouraudGrads>,
    proj_r: &mut Vec<ProjectedTri>,
    trans_r: &mut Vec<ProjectedTri>,
    gouraud_r: &mut Vec<GouraudGrads>,
    trans_gouraud_r: &mut Vec<GouraudGrads>,
    has_sky_l: &mut bool,
    any_lit_l: &mut bool,
    has_sky_r: &mut bool,
    any_lit_r: &mut bool,
) {
    let hot = &cache.hot[slot];
    let tri_idx = hot.orig_idx as usize;
    let vis_l = p1
        .pvs_row
        .is_none_or(|row| PvsData::is_tri_visible(row, tri_idx));
    let vis_r = pvs_r.is_none_or(|row| PvsData::is_tri_visible(row, tri_idx));
    if !vis_l && !vis_r {
        return;
    }

    let d_center = hot.raw_n.dot(p1.cam.pos - hot.p0);
    let d_ipd = half_ipd * hot.raw_n.dot(p1.right);
    let front_l = vis_l && (d_center - d_ipd) > 0.0;
    let front_r = vis_r && (d_center + d_ipd) > 0.0;
    if !front_l && !front_r {
        return;
    }

    let vp0 = p1.cam.world_to_view(hot.p0, p1.right, p1.up, p1.forward);
    let vp1 = p1.cam.world_to_view(hot.p1, p1.right, p1.up, p1.forward);
    let vp2 = p1.cam.world_to_view(hot.p2, p1.right, p1.up, p1.forward);

    let near = p1.cam.near;
    let i0 = vp0.z >= near;
    let i1 = vp1.z >= near;
    let i2 = vp2.z >= near;
    if !i0 && !i1 && !i2 {
        return;
    }

    let (fast_l, fast_r) = if i0 && i1 && i2 {
        let yz = match project_screen_yz(vp0, vp1, vp2, &p1.pctx) {
            Some(yz) => yz,
            None => return,
        };
        let gl = if front_l {
            finish_screen_geom_x(
                yz,
                vp0.x + half_ipd,
                vp1.x + half_ipd,
                vp2.x + half_ipd,
                &p1.pctx,
            )
        } else {
            None
        };
        let gr = if front_r {
            finish_screen_geom_x(
                yz,
                vp0.x - half_ipd,
                vp1.x - half_ipd,
                vp2.x - half_ipd,
                &p1.pctx,
            )
        } else {
            None
        };
        if gl.is_none() && gr.is_none() {
            return;
        }
        (gl, gr)
    } else {
        (None, None)
    };

    let cold = &cache.cold[slot];
    let is_sky_tri = cold.tex_id == SKY_TEX && !p1.cfg.debug_slivers;
    let tex_id = if is_sky_tri {
        if p1.use_sky_backdrop || p1.active_sky_tex.is_some() {
            SKY_TEX
        } else {
            NO_TEX
        }
    } else if p1.cfg.textures_enabled
        && !p1.cfg.debug_slivers
        && cold.tex_id != NO_TEX
        && (cold.tex_id as usize) < p1.textures.len()
    {
        cold.tex_id
    } else {
        NO_TEX
    };

    let blend = if is_sky_tri || p1.cfg.debug_slivers {
        BlendMode::Opaque
    } else if cold.mat_flags.contains(MaterialFlags::ADDITIVE) {
        BlendMode::Additive
    } else if cold.mat_flags.contains(MaterialFlags::TRANSLUCENT) || cold.opacity < 255 {
        BlendMode::Translucent
    } else if cold.mat_flags.contains(MaterialFlags::MASKED)
        && tex_id != NO_TEX
        && p1.textures[tex_id as usize].has_alpha
    {
        BlendMode::Masked
    } else {
        BlendMode::Opaque
    };
    let is_unlit = !p1.cfg.debug_slivers
        && (cold.mat_flags.contains(MaterialFlags::UNLIT) || blend == BlendMode::Additive);
    let opacity256 = u32::from(cold.opacity) + (u32::from(cold.opacity) >> 7);
    if matches!(blend, BlendMode::Translucent | BlendMode::Additive) && opacity256 == 0 {
        return;
    }

    let need_vlight = p1.cfg.vertex_lighting && !p1.cfg.debug_slivers && !is_sky_tri && !is_unlit;
    let vlight = if need_vlight {
        tris[tri_idx].vlight
    } else {
        [[0, 0, 0]; 3]
    };
    let has_vlight = vlight != [[0, 0, 0]; 3];
    let use_lightmap = need_vlight && p1.has_lightmap && cold.lm_uv[0][0] >= 0.0;
    let use_gouraud = if use_lightmap {
        has_vlight
    } else {
        need_vlight
    };
    let use_specular = p1.cfg.specular_enabled
        && !p1.cfg.debug_slivers
        && !is_sky_tri
        && !is_unlit
        && cold.upward_spec;
    let use_flashlight = (use_lightmap || use_gouraud) && p1.flashlight_enabled;
    let n = cold.normal;
    let pl_mask = if use_lightmap && p1.world_light_mask != 0 {
        filter_world_light_mask(
            p1.world_light_mask,
            p1.point_lights,
            n,
            hot.p0,
            hot.p1,
            hot.p2,
        )
    } else {
        0
    };
    let nv = if use_specular || use_flashlight || pl_mask != 0 {
        [n.dot(p1.right), n.dot(p1.up), n.dot(p1.forward)]
    } else {
        [0.0; 3]
    };
    let (shade256, solid_packed) = if tex_id == SKY_TEX {
        (256, 0)
    } else if is_sky_tri || is_unlit {
        (256, pack_rgb(cold.color[0], cold.color[1], cold.color[2]))
    } else if use_gouraud || use_lightmap {
        let solid = if tex_id == NO_TEX {
            pack_rgb(cold.color[0], cold.color[1], cold.color[2])
        } else {
            0
        };
        (256, solid)
    } else if tex_id != NO_TEX {
        let ndotl = n.dot(p1.cfg.light_dir).max(0.0);
        let light_norm = (cold.light as f32) / 255.0;
        let sector_scale = 0.22 + 0.78 * light_norm;
        let dir_shade = (0.74 + 0.08 * (n.y * 0.5 + 0.5) + 0.18 * ndotl).min(1.0);
        let s256 = ((sector_scale * dir_shade * 256.0).round() as u32).clamp(0, 256);
        (s256, 0)
    } else {
        let ndotl = n.dot(p1.cfg.light_dir).max(0.0);
        let hemi = 0.40 + 0.12 * (n.y * 0.5 + 0.5);
        let shade = (hemi + 0.48 * ndotl).min(1.0);
        let lit = if p1.cfg.debug_slivers {
            if cold.is_sliver {
                scale_rgb([250, 42, 68], 0.65 + 0.35 * ndotl)
            } else {
                scale_rgb([112, 128, 146], shade)
            }
        } else {
            scale_rgb(cold.color, shade)
        };
        (256, pack_rgb(lit[0], lit[1], lit[2]))
    };

    let (du_scroll, dv_scroll) = if cold.mat_flags.contains(MaterialFlags::SCROLL_UV)
        && !p1.cfg.debug_slivers
        && cold.tex_id != NO_TEX
        && cold.tex_id != SKY_TEX
        && (cold.tex_id as usize) < p1.textures.len()
    {
        let t = &p1.textures[cold.tex_id as usize];
        let [sx, sy] = if cold.scroll_uv == [0, 0] {
            [8i8, 0i8]
        } else {
            cold.scroll_uv
        };
        let su = (f32::from(sx) * (1.0 / 32.0) * p1.time_sec).rem_euclid(1.0) * t.width as f32;
        let sv = (f32::from(sy) * (1.0 / 32.0) * p1.time_sec).rem_euclid(1.0) * t.height as f32;
        (su, sv)
    } else {
        (0.0, 0.0)
    };

    let uvs = if du_scroll != 0.0 || dv_scroll != 0.0 {
        [
            [cold.uv0[0] + du_scroll, cold.uv0[1] + dv_scroll],
            [cold.uv1[0] + du_scroll, cold.uv1[1] + dv_scroll],
            [cold.uv2[0] + du_scroll, cold.uv2[1] + dv_scroll],
        ]
    } else {
        [cold.uv0, cold.uv1, cold.uv2]
    };
    let rgbs = if use_gouraud && has_vlight {
        [
            vlight_to_f32(vlight[0]),
            vlight_to_f32(vlight[1]),
            vlight_to_f32(vlight[2]),
        ]
    } else {
        [[0.0; 3]; 3]
    };

    let style = TriStyle {
        tex_id,
        shade256,
        solid_packed,
        allow_fog: !is_sky_tri,
        use_gouraud,
        use_lightmap,
        use_specular,
        use_flashlight,
        pl_mask,
        blend,
        opacity256,
        nv,
    };

    let is_trans = matches!(blend, BlendMode::Translucent | BlendMode::Additive);
    if i0 && i1 && i2 {
        if let Some(geom) = fast_l {
            let (tp, tg) = if is_trans {
                (trans_l, trans_gouraud_l)
            } else {
                (proj_l, gouraud_l)
            };
            let proj = finish_project_tri(
                geom,
                [vp0.z, vp1.z, vp2.z],
                uvs,
                cold.lm_uv,
                rgbs,
                &p1.pctx,
                style,
                tg,
            );
            if tex_id == SKY_TEX {
                *has_sky_l = true;
            }
            if !is_unlit {
                *any_lit_l = true;
            }
            tp.push(proj);
        }
        if let Some(geom) = fast_r {
            let (tp, tg) = if is_trans {
                (trans_r, trans_gouraud_r)
            } else {
                (proj_r, gouraud_r)
            };
            let proj = finish_project_tri(
                geom,
                [vp0.z, vp1.z, vp2.z],
                uvs,
                cold.lm_uv,
                rgbs,
                &p1.pctx,
                style,
                tg,
            );
            if tex_id == SKY_TEX {
                *has_sky_r = true;
            }
            if !is_unlit {
                *any_lit_r = true;
            }
            tp.push(proj);
        }
    } else {
        let v0 = ClipVert {
            pos: vp0,
            uv: uvs[0],
            lm_uv: cold.lm_uv[0],
            rgb: rgbs[0],
        };
        let v1 = ClipVert {
            pos: vp1,
            uv: uvs[1],
            lm_uv: cold.lm_uv[1],
            rgb: rgbs[1],
        };
        let v2 = ClipVert {
            pos: vp2,
            uv: uvs[2],
            lm_uv: cold.lm_uv[2],
            rgb: rgbs[2],
        };
        let (clipped, count) = clip_near(v0, v1, v2, near);
        let (tp_l, tg_l) = if is_trans {
            (trans_l, trans_gouraud_l)
        } else {
            (proj_l, gouraud_l)
        };
        let (tp_r, tg_r) = if is_trans {
            (trans_r, trans_gouraud_r)
        } else {
            (proj_r, gouraud_r)
        };
        for c in &clipped[..count] {
            if front_l {
                let mut cl = *c;
                cl.0.pos.x += half_ipd;
                cl.1.pos.x += half_ipd;
                cl.2.pos.x += half_ipd;
                if let Some(proj) = project_tri(cl.0, cl.1, cl.2, &p1.pctx, style, tg_l) {
                    if tex_id == SKY_TEX {
                        *has_sky_l = true;
                    }
                    if !is_unlit {
                        *any_lit_l = true;
                    }
                    tp_l.push(proj);
                }
            }
            if front_r {
                let mut cr = *c;
                cr.0.pos.x -= half_ipd;
                cr.1.pos.x -= half_ipd;
                cr.2.pos.x -= half_ipd;
                if let Some(proj) = project_tri(cr.0, cr.1, cr.2, &p1.pctx, style, tg_r) {
                    if tex_id == SKY_TEX {
                        *has_sky_r = true;
                    }
                    if !is_unlit {
                        *any_lit_r = true;
                    }
                    tp_r.push(proj);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_tri_stereo_into(
    tri_idx: usize,
    tri: &Tri,
    p1: &Phase1Ctx<'_>,
    pvs_r: Option<&[u64]>,
    half_ipd: f32,
    proj_l: &mut Vec<ProjectedTri>,
    trans_l: &mut Vec<ProjectedTri>,
    gouraud_l: &mut Vec<GouraudGrads>,
    trans_gouraud_l: &mut Vec<GouraudGrads>,
    proj_r: &mut Vec<ProjectedTri>,
    trans_r: &mut Vec<ProjectedTri>,
    gouraud_r: &mut Vec<GouraudGrads>,
    trans_gouraud_r: &mut Vec<GouraudGrads>,
    has_sky_l: &mut bool,
    any_lit_l: &mut bool,
    has_sky_r: &mut bool,
    any_lit_r: &mut bool,
) {
    let vis_l = p1
        .pvs_row
        .is_none_or(|row| PvsData::is_tri_visible(row, tri_idx));
    let vis_r = pvs_r.is_none_or(|row| PvsData::is_tri_visible(row, tri_idx));
    if !vis_l && !vis_r {
        return;
    }

    let raw_n = (tri.p1 - tri.p0).cross(tri.p2 - tri.p0);
    let d_center = raw_n.dot(p1.cam.pos - tri.p0);
    let d_ipd = half_ipd * raw_n.dot(p1.right);
    let front_l = vis_l && (d_center - d_ipd) > 0.0;
    let front_r = vis_r && (d_center + d_ipd) > 0.0;
    if !front_l && !front_r {
        return;
    }

    let vp0 = p1.cam.world_to_view(tri.p0, p1.right, p1.up, p1.forward);
    let vp1 = p1.cam.world_to_view(tri.p1, p1.right, p1.up, p1.forward);
    let vp2 = p1.cam.world_to_view(tri.p2, p1.right, p1.up, p1.forward);

    let near = p1.cam.near;
    let i0 = vp0.z >= near;
    let i1 = vp1.z >= near;
    let i2 = vp2.z >= near;
    if !i0 && !i1 && !i2 {
        return;
    }

    let (fast_l, fast_r) = if i0 && i1 && i2 {
        let yz = match project_screen_yz(vp0, vp1, vp2, &p1.pctx) {
            Some(yz) => yz,
            None => return,
        };
        let gl = if front_l {
            finish_screen_geom_x(
                yz,
                vp0.x + half_ipd,
                vp1.x + half_ipd,
                vp2.x + half_ipd,
                &p1.pctx,
            )
        } else {
            None
        };
        let gr = if front_r {
            finish_screen_geom_x(
                yz,
                vp0.x - half_ipd,
                vp1.x - half_ipd,
                vp2.x - half_ipd,
                &p1.pctx,
            )
        } else {
            None
        };
        if gl.is_none() && gr.is_none() {
            return;
        }
        (gl, gr)
    } else {
        (None, None)
    };

    let is_sky_tri = tri.tex_id == SKY_TEX && !p1.cfg.debug_slivers;
    let tex_id = if is_sky_tri {
        if p1.use_sky_backdrop || p1.active_sky_tex.is_some() {
            SKY_TEX
        } else {
            NO_TEX
        }
    } else if p1.cfg.textures_enabled
        && !p1.cfg.debug_slivers
        && tri.tex_id != NO_TEX
        && (tri.tex_id as usize) < p1.textures.len()
    {
        tri.tex_id
    } else {
        NO_TEX
    };

    let blend = if is_sky_tri || p1.cfg.debug_slivers {
        BlendMode::Opaque
    } else if tri.mat_flags.contains(MaterialFlags::ADDITIVE) {
        BlendMode::Additive
    } else if tri.mat_flags.contains(MaterialFlags::TRANSLUCENT) || tri.opacity < 255 {
        BlendMode::Translucent
    } else if tri.mat_flags.contains(MaterialFlags::MASKED)
        && tex_id != NO_TEX
        && p1.textures[tex_id as usize].has_alpha
    {
        BlendMode::Masked
    } else {
        BlendMode::Opaque
    };
    let is_unlit = !p1.cfg.debug_slivers
        && (tri.mat_flags.contains(MaterialFlags::UNLIT) || blend == BlendMode::Additive);
    let opacity256 = u32::from(tri.opacity) + (u32::from(tri.opacity) >> 7);
    if matches!(blend, BlendMode::Translucent | BlendMode::Additive) && opacity256 == 0 {
        return;
    }

    let has_vlight = tri.vlight != [[0, 0, 0]; 3];
    let use_lightmap = p1.cfg.vertex_lighting
        && !p1.cfg.debug_slivers
        && !is_sky_tri
        && !is_unlit
        && p1.has_lightmap
        && tri.lm_uv[0][0] >= 0.0;
    let use_gouraud = if use_lightmap {
        has_vlight
    } else {
        p1.cfg.vertex_lighting && !p1.cfg.debug_slivers && !is_sky_tri && !is_unlit
    };
    let raw_len2 = raw_n.dot(raw_n);
    let use_specular = p1.cfg.specular_enabled
        && !p1.cfg.debug_slivers
        && !is_sky_tri
        && !is_unlit
        && raw_n.y > 0.0
        && raw_n.y * raw_n.y > 0.49 * raw_len2;
    let use_flashlight = (use_lightmap || use_gouraud) && p1.flashlight_enabled;
    let need_flat_shade =
        tex_id != SKY_TEX && !is_sky_tri && !is_unlit && !use_gouraud && !use_lightmap;
    let world_mask = if use_lightmap { p1.world_light_mask } else { 0 };
    let n = if (use_specular || use_flashlight || need_flat_shade || world_mask != 0)
        && raw_len2 > 0.0
    {
        raw_n * (1.0 / raw_len2.sqrt())
    } else {
        Vec3::ZERO
    };
    let pl_mask = if world_mask != 0 {
        filter_world_light_mask(world_mask, p1.point_lights, n, tri.p0, tri.p1, tri.p2)
    } else {
        0
    };
    let nv = if use_specular || use_flashlight || pl_mask != 0 {
        [n.dot(p1.right), n.dot(p1.up), n.dot(p1.forward)]
    } else {
        [0.0; 3]
    };
    let (shade256, solid_packed) = if tex_id == SKY_TEX {
        (256, 0)
    } else if is_sky_tri || is_unlit {
        (256, pack_rgb(tri.color[0], tri.color[1], tri.color[2]))
    } else if use_gouraud || use_lightmap {
        let solid = if tex_id == NO_TEX {
            pack_rgb(tri.color[0], tri.color[1], tri.color[2])
        } else {
            0
        };
        (256, solid)
    } else if tex_id != NO_TEX {
        let ndotl = n.dot(p1.cfg.light_dir).max(0.0);
        let light_norm = (tri.light as f32) / 255.0;
        let sector_scale = 0.22 + 0.78 * light_norm;
        let dir_shade = (0.74 + 0.08 * (n.y * 0.5 + 0.5) + 0.18 * ndotl).min(1.0);
        let s256 = ((sector_scale * dir_shade * 256.0).round() as u32).clamp(0, 256);
        (s256, 0)
    } else {
        let ndotl = n.dot(p1.cfg.light_dir).max(0.0);
        let hemi = 0.40 + 0.12 * (n.y * 0.5 + 0.5);
        let shade = (hemi + 0.48 * ndotl).min(1.0);
        let lit = if p1.cfg.debug_slivers {
            if tri.is_sliver {
                scale_rgb([250, 42, 68], 0.65 + 0.35 * ndotl)
            } else {
                scale_rgb([112, 128, 146], shade)
            }
        } else {
            scale_rgb(tri.color, shade)
        };
        (256, pack_rgb(lit[0], lit[1], lit[2]))
    };

    let (du_scroll, dv_scroll) = if tri.mat_flags.contains(MaterialFlags::SCROLL_UV)
        && !p1.cfg.debug_slivers
        && tri.tex_id != NO_TEX
        && tri.tex_id != SKY_TEX
        && (tri.tex_id as usize) < p1.textures.len()
    {
        let t = &p1.textures[tri.tex_id as usize];
        let [sx, sy] = if tri.scroll_uv == [0, 0] {
            [8i8, 0i8]
        } else {
            tri.scroll_uv
        };
        let su = (f32::from(sx) * (1.0 / 32.0) * p1.time_sec).rem_euclid(1.0) * t.width as f32;
        let sv = (f32::from(sy) * (1.0 / 32.0) * p1.time_sec).rem_euclid(1.0) * t.height as f32;
        (su, sv)
    } else {
        (0.0, 0.0)
    };

    let uvs = if du_scroll != 0.0 || dv_scroll != 0.0 {
        [
            [tri.uv0[0] + du_scroll, tri.uv0[1] + dv_scroll],
            [tri.uv1[0] + du_scroll, tri.uv1[1] + dv_scroll],
            [tri.uv2[0] + du_scroll, tri.uv2[1] + dv_scroll],
        ]
    } else {
        [tri.uv0, tri.uv1, tri.uv2]
    };
    let rgbs = if use_gouraud && has_vlight {
        [
            vlight_to_f32(tri.vlight[0]),
            vlight_to_f32(tri.vlight[1]),
            vlight_to_f32(tri.vlight[2]),
        ]
    } else {
        [[0.0; 3]; 3]
    };

    let style = TriStyle {
        tex_id,
        shade256,
        solid_packed,
        allow_fog: !is_sky_tri,
        use_gouraud,
        use_lightmap,
        use_specular,
        use_flashlight,
        pl_mask,
        blend,
        opacity256,
        nv,
    };

    let is_trans = matches!(blend, BlendMode::Translucent | BlendMode::Additive);
    if i0 && i1 && i2 {
        if let Some(geom) = fast_l {
            let (tp, tg) = if is_trans {
                (trans_l, trans_gouraud_l)
            } else {
                (proj_l, gouraud_l)
            };
            let proj = finish_project_tri(
                geom,
                [vp0.z, vp1.z, vp2.z],
                uvs,
                tri.lm_uv,
                rgbs,
                &p1.pctx,
                style,
                tg,
            );
            if tex_id == SKY_TEX {
                *has_sky_l = true;
            }
            if !is_unlit {
                *any_lit_l = true;
            }
            tp.push(proj);
        }
        if let Some(geom) = fast_r {
            let (tp, tg) = if is_trans {
                (trans_r, trans_gouraud_r)
            } else {
                (proj_r, gouraud_r)
            };
            let proj = finish_project_tri(
                geom,
                [vp0.z, vp1.z, vp2.z],
                uvs,
                tri.lm_uv,
                rgbs,
                &p1.pctx,
                style,
                tg,
            );
            if tex_id == SKY_TEX {
                *has_sky_r = true;
            }
            if !is_unlit {
                *any_lit_r = true;
            }
            tp.push(proj);
        }
    } else {
        let v0 = ClipVert {
            pos: vp0,
            uv: uvs[0],
            lm_uv: tri.lm_uv[0],
            rgb: rgbs[0],
        };
        let v1 = ClipVert {
            pos: vp1,
            uv: uvs[1],
            lm_uv: tri.lm_uv[1],
            rgb: rgbs[1],
        };
        let v2 = ClipVert {
            pos: vp2,
            uv: uvs[2],
            lm_uv: tri.lm_uv[2],
            rgb: rgbs[2],
        };
        let (clipped, count) = clip_near(v0, v1, v2, near);
        let (tp_l, tg_l) = if is_trans {
            (trans_l, trans_gouraud_l)
        } else {
            (proj_l, gouraud_l)
        };
        let (tp_r, tg_r) = if is_trans {
            (trans_r, trans_gouraud_r)
        } else {
            (proj_r, gouraud_r)
        };
        for c in &clipped[..count] {
            if front_l {
                let mut cl = *c;
                cl.0.pos.x += half_ipd;
                cl.1.pos.x += half_ipd;
                cl.2.pos.x += half_ipd;
                if let Some(proj) = project_tri(cl.0, cl.1, cl.2, &p1.pctx, style, tg_l) {
                    if tex_id == SKY_TEX {
                        *has_sky_l = true;
                    }
                    if !is_unlit {
                        *any_lit_l = true;
                    }
                    tp_l.push(proj);
                }
            }
            if front_r {
                let mut cr = *c;
                cr.0.pos.x -= half_ipd;
                cr.1.pos.x -= half_ipd;
                cr.2.pos.x -= half_ipd;
                if let Some(proj) = project_tri(cr.0, cr.1, cr.2, &p1.pctx, style, tg_r) {
                    if tex_id == SKY_TEX {
                        *has_sky_r = true;
                    }
                    if !is_unlit {
                        *any_lit_r = true;
                    }
                    tp_r.push(proj);
                }
            }
        }
    }
}

/// Fills the strip bins with triangle indices sorted by `key`. `sort_iz` is a sum of positive
/// reciprocals, so its raw bits order the same way as its value.
pub(super) fn bin_in_depth_order<const EXACT_SORT: bool>(
    tris: &[ProjectedTri],
    key: impl Fn(&ProjectedTri) -> u32,
    order: &mut Vec<u64>,
    order_tmp: &mut Vec<u64>,
    mut bounds_out: Option<&mut Vec<TriBounds>>,
    bins: &mut [Vec<u32>],
) {
    order.clear();
    if let Some(b) = bounds_out.as_deref_mut() {
        b.clear();
        b.reserve(tris.len());
    }

    let use_radix = !EXACT_SORT && tris.len() >= 512 && bins.len() <= 256;
    if use_radix {
        let mut counts0 = [0u32; 256];
        let mut counts1 = [0u32; 256];
        order.reserve(tris.len());
        for (i, t) in tris.iter().enumerate() {
            let b0 = (t.min_y as usize / STRIP_ROWS) as u64;
            let b1 = (t.max_y as usize / STRIP_ROWS) as u64;
            let top16 = u64::from(key(t) >> 16);
            counts0[(top16 & 0xFF) as usize] += 1;
            counts1[(top16 >> 8) as usize] += 1;
            order.push((top16 << 48) | (b0 << 40) | (b1 << 32) | i as u64);
            if let Some(b) = bounds_out.as_deref_mut() {
                b.push(TriBounds {
                    min_x: t.min_x,
                    max_x: t.max_x,
                    min_y: t.min_y,
                    max_y: t.max_y,
                    max_iz: t.max_iz,
                });
            }
        }

        order_tmp.resize(order.len(), 0);
        // 2-pass 8-bit radix sort on top 16 bits of depth key (exponent + 8 mantissa bits).
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for i in 0..256 {
            offsets[i] = sum;
            sum += counts0[i] as usize;
        }
        for &e in order.iter() {
            let b = ((e >> 48) & 0xFF) as usize;
            let dst = offsets[b];
            order_tmp[dst] = e;
            offsets[b] = dst + 1;
        }

        sum = 0;
        for i in 0..256 {
            offsets[i] = sum;
            sum += counts1[i] as usize;
        }
        for &e in order_tmp.iter() {
            let b = (e >> 56) as usize;
            let dst = offsets[b];
            order[dst] = e;
            offsets[b] = dst + 1;
        }

        for bin in bins.iter_mut() {
            bin.clear();
        }
        for &entry in order.iter() {
            let idx = entry as u32;
            let b0 = ((entry >> 40) & 0xFF) as usize;
            let b1 = ((entry >> 32) & 0xFF) as usize;
            for bin in &mut bins[b0..=b1] {
                bin.push(idx);
            }
        }
    } else {
        for (i, t) in tris.iter().enumerate() {
            order.push((u64::from(key(t)) << 32) | i as u64);
            if let Some(b) = bounds_out.as_deref_mut() {
                b.push(TriBounds {
                    min_x: t.min_x,
                    max_x: t.max_x,
                    min_y: t.min_y,
                    max_y: t.max_y,
                    max_iz: t.max_iz,
                });
            }
        }
        order.sort_unstable();
        for bin in bins.iter_mut() {
            bin.clear();
        }
        for &entry in order.iter() {
            let idx = entry as u32;
            let tri = &tris[idx as usize];
            for bin in &mut bins[tri.min_y as usize / STRIP_ROWS..=tri.max_y as usize / STRIP_ROWS]
            {
                bin.push(idx);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ScreenYz {
    iz0: f32,
    iz1: f32,
    iz2: f32,
    sy0: f32,
    sy1: f32,
    sy2: f32,
    min_yf: f32,
    max_yf: f32,
    min_y: usize,
    max_y: usize,
}

#[inline(always)]
fn project_screen_yz(vp0: Vec3, vp1: Vec3, vp2: Vec3, ctx: &ProjCtx) -> Option<ScreenYz> {
    let iz0 = 1.0 / vp0.z;
    let iz1 = 1.0 / vp1.z;
    let iz2 = 1.0 / vp2.z;

    let sy0 = ctx.cy - vp0.y * iz0 * ctx.focal;
    let sy1 = ctx.cy - vp1.y * iz1 * ctx.focal;
    let sy2 = ctx.cy - vp2.y * iz2 * ctx.focal;

    let min_yf = sy0.min(sy1).min(sy2);
    let max_yf = sy0.max(sy1).max(sy2);
    if max_yf < 0.5 || min_yf > ctx.hf - 0.5 {
        return None;
    }

    let min_y = (min_yf - 0.5).ceil().max(0.0) as usize;
    let max_y = ((max_yf - 0.5).floor() as usize).min(ctx.height - 1);
    if min_y > max_y {
        return None;
    }

    Some(ScreenYz {
        iz0,
        iz1,
        iz2,
        sy0,
        sy1,
        sy2,
        min_yf,
        max_yf,
        min_y,
        max_y,
    })
}

#[inline(always)]
fn finish_screen_geom_x(
    yz: ScreenYz,
    x0: f32,
    x1: f32,
    x2: f32,
    ctx: &ProjCtx,
) -> Option<ScreenGeom> {
    let sx0 = ctx.cx + x0 * yz.iz0 * ctx.focal;
    let sx1 = ctx.cx + x1 * yz.iz1 * ctx.focal;
    let sx2 = ctx.cx + x2 * yz.iz2 * ctx.focal;

    let area = edge(sx0, yz.sy0, sx1, yz.sy1, sx2, yz.sy2);
    if area <= 0.0 || area.is_nan() {
        return None;
    }

    let min_xf = sx0.min(sx1).min(sx2);
    let max_xf = sx0.max(sx1).max(sx2);
    if max_xf < 0.5 || min_xf > ctx.wf - 0.5 {
        return None;
    }

    let min_x = (min_xf - 0.5).ceil().max(0.0) as usize;
    let max_x = ((max_xf - 0.5).floor() as usize).min(ctx.width - 1);
    if min_x > max_x {
        return None;
    }
    if min_x == max_x && yz.min_y == yz.max_y {
        let px = min_x as f32 + 0.5;
        let py = yz.min_y as f32 + 0.5;
        if edge(sx1, yz.sy1, sx2, yz.sy2, px, py) < -1e-5
            || edge(sx2, yz.sy2, sx0, yz.sy0, px, py) < -1e-5
            || edge(sx0, yz.sy0, sx1, yz.sy1, px, py) < -1e-5
        {
            return None;
        }
    }

    Some(ScreenGeom {
        iz0: yz.iz0,
        iz1: yz.iz1,
        iz2: yz.iz2,
        sx0,
        sy0: yz.sy0,
        sx1,
        sy1: yz.sy1,
        sx2,
        sy2: yz.sy2,
        area,
        min_xf,
        max_xf,
        min_yf: yz.min_yf,
        max_yf: yz.max_yf,
        min_x,
        max_x,
        min_y: yz.min_y,
        max_y: yz.max_y,
    })
}

#[inline(always)]
pub(super) fn project_screen_geom(
    vp0: Vec3,
    vp1: Vec3,
    vp2: Vec3,
    ctx: &ProjCtx,
) -> Option<ScreenGeom> {
    let yz = project_screen_yz(vp0, vp1, vp2, ctx)?;
    finish_screen_geom_x(yz, vp0.x, vp1.x, vp2.x, ctx)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn finish_project_tri(
    g: ScreenGeom,
    zs: [f32; 3],
    uv: [[f32; 2]; 3],
    lm_uv: [[f32; 2]; 3],
    rgb: [[f32; 3]; 3],
    ctx: &ProjCtx,
    style: TriStyle,
    gouraud_out: &mut Vec<GouraudGrads>,
) -> ProjectedTri {
    let start_px = g.min_x as f32 + 0.5;
    let start_py = g.min_y as f32 + 0.5;

    let e0_base = edge(g.sx1, g.sy1, g.sx2, g.sy2, start_px, start_py);
    let e1_base = edge(g.sx2, g.sy2, g.sx0, g.sy0, start_px, start_py);
    let e2_base = edge(g.sx0, g.sy0, g.sx1, g.sy1, start_px, start_py);

    let dx0 = g.sy2 - g.sy1;
    let dy0 = g.sx1 - g.sx2;
    let dx1 = g.sy0 - g.sy2;
    let dy1 = g.sx2 - g.sx0;
    let dx2 = g.sy1 - g.sy0;
    let dy2 = g.sx0 - g.sx1;

    let inv_dx0 = if dx0.abs() > 1e-7 { 1.0 / dx0 } else { 0.0 };
    let inv_dx1 = if dx1.abs() > 1e-7 { 1.0 / dx1 } else { 0.0 };
    let inv_dx2 = if dx2.abs() > 1e-7 { 1.0 / dx2 } else { 0.0 };

    let inv_area = 1.0 / g.area;
    let iz_base = (e0_base * g.iz0 + e1_base * g.iz1 + e2_base * g.iz2) * inv_area;
    let diz_dx = (dx0 * g.iz0 + dx1 * g.iz1 + dx2 * g.iz2) * inv_area;
    let diz_dy = (dy0 * g.iz0 + dy1 * g.iz1 + dy2 * g.iz2) * inv_area;

    let (uz_base, duz_dx, duz_dy, vz_base, dvz_dx, dvz_dy) =
        if style.tex_id != NO_TEX && style.tex_id != SKY_TEX {
            let u0_iz = uv[0][0] * g.iz0;
            let u1_iz = uv[1][0] * g.iz1;
            let u2_iz = uv[2][0] * g.iz2;
            let uz_b = (e0_base * u0_iz + e1_base * u1_iz + e2_base * u2_iz) * inv_area;
            let duz_x = (dx0 * u0_iz + dx1 * u1_iz + dx2 * u2_iz) * inv_area;
            let duz_y = (dy0 * u0_iz + dy1 * u1_iz + dy2 * u2_iz) * inv_area;

            let v0_iz = uv[0][1] * g.iz0;
            let v1_iz = uv[1][1] * g.iz1;
            let v2_iz = uv[2][1] * g.iz2;
            let vz_b = (e0_base * v0_iz + e1_base * v1_iz + e2_base * v2_iz) * inv_area;
            let dvz_x = (dx0 * v0_iz + dx1 * v1_iz + dx2 * v2_iz) * inv_area;
            let dvz_y = (dy0 * v0_iz + dy1 * v1_iz + dy2 * v2_iz) * inv_area;

            (uz_b, duz_x, duz_y, vz_b, dvz_x, dvz_y)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

    let (lmuz_base, dlmuz_dx, dlmuz_dy, lmvz_base, dlmvz_dx, dlmvz_dy) = if style.use_lightmap {
        let u0_iz = lm_uv[0][0] * g.iz0;
        let u1_iz = lm_uv[1][0] * g.iz1;
        let u2_iz = lm_uv[2][0] * g.iz2;
        let uz_b = (e0_base * u0_iz + e1_base * u1_iz + e2_base * u2_iz) * inv_area;
        let duz_x = (dx0 * u0_iz + dx1 * u1_iz + dx2 * u2_iz) * inv_area;
        let duz_y = (dy0 * u0_iz + dy1 * u1_iz + dy2 * u2_iz) * inv_area;

        let v0_iz = lm_uv[0][1] * g.iz0;
        let v1_iz = lm_uv[1][1] * g.iz1;
        let v2_iz = lm_uv[2][1] * g.iz2;
        let vz_b = (e0_base * v0_iz + e1_base * v1_iz + e2_base * v2_iz) * inv_area;
        let dvz_x = (dx0 * v0_iz + dx1 * v1_iz + dx2 * v2_iz) * inv_area;
        let dvz_y = (dy0 * v0_iz + dy1 * v1_iz + dy2 * v2_iz) * inv_area;
        (uz_b, duz_x, duz_y, vz_b, dvz_x, dvz_y)
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    let gouraud_idx = if style.use_gouraud {
        let idx = gouraud_out.len() as u32;
        gouraud_out.push(GouraudGrads {
            r_base: (e0_base * rgb[0][0] + e1_base * rgb[1][0] + e2_base * rgb[2][0]) * inv_area,
            dr_dx: (dx0 * rgb[0][0] + dx1 * rgb[1][0] + dx2 * rgb[2][0]) * inv_area,
            dr_dy: (dy0 * rgb[0][0] + dy1 * rgb[1][0] + dy2 * rgb[2][0]) * inv_area,
            g_base: (e0_base * rgb[0][1] + e1_base * rgb[1][1] + e2_base * rgb[2][1]) * inv_area,
            dg_dx: (dx0 * rgb[0][1] + dx1 * rgb[1][1] + dx2 * rgb[2][1]) * inv_area,
            dg_dy: (dy0 * rgb[0][1] + dy1 * rgb[1][1] + dy2 * rgb[2][1]) * inv_area,
            b_base: (e0_base * rgb[0][2] + e1_base * rgb[1][2] + e2_base * rgb[2][2]) * inv_area,
            db_dx: (dx0 * rgb[0][2] + dx1 * rgb[1][2] + dx2 * rgb[2][2]) * inv_area,
            db_dy: (dy0 * rgb[0][2] + dy1 * rgb[1][2] + dy2 * rgb[2][2]) * inv_area,
        });
        idx
    } else {
        u32::MAX
    };

    let need_fog =
        style.allow_fog && ctx.fog_enabled && zs[0].max(zs[1]).max(zs[2]) > ctx.fog_start;

    // Slight safety slack guards against f32 interpolation rounding on grazing triangles.
    let max_iz = g.iz0.max(g.iz1).max(g.iz2) * (1.0 + 1e-4) + 1e-6;
    let use_flashlight = if style.use_flashlight && max_iz > ctx.fl_inv_range {
        let rx0 = (g.min_xf - ctx.cx) * ctx.inv_focal;
        let rx1 = (g.max_xf - ctx.cx) * ctx.inv_focal;
        let ry0 = (ctx.cy - g.max_yf) * ctx.inv_focal;
        let ry1 = (ctx.cy - g.min_yf) * ctx.inv_focal;
        let near_x = 0.0_f32.clamp(rx0, rx1);
        let near_y = 0.0_f32.clamp(ry0, ry1);
        let r_perp2_min = near_x * near_x + near_y * near_y;
        let in_range = (r_perp2_min + 1.0) < ctx.fl_range_sq * max_iz * max_iz;
        let in_cone = if !ctx.fl_has_cone {
            true
        } else {
            let k = 1.0 + 1.5 * max_iz;
            (1.0 - ctx.fl_cos_outer_sq) * (k * k) > ctx.fl_cos_outer_sq * r_perp2_min
        };
        in_range && in_cone
    } else {
        false
    };
    ProjectedTri {
        e0_base,
        e1_base,
        e2_base,
        dy0,
        inv_dx0,
        dy1,
        inv_dx1,
        dy2,
        inv_dx2,
        iz_base,
        diz_dx,
        diz_dy,
        uz_base,
        duz_dx,
        duz_dy,
        vz_base,
        dvz_dx,
        dvz_dy,
        lmuz_base,
        dlmuz_dx,
        dlmuz_dy,
        lmvz_base,
        dlmvz_dx,
        dlmvz_dy,
        sort_iz: g.iz0 + g.iz1 + g.iz2,
        max_iz,
        nv: style.nv,
        solid_packed: style.solid_packed,
        pl_mask: style.pl_mask,
        gouraud_idx,
        min_x: g.min_x as u16,
        max_x: g.max_x as u16,
        min_y: g.min_y as u16,
        max_y: g.max_y as u16,
        shade256: style.shade256 as u16,
        opacity256: style.opacity256 as u16,
        tex_id: style.tex_id,
        need_fog,
        use_gouraud: style.use_gouraud,
        use_lightmap: style.use_lightmap,
        use_specular: style.use_specular,
        use_flashlight,
        blend: style.blend,
    }
}

pub(super) fn project_tri(
    v0: ClipVert,
    v1: ClipVert,
    v2: ClipVert,
    ctx: &ProjCtx,
    style: TriStyle,
    gouraud_out: &mut Vec<GouraudGrads>,
) -> Option<ProjectedTri> {
    let g = project_screen_geom(v0.pos, v1.pos, v2.pos, ctx)?;
    Some(finish_project_tri(
        g,
        [v0.pos.z, v1.pos.z, v2.pos.z],
        [v0.uv, v1.uv, v2.uv],
        [v0.lm_uv, v1.lm_uv, v2.lm_uv],
        [v0.rgb, v1.rgb, v2.rgb],
        ctx,
        style,
        gouraud_out,
    ))
}
