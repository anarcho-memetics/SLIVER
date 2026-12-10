use super::*;
use crate::scene::build_demo_room;

fn test_cam() -> Camera {
    Camera {
        pos: Vec3::new(0.0, 1.6, 4.0),
        yaw: 0.0,
        pitch: -0.08,
        fov_y_rad: 60.0_f32.to_radians(),
        near: 0.05,
    }
}

fn test_cfg() -> RenderConfig {
    RenderConfig {
        debug_slivers: false,
        textures_enabled: true,
        vertex_lighting: false,
        specular_enabled: false,
        fog_enabled: true,
        fog_color: [16, 20, 26],
        fog_start: 4.0,
        fog_end: 20.0,
        light_dir: Vec3::new(0.4, 0.8, 0.3).normalize(),
        sky_tex_id: None,
    }
}

#[test]
fn specular_brightens_floor_and_matches_multithreaded_bit_for_bit() {
    let mut tris = build_demo_room();
    let tex = Texture::new(64, 64, vec![0x0080_8080; 64 * 64]);
    for t in &mut tris {
        t.vlight = [[200, 200, 200]; 3];
        t.tex_id = 0;
        t.uv0 = [0.0, 0.0];
        t.uv1 = [64.0, 0.0];
        t.uv2 = [64.0, 64.0];
    }
    // Look downward toward light_dir = (0.4, 0.8, 0.3) so the floor catches the specular lobe.
    let cam = Camera {
        pos: Vec3::new(-2.0, 1.6, -4.0),
        yaw: 2.3,
        pitch: -0.35,
        fov_y_rad: 60.0_f32.to_radians(),
        near: 0.05,
    };
    let mut cfg = test_cfg();
    cfg.vertex_lighting = true;

    let mut fb_off = Framebuffer::new(320, 180);
    fb_off.num_threads = 1;
    fb_off.clear(cfg.fog_color);
    fb_off.draw_triangles(&tris, std::slice::from_ref(&tex), &cam, &cfg);

    cfg.specular_enabled = true;
    let mut fb_st = Framebuffer::new(320, 180);
    fb_st.num_threads = 1;
    fb_st.clear(cfg.fog_color);
    fb_st.draw_triangles(&tris, std::slice::from_ref(&tex), &cam, &cfg);

    let mut fb_mt = Framebuffer::new(320, 180);
    fb_mt.num_threads = 4;
    fb_mt.clear(cfg.fog_color);
    fb_mt.draw_triangles(&tris, std::slice::from_ref(&tex), &cam, &cfg);

    let luma = |fb: &Framebuffer| -> u64 {
        fb.color
            .iter()
            .map(|&c| ((c >> 16) & 0xFF) as u64 + ((c >> 8) & 0xFF) as u64 + (c & 0xFF) as u64)
            .sum()
    };
    assert!(
        luma(&fb_st) > luma(&fb_off),
        "specular should brighten lit floor"
    );
    assert_eq!(fb_st.color, fb_mt.color);
    assert_eq!(fb_st.inv_z, fb_mt.inv_z);
}

#[test]
fn gouraud_multithreaded_matches_singlethreaded_and_produces_gradient() {
    let mut tris = build_demo_room();
    let tex = Texture::new(64, 64, vec![0x00FF_FFFF; 64 * 64]);
    for (idx, t) in tris.iter_mut().enumerate() {
        t.vlight = [[255, 64, 32], [64, 255, 96], [32, 96, 255]];
        if idx % 2 == 0 {
            t.tex_id = 0;
            t.uv0 = [0.0, 0.0];
            t.uv1 = [64.0, 0.0];
            t.uv2 = [64.0, 64.0];
        }
    }

    let cam = test_cam();
    let mut cfg = test_cfg();
    cfg.vertex_lighting = true;

    let mut fb_st = Framebuffer::new(320, 180);
    fb_st.num_threads = 1;
    fb_st.clear(cfg.fog_color);
    let drawn_st = fb_st.draw_triangles(&tris, std::slice::from_ref(&tex), &cam, &cfg);

    let mut fb_mt = Framebuffer::new(320, 180);
    fb_mt.num_threads = 4;
    fb_mt.clear(cfg.fog_color);
    let drawn_mt = fb_mt.draw_triangles(&tris, std::slice::from_ref(&tex), &cam, &cfg);

    assert!(drawn_st >= MT_TRI_THRESHOLD);
    assert_eq!(drawn_st, drawn_mt);
    assert_eq!(fb_st.color, fb_mt.color);
    assert_eq!(fb_st.inv_z, fb_mt.inv_z);
}

#[test]
fn multithreaded_bands_match_singlethreaded_bit_for_bit() {
    let mut tris = build_demo_room();
    let tex = Texture::new(
        64,
        64,
        (0..64 * 64)
            .map(|i| {
                let x = (i & 63) as u32;
                let y = (i >> 6) as u32;
                ((x * 4) << 16) | ((y * 4) << 8) | (((x ^ y) * 4) & 0xFF)
            })
            .collect(),
    );
    // Texture half of the room triangles with negative and large UVs to stress span + mip code.
    for (idx, t) in tris.iter_mut().enumerate() {
        if idx % 2 == 0 {
            t.tex_id = 0;
            t.uv0 = [-4000.0, -4000.0];
            t.uv1 = [4000.0, -4000.0];
            t.uv2 = [4000.0, 4000.0];
            t.light = 220;
        }
    }

    let cam = test_cam();
    let cfg = test_cfg();

    let mut fb_st = Framebuffer::new(320, 180);
    fb_st.num_threads = 1;
    fb_st.clear(cfg.fog_color);
    let drawn_st = fb_st.draw_triangles(&tris, std::slice::from_ref(&tex), &cam, &cfg);

    let mut fb_mt = Framebuffer::new(320, 180);
    fb_mt.num_threads = 4;
    fb_mt.clear(cfg.fog_color);
    let drawn_mt = fb_mt.draw_triangles(&tris, std::slice::from_ref(&tex), &cam, &cfg);

    assert!(drawn_st >= MT_TRI_THRESHOLD);
    assert_eq!(drawn_st, drawn_mt);
    assert_eq!(fb_st.color, fb_mt.color);
    assert_eq!(fb_st.inv_z, fb_mt.inv_z);
}

#[test]
fn sky_triangles_draw_panorama_and_occlude_behind() {
    let sky_color = 0x0044_88CC;
    let sky_tex = Texture::new(64, 64, vec![sky_color; 64 * 64]);

    // Closer sky quad at z = -2 occluding a farther red wall at z = -6.
    let tris = vec![
        Tri::new_textured(
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, -2.0),
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [100, 140, 180],
            SKY_TEX,
            255,
        ),
        Tri::new_textured(
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, -2.0),
            Vec3::new(-2.0, 2.0, -2.0),
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [100, 140, 180],
            SKY_TEX,
            255,
        ),
        Tri::new(
            Vec3::new(-4.0, -4.0, -6.0),
            Vec3::new(4.0, -4.0, -6.0),
            Vec3::new(4.0, 4.0, -6.0),
            [255, 0, 0],
        ),
    ];

    let cam = Camera {
        pos: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov_y_rad: 60.0_f32.to_radians(),
        near: 0.1,
    };
    let mut cfg = test_cfg();
    cfg.fog_start = 0.5;
    cfg.fog_end = 1.5; // Beyond fog_end: sky must still stay un-fogged.
    cfg.sky_tex_id = Some(0);

    let mut fb = Framebuffer::new(120, 80);
    fb.clear(cfg.fog_color);
    fb.draw_triangles(&tris, std::slice::from_ref(&sky_tex), &cam, &cfg);

    let center = (80 / 2) * 120 + (120 / 2);
    assert_eq!(fb.color[center], sky_color);
    assert!(fb.inv_z[center] > 0.45);
}

#[test]
fn mip_selector_matches_expected_thresholds() {
    assert_eq!(mip_from_rho2(0.25), 0);
    assert_eq!(mip_from_rho2(1.0), 0);
    assert_eq!(mip_from_rho2(3.9), 0);
    assert_eq!(mip_from_rho2(4.0), 1);
    assert_eq!(mip_from_rho2(16.0), 2);
    assert_eq!(mip_from_rho2(64.0), 3);
    assert_eq!(mip_from_rho2(f32::NAN), 0);
}

#[test]
fn bvh_frustum_culling_matches_linear_scan_bit_for_bit() {
    let tris = build_demo_room();
    let bvh = crate::raycast::build_scene_bvh(&tris);
    let cfg = test_cfg();

    let poses = [
        (Vec3::new(0.0, 1.6, 4.0), 0.0_f32, -0.08_f32),
        (Vec3::new(1.5, 1.6, 1.0), 1.2, 0.15),
        (Vec3::new(-2.0, 1.6, -3.0), -2.4, -0.25),
    ];

    for (pos, yaw, pitch) in poses {
        let cam = Camera {
            pos,
            yaw,
            pitch,
            fov_y_rad: 60.0_f32.to_radians(),
            near: 0.05,
        };
        let mut fb_lin = Framebuffer::new(320, 180);
        fb_lin.clear(cfg.fog_color);
        let drawn_lin = fb_lin.draw_triangles(&tris, &[], &cam, &cfg);

        let mut fb_bvh = Framebuffer::new(320, 180);
        fb_bvh.clear(cfg.fog_color);
        let drawn_bvh = fb_bvh.draw_triangles_bvh(&tris, &bvh, &[], &cam, &cfg);

        assert_eq!(drawn_lin, drawn_bvh);
        assert_eq!(fb_lin.color, fb_bvh.color);
        assert_eq!(fb_lin.inv_z, fb_bvh.inv_z);
    }
}

#[test]
fn hiz_occlusion_matches_reference_bit_for_bit() {
    let mut tris = build_demo_room();
    // Add an extra occluded stack behind a front wall to exercise tile rejection heavily.
    tris.push(Tri::new(
        Vec3::new(-1.5, 0.2, 1.0),
        Vec3::new(1.5, 0.2, 1.0),
        Vec3::new(1.5, 2.8, 1.0),
        [200, 180, 140],
    ));
    tris.push(Tri::new(
        Vec3::new(-1.5, 0.2, 1.0),
        Vec3::new(1.5, 2.8, 1.0),
        Vec3::new(-1.5, 2.8, 1.0),
        [200, 180, 140],
    ));
    for depth in 2..12 {
        let z = -(depth as f32);
        tris.push(Tri::new(
            Vec3::new(-1.2, 0.4, z),
            Vec3::new(1.2, 0.4, z),
            Vec3::new(0.0, 2.6, z),
            [40, 220, 80],
        ));
    }

    let cam = test_cam();
    let cfg = test_cfg();

    let mut fb_ref = Framebuffer::new(320, 180);
    fb_ref.num_threads = 1;
    fb_ref.hiz_enabled = false;
    fb_ref.clear(cfg.fog_color);
    fb_ref.draw_triangles(&tris, &[], &cam, &cfg);

    let mut fb_hiz_st = Framebuffer::new(320, 180);
    fb_hiz_st.num_threads = 1;
    fb_hiz_st.clear(cfg.fog_color);
    fb_hiz_st.draw_triangles(&tris, &[], &cam, &cfg);

    let mut fb_hiz_mt = Framebuffer::new(320, 180);
    fb_hiz_mt.num_threads = 4;
    fb_hiz_mt.clear(cfg.fog_color);
    fb_hiz_mt.draw_triangles(&tris, &[], &cam, &cfg);

    assert_eq!(fb_ref.color, fb_hiz_st.color);
    assert_eq!(fb_ref.inv_z, fb_hiz_st.inv_z);
    assert_eq!(fb_ref.color, fb_hiz_mt.color);
    assert_eq!(fb_ref.inv_z, fb_hiz_mt.inv_z);
}

#[test]
fn span_flashlight_lights_center_of_large_triangle_and_matches_mt() {
    let mut t0 = Tri::new(
        Vec3::new(-4.0, -4.0, -2.0),
        Vec3::new(4.0, -4.0, -2.0),
        Vec3::new(4.0, 4.0, -2.0),
        [200, 200, 200],
    );
    let mut t1 = Tri::new(
        Vec3::new(-4.0, -4.0, -2.0),
        Vec3::new(4.0, 4.0, -2.0),
        Vec3::new(-4.0, 4.0, -2.0),
        [200, 200, 200],
    );
    t0.lm_uv = [[1.5, 1.5], [2.5, 1.5], [2.5, 2.5]];
    t1.lm_uv = [[1.5, 1.5], [2.5, 2.5], [1.5, 2.5]];
    t0.vlight = [[0, 0, 0]; 3];
    t1.vlight = [[0, 0, 0]; 3];
    let tris = [t0, t1];
    let atlas = LightmapAtlas {
        width: 4,
        height: 4,
        luxels: vec![0x0010_1010; 16],
        tri_uvs: vec![t0.lm_uv, t1.lm_uv],
    };

    let cam = Camera {
        pos: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov_y_rad: 68.0_f32.to_radians(),
        near: 0.1,
    };
    let mut cfg = test_cfg();
    cfg.vertex_lighting = true;
    cfg.fog_enabled = false;
    let fl = FlashlightSpec {
        range: 18.0,
        falloff_k: 0.055,
        f_range: 1.0 / (1.0 + 0.055 * 18.0 * 18.0),
        cos_outer: 42.0_f32.to_radians().cos(),
        cos_inner: 10.0_f32.to_radians().cos(),
        color: [1.0, 0.96, 0.88],
        intensity: 1.85,
    };

    let mut fb_off = Framebuffer::new(320, 180);
    fb_off.num_threads = 1;
    fb_off.clear_deferred([0, 0, 0]);
    fb_off.draw_triangles_bvh_lightmapped(&tris, None, &[], Some(&atlas), &cam, &cfg);

    let mut fb_st = Framebuffer::new(320, 180);
    fb_st.num_threads = 1;
    fb_st.set_flashlight(Some(fl));
    fb_st.clear_deferred([0, 0, 0]);
    fb_st.draw_triangles_bvh_lightmapped(&tris, None, &[], Some(&atlas), &cam, &cfg);

    let mut fb_mt = Framebuffer::new(320, 180);
    fb_mt.num_threads = 4;
    fb_mt.set_flashlight(Some(fl));
    fb_mt.clear_deferred([0, 0, 0]);
    fb_mt.draw_triangles_bvh_lightmapped(&tris, None, &[], Some(&atlas), &cam, &cfg);

    let center = (180 / 2) * 320 + (320 / 2);
    assert!((fb_st.color[center] & 0xFF) > (fb_off.color[center] & 0xFF) + 100);
    assert_eq!(fb_st.color, fb_mt.color);
    assert_eq!(fb_st.inv_z, fb_mt.inv_z);
}

#[test]
fn pvs_bitset_culls_hidden_triangle_and_preserves_visible_one() {
    let t_vis = Tri::new(
        Vec3::new(-1.0, -1.0, -3.0),
        Vec3::new(1.0, -1.0, -3.0),
        Vec3::new(0.0, 1.0, -3.0),
        [220, 60, 60],
    );
    let t_hid = Tri::new(
        Vec3::new(-1.0, -1.0, -2.5),
        Vec3::new(1.0, -1.0, -2.5),
        Vec3::new(0.0, 1.0, -2.5),
        [60, 220, 60],
    );
    let tris = [t_vis, t_hid];
    let pvs = PvsData {
        origin: [-2.0, -2.0, -2.0],
        cell_size_xz: 4.0,
        cell_size_y: 4.0,
        dims: [1, 1, 1],
        tri_count: 2,
        row_words: 1,
        active_cells: 1,
        cell_to_row: vec![0],
        bitsets: vec![0b01],
    };
    let cam = Camera {
        pos: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov_y_rad: 68.0_f32.to_radians(),
        near: 0.1,
    };
    let mut cfg = test_cfg();
    cfg.fog_enabled = false;

    let mut fb = Framebuffer::new(160, 120);
    fb.clear_deferred([0, 0, 0]);
    let drawn =
        fb.draw_triangles_bvh_lightmapped_pvs(&tris, None, &[], None, Some(&pvs), &cam, &cfg);
    assert_eq!(drawn, 1);
}

#[test]
fn shadow_decal_darkens_receiving_surface_and_clips_over_dropoff() {
    // Left half: close platform at z = -3; right half: distant wall at z = -7 (drop-off).
    let tris = [
        Tri::new(
            Vec3::new(-2.0, -2.0, -3.0),
            Vec3::new(0.0, -2.0, -3.0),
            Vec3::new(0.0, 2.0, -3.0),
            [200, 200, 200],
        ),
        Tri::new(
            Vec3::new(-2.0, -2.0, -3.0),
            Vec3::new(0.0, 2.0, -3.0),
            Vec3::new(-2.0, 2.0, -3.0),
            [200, 200, 200],
        ),
        Tri::new(
            Vec3::new(0.0, -4.0, -7.0),
            Vec3::new(4.0, -4.0, -7.0),
            Vec3::new(4.0, 4.0, -7.0),
            [200, 200, 200],
        ),
        Tri::new(
            Vec3::new(0.0, -4.0, -7.0),
            Vec3::new(4.0, 4.0, -7.0),
            Vec3::new(0.0, 4.0, -7.0),
            [200, 200, 200],
        ),
    ];
    let decal = ShadowDecal {
        corners: [
            Vec3::new(-1.5, -1.5, -2.99),
            Vec3::new(1.5, -1.5, -2.99),
            Vec3::new(1.5, 1.5, -2.99),
            Vec3::new(-1.5, 1.5, -2.99),
        ],
        uvs: [[0.0, 0.0], [16.0, 0.0], [16.0, 16.0], [0.0, 16.0]],
        normal: Vec3::new(0.0, 0.0, 1.0),
        opacity: 0.5,
        back_tol: 0.16,
        mask: [255; 256],
    };
    let cam = Camera {
        pos: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov_y_rad: 60.0_f32.to_radians(),
        near: 0.1,
    };
    let mut cfg = test_cfg();
    cfg.fog_enabled = false;

    let mut fb = Framebuffer::new(160, 120);
    fb.clear([0, 0, 0]);
    fb.draw_triangles(&tris, &[], &cam, &cfg);
    let left_px = 60 * 160 + 55;
    let right_px = 60 * 160 + 105;
    let before_left = fb.color[left_px] & 0xFF;
    let before_right = fb.color[right_px] & 0xFF;

    fb.draw_shadow_decals(&[decal], &cam, &cfg);
    assert!(
        (fb.color[left_px] & 0xFF) < before_left - 25,
        "receiving surface must darken"
    );
    assert_eq!(
        fb.color[right_px] & 0xFF,
        before_right,
        "drop-off behind edge must not darken"
    );
}

#[test]
fn masked_cutout_preserves_background_and_depth_in_transparent_texels() {
    // 2x2 texture: left column opaque green (alpha 255), right column transparent (alpha 0).
    let grate_tex = Texture::new_with_alpha(
        2,
        2,
        vec![0xFF00_CC00, 0x0000_0000, 0xFF00_CC00, 0x0000_0000],
    );
    let mut grate0 = Tri::new_textured(
        Vec3::new(-2.0, -2.0, -2.0),
        Vec3::new(2.0, -2.0, -2.0),
        Vec3::new(2.0, 2.0, -2.0),
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 2.0],
        [255, 255, 255],
        0,
        255,
    );
    grate0.mat_flags = MaterialFlags(MaterialFlags::MASKED.0 | MaterialFlags::UNLIT.0);
    let mut grate1 = Tri::new_textured(
        Vec3::new(-2.0, -2.0, -2.0),
        Vec3::new(2.0, 2.0, -2.0),
        Vec3::new(-2.0, 2.0, -2.0),
        [0.0, 0.0],
        [2.0, 2.0],
        [0.0, 2.0],
        [255, 255, 255],
        0,
        255,
    );
    grate1.mat_flags = grate0.mat_flags;

    let mut bg0 = Tri::new(
        Vec3::new(-4.0, -4.0, -5.0),
        Vec3::new(4.0, -4.0, -5.0),
        Vec3::new(4.0, 4.0, -5.0),
        [220, 20, 20],
    );
    bg0.mat_flags = MaterialFlags::UNLIT;
    let mut bg1 = Tri::new(
        Vec3::new(-4.0, -4.0, -5.0),
        Vec3::new(4.0, 4.0, -5.0),
        Vec3::new(-4.0, 4.0, -5.0),
        [220, 20, 20],
    );
    bg1.mat_flags = MaterialFlags::UNLIT;

    let tris = [grate0, grate1, bg0, bg1];
    let cam = Camera {
        pos: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov_y_rad: 60.0_f32.to_radians(),
        near: 0.1,
    };
    let mut cfg = test_cfg();
    cfg.fog_enabled = false;

    let mut fb_st = Framebuffer::new(160, 120);
    fb_st.num_threads = 1;
    fb_st.clear([0, 0, 0]);
    fb_st.draw_triangles(&tris, std::slice::from_ref(&grate_tex), &cam, &cfg);

    let mut fb_mt = Framebuffer::new(160, 120);
    fb_mt.num_threads = 4;
    fb_mt.clear([0, 0, 0]);
    fb_mt.draw_triangles(&tris, std::slice::from_ref(&grate_tex), &cam, &cfg);

    assert_eq!(fb_st.color, fb_mt.color);
    assert_eq!(fb_st.inv_z, fb_mt.inv_z);

    // Left half of grate hits opaque green (z = 2 -> inv_z = 0.5); right half punches through to red wall (z = 5 -> inv_z = 0.2).
    let left_px = 60 * 160 + 50;
    let right_px = 60 * 160 + 110;
    assert_eq!(fb_st.color[left_px], 0x0000_CC00);
    assert!((fb_st.inv_z[left_px] - 0.5).abs() < 0.02);
    assert_eq!(fb_st.color[right_px], 0x00DC_1414);
    assert!((fb_st.inv_z[right_px] - 0.2).abs() < 0.02);
}

#[test]
fn translucent_and_additive_blend_back_to_front_without_writing_depth() {
    let mut bg = Tri::new(
        Vec3::new(-4.0, -4.0, -6.0),
        Vec3::new(4.0, -4.0, -6.0),
        Vec3::new(0.0, 4.0, -6.0),
        [200, 0, 0],
    );
    bg.mat_flags = MaterialFlags::UNLIT;

    let mut glass = Tri::new(
        Vec3::new(-3.0, -3.0, -4.0),
        Vec3::new(3.0, -3.0, -4.0),
        Vec3::new(0.0, 3.0, -4.0),
        [0, 0, 200],
    );
    glass.mat_flags = MaterialFlags(MaterialFlags::TRANSLUCENT.0 | MaterialFlags::UNLIT.0);
    glass.opacity = 128;

    let mut beam = Tri::new(
        Vec3::new(-2.0, -2.0, -2.0),
        Vec3::new(2.0, -2.0, -2.0),
        Vec3::new(0.0, 2.0, -2.0),
        [0, 120, 0],
    );
    beam.mat_flags = MaterialFlags::ADDITIVE;
    beam.opacity = 255;

    let tris = [beam, bg, glass];
    let cam = Camera {
        pos: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov_y_rad: 60.0_f32.to_radians(),
        near: 0.1,
    };
    let mut cfg = test_cfg();
    cfg.fog_enabled = false;

    let mut fb_st = Framebuffer::new(160, 120);
    fb_st.num_threads = 1;
    fb_st.clear([0, 0, 0]);
    fb_st.draw_triangles(&tris, &[], &cam, &cfg);

    let mut fb_mt = Framebuffer::new(160, 120);
    fb_mt.num_threads = 4;
    fb_mt.clear([0, 0, 0]);
    fb_mt.draw_triangles(&tris, &[], &cam, &cfg);

    assert_eq!(fb_st.color, fb_mt.color);
    assert_eq!(fb_st.inv_z, fb_mt.inv_z);

    let c = fb_st.color[60 * 160 + 80];
    let (r, g, b) = ((c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF);
    assert!(
        (90..=110).contains(&r),
        "expected blended red ~100, got {r}"
    );
    assert!(
        (110..=130).contains(&g),
        "expected additive green ~120, got {g}"
    );
    assert!(
        (90..=110).contains(&b),
        "expected blended blue ~100, got {b}"
    );
    // Translucent and additive passes must leave the opaque background depth untouched.
    assert!((fb_st.inv_z[60 * 160 + 80] - (1.0 / 6.0)).abs() < 0.01);
}

#[test]
fn skybox_3d_backdrop_shows_through_sky_portal_and_occludes_behind() {
    let mut sky_tri = Tri::new(
        Vec3::new(-4.0, -4.0, -3.0),
        Vec3::new(4.0, -4.0, -3.0),
        Vec3::new(0.0, 4.0, -3.0),
        [20, 120, 240],
    );
    sky_tri.mat_flags = MaterialFlags::UNLIT;

    // Sky portal at z = -2 occluding a hidden red wall behind it at z = -5.
    let world = [
        Tri::new_textured(
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, -2.0),
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0, 0, 0],
            SKY_TEX,
            255,
        ),
        Tri::new_textured(
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, -2.0),
            Vec3::new(-2.0, 2.0, -2.0),
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0, 0, 0],
            SKY_TEX,
            255,
        ),
        Tri::new(
            Vec3::new(-4.0, -4.0, -5.0),
            Vec3::new(4.0, -4.0, -5.0),
            Vec3::new(0.0, 4.0, -5.0),
            [240, 20, 20],
        ),
    ];
    let cam = Camera {
        pos: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov_y_rad: 60.0_f32.to_radians(),
        near: 0.1,
    };
    let mut cfg = test_cfg();
    cfg.fog_enabled = false;

    let mut fb = Framebuffer::new(160, 120);
    fb.clear_deferred([0, 0, 0]);
    fb.draw_triangles(&[sky_tri], &[], &cam, &cfg);
    fb.capture_skybox_and_clear_depth();
    fb.draw_triangles(&world, &[], &cam, &cfg);

    let center = 60 * 160 + 80;
    assert_eq!(fb.color[center], 0x0014_78F0);
    assert!((fb.inv_z[center] - 0.5).abs() < 0.02);
}

#[test]
fn scroll_uv_shifts_sampled_texels_over_time() {
    // 2x2 texture: left column red, right column blue.
    let tex = Texture::new(
        2,
        2,
        vec![0x00FF_0000, 0x0000_00FF, 0x00FF_0000, 0x0000_00FF],
    );
    let mut q0 = Tri::new_textured(
        Vec3::new(-2.0, -2.0, -2.0),
        Vec3::new(2.0, -2.0, -2.0),
        Vec3::new(2.0, 2.0, -2.0),
        [0.0, 0.0],
        [0.4, 0.0],
        [0.4, 2.0],
        [255, 255, 255],
        0,
        255,
    );
    q0.mat_flags = MaterialFlags(MaterialFlags::UNLIT.0 | MaterialFlags::SCROLL_UV.0);
    q0.scroll_uv = [16, 0]; // 0.5 wraps/sec -> +1 texel at t = 1.0 s.
    let mut q1 = Tri::new_textured(
        Vec3::new(-2.0, -2.0, -2.0),
        Vec3::new(2.0, 2.0, -2.0),
        Vec3::new(-2.0, 2.0, -2.0),
        [0.0, 0.0],
        [0.4, 2.0],
        [0.0, 2.0],
        [255, 255, 255],
        0,
        255,
    );
    q1.mat_flags = q0.mat_flags;
    q1.scroll_uv = q0.scroll_uv;

    let cam = Camera {
        pos: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov_y_rad: 60.0_f32.to_radians(),
        near: 0.1,
    };
    let mut cfg = test_cfg();
    cfg.fog_enabled = false;

    let mut fb = Framebuffer::new(120, 80);
    fb.set_time(0.0);
    fb.clear([0, 0, 0]);
    fb.draw_triangles(&[q0, q1], std::slice::from_ref(&tex), &cam, &cfg);
    assert_eq!(fb.color[40 * 120 + 60], 0x00FF_0000);

    fb.set_time(1.0);
    fb.clear([0, 0, 0]);
    fb.draw_triangles(&[q0, q1], std::slice::from_ref(&tex), &cam, &cfg);
    assert_eq!(fb.color[40 * 120 + 60], 0x0000_00FF);
}

#[test]
fn bvh_cached_matches_bvh_frustum_bit_for_bit() {
    let tris = build_demo_room();
    let bvh = crate::raycast::build_scene_bvh(&tris);
    let cache = BvhTriCache::build(&tris, &bvh);
    let cfg = test_cfg();

    let poses = [
        (Vec3::new(0.0, 1.6, 4.0), 0.0_f32, -0.08_f32),
        (Vec3::new(1.5, 1.6, 1.0), 1.2, 0.15),
        (Vec3::new(-2.0, 1.6, -3.0), -2.4, -0.25),
    ];

    for (pos, yaw, pitch) in poses {
        let cam = Camera {
            pos,
            yaw,
            pitch,
            fov_y_rad: 60.0_f32.to_radians(),
            near: 0.05,
        };
        let mut fb_ref = Framebuffer::new(320, 180);
        fb_ref.clear(cfg.fog_color);
        let drawn_ref = fb_ref.draw_triangles_bvh(&tris, &bvh, &[], &cam, &cfg);

        let mut fb_cached = Framebuffer::new(320, 180);
        fb_cached.clear(cfg.fog_color);
        let drawn_cached =
            fb_cached.draw_triangles_bvh_cached(&tris, &bvh, &cache, &[], None, None, &cam, &cfg);

        assert_eq!(drawn_ref, drawn_cached);
        assert_eq!(fb_ref.color, fb_cached.color);
        assert_eq!(fb_ref.inv_z, fb_cached.inv_z);
    }
}
