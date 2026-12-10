use super::*;
use crate::scene::build_demo_room;

#[test]
fn demo_room_bakes_and_flashlight_brightens_surface_ahead() {
    let raw = build_demo_room();
    let (lights, seeds) = demo_room_lights();
    let (mut render_tris, mut state) =
        SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);
    let world_bvh = crate::raycast::build_scene_bvh(&render_tris);
    // Exercise the legacy per-vertex flashlight path used when no LMAP chunk is present.
    state.lightmap = None;

    assert!(render_tris.len() > raw.len(), "walls should be subdivided");
    assert!(state.graph.num_nodes() >= 6);

    // Measure total brightness with flashlight OFF vs ON aiming toward the north wall (-Z).
    state.flashlight_on = false;
    state.update_frame(
        &mut render_tris,
        &world_bvh,
        Vec3::new(0.0, 1.5, 3.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    let sum_off: u64 = render_tris
        .iter()
        .flat_map(|t| t.vlight.iter())
        .map(|rgb| rgb[0] as u64 + rgb[1] as u64 + rgb[2] as u64)
        .sum();

    state.flashlight_on = true;
    let visited = state.update_frame(
        &mut render_tris,
        &world_bvh,
        Vec3::new(0.0, 1.5, 3.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    let sum_on: u64 = render_tris
        .iter()
        .flat_map(|t| t.vlight.iter())
        .map(|rgb| rgb[0] as u64 + rgb[1] as u64 + rgb[2] as u64)
        .sum();

    assert!(visited > 0);
    assert!(
        sum_on > sum_off,
        "flashlight should brighten vertices: on={sum_on} vs off={sum_off}"
    );

    // Moving far away must cleanly restore all previously lit triangles to static values.
    state.update_frame(
        &mut render_tris,
        &world_bvh,
        Vec3::new(0.0, 1.5, 200.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    let sum_away: u64 = render_tris
        .iter()
        .flat_map(|t| t.vlight.iter())
        .map(|rgb| rgb[0] as u64 + rgb[1] as u64 + rgb[2] as u64)
        .sum();
    assert_eq!(
        sum_away, sum_off,
        "moving outside query radius must restore exact static lighting"
    );
    assert!(
        state.dirty_tris.is_empty(),
        "dirty triangle list should be empty once outside the room"
    );
}

#[test]
fn incremental_anchor_tracking_matches_full_scan() {
    let raw = build_demo_room();
    let (lights, seeds) = demo_room_lights();
    let (_, state) = SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);

    let path = [
        Vec3::new(0.0, 1.5, 4.0),
        Vec3::new(0.5, 1.5, 2.0),
        Vec3::new(0.0, 1.5, -1.0),
        Vec3::new(-3.0, 1.5, -3.5),
        Vec3::new(3.5, 1.5, -3.5),
        Vec3::new(0.0, 2.0, -8.0),
    ];

    let mut hint = None;
    for pos in path {
        let exact = find_visible_anchor(&state.graph, &state.bvh, pos, None);
        let tracked = find_visible_anchor(&state.graph, &state.bvh, pos, hint);
        assert_eq!(tracked, exact, "anchor mismatch at {pos:?}");
        hint = Some(tracked);
    }
}

#[test]
fn multiple_dynamic_point_lights_accumulate_and_restore_cleanly() {
    let raw = build_demo_room();
    let (lights, seeds) = demo_room_lights();
    let (mut render_tris, mut state) =
        SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);
    let world_bvh = crate::raycast::build_scene_bvh(&render_tris);

    let cam_pos = Vec3::new(0.0, 1.5, 3.0);
    let cam_fwd = Vec3::new(0.0, 0.0, -1.0);
    state.flashlight_on = false;
    state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);

    let rgb_sums = |st: &SceneLighting| -> [u64; 3] {
        st.lightmap
            .as_ref()
            .unwrap()
            .luxels
            .iter()
            .fold([0u64; 3], |acc, &c| {
                [
                    acc[0] + u64::from((c >> 16) & 0xFF),
                    acc[1] + u64::from((c >> 8) & 0xFF),
                    acc[2] + u64::from(c & 0xFF),
                ]
            })
    };
    let base = rgb_sums(&state);

    // Two colored lights on opposite sides of the hall (red-orange and cyan-blue).
    state.point_lights.push(DynamicPointLight::new(
        Vec3::new(-4.0, 1.4, -3.5),
        [1.0, 0.25, 0.1],
        7.0,
        0.9,
    ));
    state.point_lights.push(DynamicPointLight::new(
        Vec3::new(4.0, 1.4, -3.5),
        [0.1, 0.6, 1.0],
        7.0,
        0.9,
    ));

    let visited = state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    let lit = rgb_sums(&state);
    assert!(visited > 0);
    assert!(
        lit[0] > base[0],
        "red channel should rise: {lit:?} vs {base:?}"
    );
    assert!(
        lit[2] > base[2],
        "blue channel should rise: {lit:?} vs {base:?}"
    );

    state.point_lights.clear();
    state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    assert_eq!(
        rgb_sums(&state),
        base,
        "clearing point lights must restore exact static lighting"
    );
    assert!(state.dirty_tris.is_empty());
}

#[test]
fn entity_shadow_decal_tracks_linear_motion_smoothly_on_floor() {
    use crate::entity::{DynamicMesh, Entity, EntityMotion, EntityWorld, Transform};

    let raw = build_demo_room();
    let (lights, seeds) = demo_room_lights();
    let (_, mut state) = SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);
    let collision_bvh = crate::raycast::build_scene_bvh(&raw);

    // Drop a strong static point light north of the track so the shadow moves along a straight line.
    state.point_lights.push(DynamicPointLight::new(
        Vec3::new(0.0, 3.0, -2.0),
        [1.0, 1.0, 1.0],
        14.0,
        2.5,
    ));

    let mut entities = EntityWorld::new();
    let mesh = entities.add_mesh(DynamicMesh::box_mesh(
        Vec3::new(0.4, 0.4, 0.4),
        [180, 170, 150],
    ));
    entities.spawn(Entity::new(
        mesh,
        Transform::from_pos(Vec3::new(-2.0, 0.4, 0.5)),
        EntityMotion::Static,
        true,
    ));

    let mut decals = Vec::new();
    let mut prev_x = f32::NEG_INFINITY;
    for step in 0..=4 {
        let x = -2.0 + step as f32;
        entities.entities[0].transform.pos.x = x;
        state.collect_entity_shadow_decals(
            &entities,
            &raw,
            &collision_bvh,
            Vec3::new(0.0, 1.6, 4.0),
            &mut decals,
        );
        assert_eq!(decals.len(), 1);
        let center = (decals[0].corners[0] + decals[0].corners[2]) * 0.5;
        assert!(center.y < 0.05 && decals[0].normal.y > 0.99);
        assert!(
            center.x > prev_x,
            "shadow x must advance monotonically: {center:?}"
        );
        assert!(
            (center.z - 0.85).abs() < 0.35,
            "shadow z should stay near linear track: {center:?}"
        );
        prev_x = center.x;
    }
}

#[test]
fn reactive_gi_pure_and_hybrid_bleed_color_and_restore_cleanly() {
    let raw = build_demo_room();
    let (lights, seeds) = demo_room_lights();
    let (mut render_tris, mut state) =
        SceneLighting::bake(&raw, &[], &lights, &seeds, 0.05, 2.0, false);
    let world_bvh = crate::raycast::build_scene_bvh(&render_tris);
    assert!(
        state
            .gi
            .env
            .face_dist
            .iter()
            .any(|d| d.iter().any(|&v| v < ENV_OPEN_DIST)),
        "GraphEnv should detect surrounding room walls"
    );

    let cam_pos = Vec3::new(0.0, 1.5, 3.0);
    let cam_fwd = Vec3::new(0.0, 0.0, -1.0);
    state.flashlight_on = true;

    // 1) PureGraph mode (0 BVH raycasts) should inject additive bounce into tri.vlight.
    state.gi_mode = GiMode::PureGraph;
    for _ in 0..4 {
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    }
    let pure_sum: u64 = render_tris
        .iter()
        .flat_map(|t| t.vlight.iter())
        .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
        .sum();
    assert!(pure_sum > 0, "PureGraph GI should brighten nearby surfaces");

    // 2) Hybrid mode (exact BVH hits -> same LightGraph propagator) should also brighten surfaces.
    state.gi_mode = GiMode::Hybrid;
    for _ in 0..4 {
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    }
    let hybrid_sum: u64 = render_tris
        .iter()
        .flat_map(|t| t.vlight.iter())
        .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
        .sum();
    assert!(hybrid_sum > 0, "Hybrid GI should brighten nearby surfaces");

    // 3) Turning GI off must cleanly zero out all additive tri.vlight values.
    state.gi_mode = GiMode::Off;
    state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    let off_sum: u64 = render_tris
        .iter()
        .flat_map(|t| t.vlight.iter())
        .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
        .sum();
    assert_eq!(off_sum, 0, "GiMode::Off must restore zero additive vlight");
}

#[test]
fn door_valve_blocks_gi_when_closed_and_transmits_when_open() {
    use crate::entity::{DynamicMesh, Entity, EntityMotion, EntityWorld, Transform};

    // Open hallway along X from -4 to +4 with a door splitting x = 0.
    let mut raw = Vec::new();
    let mut quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, col: [u8; 3]| {
        raw.push(Tri::new(a, b, c, col));
        raw.push(Tri::new(a, c, d, col));
    };
    let (x0, x1, y0, y1, z0, z1) = (-4.0, 4.0, 0.0, 3.0, -1.5, 1.5);
    quad(
        Vec3::new(x0, y0, z0),
        Vec3::new(x0, y0, z1),
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y0, z0),
        [180, 180, 180],
    );
    quad(
        Vec3::new(x0, y1, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x1, y1, z1),
        Vec3::new(x0, y1, z1),
        [180, 180, 180],
    );
    quad(
        Vec3::new(x0, y0, z0),
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x0, y1, z0),
        [200, 80, 80],
    );
    quad(
        Vec3::new(x0, y0, z1),
        Vec3::new(x0, y1, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x1, y0, z1),
        [200, 80, 80],
    );

    let seeds = vec![[-1.5, 1.2, 0.0], [1.5, 1.2, 0.0]];
    let (mut render_tris, mut state) =
        SceneLighting::bake(&raw, &[], &[], &seeds, 0.02, 2.0, false);
    let world_bvh = crate::raycast::build_scene_bvh(&render_tris);

    let mut entities = EntityWorld::new();
    let door_mesh = entities.add_mesh(DynamicMesh::box_mesh(
        Vec3::new(0.15, 1.5, 1.5),
        [140, 150, 160],
    ));
    let closed = Vec3::new(0.0, 1.5, 0.0);
    entities.spawn(Entity::new(
        door_mesh,
        Transform::from_pos(closed),
        EntityMotion::Door {
            closed_pos: closed,
            open_pos: Vec3::new(0.0, 4.5, 0.0),
            speed: 2.0,
            open_t: 0.0,
            target_open: false,
            auto_close_delay: 4.0,
            open_hold: 0.0,
        },
        true,
    ));
    state.bind_doors(&entities);

    state.gi_mode = GiMode::Hybrid;
    state.flashlight_on = true;
    let cam_pos = Vec3::new(-2.5, 1.2, 0.0);
    let cam_fwd = Vec3::new(1.0, 0.0, 0.0);

    // Closed door: flashlight bounces off the door; right half (x > 0.5) stays dark.
    for _ in 0..5 {
        state.sync_door_valves(&entities);
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    }
    let right_closed: u64 = render_tris
        .iter()
        .filter(|t| (t.p0.x + t.p1.x + t.p2.x) > 1.5)
        .flat_map(|t| t.vlight.iter())
        .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
        .sum();

    // Open door: valve opens and bounce propagates into the right half.
    if let EntityMotion::Door { open_t, .. } = &mut entities.entities[0].motion {
        *open_t = 1.0;
    }
    for _ in 0..6 {
        state.sync_door_valves(&entities);
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    }
    let right_open: u64 = render_tris
        .iter()
        .filter(|t| (t.p0.x + t.p1.x + t.p2.x) > 1.5)
        .flat_map(|t| t.vlight.iter())
        .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
        .sum();

    assert_eq!(right_closed, 0, "closed door must block GI bounce");
    assert!(right_open > 0, "open door must allow GI bounce through");
}

#[test]
fn point_light_direct_and_gi_respect_closed_and_opening_door() {
    use crate::entity::{DynamicMesh, Entity, EntityMotion, EntityWorld, Transform};

    // Hallway along X from -4 to +4 split by a sliding door at x = 0.
    let mut raw = Vec::new();
    let mut quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, col: [u8; 3]| {
        raw.push(Tri::new(a, b, c, col));
        raw.push(Tri::new(a, c, d, col));
    };
    let (x0, x1, y0, y1, z0, z1) = (-4.0, 4.0, 0.0, 3.0, -1.5, 1.5);
    quad(
        Vec3::new(x0, y0, z0),
        Vec3::new(x0, y0, z1),
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y0, z0),
        [180, 180, 180],
    );
    quad(
        Vec3::new(x0, y1, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x1, y1, z1),
        Vec3::new(x0, y1, z1),
        [180, 180, 180],
    );
    quad(
        Vec3::new(x0, y0, z0),
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x0, y1, z0),
        [200, 80, 80],
    );
    quad(
        Vec3::new(x0, y0, z1),
        Vec3::new(x0, y1, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x1, y0, z1),
        [200, 80, 80],
    );
    // End caps so the lightmap has clean walls on both sides.
    quad(
        Vec3::new(x0, y0, z0),
        Vec3::new(x0, y1, z0),
        Vec3::new(x0, y1, z1),
        Vec3::new(x0, y0, z1),
        [180, 180, 180],
    );
    quad(
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x1, y1, z0),
        [180, 180, 180],
    );

    let seeds = vec![[-1.5, 1.2, 0.0], [1.5, 1.2, 0.0]];
    let (mut render_tris, mut state) =
        SceneLighting::bake(&raw, &[], &[], &seeds, 0.02, 2.0, false);
    let world_bvh = crate::raycast::build_scene_bvh(&render_tris);

    let mut entities = EntityWorld::new();
    let door_mesh = entities.add_mesh(DynamicMesh::box_mesh(
        Vec3::new(0.15, 1.5, 1.5),
        [140, 150, 160],
    ));
    let closed = Vec3::new(0.0, 1.5, 0.0);
    entities.spawn(Entity::new(
        door_mesh,
        Transform::from_pos(closed),
        EntityMotion::Door {
            closed_pos: closed,
            open_pos: Vec3::new(0.0, 4.5, 0.0),
            speed: 2.0,
            open_t: 0.0,
            target_open: false,
            auto_close_delay: 4.0,
            open_hold: 0.0,
        },
        true,
    ));
    state.bind_doors(&entities);

    state.gi_mode = GiMode::Hybrid;
    state.flashlight_on = false;
    let cam_pos = Vec3::new(-2.5, 1.2, 0.0);
    let cam_fwd = Vec3::new(1.0, 0.0, 0.0);

    let lm_total = |st: &SceneLighting| -> u64 {
        st.lightmap
            .as_ref()
            .unwrap()
            .luxels
            .iter()
            .map(|&c| {
                u64::from((c >> 16) & 0xFF) + u64::from((c >> 8) & 0xFF) + u64::from(c & 0xFF)
            })
            .sum()
    };

    // Drop a point light on the left side while the door is closed.
    state.point_lights.push(DynamicPointLight::new(
        Vec3::new(-1.0, 1.2, 0.0),
        [1.0, 0.5, 0.2],
        7.0,
        1.4,
    ));
    for _ in 0..5 {
        state.sync_door_valves(&entities);
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    }
    let lm_closed = lm_total(&state);
    let right_gi_closed: u64 = render_tris
        .iter()
        .filter(|t| (t.p0.x + t.p1.x + t.p2.x) > 1.5)
        .flat_map(|t| t.vlight.iter())
        .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
        .sum();

    // Open the door: direct lightmap luxels and GI bounce must spill into the right half.
    if let EntityMotion::Door { open_t, .. } = &mut entities.entities[0].motion {
        *open_t = 1.0;
    }
    for _ in 0..6 {
        state.sync_door_valves(&entities);
        state.update_frame(&mut render_tris, &world_bvh, cam_pos, cam_fwd);
    }
    let lm_open = lm_total(&state);
    let right_gi_open: u64 = render_tris
        .iter()
        .filter(|t| (t.p0.x + t.p1.x + t.p2.x) > 1.5)
        .flat_map(|t| t.vlight.iter())
        .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
        .sum();

    assert_eq!(
        right_gi_closed, 0,
        "closed door must block point-light GI behind it"
    );
    assert!(
        lm_open > lm_closed,
        "opening door must let direct point light into far room"
    );
    assert!(
        right_gi_open > 0,
        "opening door must let GI bounce into far room"
    );
}
