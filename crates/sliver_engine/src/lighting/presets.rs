//! Part of the lighting runtime (see `mod.rs`).

use super::*;

pub(super) fn default_flashlight_profile() -> LightProfile {
    let range = 18.0f32;
    let falloff_k = 0.055f32;
    LightProfile {
        range,
        falloff_k,
        f_range: 1.0 / (1.0 + falloff_k * range * range),
        cos_outer: 42.0f32.to_radians().cos(),
        cos_inner: 10.0f32.to_radians().cos(),
        cos_search: 78.0f32.to_radians().cos(),
        color: [1.0, 0.96, 0.88],
        intensity: 1.85,
    }
}

pub(super) fn omni_profile(
    range: f32,
    falloff_k: f32,
    color: [f32; 3],
    intensity: f32,
) -> LightProfile {
    LightProfile {
        range,
        falloff_k,
        f_range: 1.0 / (1.0 + falloff_k * range * range),
        cos_outer: -1.0,
        cos_inner: -1.0,
        cos_search: -1.0,
        color,
        intensity,
    }
}

pub(super) fn spot_profile(
    range: f32,
    falloff_k: f32,
    color: [f32; 3],
    intensity: f32,
) -> LightProfile {
    LightProfile {
        range,
        falloff_k,
        f_range: 1.0 / (1.0 + falloff_k * range * range),
        cos_outer: 72.0f32.to_radians().cos(),
        cos_inner: 42.0f32.to_radians().cos(),
        cos_search: 82.0f32.to_radians().cos(),
        color,
        intensity,
    }
}

/// Curated colored lights for `demo_room` to verify shadows, color bleed, and Gouraud gradients.
pub fn demo_room_lights() -> (Vec<StaticLight>, Vec<[f32; 3]>) {
    let lights = vec![
        // Warm overhead lamp near central pedestal
        StaticLight {
            pos: [0.0, 4.4, -3.5],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(12.0, 0.18, [1.0, 0.90, 0.74], 0.95),
        },
        // Cool cyan-blue accent over the north platform
        StaticLight {
            pos: [0.0, 3.6, -8.4],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(9.0, 0.25, [0.45, 0.78, 1.0], 0.80),
        },
        // Warm amber light over the east staircase
        StaticLight {
            pos: [4.2, 2.8, 2.0],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(8.0, 0.25, [1.0, 0.62, 0.30], 0.75),
        },
    ];
    let seeds = vec![
        [0.0, 1.1, 4.2],
        [0.0, 1.1, -3.5],
        [-4.5, 1.1, -4.0],
        [4.5, 1.1, -4.0],
        [0.0, 1.8, -8.4],
    ];
    (lights, seeds)
}

/// Curated lights for the 80x80 m `playground` arena.
pub fn playground_lights() -> (Vec<StaticLight>, Vec<[f32; 3]>) {
    let mut lights = Vec::new();
    let mut seeds = vec![[0.0, 1.1, 25.0]];
    for &z in &[-24.0, -8.0, 8.0, 24.0] {
        lights.push(StaticLight {
            pos: [0.0, 5.2, z],
            dir: [0.0, -1.0, 0.0],
            profile: omni_profile(22.0, 0.06, [0.95, 0.95, 1.0], 0.85),
        });
        seeds.push([0.0, 1.1, z]);
    }
    lights.push(StaticLight {
        pos: [15.0, 4.5, -2.0],
        dir: [0.0, -1.0, 0.0],
        profile: omni_profile(18.0, 0.08, [1.0, 0.86, 0.68], 0.85),
    });
    (lights, seeds)
}

/// Converts read-only WAD light hints into `sliver_baker::direct::StaticLight`s.
pub fn lights_from_wad_hints(
    hints: &[WadLightHint],
    seed_points: &[Vec3],
) -> (Vec<StaticLight>, Vec<[f32; 3]>) {
    let lights = hints
        .iter()
        .map(|h| StaticLight {
            pos: [h.pos.x, h.pos.y, h.pos.z],
            dir: [h.dir.x, h.dir.y, h.dir.z],
            profile: if h.is_spot {
                spot_profile(h.range, 0.22, h.color, h.intensity)
            } else {
                omni_profile(h.range, 0.20, h.color, h.intensity)
            },
        })
        .collect();
    let seeds = seed_points.iter().map(|p| [p.x, p.y, p.z]).collect();
    (lights, seeds)
}
