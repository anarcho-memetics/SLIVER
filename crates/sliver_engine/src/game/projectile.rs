//! Projectiles (bullets, fireballs, missiles) with cheap analytic lights.
//!
//! A projectile is a point that moves along a swept ray against the collision BVH. Its light is
//! NOT baked: the rasterizer evaluates it per 16 px span (like the flashlight), only on triangles
//! inside the light's range, so moving lights cost nothing when they are far from the view and a
//! small, bounded amount when they are near. There are no shadows by design.

use crate::raster::{MAX_WORLD_LIGHTS, PointLightSpec, SHADOW_CUBE_RES, SHADOW_CUBE_TEXELS};
use crate::scene::{MaterialFlags, Tri};
use sliver_math::Vec3;

/// Maximum simultaneous projectiles in flight.
pub const MAX_SHOTS: usize = 16;
/// Maximum simultaneous impact/muzzle flashes.
pub const MAX_FLASHES: usize = 8;
/// Distance (m) the impact flash is lifted off the surface so it lights the wall, not its inside.
const IMPACT_OFFSET: f32 = 0.25;
/// Duration (s) of the short light flash at the muzzle.
const MUZZLE_FLASH_DUR: f32 = 0.07;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectileKind {
    Bullet,
    Fireball,
    Missile,
}

struct KindSpec {
    name: &'static str,
    speed: f32,
    gravity: f32,
    ttl: f32,
    cooldown: f32,
    body_radius: f32,
    body_half_len: f32,
    body_colors: ([u8; 3], [u8; 3]),
    /// Halo (additive shell) opacity; `0` disables it.
    halo_opacity: u8,
    light_color: [f32; 3],
    light_range: f32,
    light_intensity: f32,
    flash_range: f32,
    flash_intensity: f32,
    flash_dur: f32,
}

const BULLET: KindSpec = KindSpec {
    name: "BULLET",
    speed: 60.0,
    gravity: 0.0,
    ttl: 2.0,
    cooldown: 0.09,
    body_radius: 0.025,
    body_half_len: 0.14,
    body_colors: ([255, 244, 180], [255, 200, 90]),
    halo_opacity: 0,
    light_color: [1.0, 0.85, 0.5],
    light_range: 3.5,
    light_intensity: 0.9,
    flash_range: 3.2,
    flash_intensity: 1.4,
    flash_dur: 0.08,
};

const FIREBALL: KindSpec = KindSpec {
    name: "FIREBALL",
    speed: 14.0,
    gravity: 0.0,
    ttl: 4.0,
    cooldown: 0.45,
    body_radius: 0.15,
    body_half_len: 0.15,
    body_colors: ([255, 120, 20], [255, 225, 100]),
    halo_opacity: 70,
    light_color: [1.0, 0.5, 0.12],
    light_range: 7.5,
    light_intensity: 1.4,
    flash_range: 10.0,
    flash_intensity: 2.4,
    flash_dur: 0.45,
};

const MISSILE: KindSpec = KindSpec {
    name: "MISSILE",
    speed: 22.0,
    gravity: 0.0,
    ttl: 5.0,
    cooldown: 0.8,
    body_radius: 0.07,
    body_half_len: 0.38,
    body_colors: ([190, 192, 205], [255, 140, 40]),
    halo_opacity: 55,
    light_color: [1.0, 0.6, 0.2],
    light_range: 6.5,
    light_intensity: 1.5,
    flash_range: 13.0,
    flash_intensity: 3.0,
    flash_dur: 0.6,
};

impl ProjectileKind {
    pub const ALL: [Self; 3] = [Self::Bullet, Self::Fireball, Self::Missile];

    fn spec(self) -> &'static KindSpec {
        match self {
            Self::Bullet => &BULLET,
            Self::Fireball => &FIREBALL,
            Self::Missile => &MISSILE,
        }
    }

    pub fn name(self) -> &'static str {
        self.spec().name
    }

    /// Next weapon in the cycle `BULLET -> FIREBALL -> MISSILE -> BULLET`.
    pub fn next(self) -> Self {
        match self {
            Self::Bullet => Self::Fireball,
            Self::Fireball => Self::Missile,
            Self::Missile => Self::Bullet,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Shot {
    kind: ProjectileKind,
    pos: Vec3,
    vel: Vec3,
    age: f32,
    shadow: [f32; SHADOW_CUBE_TEXELS],
    shadow_pos: Vec3,
    shadow_baked: bool,
}

#[derive(Clone, Copy, Debug)]
struct Flash {
    pos: Vec3,
    color: [f32; 3],
    range: f32,
    intensity: f32,
    age: f32,
    dur: f32,
    shadow: [f32; SHADOW_CUBE_TEXELS],
    shadow_baked: bool,
}

/// Owns every projectile and transient flash; no heap allocation after construction.
pub struct ProjectileSystem {
    shots: Vec<Shot>,
    flashes: Vec<Flash>,
    recent_impacts: Vec<(Vec3, Vec3)>,
    cooldown: f32,
    scratch: Vec<(f32, PointLightSpec, Option<[f32; SHADOW_CUBE_TEXELS]>)>,
}

impl Default for ProjectileSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl ProjectileSystem {
    pub fn new() -> Self {
        Self {
            shots: Vec::with_capacity(MAX_SHOTS),
            flashes: Vec::with_capacity(MAX_FLASHES),
            recent_impacts: Vec::with_capacity(MAX_SHOTS),
            cooldown: 0.0,
            scratch: Vec::with_capacity(MAX_SHOTS + MAX_FLASHES),
        }
    }

    pub fn clear(&mut self) {
        self.shots.clear();
        self.flashes.clear();
        self.recent_impacts.clear();
        self.cooldown = 0.0;
    }

    pub fn shot_count(&self) -> usize {
        self.shots.len()
    }

    pub fn flash_count(&self) -> usize {
        self.flashes.len()
    }

    /// Iterates over active in-flight projectiles as `(position, velocity)`.
    pub fn active_shots(&self) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        self.shots.iter().map(|s| (s.pos, s.vel))
    }

    /// Drains recent projectile impacts as `(impact_pos, incoming_unit_dir)`.
    pub fn drain_impacts(&mut self) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        self.recent_impacts.drain(..)
    }

    fn push_flash(&mut self, flash: Flash) {
        if self.flashes.len() >= MAX_FLASHES {
            // Replace the oldest flash (the one closest to expiring).
            let oldest = self
                .flashes
                .iter()
                .enumerate()
                .max_by(|a, b| (a.1.age / a.1.dur).total_cmp(&(b.1.age / b.1.dur)))
                .map(|(i, _)| i);
            if let Some(i) = oldest {
                self.flashes[i] = flash;
            }
        } else {
            self.flashes.push(flash);
        }
    }

    /// Fires a projectile if the weapon cooldown allows it. `dir` must be a unit vector.
    pub fn try_fire(&mut self, kind: ProjectileKind, origin: Vec3, dir: Vec3) -> bool {
        if self.cooldown > 0.0 {
            return false;
        }
        if !self.spawn_shot(kind, origin, dir) {
            return false;
        }
        self.cooldown = kind.spec().cooldown;
        true
    }

    /// Spawns a projectile ignoring the player's weapon cooldown (used by AI agents).
    pub fn spawn_shot(&mut self, kind: ProjectileKind, origin: Vec3, dir: Vec3) -> bool {
        if self.shots.len() >= MAX_SHOTS {
            return false;
        }
        let spec = kind.spec();
        self.shots.push(Shot {
            kind,
            pos: origin,
            vel: dir * spec.speed,
            age: 0.0,
            shadow: [spec.light_range; SHADOW_CUBE_TEXELS],
            shadow_pos: origin,
            shadow_baked: false,
        });
        self.push_flash(Flash {
            pos: origin + dir * 0.3,
            color: spec.light_color,
            range: spec.light_range,
            intensity: spec.light_intensity * 1.3,
            age: 0.0,
            dur: MUZZLE_FLASH_DUR,
            shadow: [spec.light_range; SHADOW_CUBE_TEXELS],
            shadow_baked: false,
        });
        true
    }

    /// Advances every projectile by `dt` seconds. `cast(origin, unit_dir, max_dist)` must return
    /// the distance and the surface normal of the nearest world hit, if any.
    pub fn update<F>(&mut self, dt: f32, mut cast: F)
    where
        F: FnMut(Vec3, Vec3, f32) -> Option<(f32, Vec3)>,
    {
        self.cooldown = (self.cooldown - dt).max(0.0);
        self.flashes.retain_mut(|f| {
            f.age += dt;
            f.age < f.dur
        });

        let mut i = 0;
        while i < self.shots.len() {
            let mut s = self.shots[i];
            let spec = s.kind.spec();
            s.age += dt;
            s.vel.y -= spec.gravity * dt;
            let step = s.vel * dt;
            let dist = step.len();
            let mut remove = s.age >= spec.ttl;
            let mut impact = None;
            if dist > 1e-6 {
                let dir = step * (1.0 / dist);
                if let Some((t, normal)) = cast(s.pos, dir, dist) {
                    impact = Some((s.pos + dir * t + normal * IMPACT_OFFSET, dir));
                    remove = true;
                } else {
                    s.pos = s.pos + step;
                }
            }
            if let Some((pos, dir)) = impact {
                if self.recent_impacts.len() < MAX_SHOTS {
                    self.recent_impacts.push((pos, dir));
                }
                self.push_flash(Flash {
                    pos,
                    color: spec.light_color,
                    range: spec.flash_range,
                    intensity: spec.flash_intensity,
                    age: 0.0,
                    dur: spec.flash_dur,
                    shadow: [spec.flash_range; SHADOW_CUBE_TEXELS],
                    shadow_baked: false,
                });
            }
            if remove {
                self.shots.swap_remove(i);
            } else {
                let moved = s.pos - s.shadow_pos;
                if !s.shadow_baked || moved.dot(moved) >= 0.25 {
                    s.shadow = bake_shadow_cube(s.pos, spec.light_range, &mut cast);
                    s.shadow_pos = s.pos;
                    s.shadow_baked = true;
                }
                self.shots[i] = s;
                i += 1;
            }
        }

        for f in &mut self.flashes {
            if !f.shadow_baked {
                f.shadow = bake_shadow_cube(f.pos, f.range, &mut cast);
                f.shadow_baked = true;
            }
        }
    }

    /// Writes the lights and their optional `8x8x6` shadow cubemaps for this frame
    /// (at most `MAX_WORLD_LIGHTS`, nearest to `cam_pos` first).
    pub fn collect_lights(
        &mut self,
        cam_pos: Vec3,
        out: &mut Vec<PointLightSpec>,
        shadows_out: &mut Vec<Option<[f32; SHADOW_CUBE_TEXELS]>>,
    ) {
        out.clear();
        shadows_out.clear();
        self.scratch.clear();
        for s in &self.shots {
            let spec = s.kind.spec();
            // Subtle flicker so fire reads as fire; bullets stay steady.
            let flicker = if spec.halo_opacity > 0 {
                0.92 + 0.08 * (s.age * 37.0).sin()
            } else {
                1.0
            };
            let d = s.pos - cam_pos;
            self.scratch.push((
                d.dot(d),
                PointLightSpec {
                    pos: s.pos,
                    color: spec.light_color,
                    range: spec.light_range,
                    intensity: spec.light_intensity * flicker,
                },
                s.shadow_baked.then_some(s.shadow),
            ));
        }
        for f in &self.flashes {
            let k = (1.0 - f.age / f.dur).clamp(0.0, 1.0);
            let d = f.pos - cam_pos;
            self.scratch.push((
                d.dot(d),
                PointLightSpec {
                    pos: f.pos,
                    color: f.color,
                    range: f.range,
                    intensity: f.intensity * k * k,
                },
                f.shadow_baked.then_some(f.shadow),
            ));
        }
        if self.scratch.len() > MAX_WORLD_LIGHTS {
            self.scratch.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            self.scratch.truncate(MAX_WORLD_LIGHTS);
        }
        for &(_, l, sh) in &self.scratch {
            out.push(l);
            shadows_out.push(sh);
        }
    }

    /// Appends the visible bodies (unlit octahedra, plus an additive halo for fire) to `out`.
    pub fn emit_body_tris(&self, out: &mut Vec<Tri>) {
        for s in &self.shots {
            let spec = s.kind.spec();
            let speed = s.vel.len();
            if speed < 1e-4 {
                continue;
            }
            let fwd = s.vel * (1.0 / speed);
            push_octahedron(
                out,
                s.pos,
                fwd,
                spec.body_radius,
                spec.body_half_len,
                spec.body_colors,
                MaterialFlags::UNLIT,
                255,
            );
            if spec.halo_opacity > 0 {
                push_octahedron(
                    out,
                    s.pos,
                    fwd,
                    spec.body_radius * 2.3,
                    spec.body_half_len * 2.3,
                    (spec.body_colors.1, spec.body_colors.0),
                    MaterialFlags(MaterialFlags::UNLIT.0 | MaterialFlags::ADDITIVE.0),
                    spec.halo_opacity,
                );
            }
        }
    }
}

fn bake_shadow_cube<F>(pos: Vec3, range: f32, cast: &mut F) -> [f32; SHADOW_CUBE_TEXELS]
where
    F: FnMut(Vec3, Vec3, f32) -> Option<(f32, Vec3)>,
{
    let mut cube = [range; SHADOW_CUBE_TEXELS];
    let inv_res = 1.0 / SHADOW_CUBE_RES as f32;
    for face in 0..6 {
        let base = face * (SHADOW_CUBE_RES * SHADOW_CUBE_RES);
        for iy in 0..SHADOW_CUBE_RES {
            let v = (iy as f32 + 0.5) * inv_res * 2.0 - 1.0;
            for ix in 0..SHADOW_CUBE_RES {
                let u = (ix as f32 + 0.5) * inv_res * 2.0 - 1.0;
                let raw = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                };
                let dir = raw.normalize();
                if let Some((t, _)) = cast(pos, dir, range) {
                    cube[base + iy * SHADOW_CUBE_RES + ix] = t;
                }
            }
        }
    }
    cube
}

/// Pushes an octahedron whose long axis follows `fwd` (`pos` is its center).
#[allow(clippy::too_many_arguments)]
fn push_octahedron(
    out: &mut Vec<Tri>,
    pos: Vec3,
    fwd: Vec3,
    radius: f32,
    half_len: f32,
    colors: ([u8; 3], [u8; 3]),
    flags: MaterialFlags,
    opacity: u8,
) {
    let helper = if fwd.y.abs() > 0.95 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    // `(a, fwd, c)` is right-handed, so mapping the local (x, y, z) octahedron through it keeps
    // the original winding.
    let a = fwd.cross(helper).normalize();
    let c = a.cross(fwd);
    let r = [a * radius, -(c * radius), -(a * radius), c * radius];
    let top = pos + fwd * half_len;
    let bot = pos - fwd * half_len;
    let r = [pos + r[0], pos + r[1], pos + r[2], pos + r[3]];
    let (c1, c2) = colors;
    let tris = [
        (r[0], r[1], top, c1),
        (r[1], r[2], top, c2),
        (r[2], r[3], top, c1),
        (r[3], r[0], top, c2),
        (r[1], r[0], bot, c2),
        (r[2], r[1], bot, c1),
        (r[3], r[2], bot, c2),
        (r[0], r[3], bot, c1),
    ];
    for (p0, p1, p2, color) in tris {
        let mut t = Tri::new(p0, p1, p2, color);
        t.mat_flags = flags;
        t.opacity = opacity;
        out.push(t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_hit(_: Vec3, _: Vec3, _: f32) -> Option<(f32, Vec3)> {
        None
    }

    #[test]
    fn fire_respects_cooldown_and_cap() {
        let mut sys = ProjectileSystem::new();
        assert!(sys.try_fire(
            ProjectileKind::Fireball,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0)
        ));
        assert!(!sys.try_fire(
            ProjectileKind::Fireball,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0)
        ));
        sys.update(1.0, no_hit);
        assert!(sys.try_fire(
            ProjectileKind::Bullet,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0)
        ));
        for _ in 0..40 {
            sys.update(0.2, no_hit);
            sys.try_fire(ProjectileKind::Bullet, Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0));
            assert!(sys.shot_count() <= MAX_SHOTS);
        }
    }

    #[test]
    fn impact_removes_shot_and_spawns_fading_flash() {
        let mut sys = ProjectileSystem::new();
        let dir = Vec3::new(0.0, 0.0, -1.0);
        sys.try_fire(ProjectileKind::Missile, Vec3::ZERO, dir);
        // Wall at z = -1, normal facing the shooter.
        let wall = |o: Vec3, d: Vec3, max: f32| {
            let t = (-1.0 - o.z) / d.z;
            (t > 0.0 && t <= max).then_some((t, Vec3::new(0.0, 0.0, 1.0)))
        };
        sys.update(0.1, wall);
        assert_eq!(sys.shot_count(), 0);
        let mut lights = Vec::new();
        let mut shadows = Vec::new();
        sys.collect_lights(Vec3::ZERO, &mut lights, &mut shadows);
        let first = lights.iter().map(|l| l.intensity).fold(0.0, f32::max);
        assert!(first > 0.0);
        // The impact flash sits in front of the wall, not behind it.
        assert!(lights.iter().any(|l| l.pos.z > -1.0 && l.range > 10.0));
        sys.update(0.3, no_hit);
        sys.collect_lights(Vec3::ZERO, &mut lights, &mut shadows);
        let later = lights.iter().map(|l| l.intensity).fold(0.0, f32::max);
        assert!(later < first);
        sys.update(1.0, no_hit);
        assert_eq!(sys.flash_count(), 0);
    }

    #[test]
    fn collected_lights_are_bounded_and_nearest_first() {
        let mut sys = ProjectileSystem::new();
        for i in 0..MAX_SHOTS {
            sys.cooldown = 0.0;
            sys.try_fire(
                ProjectileKind::Bullet,
                Vec3::new(i as f32, 0.0, 0.0),
                Vec3::new(0.0, 0.0, -1.0),
            );
        }
        let mut lights = Vec::new();
        let mut shadows = Vec::new();
        sys.collect_lights(Vec3::ZERO, &mut lights, &mut shadows);
        assert_eq!(lights.len(), MAX_WORLD_LIGHTS);
        let far = lights.iter().map(|l| l.pos.x).fold(0.0, f32::max);
        assert!(far <= 8.0, "kept a far light: {far}");
    }

    #[test]
    fn body_tris_are_eight_per_shot_plus_halo_for_fire() {
        let mut sys = ProjectileSystem::new();
        sys.try_fire(
            ProjectileKind::Bullet,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0),
        );
        let mut tris = Vec::new();
        sys.emit_body_tris(&mut tris);
        assert_eq!(tris.len(), 8);
        sys.update(1.0, no_hit);
        sys.try_fire(
            ProjectileKind::Fireball,
            Vec3::ZERO,
            Vec3::new(0.0, 1.0, 0.0),
        );
        tris.clear();
        sys.emit_body_tris(&mut tris);
        assert_eq!(tris.len(), 8 + 16);
    }
}
