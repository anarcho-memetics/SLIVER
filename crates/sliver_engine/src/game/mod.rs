//! Gameplay built on top of the engine: weapons, projectiles and the AI companion.
//!
//! Nothing here is referenced by the engine itself; the engine only talks to the generic
//! [`Gameplay`] trait (see `crate::gameplay`). A host (`main.rs`) installs [`Game`] with
//! `Engine::set_gameplay`.

pub mod companion;
pub mod projectile;

use crate::gameplay::{CameraOverride, EngineEvent, Gameplay, LightShadow, WorldView};
use crate::raster::{Camera, PointLightSpec};
use crate::raycast;
use crate::scene::Tri;
use companion::{Companion, spawn_companion_entity};
use projectile::{ProjectileKind, ProjectileSystem};
use sliver_math::Vec3;
use std::any::Any;

pub struct Game {
    projectiles: ProjectileSystem,
    weapon: ProjectileKind,
    companion: Option<Companion>,
    bot_cam: bool,
    footstep_noise_timer: f32,
}

impl Default for Game {
    fn default() -> Self {
        Self::new()
    }
}

impl Game {
    pub fn new() -> Self {
        Self {
            projectiles: ProjectileSystem::new(),
            weapon: ProjectileKind::Fireball,
            companion: None,
            bot_cam: false,
            footstep_noise_timer: 0.0,
        }
    }

    pub fn projectiles(&self) -> &ProjectileSystem {
        &self.projectiles
    }

    /// Fires the selected weapon from the camera toward the crosshair (respects its cooldown).
    pub fn fire_weapon(&mut self, w: &mut WorldView<'_>) -> bool {
        let (right, up, fwd) = w.cam.basis();
        let cam_pos = w.cam.pos;
        let desired_origin = cam_pos + fwd * 0.5 + right * 0.18 - up * 0.14;
        let to_origin = desired_origin - cam_pos;
        let origin_dist = to_origin.len();
        let origin = if origin_dist > 1e-4 {
            let o_dir = to_origin * (1.0 / origin_dist);
            if let Some((_, hit)) = raycast::raycast_bvh(
                w.collision_bvh,
                w.collision_tris,
                cam_pos,
                o_dir,
                origin_dist,
            ) {
                cam_pos + o_dir * (hit.t - 0.08).max(0.0)
            } else {
                desired_origin
            }
        } else {
            cam_pos
        };
        // Aim at what the crosshair hits so shots converge on the center of the screen.
        let target = raycast::raycast_bvh(w.collision_bvh, w.collision_tris, cam_pos, fwd, 200.0)
            .map_or(cam_pos + fwd * 60.0, |(_, hit)| cam_pos + fwd * hit.t);
        let to_target = target - origin;
        let dir = if to_target.len() > 0.6 {
            to_target.normalize()
        } else {
            fwd
        };
        let fired = self.projectiles.try_fire(self.weapon, origin, dir);
        if fired && let Some(comp) = self.companion.as_mut() {
            comp.hear_noise(cam_pos, 20.0, w.collision_bvh, w.collision_tris);
            comp.observe_player_fire(self.weapon, target);
        }
        fired
    }

    /// Cycles `BULLET -> FIREBALL -> MISSILE` and returns the new weapon name.
    pub fn cycle_weapon(&mut self) -> &'static str {
        self.weapon = self.weapon.next();
        self.weapon.name()
    }

    /// Spawns (in front of the player) or hides the AI companion.
    pub fn toggle_companion(&mut self, w: &mut WorldView<'_>) -> &'static str {
        let (_, _, fwd) = w.cam.basis();
        let flat_fwd = Vec3::new(fwd.x, 0.0, fwd.z);
        let dir = if flat_fwd.len() > 1e-4 {
            flat_fwd.normalize()
        } else {
            Vec3::new(0.0, 0.0, -1.0)
        };
        let want_dist = 2.6;
        let player_pos = w.walker.pos;
        let radius = w.walk_cfg.radius;
        let dist = raycast::raycast_bvh(
            w.collision_bvh,
            w.collision_tris,
            player_pos,
            dir,
            want_dist,
        )
        .map_or(want_dist, |(_, hit)| (hit.t - radius - 0.15).max(0.8));
        let spawn_pos = player_pos + dir * dist;

        if let Some(comp) = self.companion.as_mut() {
            if comp.active {
                comp.active = false;
                self.bot_cam = false;
                if let Some(e) = w.entities.entities.get_mut(comp.entity_id) {
                    e.visible = false;
                }
                return "OFF";
            }
            comp.reset_at(spawn_pos, player_pos);
            if let Some(e) = w.entities.entities.get_mut(comp.entity_id) {
                e.visible = true;
                e.transform = comp.transform();
            }
            return "ON";
        }

        let eid = spawn_companion_entity(w.entities, spawn_pos);
        let eye_h = w.eye_offset.y + radius;
        let mut comp = Companion::new(eid, *w.walk_cfg, eye_h, spawn_pos);
        comp.reset_at(spawn_pos, player_pos);
        if let Some(e) = w.entities.entities.get_mut(eid) {
            e.transform = comp.transform();
        }
        self.companion = Some(comp);
        "ON"
    }

    /// Switches the render camera between the player and the AI companion's eyes.
    pub fn toggle_bot_cam(&mut self) -> &'static str {
        if self.companion.as_ref().is_some_and(|c| c.active) {
            self.bot_cam = !self.bot_cam;
        } else {
            self.bot_cam = false;
        }
        if self.bot_cam { "BOT" } else { "PLAYER" }
    }
}

impl Gameplay for Game {
    fn reset(&mut self) {
        self.projectiles.clear();
        self.companion = None;
        self.bot_cam = false;
        self.footstep_noise_timer = 0.0;
    }

    fn on_event(&mut self, w: &mut WorldView<'_>, event: &EngineEvent) {
        match *event {
            EngineEvent::DoorUsed { pos } => {
                if let Some(comp) = self.companion.as_mut() {
                    comp.hear_noise(pos, 15.0, w.collision_bvh, w.collision_tris);
                }
            }
        }
    }

    fn fixed_tick(&mut self, w: &mut WorldView<'_>, dt: f32) {
        let Some(comp) = self.companion.as_mut() else {
            return;
        };
        if !comp.active {
            return;
        }
        let walker = w.walker;
        let speed = Vec3::new(walker.vel.x, 0.0, walker.vel.z).len();
        if walker.just_jumped {
            comp.observe_player_jump();
        }
        if walker.last_landing_speed > 1.5 {
            let r = (walker.last_landing_speed * 2.5).clamp(4.0, 12.0);
            comp.hear_noise(walker.pos, r, w.collision_bvh, w.collision_tris);
        }
        if walker.grounded && speed > 1.2 {
            self.footstep_noise_timer -= dt;
            if self.footstep_noise_timer <= 0.0 {
                let (interval, radius) = if walker.sprinting {
                    (0.28, 11.0)
                } else {
                    (0.45, 4.0)
                };
                self.footstep_noise_timer = interval;
                comp.hear_noise(walker.pos, radius, w.collision_bvh, w.collision_tris);
            }
        } else {
            self.footstep_noise_timer = 0.0;
        }
        comp.tick(
            dt,
            walker.pos,
            walker.pos + w.eye_offset,
            walker.sprinting,
            w.collision_bvh,
            w.collision_tris,
            w.entities,
            w.graph,
        );
        if comp.take_door_request() {
            w.entities.trigger_nearest_door(comp.walker.pos, 2.8);
        }
    }

    fn after_physics(&mut self, w: &mut WorldView<'_>, sim_dt: f32) {
        if let Some(comp) = self.companion.as_mut()
            && comp.active
        {
            if let Some(e) = w.entities.entities.get_mut(comp.entity_id) {
                e.transform = comp.transform();
            }
            if let Some((kind, origin, dir)) = comp.take_ready_fire() {
                self.projectiles.spawn_shot(kind, origin, dir);
            }
        }

        // Projectiles use the frame delta (scaled by slow-mo) and a swept ray per frame.
        {
            let bvh = w.collision_bvh;
            let tris = w.collision_tris;
            self.projectiles.update(sim_dt, |origin, dir, max_dist| {
                raycast::raycast_bvh(bvh, tris, origin, dir, max_dist).map(|(idx, hit)| {
                    let mut n = tris[idx].normal();
                    if n.dot(dir) > 0.0 {
                        n = -n;
                    }
                    (hit.t, n)
                })
            });
        }

        // Feed in-flight projectiles and recent impacts to the AI companion.
        if let Some(comp) = self.companion.as_mut()
            && comp.active
        {
            for (pos, vel) in self.projectiles.active_shots() {
                comp.observe_projectile(pos, vel, w.collision_bvh, w.collision_tris);
            }
            for (impact_pos, dir) in self.projectiles.drain_impacts() {
                comp.observe_impact(impact_pos, dir, w.collision_bvh, w.collision_tris);
            }
        }
    }

    fn camera_override(&self, fov_y_rad: f32, near: f32) -> Option<CameraOverride> {
        let comp = self
            .companion
            .as_ref()
            .filter(|c| c.active && self.bot_cam)?;
        let fwd = comp.forward_dir();
        Some(CameraOverride {
            camera: Camera {
                pos: comp.eye_pos() + fwd * 0.22,
                yaw: fwd.x.atan2(-fwd.z),
                pitch: -0.05,
                fov_y_rad,
                near,
            },
            hide_entity: Some(comp.entity_id),
        })
    }

    fn collect_lights(
        &mut self,
        cam_pos: Vec3,
        lights: &mut Vec<PointLightSpec>,
        shadows: &mut Vec<LightShadow>,
    ) {
        self.projectiles.collect_lights(cam_pos, lights, shadows);
    }

    fn emit_tris(&self, out: &mut Vec<Tri>) {
        self.projectiles.emit_body_tris(out);
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
