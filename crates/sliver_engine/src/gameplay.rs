//! Engine-side gameplay interface.
//!
//! The engine knows nothing about weapons, AI or projectiles. It only calls the hooks of a
//! [`Gameplay`] implementation at fixed points of the frame and hands it a [`WorldView`] with
//! the data it may read or change. Concrete gameplay lives in `crate::game`.

use crate::controller::{WalkConfig, Walker};
use crate::entity::EntityWorld;
use crate::raster::{Camera, PointLightSpec, SHADOW_CUBE_TEXELS};
use crate::scene::Tri;
use sliver_baker::graph::LightGraph;
use sliver_math::{Bvh, Vec3};
use std::any::Any;

/// Per-light shadow cubemap (optional) paired with `transient lights`.
pub type LightShadow = Option<[f32; SHADOW_CUBE_TEXELS]>;

/// What the engine lends to gameplay code while a hook runs.
pub struct WorldView<'a> {
    pub collision_bvh: &'a Bvh,
    pub collision_tris: &'a [Tri],
    pub entities: &'a mut EntityWorld,
    pub walker: &'a Walker,
    pub walk_cfg: &'a WalkConfig,
    pub eye_offset: Vec3,
    /// The player's camera (without view bob).
    pub cam: &'a Camera,
    pub graph: Option<&'a LightGraph>,
}

/// Notifications the engine sends to gameplay.
#[derive(Clone, Copy, Debug)]
pub enum EngineEvent {
    /// The player used a door at `pos`.
    DoorUsed { pos: Vec3 },
}

/// Replaces the render camera for one frame (e.g. a bot's point of view).
pub struct CameraOverride {
    pub camera: Camera,
    /// Entity that must not be drawn from this camera (the owner of the view).
    pub hide_entity: Option<usize>,
}

pub trait Gameplay: Any {
    /// The level was rebuilt: drop every reference to entities and geometry.
    fn reset(&mut self) {}

    fn on_event(&mut self, _world: &mut WorldView<'_>, _event: &EngineEvent) {}

    /// Called once per fixed physics step, after the player moved.
    fn fixed_tick(&mut self, _world: &mut WorldView<'_>, _dt: f32) {}

    /// Called once per frame after all physics steps. `sim_dt` already includes slow-mo.
    fn after_physics(&mut self, _world: &mut WorldView<'_>, _sim_dt: f32) {}

    fn camera_override(&self, _fov_y_rad: f32, _near: f32) -> Option<CameraOverride> {
        None
    }

    /// Appends this frame's transient lights (and optional shadow cubemaps, same indices).
    fn collect_lights(
        &mut self,
        _cam_pos: Vec3,
        _lights: &mut Vec<PointLightSpec>,
        _shadows: &mut Vec<LightShadow>,
    ) {
    }

    /// Appends visible gameplay bodies (unlit tris) to the dynamic triangle list.
    fn emit_tris(&self, _out: &mut Vec<Tri>) {}

    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Default gameplay: does nothing.
pub struct NoGameplay;

impl Gameplay for NoGameplay {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
