use crate::companion::{Companion, spawn_companion_entity};
use crate::controller::{WalkConfig, Walker};
use crate::entity::{DynamicMesh, Entity, EntityDrawSpan, EntityMotion, EntityWorld, Transform};
use crate::lighting::{DynamicPointLight, SceneLighting, demo_room_lights, playground_lights};
use crate::obj;
use crate::perf::{FrameSample, PerfMonitor};
use crate::projectile::{ProjectileKind, ProjectileSystem};
use crate::raster::{
    BvhTriCache, Camera, FlashlightSpec, Framebuffer, MAX_RASTER_POINT_LIGHTS, MAX_WORLD_LIGHTS,
    PointLightSpec, RenderConfig, SHADOW_CUBE_TEXELS, ShadowDecal,
};
use crate::raycast;
use crate::scene::{
    Material, Skybox3D, Texture, Tri, build_demo_room, build_playground, tag_slivers,
};
use crate::slvg::{BakedScene, load_slvg, load_slvg_file};
use crate::stereo::{StereoConfig, StereoRenderer, StereoScene};
use crate::view_bob::{JumpFeedback, ViewBob};
use crate::wad;
use sliver_baker::pvs::PvsData;
use sliver_math::{Bvh, Vec3};
use std::path::Path;
use std::time::Instant;

const THRESHOLDS: [f32; 4] = [1.0, 5.0, 12.0, 25.0];
const STEP: f32 = 1.0 / 120.0;
pub const DEFAULT_EYE_HEIGHT: f32 = 1.65;

/// Platform-agnostic world data loaded from a Doom WAD, Wavefront OBJ, or built-in test scene.
pub struct World {
    pub name: String,
    pub tris: Vec<Tri>,
    pub textures: Vec<Texture>,
    pub materials: Vec<Material>,
    pub sky_tex_id: Option<u16>,
    pub skybox: Option<Skybox3D>,
    pub is_external_map: bool,
    pub body_start: Vec3,
    pub start_yaw: f32,
    pub default_fog_end: f32,
    pub eye_height: f32,
    pub walk_cfg: WalkConfig,
    pub light_hints: Vec<wad::WadLightHint>,
    pub light_seeds: Vec<Vec3>,
    pub doors: Vec<wad::WadDoor>,
}

impl World {
    pub fn demo_room() -> Self {
        let walk_cfg = WalkConfig::default();
        Self {
            name: "demo_room".into(),
            tris: build_demo_room(),
            textures: Vec::new(),
            materials: Vec::new(),
            light_hints: Vec::new(),
            light_seeds: Vec::new(),
            doors: Vec::new(),
            sky_tex_id: None,
            skybox: None,
            is_external_map: false,
            body_start: Vec3::new(0.0, walk_cfg.radius, 4.2),
            start_yaw: 0.0,
            default_fog_end: 20.0,
            eye_height: DEFAULT_EYE_HEIGHT,
            walk_cfg,
        }
    }

    pub fn from_wad_file(path: &Path, map_name: Option<&str>) -> Result<Self, String> {
        let map = wad::load_wad_map(path, map_name)?;
        Ok(Self::from_wad_map(map))
    }

    pub fn from_wad_bytes(bytes: &[u8], map_name: Option<&str>) -> Result<Self, String> {
        let map = wad::load_wad_map_bytes(bytes, map_name)?;
        Ok(Self::from_wad_map(map))
    }

    fn from_wad_map(map: wad::WadMap) -> Self {
        // Doom's MAXSTEPHEIGHT is 24 units (0.80 m at 1.2/36 Y scale) and VIEWHEIGHT is 41 (~1.37 m).
        let walk_cfg = WalkConfig {
            max_step_height: 0.82,
            ..WalkConfig::default()
        };
        let body_start = map.spawn_pos + Vec3::new(0.0, walk_cfg.radius, 0.0);
        Self {
            name: map.name,
            tris: map.tris,
            textures: map.textures,
            materials: Vec::new(),
            sky_tex_id: map.sky_tex_id,
            skybox: None,
            is_external_map: true,
            body_start,
            start_yaw: map.spawn_yaw,
            default_fog_end: 55.0,
            eye_height: 41.0 * (1.2 / 36.0),
            walk_cfg,
            light_hints: map.lights,
            light_seeds: map.seed_points,
            doors: map.doors,
        }
    }

    pub fn from_obj_file(path: &Path) -> Result<Self, String> {
        let map = obj::load_obj_map(path)?;
        let walk_cfg = WalkConfig::default();
        let body_start = map.spawn_pos + Vec3::new(0.0, walk_cfg.radius, 0.0);
        Ok(Self {
            name: map.name,
            tris: map.tris,
            textures: map.textures,
            materials: map.materials,
            light_hints: map.lights,
            light_seeds: map.seed_points,
            doors: Vec::new(),
            sky_tex_id: map.sky_tex_id,
            skybox: map.skybox,
            is_external_map: true,
            body_start,
            start_yaw: map.spawn_yaw,
            default_fog_end: map.default_fog_end,
            eye_height: DEFAULT_EYE_HEIGHT,
            walk_cfg,
        })
    }
}

/// Host-supplied per-frame controls (keyboard/mouse on desktop, touch/gamepad/IMU on Android).
#[derive(Clone, Copy, Default, Debug)]
pub struct InputState {
    /// Forward/backward movement in `[-1.0, 1.0]`.
    pub move_forward: f32,
    /// Strafe right/left movement in `[-1.0, 1.0]`.
    pub move_right: f32,
    /// Incremental yaw delta in radians.
    pub yaw_delta: f32,
    /// Incremental pitch delta in radians.
    pub pitch_delta: f32,
    pub sprint: bool,
    pub jump_pressed: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct FrameReport {
    pub drawn_tris: usize,
    pub total_tris: usize,
    pub render_ms: f32,
}

struct PendingSample {
    phys_ms: f32,
    light_ms: f32,
    clear_ms: f32,
    rast_ms: f32,
    frame_ms: f32,
    drawn: usize,
}

/// Frame time (ms) the dynamic-light bake budget aims to stay within (60 FPS).
const FRAME_TARGET_MS: f32 = 1000.0 / 60.0;
/// Time (ms) reserved for presenting the frame to the window.
const PRESENT_MARGIN_MS: f32 = 1.5;

/// Headless engine core: physics, camera, rasterizer, stereo SBS, and rolling profiler.
pub struct Engine {
    collision_tris: Vec<Tri>,
    world_tris: Vec<Tri>,
    world_bvh: Bvh,
    world_bvh_cache: BvhTriCache,
    collision_bvh: Bvh,
    world_textures: Vec<Texture>,
    skybox: Option<Skybox3D>,
    pub entities: EntityWorld,
    dynamic_tris: Vec<Tri>,
    dynamic_spans: Vec<EntityDrawSpan>,
    dynamic_point_lights: Vec<PointLightSpec>,
    dynamic_tri_light_masks: Vec<u32>,
    projectiles: ProjectileSystem,
    weapon: ProjectileKind,
    companion: Option<Companion>,
    bot_cam: bool,
    footstep_noise_timer: f32,
    /// Transient projectile/flash lights for this frame (world pass + entity pass).
    projectile_lights: Vec<PointLightSpec>,
    projectile_light_shadows: Vec<Option<[f32; SHADOW_CUBE_TEXELS]>>,
    shadow_decals: Vec<ShadowDecal>,
    solid_entity_tris: Vec<Tri>,
    solid_entity_spans: Vec<(usize, usize, usize)>,
    riding_entity: Option<usize>,
    lighting: Option<SceneLighting>,
    pvs: Option<PvsData>,
    pvs_enabled: bool,
    is_external_map: bool,
    thresh_idx: usize,
    sliver_count: usize,
    fb: Framebuffer,
    stereo_renderer: StereoRenderer,
    /// Smoothed cost (ms) of everything except the lighting pass; sizes the point-light bake budget.
    nonlight_ms_ema: f32,
    pub stereo: StereoConfig,
    pub perf: PerfMonitor,
    walk_cfg: WalkConfig,
    eye_offset: Vec3,
    walker: Walker,
    bob: ViewBob,
    prev_body_pos: Vec3,
    prev_bob: ViewBob,
    pub cam: Camera,
    pub cfg: RenderConfig,
    step_acc: f32,
    jump_queued: bool,
    in_playground: bool,
    slow_mo: bool,
    elapsed: f32,
    sim_elapsed: f32,
    pending_sample: Option<PendingSample>,
}

impl Engine {
    pub fn new(width: usize, height: usize, world: World) -> Self {
        Self::from_baked(width, height, BakedScene::from_world(world))
    }

    pub fn from_slvg_bytes(width: usize, height: usize, bytes: &[u8]) -> Result<Self, String> {
        let scene = load_slvg(bytes).map_err(|e| e.to_string())?;
        Ok(Self::from_baked(width, height, scene))
    }

    pub fn from_slvg_file(width: usize, height: usize, path: &Path) -> Result<Self, String> {
        let scene = load_slvg_file(path)?;
        Ok(Self::from_baked(width, height, scene))
    }

    pub fn from_baked(width: usize, height: usize, scene: BakedScene) -> Self {
        let collision_tris = scene.collision_tris;
        let mut world_tris = scene.world_tris;
        let mut lighting = scene.lighting;
        let pvs = scene.pvs;
        let pvs_enabled = pvs.is_some();

        let thresh_idx = 2usize; // default threshold: 12 deg
        let sliver_count = tag_slivers(&mut world_tris, THRESHOLDS[thresh_idx]);
        let collision_bvh = raycast::build_scene_bvh(&collision_tris);
        let world_bvh = raycast::build_scene_bvh(&world_tris);
        let world_bvh_cache =
            BvhTriCache::build_clustered(&world_tris, scene.clusters, pvs.as_ref());

        let eye_offset = Vec3::new(0.0, scene.eye_height - scene.walk_cfg.radius, 0.0);
        let walker = Walker::new(scene.walk_cfg, scene.body_start);
        let bob = ViewBob::new();
        let prev_body_pos = walker.pos;
        let prev_bob = bob;

        let cam = Camera {
            pos: walker.pos + eye_offset,
            yaw: scene.start_yaw,
            pitch: -0.05,
            fov_y_rad: 68.0_f32.to_radians(),
            near: 0.12,
        };

        let cfg = RenderConfig {
            debug_slivers: false,
            textures_enabled: true,
            vertex_lighting: lighting.is_some(),
            specular_enabled: true,
            fog_enabled: true,
            fog_color: [16, 20, 26],
            fog_start: 4.5,
            fog_end: scene.default_fog_end,
            light_dir: Vec3::new(0.45, 0.82, 0.35).normalize(),
            sky_tex_id: scene.sky_tex_id,
        };

        let mut entities = EntityWorld::new();
        if !scene.doors.is_empty() {
            populate_wad_doors(&mut entities, &scene.doors);
        } else {
            populate_default_entities(&mut entities, scene.is_external_map, false);
        }
        if let Some(l) = lighting.as_mut() {
            l.bind_doors(&entities);
        }

        Self {
            collision_tris,
            collision_bvh,
            world_tris,
            world_bvh,
            world_bvh_cache,
            world_textures: scene.textures,
            skybox: scene.skybox,
            entities,
            dynamic_tris: Vec::with_capacity(256),
            dynamic_spans: Vec::with_capacity(32),
            dynamic_point_lights: Vec::with_capacity(16),
            dynamic_tri_light_masks: Vec::with_capacity(256),
            projectiles: ProjectileSystem::new(),
            weapon: ProjectileKind::Fireball,
            companion: None,
            bot_cam: false,
            footstep_noise_timer: 0.0,
            projectile_lights: Vec::with_capacity(MAX_WORLD_LIGHTS),
            projectile_light_shadows: Vec::with_capacity(MAX_WORLD_LIGHTS),
            shadow_decals: Vec::with_capacity(16),
            solid_entity_tris: Vec::with_capacity(128),
            solid_entity_spans: Vec::with_capacity(16),
            riding_entity: None,
            lighting,
            pvs,
            pvs_enabled,
            is_external_map: scene.is_external_map,
            thresh_idx,
            sliver_count,
            fb: Framebuffer::new(width, height),
            stereo_renderer: StereoRenderer::new(),
            nonlight_ms_ema: 0.0,
            stereo: StereoConfig::cardboard(),
            perf: PerfMonitor::new(),
            walk_cfg: scene.walk_cfg,
            eye_offset,
            walker,
            bob,
            prev_body_pos,
            prev_bob,
            cam,
            cfg,
            step_acc: 0.0,
            jump_queued: false,
            in_playground: false,
            slow_mo: false,
            elapsed: 0.0,
            sim_elapsed: 0.0,
            pending_sample: None,
        }
    }

    pub fn width(&self) -> usize {
        self.fb.width
    }

    pub fn height(&self) -> usize {
        self.fb.height
    }

    /// Packed `0x00RRGGBB` output framebuffer (`width() * height()`).
    pub fn framebuffer(&self) -> &[u32] {
        &self.fb.color
    }

    pub fn resize(&mut self, width: usize, height: usize) {
        if width > 0 && height > 0 && (width != self.fb.width || height != self.fb.height) {
            self.fb = Framebuffer::new(width, height);
        }
    }

    /// Sets camera orientation directly (e.g., from an Android gyroscope / rotation vector).
    pub fn set_look(&mut self, yaw: f32, pitch: f32) {
        self.cam.yaw = yaw;
        self.cam.pitch = pitch.clamp(-1.35, 1.35);
    }

    pub fn toggle_sliver_debug(&mut self) {
        self.cfg.debug_slivers = !self.cfg.debug_slivers;
    }

    pub fn cycle_sliver_threshold(&mut self) {
        self.thresh_idx = (self.thresh_idx + 1) % THRESHOLDS.len();
        self.sliver_count = tag_slivers(&mut self.world_tris, THRESHOLDS[self.thresh_idx]);
        self.collision_bvh = raycast::build_scene_bvh(&self.collision_tris);
        self.world_bvh = raycast::build_scene_bvh(&self.world_tris);
        self.world_bvh_cache =
            BvhTriCache::build_clustered(&self.world_tris, None, self.pvs.as_ref());
    }

    pub fn toggle_fog(&mut self) {
        self.cfg.fog_enabled = !self.cfg.fog_enabled;
    }

    pub fn raycast_center(&self) -> Option<(usize, f32, bool)> {
        let (_, _, forward) = self.cam.basis();
        raycast::raycast_bvh(
            &self.collision_bvh,
            &self.collision_tris,
            self.cam.pos,
            forward,
            100.0,
        )
        .map(|(i, hit)| (i, hit.t, hit.front_face))
    }

    pub fn toggle_playground(&mut self) {
        if self.is_external_map {
            return;
        }
        self.in_playground = !self.in_playground;
        let (raw_tris, (lights, seeds), max_edge_len) = if self.in_playground {
            (build_playground(), playground_lights(), 4.0)
        } else {
            (build_demo_room(), demo_room_lights(), 2.0)
        };
        self.collision_tris = raw_tris;
        let (baked_tris, mut lighting) = SceneLighting::bake(
            &self.collision_tris,
            &self.world_textures,
            &lights,
            &seeds,
            0.06,
            max_edge_len,
            false,
        );
        self.world_tris = baked_tris;
        self.pvs = None;
        self.pvs_enabled = false;
        self.skybox = if self.in_playground {
            Some(Skybox3D::procedural_dusk())
        } else {
            None
        };
        populate_default_entities(&mut self.entities, false, self.in_playground);
        lighting.bind_doors(&self.entities);
        self.lighting = Some(lighting);
        self.projectiles.clear();
        self.companion = None;
        self.bot_cam = false;
        self.riding_entity = None;
        self.sim_elapsed = 0.0;
        self.sliver_count = tag_slivers(&mut self.world_tris, THRESHOLDS[self.thresh_idx]);
        self.collision_bvh = raycast::build_scene_bvh(&self.collision_tris);
        self.world_bvh = raycast::build_scene_bvh(&self.world_tris);
        self.world_bvh_cache = BvhTriCache::build_clustered(&self.world_tris, None, None);
        let spawn = if self.in_playground {
            Vec3::new(0.0, self.walk_cfg.radius, 25.0)
        } else {
            Vec3::new(0.0, self.walk_cfg.radius, 4.2)
        };
        self.walker = Walker::new(self.walk_cfg, spawn);
        self.bob = ViewBob::new();
        self.prev_body_pos = self.walker.pos;
        self.prev_bob = self.bob;
        self.jump_queued = false;
        self.cfg.fog_end = if self.in_playground { 48.0 } else { 20.0 };
    }

    pub fn toggle_lighting(&mut self) -> bool {
        if self.lighting.is_some() {
            self.cfg.vertex_lighting = !self.cfg.vertex_lighting;
        }
        self.cfg.vertex_lighting
    }

    pub fn toggle_pvs(&mut self) -> bool {
        if self.pvs.is_some() {
            self.pvs_enabled = !self.pvs_enabled;
        }
        self.pvs_enabled
    }

    pub fn toggle_flashlight(&mut self) -> bool {
        if let Some(l) = self.lighting.as_mut() {
            l.flashlight_on = !l.flashlight_on;
            return l.flashlight_on;
        }
        false
    }

    /// Cycles reactive Global Illumination mode: `PURE-GRAPH` -> `HYBRID-BVH` -> `OFF`.
    pub fn cycle_gi_mode(&mut self) -> &'static str {
        if let Some(l) = self.lighting.as_mut() {
            l.gi_mode = l.gi_mode.next();
            return l.gi_mode.label();
        }
        "OFF"
    }

    /// Returns `(mode_label, total_nodes, active_gi_nodes, updated_gi_tris)`.
    pub fn gi_stats(&self) -> (&'static str, usize, usize, usize) {
        self.lighting
            .as_ref()
            .map_or(("OFF", 0, 0, 0), |l| l.gi_stats())
    }

    pub fn add_point_light(&mut self, light: DynamicPointLight) -> usize {
        if let Some(l) = self.lighting.as_mut() {
            l.point_lights.push(light);
            return l.point_lights.len();
        }
        0
    }

    pub fn clear_point_lights(&mut self) {
        if let Some(l) = self.lighting.as_mut() {
            l.point_lights.clear();
        }
    }

    pub fn point_lights_mut(&mut self) -> Option<&mut Vec<DynamicPointLight>> {
        self.lighting.as_mut().map(|l| &mut l.point_lights)
    }

    /// Computes a collision-safe spawn point near the camera so dropped lights
    /// never graze or clip through nearby walls, ceilings, or corners.
    fn safe_light_pos(&self) -> Vec3 {
        const MARGIN: f32 = 0.25;
        const WALL_CLEARANCE: f32 = 0.35;
        const DIAG: f32 = std::f32::consts::FRAC_1_SQRT_2;

        let body = self.walker.pos;
        let mut pos = self.cam.pos;
        let to_cam = pos - body;
        let dist = to_cam.len();
        if dist > 1e-4 {
            let dir = to_cam * (1.0 / dist);
            if let Some((_, hit)) =
                raycast::raycast_bvh(&self.collision_bvh, &self.collision_tris, body, dir, dist)
            {
                pos = body + dir * (hit.t - MARGIN).max(0.0);
            }
        }

        let probes = [
            (Vec3::new(1.0, 0.0, 0.0), WALL_CLEARANCE),
            (Vec3::new(-1.0, 0.0, 0.0), WALL_CLEARANCE),
            (Vec3::new(0.0, 0.0, 1.0), WALL_CLEARANCE),
            (Vec3::new(0.0, 0.0, -1.0), WALL_CLEARANCE),
            (Vec3::new(DIAG, 0.0, DIAG), WALL_CLEARANCE),
            (Vec3::new(-DIAG, 0.0, DIAG), WALL_CLEARANCE),
            (Vec3::new(DIAG, 0.0, -DIAG), WALL_CLEARANCE),
            (Vec3::new(-DIAG, 0.0, -DIAG), WALL_CLEARANCE),
            (Vec3::new(0.0, 1.0, 0.0), MARGIN),
            (Vec3::new(0.0, -1.0, 0.0), MARGIN),
        ];
        for (dir, clearance) in probes {
            if let Some((_, hit)) = raycast::raycast_bvh(
                &self.collision_bvh,
                &self.collision_tris,
                pos,
                dir,
                clearance,
            ) {
                let want = clearance - hit.t;
                let push_dir = Vec3::new(-dir.x, -dir.y, -dir.z);
                let max_push = match raycast::raycast_bvh(
                    &self.collision_bvh,
                    &self.collision_tris,
                    pos,
                    push_dir,
                    want + 0.05,
                ) {
                    Some((_, opp)) => ((opp.t - hit.t) * 0.5).max(0.0),
                    None => want,
                };
                pos = pos + push_dir * want.min(max_push);
            }
        }
        pos
    }

    /// Drops a colored test point light at the current camera position (up to 16 active).
    pub fn drop_test_light(&mut self) -> Option<(usize, &'static str)> {
        const PALETTE: [([f32; 3], &str); 4] = [
            ([1.0, 0.55, 0.15], "AMBER"),
            ([0.15, 0.75, 1.0], "CYAN"),
            ([0.25, 1.0, 0.35], "TOXIC"),
            ([1.0, 0.22, 0.25], "CRIMSON"),
        ];
        self.lighting.as_ref()?;
        let pos = self.safe_light_pos();
        let l = self.lighting.as_mut()?;
        if l.point_lights.len() >= 16 {
            return Some((l.point_lights.len(), "MAX"));
        }
        let (color, name) = PALETTE[l.point_lights.len() % PALETTE.len()];
        l.point_lights
            .push(DynamicPointLight::new(pos, color, 9.0, 1.15));
        Some((l.point_lights.len(), name))
    }

    pub fn toggle_slow_mo(&mut self) -> bool {
        self.slow_mo = !self.slow_mo;
        self.slow_mo
    }

    pub fn toggle_textures(&mut self) {
        self.cfg.textures_enabled = !self.cfg.textures_enabled;
    }

    pub fn toggle_specular(&mut self) -> bool {
        self.cfg.specular_enabled = !self.cfg.specular_enabled;
        self.cfg.specular_enabled
    }

    pub fn toggle_sbs(&mut self) -> bool {
        self.stereo.enabled = !self.stereo.enabled;
        self.stereo.enabled
    }

    pub fn cycle_sbs_distortion(&mut self) -> &'static str {
        if self.stereo.has_warp() {
            self.stereo.k1 = 0.0;
            self.stereo.k2 = 0.0;
            self.stereo.zoom = 1.0;
            "FLAT"
        } else {
            let def = StereoConfig::cardboard();
            self.stereo.k1 = def.k1;
            self.stereo.k2 = def.k2;
            self.stereo.zoom = def.zoom;
            "CARDBOARD"
        }
    }

    pub fn adjust_ipd(&mut self, delta_m: f32) -> f32 {
        self.stereo.ipd_m = (self.stereo.ipd_m + delta_m).clamp(0.0, 0.12);
        self.stereo.ipd_m
    }

    pub fn toggle_perf(&mut self) -> bool {
        self.perf.hud_enabled = !self.perf.hud_enabled;
        self.perf.log_enabled = self.perf.hud_enabled;
        self.perf.hud_enabled
    }

    /// Triggers the closest interactive `Door` entity within reach of the camera.
    /// Fires the selected weapon from the camera toward the crosshair (respects its cooldown).
    pub fn fire_weapon(&mut self) -> bool {
        let (right, up, fwd) = self.cam.basis();
        let desired_origin = self.cam.pos + fwd * 0.5 + right * 0.18 - up * 0.14;
        let to_origin = desired_origin - self.cam.pos;
        let origin_dist = to_origin.len();
        let origin = if origin_dist > 1e-4 {
            let o_dir = to_origin * (1.0 / origin_dist);
            if let Some((_, hit)) = raycast::raycast_bvh(
                &self.collision_bvh,
                &self.collision_tris,
                self.cam.pos,
                o_dir,
                origin_dist,
            ) {
                self.cam.pos + o_dir * (hit.t - 0.08).max(0.0)
            } else {
                desired_origin
            }
        } else {
            self.cam.pos
        };
        // Aim at what the crosshair hits so shots converge on the center of the screen.
        let target = raycast::raycast_bvh(
            &self.collision_bvh,
            &self.collision_tris,
            self.cam.pos,
            fwd,
            200.0,
        )
        .map_or(self.cam.pos + fwd * 60.0, |(_, hit)| {
            self.cam.pos + fwd * hit.t
        });
        let to_target = target - origin;
        let dir = if to_target.len() > 0.6 {
            to_target.normalize()
        } else {
            fwd
        };
        let fired = self.projectiles.try_fire(self.weapon, origin, dir);
        if fired && let Some(comp) = self.companion.as_mut() {
            comp.hear_noise(
                self.cam.pos,
                20.0,
                &self.collision_bvh,
                &self.collision_tris,
            );
            comp.observe_player_fire(self.weapon, target);
        }
        fired
    }

    /// Cycles `BULLET -> FIREBALL -> MISSILE` and returns the new weapon name.
    pub fn cycle_weapon(&mut self) -> &'static str {
        self.weapon = self.weapon.next();
        self.weapon.name()
    }

    pub fn trigger_nearby_door(&mut self) -> bool {
        let ok = self.entities.trigger_nearest_door(self.cam.pos, 4.0);
        if ok && let Some(comp) = self.companion.as_mut() {
            comp.hear_noise(
                self.cam.pos,
                15.0,
                &self.collision_bvh,
                &self.collision_tris,
            );
        }
        ok
    }

    /// Spawns (in front of the player) or hides the AI companion.
    pub fn toggle_companion(&mut self) -> &'static str {
        let (_, _, fwd) = self.cam.basis();
        let flat_fwd = Vec3::new(fwd.x, 0.0, fwd.z);
        let dir = if flat_fwd.len() > 1e-4 {
            flat_fwd.normalize()
        } else {
            Vec3::new(0.0, 0.0, -1.0)
        };
        let want_dist = 2.6;
        let dist = raycast::raycast_bvh(
            &self.collision_bvh,
            &self.collision_tris,
            self.walker.pos,
            dir,
            want_dist,
        )
        .map_or(want_dist, |(_, hit)| {
            (hit.t - self.walk_cfg.radius - 0.15).max(0.8)
        });
        let spawn_pos = self.walker.pos + dir * dist;

        if let Some(comp) = self.companion.as_mut() {
            if comp.active {
                comp.active = false;
                self.bot_cam = false;
                if let Some(e) = self.entities.entities.get_mut(comp.entity_id) {
                    e.visible = false;
                }
                return "OFF";
            }
            comp.reset_at(spawn_pos, self.walker.pos);
            if let Some(e) = self.entities.entities.get_mut(comp.entity_id) {
                e.visible = true;
                e.transform = comp.transform();
            }
            return "ON";
        }

        let eid = spawn_companion_entity(&mut self.entities, spawn_pos);
        let eye_h = self.eye_offset.y + self.walk_cfg.radius;
        let mut comp = Companion::new(eid, self.walk_cfg, eye_h, spawn_pos);
        comp.reset_at(spawn_pos, self.walker.pos);
        if let Some(e) = self.entities.entities.get_mut(eid) {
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

    /// Advances physics and renders one frame (mono or SBS) into `self.framebuffer()`.
    pub fn step(&mut self, raw_dt: f32, input: InputState) -> FrameReport {
        let frame_ms = raw_dt * 1000.0;
        let dt = raw_dt.min(0.05);
        self.elapsed += dt;

        if input.jump_pressed {
            self.jump_queued = true;
        }

        self.cam.yaw += input.yaw_delta;
        self.cam.pitch = (self.cam.pitch + input.pitch_delta).clamp(-1.35, 1.35);

        // Horizontal desired velocity direction from camera yaw.
        let (sy, cy) = self.cam.yaw.sin_cos();
        let fwd_xz = Vec3::new(sy, 0.0, -cy);
        let right_xz = Vec3::new(cy, 0.0, sy);
        let wish = fwd_xz * input.move_forward + right_xz * input.move_right;
        let wish_len = wish.len();
        let wish_dir = if wish_len > 1.0 {
            wish * (1.0 / wish_len)
        } else if wish_len > 1e-6 {
            wish
        } else {
            Vec3::ZERO
        };

        self.walker.sprinting = input.sprint;

        // 1) Fixed-timestep physics.
        let t_phys = Instant::now();
        let sim_dt = if self.slow_mo { dt * 0.2 } else { dt };
        self.step_acc += sim_dt;
        while self.step_acc >= STEP {
            self.step_acc -= STEP;
            self.prev_body_pos = self.walker.pos;
            self.prev_bob = self.bob;
            self.sim_elapsed += STEP;

            let ride_prev = self
                .riding_entity
                .and_then(|eid| self.entities.entities.get(eid))
                .map(|e| e.transform.pos);

            // Reopen any closing door if the player is standing inside its doorway footprint.
            let pad = self.walk_cfg.radius + 0.12;
            for e in &mut self.entities.entities {
                if let EntityMotion::Door {
                    closed_pos,
                    open_pos,
                    open_t,
                    target_open,
                    open_hold,
                    ..
                } = &mut e.motion
                    && !*target_open
                    && *open_t > 0.02
                    && let Some(mesh) = self.entities.meshes.get(e.mesh_id)
                {
                    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
                    let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
                    for t in &mesh.tris {
                        for p in [t.p0, t.p1, t.p2] {
                            min_x = min_x.min(p.x);
                            max_x = max_x.max(p.x);
                            min_z = min_z.min(p.z);
                            max_z = max_z.max(p.z);
                        }
                    }
                    let lx = self.walker.pos.x - closed_pos.x;
                    let lz = self.walker.pos.z - closed_pos.z;
                    let in_xz = lx >= min_x - pad
                        && lx <= max_x + pad
                        && lz >= min_z - pad
                        && lz <= max_z + pad;
                    let in_y = self.walker.pos.y < open_pos.y + self.walk_cfg.radius;
                    if in_xz && in_y {
                        *target_open = true;
                        *open_hold = 0.0;
                    }
                }
            }

            self.entities.update(STEP, self.sim_elapsed);
            if let (Some(eid), Some(old_pos)) = (self.riding_entity, ride_prev)
                && let Some(e) = self.entities.entities.get(eid)
            {
                let carry = e.transform.pos - old_pos;
                self.walker.pos = self.walker.pos + carry;
                self.prev_body_pos = self.prev_body_pos + carry;
            }

            self.entities.emit_solid_tris_near(
                self.walker.pos,
                self.walk_cfg.radius + 2.5,
                &mut self.solid_entity_tris,
                &mut self.solid_entity_spans,
            );

            self.walker.tick_bvh_with_extra(
                &self.collision_tris,
                &self.collision_bvh,
                &self.solid_entity_tris,
                STEP,
                wish_dir,
                self.jump_queued,
            );
            self.riding_entity = self.walker.contacts.iter().find_map(|c| {
                (c.normal.y > self.walk_cfg.walkable_normal_y && c.tri >= self.collision_tris.len())
                    .then(|| c.tri - self.collision_tris.len())
                    .and_then(|di| {
                        self.solid_entity_spans
                            .iter()
                            .find(|&&(s, e, _)| di >= s && di < e)
                            .map(|&(_, _, eid)| eid)
                    })
            });
            self.jump_queued = false;

            let speed = Vec3::new(self.walker.vel.x, 0.0, self.walker.vel.z).len();
            self.bob.tick(
                STEP,
                speed,
                self.walker.cfg.max_speed,
                self.walker.grounded,
                self.walker.last_step_y,
                JumpFeedback {
                    crouch: self.walker.jump_crouch,
                    just_jumped: self.walker.just_jumped,
                    landing_speed: self.walker.last_landing_speed,
                },
            );

            if let Some(comp) = self.companion.as_mut()
                && comp.active
            {
                if self.walker.just_jumped {
                    comp.observe_player_jump();
                }
                if self.walker.last_landing_speed > 1.5 {
                    let r = (self.walker.last_landing_speed * 2.5).clamp(4.0, 12.0);
                    comp.hear_noise(
                        self.walker.pos,
                        r,
                        &self.collision_bvh,
                        &self.collision_tris,
                    );
                }
                if self.walker.grounded && speed > 1.2 {
                    self.footstep_noise_timer -= STEP;
                    if self.footstep_noise_timer <= 0.0 {
                        let (interval, radius) = if self.walker.sprinting {
                            (0.28, 11.0)
                        } else {
                            (0.45, 4.0)
                        };
                        self.footstep_noise_timer = interval;
                        comp.hear_noise(
                            self.walker.pos,
                            radius,
                            &self.collision_bvh,
                            &self.collision_tris,
                        );
                    }
                } else {
                    self.footstep_noise_timer = 0.0;
                }
                let graph = self.lighting.as_ref().map(|l| &l.graph);
                comp.tick(
                    STEP,
                    self.walker.pos,
                    self.walker.pos + self.eye_offset,
                    self.walker.sprinting,
                    &self.collision_bvh,
                    &self.collision_tris,
                    &self.entities,
                    graph,
                );
                if comp.take_door_request() {
                    self.entities.trigger_nearest_door(comp.walker.pos, 2.8);
                }
            }
        }
        if let Some(comp) = self.companion.as_mut()
            && comp.active
        {
            if let Some(e) = self.entities.entities.get_mut(comp.entity_id) {
                e.transform = comp.transform();
            }
            if let Some((kind, origin, dir)) = comp.take_ready_fire() {
                self.projectiles.spawn_shot(kind, origin, dir);
            }
        }
        let phys_ms = t_phys.elapsed().as_secs_f32() * 1000.0;

        // Projectiles use the frame delta (scaled by slow-mo) and a swept ray per frame.
        {
            let bvh = &self.collision_bvh;
            let tris = &self.collision_tris;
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
                comp.observe_projectile(pos, vel, &self.collision_bvh, &self.collision_tris);
            }
            for (impact_pos, dir) in self.projectiles.drain_impacts() {
                comp.observe_impact(impact_pos, dir, &self.collision_bvh, &self.collision_tris);
            }
        }

        // Interpolate between the last two physics ticks to avoid 1-vs-2 tick stutter at 60 FPS.
        let alpha = (self.step_acc / STEP).clamp(0.0, 1.0);
        let body_pos = self.prev_body_pos + (self.walker.pos - self.prev_body_pos) * alpha;
        let (right, _, _) = self.cam.basis();
        let prev_off = self.prev_bob.offset(right);
        let curr_off = self.bob.offset(right);
        self.cam.pos = body_pos + self.eye_offset + prev_off + (curr_off - prev_off) * alpha;

        let (prev_yaw, prev_pitch) = self.prev_bob.angles();
        let (curr_yaw, curr_pitch) = self.bob.angles();
        let bob_yaw = prev_yaw + (curr_yaw - prev_yaw) * alpha;
        let bob_pitch = prev_pitch + (curr_pitch - prev_pitch) * alpha;
        let (render_cam, hiding_bot_id) = if self.bot_cam
            && let Some(comp) = self.companion.as_ref()
            && comp.active
        {
            let fwd = comp.forward_dir();
            (
                Camera {
                    pos: comp.eye_pos() + fwd * 0.22,
                    yaw: fwd.x.atan2(-fwd.z),
                    pitch: -0.05,
                    fov_y_rad: self.cam.fov_y_rad,
                    near: self.cam.near,
                },
                Some(comp.entity_id),
            )
        } else {
            (
                Camera {
                    pos: self.cam.pos,
                    yaw: self.cam.yaw + bob_yaw,
                    pitch: (self.cam.pitch + bob_pitch).clamp(-1.45, 1.45),
                    fov_y_rad: self.cam.fov_y_rad,
                    near: self.cam.near,
                },
                None,
            )
        };

        // 1.5) Dynamic lighting pass (runs ONCE per frame before BandPool / SBS eyes).
        let t_light = Instant::now();
        let (_, _, cam_fwd) = render_cam.basis();
        if self.cfg.vertex_lighting
            && let Some(l) = self.lighting.as_mut()
        {
            // Spend only the time this frame has left for a 60 FPS target on incremental
            // point-light baking (lights then appear a little later in heavy views instead of
            // dropping the frame rate).
            let spare = FRAME_TARGET_MS - self.nonlight_ms_ema - PRESENT_MARGIN_MS;
            l.set_point_bake_budget_ms(f64::from(spare));
            l.sync_door_valves(&self.entities);
            l.update_frame(
                &mut self.world_tris,
                &self.world_bvh,
                render_cam.pos,
                cam_fwd,
            );
            l.collect_entity_shadow_decals(
                &self.entities,
                &self.collision_tris,
                &self.collision_bvh,
                render_cam.pos,
                &mut self.shadow_decals,
            );
        } else {
            self.shadow_decals.clear();
        }
        if let Some(eid) = hiding_bot_id
            && let Some(e) = self.entities.entities.get_mut(eid)
        {
            e.visible = false;
        }
        self.entities.emit_visible_tris(
            &render_cam,
            self.fb.width,
            self.fb.height,
            &mut self.dynamic_tris,
            &mut self.dynamic_spans,
        );
        if let Some(eid) = hiding_bot_id
            && let Some(e) = self.entities.entities.get_mut(eid)
        {
            e.visible = true;
        }
        self.dynamic_point_lights.clear();
        self.dynamic_tri_light_masks.clear();
        let use_span_point_lights = self.cfg.vertex_lighting
            && self.lighting.as_ref().is_some_and(|l| l.lightmap.is_some());
        if self.cfg.vertex_lighting
            && let Some(l) = self.lighting.as_mut()
        {
            if use_span_point_lights {
                l.collect_dynamic_point_lights(
                    &self.dynamic_tris,
                    &self.dynamic_spans,
                    render_cam.pos,
                    &mut self.dynamic_point_lights,
                    &mut self.dynamic_tri_light_masks,
                );
            }
            for span in &self.dynamic_spans {
                l.shade_dynamic_tris_mode(
                    &mut self.dynamic_tris[span.start..span.end],
                    span.center,
                    render_cam.pos,
                    cam_fwd,
                    !use_span_point_lights,
                );
            }
        }
        // Projectile lights: analytic per-span lights for the world pass, plus the same lights
        // appended to the entity pass (their per-triangle masks get the new bits).
        self.projectile_lights.clear();
        self.projectile_light_shadows.clear();
        if self.cfg.vertex_lighting {
            self.projectiles.collect_lights(
                render_cam.pos,
                &mut self.projectile_lights,
                &mut self.projectile_light_shadows,
            );
        }
        let base = self.dynamic_point_lights.len();
        let n_ent = self
            .projectile_lights
            .len()
            .min(MAX_RASTER_POINT_LIGHTS.saturating_sub(base));
        if n_ent > 0 {
            self.dynamic_point_lights
                .extend_from_slice(&self.projectile_lights[..n_ent]);
            let bits = ((1u32 << n_ent) - 1) << base;
            for m in &mut self.dynamic_tri_light_masks {
                *m |= bits;
            }
        }
        self.projectiles.emit_body_tris(&mut self.dynamic_tris);
        let light_ms = t_light.elapsed().as_secs_f32() * 1000.0;

        let extra_tris: &[Tri] = &self.dynamic_tris;

        // 2) Clear + rasterize (mono or SBS).
        let lightmap = self.lighting.as_ref().and_then(|l| l.lightmap.as_ref());
        let active_pvs = self.pvs.as_ref().filter(|_| self.pvs_enabled);
        let flashlight = self
            .cfg
            .vertex_lighting
            .then_some(self.lighting.as_ref())
            .flatten()
            .filter(|l| l.lightmap.is_some() && l.flashlight_on)
            .map(|l| {
                let p = &l.flashlight_profile;
                FlashlightSpec {
                    range: p.range,
                    falloff_k: p.falloff_k,
                    f_range: p.f_range,
                    cos_outer: p.cos_outer,
                    cos_inner: p.cos_inner,
                    color: p.color,
                    intensity: p.intensity,
                }
            });
        let (clear_ms, rast_ms, drawn) = if self.stereo.enabled {
            self.fb.set_time(self.elapsed);
            let t_rast = Instant::now();
            let w = self.fb.width;
            let h = self.fb.height;
            let drawn = self.stereo_renderer.render(
                &mut self.fb.color,
                w,
                h,
                &StereoScene {
                    world_tris: &self.world_tris,
                    world_bvh: Some(&self.world_bvh),
                    world_bvh_cache: Some(&self.world_bvh_cache),
                    extra_tris,
                    extra_point_lights: &self.dynamic_point_lights,
                    extra_tri_light_masks: (!self.dynamic_point_lights.is_empty())
                        .then_some(self.dynamic_tri_light_masks.as_slice()),
                    world_lights: &self.projectile_lights,
                    world_light_shadows: &self.projectile_light_shadows,
                    shadow_decals: &self.shadow_decals,
                    textures: &self.world_textures,
                    skybox: self.skybox.as_ref(),
                    lightmap,
                    pvs: active_pvs,
                    flashlight,
                    time_sec: self.elapsed,
                    cam: &render_cam,
                    cfg: &self.cfg,
                },
                &self.stereo,
            );
            (0.0, t_rast.elapsed().as_secs_f32() * 1000.0, drawn)
        } else {
            let t_clear = Instant::now();
            self.fb.clear_deferred(self.cfg.fog_color);
            let clear_ms = t_clear.elapsed().as_secs_f32() * 1000.0;

            let t_rast = Instant::now();
            self.fb.set_time(self.elapsed);
            if !self.cfg.debug_slivers
                && let Some(sky) = self.skybox.as_ref()
            {
                let sky_cam = Camera {
                    pos: sky.origin + render_cam.pos * sky.parallax,
                    yaw: render_cam.yaw + sky.yaw_speed * self.elapsed,
                    pitch: render_cam.pitch,
                    fov_y_rad: render_cam.fov_y_rad,
                    near: 0.05,
                };
                let mut sky_cfg = self.cfg;
                sky_cfg.vertex_lighting = false;
                sky_cfg.fog_enabled = false;
                sky_cfg.specular_enabled = false;
                sky_cfg.sky_tex_id = None;
                self.fb.set_flashlight(None);
                self.fb
                    .draw_triangles(&sky.tris, &sky.textures, &sky_cam, &sky_cfg);
                self.fb.capture_skybox_and_clear_depth();
            }
            self.fb.set_flashlight(flashlight);
            self.fb
                .set_world_lights(&self.projectile_lights, &self.projectile_light_shadows);
            let mut drawn = self.fb.draw_triangles_bvh_cached(
                &self.world_tris,
                &self.world_bvh,
                &self.world_bvh_cache,
                &self.world_textures,
                lightmap,
                active_pvs,
                &render_cam,
                &self.cfg,
            );
            if !self.shadow_decals.is_empty() {
                self.fb
                    .draw_shadow_decals(&self.shadow_decals, &render_cam, &self.cfg);
            }
            if !extra_tris.is_empty() {
                drawn += self.fb.draw_triangles_with_point_lights(
                    extra_tris,
                    &self.world_textures,
                    &render_cam,
                    &self.cfg,
                    &self.dynamic_point_lights,
                    (!self.dynamic_point_lights.is_empty())
                        .then_some(self.dynamic_tri_light_masks.as_slice()),
                );
            }
            (clear_ms, t_rast.elapsed().as_secs_f32() * 1000.0, drawn)
        };

        let w = self.fb.width;
        let h = self.fb.height;
        self.perf.draw_hud(&mut self.fb.color, w, h);

        self.nonlight_ms_ema = self.nonlight_ms_ema * 0.8 + (phys_ms + clear_ms + rast_ms) * 0.2;

        self.pending_sample = Some(PendingSample {
            phys_ms,
            light_ms,
            clear_ms,
            rast_ms,
            frame_ms,
            drawn,
        });

        FrameReport {
            drawn_tris: drawn,
            total_tris: self.world_tris.len(),
            render_ms: clear_ms + rast_ms,
        }
    }

    /// Completes the profiler record after the host presents the framebuffer.
    pub fn record_present_ms(&mut self, present_ms: f32) {
        if let Some(p) = self.pending_sample.take() {
            self.perf.push(FrameSample {
                phys_ms: p.phys_ms,
                light_ms: p.light_ms,
                clear_ms: p.clear_ms,
                rast_ms: p.rast_ms,
                present_ms,
                frame_ms: p.frame_ms,
            });
            self.perf.maybe_log(p.drawn, self.world_tris.len());
        }
    }

    pub fn format_title(&self, fps: f32, avg_render_ms: f32, drawn: usize) -> String {
        let mode = if self.cfg.debug_slivers {
            "SLIVER-DEBUG"
        } else if self.cfg.textures_enabled {
            "TEX"
        } else {
            "FLAT"
        };
        let view = if !self.stereo.enabled {
            ""
        } else if self.stereo.has_warp() {
            " | SBS-VR"
        } else {
            " | SBS-FLAT"
        };

        if self.perf.hud_enabled {
            let s = self.perf.summary();
            format!(
                "sliver_engine | {:.0} FPS | work {:.2} ms (phys {:.2} clr {:.2} rast {:.2}) | p95 {:.1} max {:.1} | tris {}/{} | {}{}",
                fps,
                s.work_avg,
                s.phys_avg,
                s.clear_avg,
                s.rast_avg,
                s.frame_p95,
                s.frame_max,
                drawn,
                self.world_tris.len(),
                mode,
                view
            )
        } else {
            format!(
                "sliver_engine | {:.0} FPS ({:.2} ms) | tris: {}/{} | slivers (<{}°): {} | [F1] {}{}",
                fps,
                avg_render_ms,
                drawn,
                self.world_tris.len(),
                THRESHOLDS[self.thresh_idx],
                self.sliver_count,
                mode,
                view
            )
        }
    }
}

fn populate_wad_doors(entities: &mut EntityWorld, doors: &[wad::WadDoor]) {
    entities.clear();
    for door in doors {
        let mesh_id = entities.add_mesh(DynamicMesh::from_tris(door.tris.clone()));
        let mut ent = Entity::new(
            mesh_id,
            Transform::from_pos(door.closed_pos),
            EntityMotion::Door {
                closed_pos: door.closed_pos,
                open_pos: door.open_pos,
                speed: door.speed,
                open_t: 0.0,
                target_open: false,
                auto_close_delay: door.auto_close_delay,
                open_hold: 0.0,
            },
            true,
        );
        // Doors sit flush inside wall jambs; skipping decal raycasts avoids wasted CPU on large WADs.
        ent.casts_shadow = false;
        entities.spawn(ent);
    }
}

fn populate_default_entities(
    entities: &mut EntityWorld,
    is_external_map: bool,
    in_playground: bool,
) {
    entities.clear();
    if is_external_map {
        return;
    }

    let spinner_mesh = entities.add_mesh(DynamicMesh::octahedron(
        0.65,
        1.15,
        [86, 172, 224],
        [62, 134, 189],
    ));
    let crate_mesh = entities.add_mesh(DynamicMesh::box_mesh(
        Vec3::new(0.40, 0.40, 0.40),
        [184, 170, 146],
    ));
    let demo_door_mesh = entities.add_mesh(DynamicMesh::box_mesh(
        Vec3::new(0.94, 1.20, 0.14),
        [136, 150, 168],
    ));
    let gate_mesh = entities.add_mesh(DynamicMesh::box_mesh(
        Vec3::new(2.40, 1.50, 0.18),
        [136, 150, 168],
    ));

    if !in_playground {
        entities.spawn(Entity::new(
            spinner_mesh,
            Transform::from_pos(Vec3::new(0.0, 2.5, -4.0)),
            EntityMotion::Spin {
                yaw_speed: 1.1,
                bob_amp: 0.08,
                bob_freq: 2.0,
                base_y: 2.5,
            },
            false,
        ));
        entities.spawn(Entity::new(
            crate_mesh,
            Transform::from_pos(Vec3::new(-3.8, 0.40, 0.5)),
            EntityMotion::PingPong {
                start: Vec3::new(-3.8, 0.40, 0.5),
                end: Vec3::new(3.2, 0.40, 0.5),
                speed: 0.75,
                phase: 0.0,
            },
            true,
        ));
        // Vertical sliding door spanning the west-wall to SW-pillar archway.
        let door_closed = Vec3::new(-5.0, 1.20, -1.5);
        entities.spawn(Entity::new(
            demo_door_mesh,
            Transform::from_pos(door_closed),
            EntityMotion::Door {
                closed_pos: door_closed,
                open_pos: Vec3::new(-5.0, 3.55, -1.5),
                speed: 1.35,
                open_t: 0.0,
                target_open: false,
                auto_close_delay: 4.0,
                open_hold: 0.0,
            },
            true,
        ));
    } else {
        entities.spawn(Entity::new(
            spinner_mesh,
            Transform::from_pos(Vec3::new(0.0, 2.5, 0.0)),
            EntityMotion::Spin {
                yaw_speed: 1.1,
                bob_amp: 0.15,
                bob_freq: 2.0,
                base_y: 2.5,
            },
            false,
        ));
        let gate_closed = Vec3::new(0.0, 1.50, 10.0);
        entities.spawn(Entity::new(
            gate_mesh,
            Transform::from_pos(gate_closed),
            EntityMotion::Door {
                closed_pos: gate_closed,
                open_pos: Vec3::new(0.0, 4.40, 10.0),
                speed: 1.2,
                open_t: 0.0,
                target_open: false,
                auto_close_delay: 4.5,
                open_hold: 0.0,
            },
            true,
        ));
    }
}
