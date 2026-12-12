use crate::scene::{MaterialFlags, NO_TEX, SKY_TEX, Texture, Tri};
use sliver_baker::gouraud::{LightStepper16, RgbLightFp16, modulate_xrgb8888};
use sliver_baker::lightmap::LightmapAtlas;
use sliver_baker::pvs::PvsData;
use sliver_math::{Bvh, Frustum, Vec3};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

mod band;
mod bvh_cache;
mod decals;
mod draw;
mod hiz;
mod project;
mod scan_solid;
mod scan_textured;
mod scan_translucent;
mod shading;
mod sky;
mod strips;
#[cfg(test)]
mod tests;
mod util;

use band::*;
pub use bvh_cache::*;
use draw::*;
use hiz::*;
use project::*;
use scan_solid::*;
use scan_textured::*;
use scan_translucent::*;
use shading::*;
use sky::*;
use strips::*;
use util::*;

/// Perspective-correct texture span length in pixels (Quake-style 16 px subdivision).
const SPAN_SIZE: usize = 16;
const INV_SPAN_SIZE: f32 = 1.0 / SPAN_SIZE as f32;
/// Precomputed `1.0 / steps` for short spans (`chunk in 2..=SPAN_SIZE`) to avoid per-span `f32` div.
const INV_STEPS: [f32; SPAN_SIZE] = [
    0.0,
    1.0,
    1.0 / 2.0,
    1.0 / 3.0,
    1.0 / 4.0,
    1.0 / 5.0,
    1.0 / 6.0,
    1.0 / 7.0,
    1.0 / 8.0,
    1.0 / 9.0,
    1.0 / 10.0,
    1.0 / 11.0,
    1.0 / 12.0,
    1.0 / 13.0,
    1.0 / 14.0,
    1.0 / 15.0,
];
/// Minimum projected triangle count before waking worker bands.
const MT_TRI_THRESHOLD: usize = 16;
/// Default cap on threads (main + persistent workers); overrideable via `SLIVER_THREADS`.
const DEFAULT_MAX_THREADS: usize = 6;
const MAX_THREADS: usize = 16;
/// Hi-Z tile size (8x8 pixels) for per-band conservative occlusion rejection.
const HIZ_SHIFT: usize = 3;
const HIZ_TILE: usize = 1 << HIZ_SHIFT;
/// Horizontal strip height (multiple of `HIZ_TILE`) sized so `color + inv_z` stays in L2 cache.
const STRIP_ROWS: usize = 32;
const MAX_STRIP_SLOTS: usize = 128;

pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_rad: f32,
    pub near: f32,
}

impl Camera {
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let forward = Vec3::new(sy * cp, sp, -cy * cp);
        let right = Vec3::new(cy, 0.0, sy);
        let up = right.cross(forward);
        (right, up, forward)
    }

    /// Transforms a world-space point into view space (+X right, +Y up, +Z forward).
    #[inline(always)]
    pub fn world_to_view(&self, p: Vec3, right: Vec3, up: Vec3, forward: Vec3) -> Vec3 {
        let rel = p - self.pos;
        Vec3::new(rel.dot(right), rel.dot(up), rel.dot(forward))
    }
}

#[derive(Clone, Copy)]
pub struct RenderConfig {
    pub debug_slivers: bool,
    pub textures_enabled: bool,
    pub vertex_lighting: bool,
    pub specular_enabled: bool,
    pub fog_enabled: bool,
    pub fog_color: [u8; 3],
    pub fog_start: f32,
    pub fog_end: f32,
    pub light_dir: Vec3,
    pub sky_tex_id: Option<u16>,
}

/// Maximum analytical dynamic point lights evaluated per span on dynamic geometry.
pub const MAX_RASTER_POINT_LIGHTS: usize = 32;

/// Maximum transient analytic lights (projectiles, muzzle/impact flashes) applied to the world pass.
pub const MAX_WORLD_LIGHTS: usize = 8;
/// Resolution per face of the per-light omnidirectional shadow cubemap (`16x16x6 = 1536` texels).
pub const SHADOW_CUBE_RES: usize = 16;
pub const SHADOW_CUBE_TEXELS: usize = SHADOW_CUBE_RES * SHADOW_CUBE_RES * 6;

/// View-space analytical spotlight configuration evaluated per 16 px span on lightmapped geometry.
#[derive(Clone, Copy, Debug)]
pub struct FlashlightSpec {
    pub range: f32,
    pub falloff_k: f32,
    pub f_range: f32,
    pub cos_outer: f32,
    pub cos_inner: f32,
    pub color: [f32; 3],
    pub intensity: f32,
}

/// World-space analytical point light evaluated per 16 px span on dynamic (non-lightmapped) meshes.
#[derive(Clone, Copy, Debug)]
pub struct PointLightSpec {
    pub pos: Vec3,
    pub color: [f32; 3],
    pub range: f32,
    pub intensity: f32,
}

#[derive(Clone, Copy)]
struct PointLightView {
    pos: [f32; 3],
    color_int: [f32; 3],
    range_sq: f32,
    inv_range: f32,
    /// Index into `PointLightsCtx::shadows`, or `u8::MAX` when unshadowed.
    shadow_idx: u8,
}

#[derive(Clone, Copy)]
struct PointLightsCtx<'a> {
    lights: &'a [PointLightView],
    shadows: &'a [[f32; SHADOW_CUBE_TEXELS]],
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
    inv_focal: f32,
    cx: f32,
    cy: f32,
}

/// Multiplicative world-space shadow decal rendered against the existing Z-buffer.
#[derive(Clone, Copy, Debug)]
pub struct ShadowDecal {
    /// Four world-space quad corners in CCW order facing `normal`.
    pub corners: [Vec3; 4],
    /// Mask UV coordinates in `[0.0, 16.0]` for each corner.
    pub uvs: [[f32; 2]; 4],
    /// Receiving surface unit normal.
    pub normal: Vec3,
    /// Maximum darkening opacity in `0.0..=1.0`.
    pub opacity: f32,
    /// Max world-space depth gap (meters) behind the decal plane that still accepts shadow.
    pub back_tol: f32,
    /// Pre-blended `16x16` soft silhouette mask (`0` = lit, `255` = full shadow).
    pub mask: [u8; 256],
}

#[derive(Clone, Copy)]
struct FlashlightParams {
    enabled: bool,
    range_sq: f32,
    inv_range: f32,
    falloff_k: f32,
    f_range: f32,
    inv_range_span: f32,
    cos_outer: f32,
    cos_outer_sq: f32,
    inv_cone_span: f32,
    color: [f32; 3],
    intensity: f32,
    inv_focal: f32,
    cx: f32,
    cy: f32,
}

#[derive(Clone, Copy)]
struct FogParams {
    packed: u32,
    start: f32,
    iz_near: f32,
    iz_far: f32,
    inv_iz_span: f32,
    enabled: bool,
}

#[derive(Clone, Copy)]
struct SpecParams {
    l_view: [f32; 3],
    inv_focal: f32,
    cx: f32,
    cy: f32,
}

#[derive(Clone, Copy)]
struct ClipVert {
    pos: Vec3,
    uv: [f32; 2],
    lm_uv: [f32; 2],
    /// Per-vertex RGB light in `0.0..=256.0` (used for Variant 7A Gouraud shading).
    rgb: [f32; 3],
}

#[derive(Clone, Copy)]
struct ProjCtx {
    width: usize,
    height: usize,
    wf: f32,
    hf: f32,
    cx: f32,
    cy: f32,
    focal: f32,
    inv_focal: f32,
    fog_enabled: bool,
    fog_start: f32,
    fl_inv_range: f32,
    fl_range_sq: f32,
    fl_cos_outer_sq: f32,
    fl_has_cone: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlendMode {
    Opaque,
    Masked,
    Translucent,
    Additive,
}

#[derive(Clone, Copy)]
struct TriStyle {
    tex_id: u16,
    shade256: u32,
    solid_packed: u32,
    allow_fog: bool,
    use_gouraud: bool,
    use_lightmap: bool,
    use_specular: bool,
    use_flashlight: bool,
    pl_mask: u32,
    blend: BlendMode,
    opacity256: u32,
    nv: [f32; 3],
}
#[derive(Clone, Copy)]
struct SkyRow {
    tex_y: usize,
    cap_color: u32,
    fade256: u32,
}

#[derive(Clone, Default)]
struct SkyLut {
    tex_id: u16,
    u_cols: Vec<usize>,
    v_rows: Vec<SkyRow>,
}

#[derive(Clone, Copy)]
struct TriBounds {
    min_x: u16,
    max_x: u16,
    min_y: u16,
    max_y: u16,
    max_iz: f32,
}

#[derive(Clone, Copy)]
struct GouraudGrads {
    r_base: f32,
    dr_dx: f32,
    dr_dy: f32,
    g_base: f32,
    dg_dx: f32,
    dg_dy: f32,
    b_base: f32,
    db_dx: f32,
    db_dy: f32,
}

impl GouraudGrads {
    const ZERO: Self = Self {
        r_base: 0.0,
        dr_dx: 0.0,
        dr_dy: 0.0,
        g_base: 0.0,
        dg_dx: 0.0,
        dg_dy: 0.0,
        b_base: 0.0,
        db_dx: 0.0,
        db_dy: 0.0,
    };
}

#[derive(Clone, Copy)]
struct ScreenGeom {
    iz0: f32,
    iz1: f32,
    iz2: f32,
    sx0: f32,
    sy0: f32,
    sx1: f32,
    sy1: f32,
    sx2: f32,
    sy2: f32,
    area: f32,
    min_xf: f32,
    max_xf: f32,
    min_yf: f32,
    max_yf: f32,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
}

#[derive(Clone, Copy)]
struct ProjectedTri {
    e0_base: f32,
    e1_base: f32,
    e2_base: f32,
    dy0: f32,
    inv_dx0: f32,
    dy1: f32,
    inv_dx1: f32,
    dy2: f32,
    inv_dx2: f32,
    iz_base: f32,
    diz_dx: f32,
    diz_dy: f32,
    uz_base: f32,
    duz_dx: f32,
    duz_dy: f32,
    vz_base: f32,
    dvz_dx: f32,
    dvz_dy: f32,
    lmuz_base: f32,
    dlmuz_dx: f32,
    dlmuz_dy: f32,
    lmvz_base: f32,
    dlmvz_dx: f32,
    dlmvz_dy: f32,
    /// Descending sort key (`iz0 + iz1 + iz2`) for front-to-back overdraw rejection.
    sort_iz: f32,
    /// Conservative upper bound on interpolated `1/z` for Hi-Z rejection.
    max_iz: f32,
    nv: [f32; 3],
    solid_packed: u32,
    pl_mask: u32,
    /// Index into `gouraud` / `trans_gouraud`, or `u32::MAX` when `!use_gouraud`.
    gouraud_idx: u32,
    min_x: u16,
    max_x: u16,
    min_y: u16,
    max_y: u16,
    shade256: u16,
    opacity256: u16,
    tex_id: u16,
    need_fog: bool,
    use_gouraud: bool,
    use_lightmap: bool,
    use_specular: bool,
    use_flashlight: bool,
    blend: BlendMode,
}

pub struct Framebuffer {
    pub width: usize,
    pub height: usize,
    pub color: Vec<u32>,
    pub inv_z: Vec<f32>,
    projected: Vec<ProjectedTri>,
    trans_projected: Vec<ProjectedTri>,
    gouraud: Vec<GouraudGrads>,
    trans_gouraud: Vec<GouraudGrads>,
    visible_indices: Vec<u32>,
    visible_ranges: Vec<(u32, u32)>,
    /// Draw order as `(depth key << 32) | triangle index`; sorting it avoids moving triangles.
    draw_order: Vec<u64>,
    order_tmp: Vec<u64>,
    projected_bounds: Vec<TriBounds>,
    phase1_scratch: Vec<Phase1Scratch>,
    stereo_scratch: Vec<StereoPhase1Scratch>,
    strip_hiz: Vec<BandHiZ>,
    strip_bins: Vec<Vec<u32>>,
    strip_trans_bins: Vec<Vec<u32>>,
    sky_lut: SkyLut,
    sky_backdrop: Vec<u32>,
    has_sky_backdrop: bool,
    pending_clear: Option<u32>,
    pending_depth_clear: bool,
    clean_clear: Option<u32>,
    flashlight: Option<FlashlightSpec>,
    point_lights_view: Vec<PointLightView>,
    /// Transient analytic lights applied to lightmapped world triangles (per 16 px span).
    world_lights: [PointLightSpec; MAX_WORLD_LIGHTS],
    world_lights_len: usize,
    world_light_shadows: Vec<[f32; SHADOW_CUBE_TEXELS]>,
    world_light_shadow_mask: u8,
    time_sec: f32,
    num_threads: usize,
    pool: Option<rayon::ThreadPool>,
    hiz_enabled: bool,
    prof_enabled: bool,
    prof_frames: u32,
    prof_bvh_ns: u64,
    prof_p1_ns: u64,
    prof_bin_ns: u64,
    prof_p2_ns: u64,
    prof_cand: u64,
    prof_drawn: u64,
    prof_bin_refs: u64,
    prof_hiz_cull: u64,
    prof_hiz_recomp: u64,
    prof_span_full: u64,
    prof_span_part: u64,
    prof_span_skip: u64,
}

impl Framebuffer {
    pub fn new(width: usize, height: usize) -> Self {
        let avail = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let reserve = if avail >= 8 {
            2
        } else if avail >= 6 {
            1
        } else {
            0
        };
        let default_threads = avail.saturating_sub(reserve).clamp(1, DEFAULT_MAX_THREADS);
        let num_threads = std::env::var("SLIVER_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.clamp(1, MAX_THREADS))
            .unwrap_or(default_threads);
        let num_strips = height.div_ceil(STRIP_ROWS);
        let mut strip_hiz = Vec::with_capacity(num_strips);
        for s in 0..num_strips {
            let y0 = s * STRIP_ROWS;
            let rows = (height - y0).min(STRIP_ROWS);
            strip_hiz.push(BandHiZ::new(width, rows));
        }
        let strip_bins = (0..num_strips).map(|_| Vec::with_capacity(256)).collect();
        let strip_trans_bins = (0..num_strips).map(|_| Vec::with_capacity(64)).collect();
        let pool = if num_threads > 1 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads - 1)
                .thread_name(|i| format!("sliver-rast-{i}"))
                .build()
                .ok()
        } else {
            None
        };
        Self {
            width,
            height,
            color: vec![0; width * height],
            inv_z: vec![0.0; width * height],
            projected: Vec::with_capacity(1024),
            trans_projected: Vec::with_capacity(256),
            gouraud: Vec::new(),
            trans_gouraud: Vec::new(),
            visible_indices: Vec::with_capacity(1024),
            visible_ranges: Vec::with_capacity(256),
            draw_order: Vec::with_capacity(1024),
            order_tmp: Vec::with_capacity(1024),
            projected_bounds: Vec::with_capacity(1024),
            phase1_scratch: (0..num_threads.saturating_sub(1))
                .map(|_| Phase1Scratch {
                    proj: Vec::with_capacity(512),
                    trans: Vec::with_capacity(64),
                    gouraud: Vec::new(),
                    trans_gouraud: Vec::new(),
                })
                .collect(),
            stereo_scratch: Vec::new(),
            strip_hiz,
            strip_bins,
            strip_trans_bins,
            sky_lut: SkyLut::default(),
            sky_backdrop: Vec::new(),
            has_sky_backdrop: false,
            pending_clear: None,
            pending_depth_clear: false,
            clean_clear: None,
            flashlight: None,
            point_lights_view: Vec::with_capacity(MAX_RASTER_POINT_LIGHTS),
            world_lights: [PointLightSpec {
                pos: Vec3::ZERO,
                color: [0.0; 3],
                range: 0.0,
                intensity: 0.0,
            }; MAX_WORLD_LIGHTS],
            world_lights_len: 0,
            world_light_shadows: vec![[f32::INFINITY; SHADOW_CUBE_TEXELS]; MAX_WORLD_LIGHTS],
            world_light_shadow_mask: 0,
            time_sec: 0.0,
            num_threads,
            pool,
            hiz_enabled: true,
            prof_enabled: std::env::var("SLIVER_RAST_PROF")
                .is_ok_and(|v| !v.is_empty() && v != "0"),
            prof_frames: 0,
            prof_bvh_ns: 0,
            prof_p1_ns: 0,
            prof_bin_ns: 0,
            prof_p2_ns: 0,
            prof_cand: 0,
            prof_drawn: 0,
            prof_bin_refs: 0,
            prof_hiz_cull: 0,
            prof_hiz_recomp: 0,
            prof_span_full: 0,
            prof_span_part: 0,
            prof_span_skip: 0,
        }
    }
}

impl Framebuffer {
    pub fn clear(&mut self, rgb: [u8; 3]) {
        let packed = pack_rgb(rgb[0], rgb[1], rgb[2]);
        self.color.fill(packed);
        self.inv_z.fill(0.0);
        self.has_sky_backdrop = false;
        self.pending_clear = None;
        self.pending_depth_clear = false;
        self.clean_clear = Some(packed);
    }
}

impl Framebuffer {
    /// Schedules an in-place parallel clear to execute inside the next `draw_triangles*` pass
    /// so each 32-row strip is cleared directly in L2 cache before rasterization.
    pub fn clear_deferred(&mut self, rgb: [u8; 3]) {
        let packed = pack_rgb(rgb[0], rgb[1], rgb[2]);
        self.has_sky_backdrop = false;
        self.pending_clear = Some(packed);
        self.pending_depth_clear = false;
        self.clean_clear = Some(packed);
    }
}

impl Framebuffer {
    /// Snapshots the rendered 3D skybox into `sky_backdrop` (used by `SKY_TEX` portals)
    /// and schedules a depth-only clear in L2 cache before rasterizing the main world.
    pub fn capture_skybox_and_clear_depth(&mut self) {
        if self.sky_backdrop.len() != self.color.len() {
            self.sky_backdrop.resize(self.color.len(), 0);
        }
        self.sky_backdrop.copy_from_slice(&self.color);
        self.has_sky_backdrop = true;
        self.pending_clear = None;
        self.pending_depth_clear = true;
        self.clean_clear = Some(0);
    }
}

impl Framebuffer {
    /// Sets the analytical camera-mounted spotlight used on lightmapped spans.
    pub fn set_flashlight(&mut self, fl: Option<FlashlightSpec>) {
        self.flashlight = fl;
    }

    /// Sets transient analytic lights (projectiles, flashes) and optional `8x8x6` shadow cubemaps
    /// for the lightmapped world pass.
    pub fn set_world_lights(
        &mut self,
        lights: &[PointLightSpec],
        shadows: &[Option<[f32; SHADOW_CUBE_TEXELS]>],
    ) {
        let n = lights.len().min(MAX_WORLD_LIGHTS);
        self.world_lights[..n].copy_from_slice(&lights[..n]);
        self.world_lights_len = n;
        let mut mask = 0u8;
        for i in 0..n {
            if let Some(Some(cube)) = shadows.get(i) {
                self.world_light_shadows[i] = *cube;
                mask |= 1u8 << i;
            }
        }
        self.world_light_shadow_mask = mask;
    }
}

impl Framebuffer {
    /// Sets elapsed scene time in seconds for animated `MaterialFlags::SCROLL_UV` surfaces.
    pub fn set_time(&mut self, time_sec: f32) {
        self.time_sec = time_sec;
    }
}

impl Framebuffer {
    pub fn draw_triangles(
        &mut self,
        tris: &[Tri],
        textures: &[Texture],
        cam: &Camera,
        cfg: &RenderConfig,
    ) -> usize {
        self.draw_triangles_inner(tris, None, None, textures, None, None, &[], None, cam, cfg)
    }
}

impl Framebuffer {
    /// Draws dynamic `tris` with per-16 px analytical point lights and optional per-triangle bitmasks.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_triangles_with_point_lights(
        &mut self,
        tris: &[Tri],
        textures: &[Texture],
        cam: &Camera,
        cfg: &RenderConfig,
        point_lights: &[PointLightSpec],
        tri_light_masks: Option<&[u32]>,
    ) -> usize {
        self.draw_triangles_inner(
            tris,
            None,
            None,
            textures,
            None,
            None,
            point_lights,
            tri_light_masks,
            cam,
            cfg,
        )
    }
}

impl Framebuffer {
    /// Draws `tris` using hierarchical BVH frustum culling before projection and clipping.
    pub fn draw_triangles_bvh(
        &mut self,
        tris: &[Tri],
        bvh: &Bvh,
        textures: &[Texture],
        cam: &Camera,
        cfg: &RenderConfig,
    ) -> usize {
        self.draw_triangles_inner(
            tris,
            Some(bvh),
            None,
            textures,
            None,
            None,
            &[],
            None,
            cam,
            cfg,
        )
    }
}

impl Framebuffer {
    /// Draws `tris` using BVH frustum culling and an optional static `LightmapAtlas`.
    pub fn draw_triangles_bvh_lightmapped(
        &mut self,
        tris: &[Tri],
        bvh: Option<&Bvh>,
        textures: &[Texture],
        lightmap: Option<&LightmapAtlas>,
        cam: &Camera,
        cfg: &RenderConfig,
    ) -> usize {
        self.draw_triangles_inner(
            tris,
            bvh,
            None,
            textures,
            lightmap,
            None,
            &[],
            None,
            cam,
            cfg,
        )
    }
}

impl Framebuffer {
    /// Draws `tris` using BVH frustum culling, optional static `LightmapAtlas`, and optional `PvsData`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_triangles_bvh_lightmapped_pvs(
        &mut self,
        tris: &[Tri],
        bvh: Option<&Bvh>,
        textures: &[Texture],
        lightmap: Option<&LightmapAtlas>,
        pvs: Option<&PvsData>,
        cam: &Camera,
        cfg: &RenderConfig,
    ) -> usize {
        self.draw_triangles_inner(
            tris,
            bvh,
            None,
            textures,
            lightmap,
            pvs,
            &[],
            None,
            cam,
            cfg,
        )
    }
}

impl Framebuffer {
    /// Draws `tris` using BVH frustum culling with a BVH-leaf-ordered `BvhTriCache`,
    /// optional static `LightmapAtlas`, and optional `PvsData`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_triangles_bvh_cached(
        &mut self,
        tris: &[Tri],
        bvh: &Bvh,
        cache: &BvhTriCache,
        textures: &[Texture],
        lightmap: Option<&LightmapAtlas>,
        pvs: Option<&PvsData>,
        cam: &Camera,
        cfg: &RenderConfig,
    ) -> usize {
        self.draw_triangles_inner(
            tris,
            Some(bvh),
            Some(cache),
            textures,
            lightmap,
            pvs,
            &[],
            None,
            cam,
            cfg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_world_stereo(
        &mut self,
        right_fb: &mut Framebuffer,
        tris: &[Tri],
        bvh: Option<&Bvh>,
        bvh_cache: Option<&BvhTriCache>,
        textures: &[Texture],
        lightmap: Option<&LightmapAtlas>,
        pvs: Option<&PvsData>,
        cam: &Camera,
        half_ipd: f32,
        cfg: &RenderConfig,
    ) -> usize {
        self.draw_world_stereo_inner(
            right_fb, tris, bvh, bvh_cache, textures, lightmap, pvs, cam, half_ipd, cfg,
        )
    }
}
