use crate::scene::{MaterialFlags, NO_TEX, SKY_TEX, Texture, Tri};
use sliver_baker::gouraud::{LightStepper16, RgbLightFp16, modulate_xrgb8888};
use sliver_baker::lightmap::LightmapAtlas;
use sliver_baker::pvs::PvsData;
use sliver_math::{Bvh, Frustum, Vec3};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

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
}

#[derive(Clone, Copy)]
struct PointLightsCtx<'a> {
    lights: &'a [PointLightView],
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

struct Phase1Scratch {
    proj: Vec<ProjectedTri>,
    trans: Vec<ProjectedTri>,
    gouraud: Vec<GouraudGrads>,
    trans_gouraud: Vec<GouraudGrads>,
}

#[derive(Clone, Copy)]
struct BvhTriHot {
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    raw_n: Vec3,
    orig_idx: u32,
}

#[derive(Clone, Copy)]
struct BvhTriCold {
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    lm_uv: [[f32; 2]; 3],
    normal: Vec3,
    color: [u8; 3],
    light: u8,
    tex_id: u16,
    is_sliver: bool,
    mat_flags: MaterialFlags,
    opacity: u8,
    scroll_uv: [i8; 2],
    upward_spec: bool,
}

/// BVH-leaf-ordered hot/cold triangle cache for sequential Phase 1 culling and setup.
/// Keeps `world_tris` indices untouched so `PvsData`, `SceneLighting`, and `.slvg` stay valid.
pub struct BvhTriCache {
    hot: Vec<BvhTriHot>,
    cold: Vec<BvhTriCold>,
}

impl BvhTriCache {
    pub fn build(tris: &[Tri], bvh: &Bvh) -> Self {
        let indices = bvh.prim_indices();
        let mut hot = Vec::with_capacity(indices.len());
        let mut cold = Vec::with_capacity(indices.len());
        for &orig in indices {
            let t = &tris[orig as usize];
            let raw_n = (t.p1 - t.p0).cross(t.p2 - t.p0);
            let raw_len2 = raw_n.dot(raw_n);
            let normal = if raw_len2 > 0.0 {
                raw_n * (1.0 / raw_len2.sqrt())
            } else {
                Vec3::ZERO
            };
            let upward_spec = raw_n.y > 0.0 && raw_n.y * raw_n.y > 0.49 * raw_len2;
            hot.push(BvhTriHot {
                p0: t.p0,
                p1: t.p1,
                p2: t.p2,
                raw_n,
                orig_idx: orig,
            });
            cold.push(BvhTriCold {
                uv0: t.uv0,
                uv1: t.uv1,
                uv2: t.uv2,
                lm_uv: t.lm_uv,
                normal,
                color: t.color,
                light: t.light,
                tex_id: t.tex_id,
                is_sliver: t.is_sliver,
                mat_flags: t.mat_flags,
                opacity: t.opacity,
                scroll_uv: t.scroll_uv,
                upward_spec,
            });
        }
        Self { hot, cold }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.hot.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.hot.is_empty()
    }
}

/// Lazy 8x8 hierarchical-Z grid local to one horizontal band.
/// Stores the minimum `inv_z` (`1/z`, farthest pixel) per tile so any triangle with
/// `max_iz <= min_iz` across all covered tiles is provably occluded.
struct BandHiZ {
    tiles_x: usize,
    min_iz: Vec<f32>,
    dirty: Vec<u8>,
    recomp_count: u64,
}

impl BandHiZ {
    fn new(width: usize, band_rows: usize) -> Self {
        let tiles_x = width.div_ceil(HIZ_TILE);
        let tiles_y = band_rows.div_ceil(HIZ_TILE);
        let len = tiles_x * tiles_y;
        Self {
            tiles_x,
            min_iz: vec![0.0; len],
            dirty: vec![0; len],
            recomp_count: 0,
        }
    }

    #[inline]
    fn reset_clear(&mut self) {
        self.min_iz.fill(0.0);
        self.dirty.fill(0);
        self.recomp_count = 0;
    }

    #[inline]
    fn mark_all_dirty(&mut self) {
        self.dirty.fill(1);
        self.recomp_count = 0;
    }

    #[inline]
    fn mark_row_dirty(&mut self, local_y: usize, x_start: usize, x_end: usize) {
        let ty = local_y >> HIZ_SHIFT;
        let row_off = ty * self.tiles_x;
        let tx0 = x_start >> HIZ_SHIFT;
        let tx1 = x_end >> HIZ_SHIFT;
        self.dirty[row_off + tx0..=row_off + tx1].fill(1);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn is_occluded(
        &mut self,
        inv_z: &[f32],
        width: usize,
        band_rows: usize,
        x0: usize,
        x1: usize,
        ly0: usize,
        ly1: usize,
        tri_max_iz: f32,
    ) -> bool {
        let tx0 = x0 >> HIZ_SHIFT;
        let tx1 = x1 >> HIZ_SHIFT;
        let ty0 = ly0 >> HIZ_SHIFT;
        let ty1 = ly1 >> HIZ_SHIFT;

        for ty in ty0..=ty1 {
            let row_off = ty * self.tiles_x;
            for tx in tx0..=tx1 {
                let tidx = row_off + tx;
                if tri_max_iz > self.min_iz[tidx] {
                    if self.dirty[tidx] != 0 {
                        self.recompute_tile(inv_z, width, band_rows, tx, ty, tidx);
                        if tri_max_iz > self.min_iz[tidx] {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn recompute_tile(
        &mut self,
        inv_z: &[f32],
        width: usize,
        band_rows: usize,
        tx: usize,
        ty: usize,
        tidx: usize,
    ) {
        self.recomp_count += 1;
        let px0 = tx << HIZ_SHIFT;
        let px1 = (px0 + HIZ_TILE).min(width);
        let py0 = ty << HIZ_SHIFT;
        let py1 = (py0 + HIZ_TILE).min(band_rows);

        let mut min_v = f32::INFINITY;
        if px1 - px0 == HIZ_TILE {
            for ly in py0..py1 {
                let base = ly * width + px0;
                let r = &inv_z[base..base + HIZ_TILE];
                let m0 = r[0].min(r[1]).min(r[2].min(r[3]));
                let m1 = r[4].min(r[5]).min(r[6].min(r[7]));
                let row_min = m0.min(m1);
                if row_min <= 0.0 {
                    self.min_iz[tidx] = 0.0;
                    self.dirty[tidx] = 0;
                    return;
                }
                min_v = min_v.min(row_min);
            }
        } else {
            for ly in py0..py1 {
                let row = &inv_z[ly * width + px0..ly * width + px1];
                for &z in row {
                    min_v = min_v.min(z);
                }
                if min_v <= 0.0 {
                    min_v = 0.0;
                    break;
                }
            }
        }
        self.min_iz[tidx] = if min_v.is_finite() { min_v } else { 0.0 };
        self.dirty[tidx] = 0;
    }
}

#[derive(Default)]
struct BandStats {
    hiz_cull: u64,
    span_full: u64,
    span_part: u64,
    span_skip: u64,
}

#[derive(Default)]
struct P2Stats {
    hiz_cull: AtomicU64,
    hiz_recomp: AtomicU64,
    span_full: AtomicU64,
    span_part: AtomicU64,
    span_skip: AtomicU64,
}

struct Band<'a> {
    color: &'a mut [u32],
    inv_z: &'a mut [f32],
    hiz: &'a mut BandHiZ,
    width: usize,
    y0: usize,
    stats: BandStats,
}

#[derive(Clone, Copy)]
struct LightmapView<'a> {
    luxels: &'a [u32],
    w_shift: u32,
    max_x: usize,
    max_y: usize,
}

#[derive(Clone, Copy)]
struct RasterCtx<'a> {
    projected: &'a [ProjectedTri],
    projected_bounds: &'a [TriBounds],
    trans_projected: &'a [ProjectedTri],
    gouraud: &'a [GouraudGrads],
    trans_gouraud: &'a [GouraudGrads],
    textures: &'a [Texture],
    sky_lut: &'a SkyLut,
    sky_backdrop: Option<&'a [u32]>,
    lightmap: Option<LightmapView<'a>>,
    fog: FogParams,
    spec: SpecParams,
    flashlight: FlashlightParams,
    point_lights: PointLightsCtx<'a>,
}

struct StripJob<'a> {
    y0: usize,
    color: &'a mut [u32],
    inv_z: &'a mut [f32],
    hiz: &'a mut BandHiZ,
    bin: &'a [u32],
    trans_bin: &'a [u32],
}

#[derive(Clone, Copy)]
struct StripPass<'a> {
    width: usize,
    pending_clear: Option<u32>,
    pending_depth_clear: bool,
    was_clean_clear: bool,
    hiz_enabled: bool,
    ctx: RasterCtx<'a>,
    stats: &'a P2Stats,
}

fn process_strip(job: StripJob<'_>, pass: StripPass<'_>) {
    let has_work = !job.bin.is_empty() || !job.trans_bin.is_empty();
    if let Some(packed) = pass.pending_clear {
        job.color.fill(packed);
        job.inv_z.fill(0.0);
        job.hiz.reset_clear();
    } else if pass.pending_depth_clear {
        job.inv_z.fill(0.0);
        job.hiz.reset_clear();
    } else if pass.was_clean_clear {
        job.hiz.reset_clear();
    } else if has_work {
        job.hiz.mark_all_dirty();
    }

    if !has_work {
        return;
    }

    job.hiz.recomp_count = 0;
    let mut band = Band {
        color: job.color,
        inv_z: job.inv_z,
        hiz: job.hiz,
        width: pass.width,
        y0: job.y0,
        stats: BandStats::default(),
    };
    if !job.bin.is_empty() {
        if pass.hiz_enabled {
            rasterize_band::<true>(&mut band, job.bin, pass.ctx);
        } else {
            rasterize_band::<false>(&mut band, job.bin, pass.ctx);
        }
    }
    if !job.trans_bin.is_empty() {
        if pass.hiz_enabled {
            rasterize_translucent_band::<true>(&mut band, job.trans_bin, pass.ctx);
        } else {
            rasterize_translucent_band::<false>(&mut band, job.trans_bin, pass.ctx);
        }
    }
    pass.stats
        .hiz_cull
        .fetch_add(band.stats.hiz_cull, Ordering::Relaxed);
    pass.stats
        .hiz_recomp
        .fetch_add(band.hiz.recomp_count, Ordering::Relaxed);
    pass.stats
        .span_full
        .fetch_add(band.stats.span_full, Ordering::Relaxed);
    pass.stats
        .span_part
        .fetch_add(band.stats.span_part, Ordering::Relaxed);
    pass.stats
        .span_skip
        .fetch_add(band.stats.span_skip, Ordering::Relaxed);
}

struct StripQueue<'a> {
    next: usize,
    count: usize,
    slots: [Option<StripJob<'a>>; MAX_STRIP_SLOTS],
}

fn drain_strip_queue(queue: &Mutex<StripQueue<'_>>, pass: StripPass<'_>) {
    loop {
        let next_job = {
            let mut guard = queue.lock().unwrap();
            let idx = guard.next;
            if idx < guard.count {
                guard.next = idx + 1;
                guard.slots[idx].take()
            } else {
                None
            }
        };
        match next_job {
            Some(job) => process_strip(job, pass),
            None => break,
        }
    }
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

    pub fn clear(&mut self, rgb: [u8; 3]) {
        let packed = pack_rgb(rgb[0], rgb[1], rgb[2]);
        self.color.fill(packed);
        self.inv_z.fill(0.0);
        self.has_sky_backdrop = false;
        self.pending_clear = None;
        self.pending_depth_clear = false;
        self.clean_clear = Some(packed);
    }

    /// Schedules an in-place parallel clear to execute inside the next `draw_triangles*` pass
    /// so each 32-row strip is cleared directly in L2 cache before rasterization.
    pub fn clear_deferred(&mut self, rgb: [u8; 3]) {
        let packed = pack_rgb(rgb[0], rgb[1], rgb[2]);
        self.has_sky_backdrop = false;
        self.pending_clear = Some(packed);
        self.pending_depth_clear = false;
        self.clean_clear = Some(packed);
    }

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

    /// Sets the analytical camera-mounted spotlight used on lightmapped spans.
    pub fn set_flashlight(&mut self, fl: Option<FlashlightSpec>) {
        self.flashlight = fl;
    }

    /// Sets elapsed scene time in seconds for animated `MaterialFlags::SCROLL_UV` surfaces.
    pub fn set_time(&mut self, time_sec: f32) {
        self.time_sec = time_sec;
    }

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

    #[allow(clippy::too_many_arguments)]
    fn rasterize_shadow_decal_tri(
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

    pub fn draw_triangles(
        &mut self,
        tris: &[Tri],
        textures: &[Texture],
        cam: &Camera,
        cfg: &RenderConfig,
    ) -> usize {
        self.draw_triangles_inner(tris, None, None, textures, None, None, &[], None, cam, cfg)
    }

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
    fn draw_triangles_inner(
        &mut self,
        tris: &[Tri],
        bvh: Option<&Bvh>,
        bvh_cache: Option<&BvhTriCache>,
        textures: &[Texture],
        lightmap: Option<&LightmapAtlas>,
        pvs: Option<&PvsData>,
        point_lights: &[PointLightSpec],
        tri_light_masks: Option<&[u32]>,
        cam: &Camera,
        cfg: &RenderConfig,
    ) -> usize {
        if self.width == 0 || self.height == 0 {
            return 0;
        }
        let lm_view = lightmap.and_then(|lm| {
            if lm.width > 0
                && lm.height > 0
                && lm.width.is_power_of_two()
                && lm.luxels.len() == lm.width * lm.height
            {
                Some(LightmapView {
                    luxels: &lm.luxels,
                    w_shift: lm.width.trailing_zeros(),
                    max_x: lm.width - 1,
                    max_y: lm.height - 1,
                })
            } else {
                None
            }
        });
        let pvs_row = pvs.and_then(|p| p.row_for_pos([cam.pos.x, cam.pos.y, cam.pos.z]));

        let (right, up, forward) = cam.basis();

        let wf = self.width as f32;
        let hf = self.height as f32;
        let focal = (hf * 0.5) / (cam.fov_y_rad * 0.5).tan();
        let iz_near = 1.0 / cfg.fog_start.max(1e-4);
        let iz_far = 1.0 / cfg.fog_end.max(cfg.fog_start + 1e-4);
        let fog = FogParams {
            packed: pack_rgb(cfg.fog_color[0], cfg.fog_color[1], cfg.fog_color[2]),
            start: cfg.fog_start,
            iz_near,
            iz_far,
            inv_iz_span: 256.0 / (iz_near - iz_far),
            enabled: cfg.fog_enabled,
        };
        let spec = SpecParams {
            l_view: [
                cfg.light_dir.dot(right),
                cfg.light_dir.dot(up),
                cfg.light_dir.dot(forward),
            ],
            inv_focal: 1.0 / focal,
            cx: wf * 0.5,
            cy: hf * 0.5,
        };
        let flashlight = match self.flashlight {
            Some(fl)
                if fl.range > 0.0
                    && fl.intensity > 0.0
                    && cfg.vertex_lighting
                    && !cfg.debug_slivers =>
            {
                FlashlightParams {
                    enabled: true,
                    range_sq: fl.range * fl.range,
                    inv_range: 1.0 / fl.range,
                    falloff_k: fl.falloff_k,
                    f_range: fl.f_range,
                    inv_range_span: 1.0 / (1.0 - fl.f_range).max(1e-4),
                    cos_outer: fl.cos_outer,
                    cos_outer_sq: fl.cos_outer.max(0.0) * fl.cos_outer.max(0.0),
                    inv_cone_span: 1.0 / (fl.cos_inner - fl.cos_outer).max(1e-4),
                    color: fl.color,
                    intensity: fl.intensity,
                    inv_focal: 1.0 / focal,
                    cx: wf * 0.5,
                    cy: hf * 0.5,
                }
            }
            _ => FlashlightParams {
                enabled: false,
                range_sq: 0.0,
                inv_range: 0.0,
                falloff_k: 0.0,
                f_range: 0.0,
                inv_range_span: 0.0,
                cos_outer: 1.0,
                cos_outer_sq: 1.0,
                inv_cone_span: 0.0,
                color: [0.0; 3],
                intensity: 0.0,
                inv_focal: 0.0,
                cx: 0.0,
                cy: 0.0,
            },
        };
        self.point_lights_view.clear();
        if !point_lights.is_empty() && cfg.vertex_lighting && !cfg.debug_slivers {
            for pl in point_lights.iter().take(MAX_RASTER_POINT_LIGHTS) {
                let pv = cam.world_to_view(pl.pos, right, up, forward);
                let inv_range = if pl.range > 1e-4 { 1.0 / pl.range } else { 0.0 };
                self.point_lights_view.push(PointLightView {
                    pos: [pv.x, pv.y, pv.z],
                    color_int: [
                        pl.color[0] * pl.intensity,
                        pl.color[1] * pl.intensity,
                        pl.color[2] * pl.intensity,
                    ],
                    range_sq: pl.range * pl.range,
                    inv_range,
                });
            }
        }
        let pl_count = self.point_lights_view.len();

        let pctx = ProjCtx {
            width: self.width,
            height: self.height,
            wf,
            hf,
            cx: wf * 0.5,
            cy: hf * 0.5,
            focal,
            inv_focal: 1.0 / focal,
            fog_enabled: fog.enabled,
            fog_start: fog.start,
            fl_inv_range: flashlight.inv_range,
            fl_range_sq: flashlight.range_sq,
            fl_cos_outer_sq: flashlight.cos_outer_sq,
            fl_has_cone: flashlight.cos_outer > 0.0,
        };

        let active_sky_tex = if cfg.textures_enabled && !cfg.debug_slivers {
            cfg.sky_tex_id.filter(|&id| {
                textures
                    .get(id as usize)
                    .is_some_and(|t| t.width > 0 && t.height > 0)
            })
        } else {
            None
        };
        let mut has_sky = false;
        let mut any_lit = false;
        let use_sky_backdrop = self.has_sky_backdrop
            && !cfg.debug_slivers
            && self.sky_backdrop.len() == self.color.len();
        let time_sec = self.time_sec;

        // Phase 1: cull, clip against near plane, shade, and project into a reusable buffer.
        let t0 = Instant::now();
        let active_cache =
            bvh.and_then(|b| bvh_cache.filter(|c| c.len() == b.prim_indices().len()));
        let mut cached_cand_count = 0usize;
        if let Some(bvh) = bvh {
            // Add a 1 px safety margin per edge so float rounding never drops border triangles.
            let frustum = Frustum::from_camera(
                cam.pos,
                right,
                up,
                forward,
                wf + 2.0,
                hf + 2.0,
                focal,
                cam.near,
                None,
            );
            if active_cache.is_some() {
                cached_cand_count = bvh.query_frustum_ranges(&frustum, &mut self.visible_ranges);
            } else {
                bvh.query_frustum(&frustum, &mut self.visible_indices);
            }
        }
        let t1 = Instant::now();

        self.projected.clear();
        self.trans_projected.clear();
        self.gouraud.clear();
        self.trans_gouraud.clear();

        let p1 = Phase1Ctx {
            cam,
            right,
            up,
            forward,
            cfg,
            textures,
            pvs_row,
            point_lights,
            tri_light_masks,
            pctx,
            time_sec,
            use_sky_backdrop,
            active_sky_tex,
            has_lightmap: lm_view.is_some(),
            flashlight_enabled: flashlight.enabled,
            pl_count,
        };

        let cand_count = if active_cache.is_some() {
            cached_cand_count
        } else if bvh.is_some() {
            self.visible_indices.len()
        } else {
            tris.len()
        };
        let workers = self
            .num_threads
            .min(self.phase1_scratch.len() + 1)
            .min(MAX_THREADS);
        if workers > 1
            && cand_count >= 512
            && let Some(pool) = self.pool.as_ref()
        {
            let chunk_size = cand_count.div_ceil(workers);
            let vis_slice = (active_cache.is_none() && bvh.is_some())
                .then_some(self.visible_indices.as_slice());
            let ranges_slice = active_cache.map(|_| self.visible_ranges.as_slice());
            let projected_main = &mut self.projected;
            let trans_main = &mut self.trans_projected;
            let gouraud_main = &mut self.gouraud;
            let trans_gouraud_main = &mut self.trans_gouraud;
            let scratch = &mut self.phase1_scratch[..workers - 1];
            let mut worker_flags = [(false, false); MAX_THREADS];
            let p1_ref = &p1;

            pool.in_place_scope(|s| {
                for (w_idx, (flags, w)) in worker_flags[..workers - 1]
                    .iter_mut()
                    .zip(scratch.iter_mut())
                    .enumerate()
                {
                    let start = (w_idx + 1) * chunk_size;
                    let end = (start + chunk_size).min(cand_count);
                    w.proj.clear();
                    w.trans.clear();
                    w.gouraud.clear();
                    w.trans_gouraud.clear();
                    if start < end {
                        s.spawn(move |_| {
                            let mut w_sky = false;
                            let mut w_lit = false;
                            if let (Some(cache), Some(ranges)) = (active_cache, ranges_slice) {
                                for_each_slot_slice(ranges, start, end - start, |a, b| {
                                    for slot in a..b {
                                        process_cached_tri_into(
                                            slot,
                                            cache,
                                            tris,
                                            p1_ref,
                                            &mut w.proj,
                                            &mut w.trans,
                                            &mut w.gouraud,
                                            &mut w.trans_gouraud,
                                            &mut w_sky,
                                            &mut w_lit,
                                        );
                                    }
                                });
                            } else if let Some(vis) = vis_slice {
                                for &idx in &vis[start..end] {
                                    process_tri_into(
                                        idx as usize,
                                        &tris[idx as usize],
                                        p1_ref,
                                        &mut w.proj,
                                        &mut w.trans,
                                        &mut w.gouraud,
                                        &mut w.trans_gouraud,
                                        &mut w_sky,
                                        &mut w_lit,
                                    );
                                }
                            } else {
                                for (idx, tri) in tris[start..end].iter().enumerate() {
                                    process_tri_into(
                                        start + idx,
                                        tri,
                                        p1_ref,
                                        &mut w.proj,
                                        &mut w.trans,
                                        &mut w.gouraud,
                                        &mut w.trans_gouraud,
                                        &mut w_sky,
                                        &mut w_lit,
                                    );
                                }
                            }
                            *flags = (w_sky, w_lit);
                        });
                    }
                }

                let main_end = chunk_size.min(cand_count);
                if let (Some(cache), Some(ranges)) = (active_cache, ranges_slice) {
                    for_each_slot_slice(ranges, 0, main_end, |a, b| {
                        for slot in a..b {
                            process_cached_tri_into(
                                slot,
                                cache,
                                tris,
                                p1_ref,
                                projected_main,
                                trans_main,
                                gouraud_main,
                                trans_gouraud_main,
                                &mut has_sky,
                                &mut any_lit,
                            );
                        }
                    });
                } else if let Some(vis) = vis_slice {
                    for &idx in &vis[..main_end] {
                        process_tri_into(
                            idx as usize,
                            &tris[idx as usize],
                            p1_ref,
                            projected_main,
                            trans_main,
                            gouraud_main,
                            trans_gouraud_main,
                            &mut has_sky,
                            &mut any_lit,
                        );
                    }
                } else {
                    for (idx, tri) in tris[..main_end].iter().enumerate() {
                        process_tri_into(
                            idx,
                            tri,
                            p1_ref,
                            projected_main,
                            trans_main,
                            gouraud_main,
                            trans_gouraud_main,
                            &mut has_sky,
                            &mut any_lit,
                        );
                    }
                }
            });

            let extra_proj: usize = scratch.iter().map(|w| w.proj.len()).sum();
            let extra_trans: usize = scratch.iter().map(|w| w.trans.len()).sum();
            let extra_g: usize = scratch.iter().map(|w| w.gouraud.len()).sum();
            let extra_tg: usize = scratch.iter().map(|w| w.trans_gouraud.len()).sum();
            projected_main.reserve(extra_proj);
            trans_main.reserve(extra_trans);
            gouraud_main.reserve(extra_g);
            trans_gouraud_main.reserve(extra_tg);
            for (&(w_sky, w_lit), w) in worker_flags[..workers - 1].iter().zip(scratch.iter()) {
                has_sky |= w_sky;
                any_lit |= w_lit;
                let g_off = gouraud_main.len() as u32;
                if g_off == 0 || w.gouraud.is_empty() {
                    projected_main.extend_from_slice(&w.proj);
                } else {
                    projected_main.extend(w.proj.iter().map(|&t| {
                        let mut t = t;
                        if t.gouraud_idx != u32::MAX {
                            t.gouraud_idx += g_off;
                        }
                        t
                    }));
                }
                gouraud_main.extend_from_slice(&w.gouraud);

                let tg_off = trans_gouraud_main.len() as u32;
                if tg_off == 0 || w.trans_gouraud.is_empty() {
                    trans_main.extend_from_slice(&w.trans);
                } else {
                    trans_main.extend(w.trans.iter().map(|&t| {
                        let mut t = t;
                        if t.gouraud_idx != u32::MAX {
                            t.gouraud_idx += tg_off;
                        }
                        t
                    }));
                }
                trans_gouraud_main.extend_from_slice(&w.trans_gouraud);
            }
        } else if let Some(cache) = active_cache {
            for &(s, e) in &self.visible_ranges {
                for slot in s as usize..e as usize {
                    process_cached_tri_into(
                        slot,
                        cache,
                        tris,
                        &p1,
                        &mut self.projected,
                        &mut self.trans_projected,
                        &mut self.gouraud,
                        &mut self.trans_gouraud,
                        &mut has_sky,
                        &mut any_lit,
                    );
                }
            }
        } else if bvh.is_some() {
            for &idx in &self.visible_indices {
                process_tri_into(
                    idx as usize,
                    &tris[idx as usize],
                    &p1,
                    &mut self.projected,
                    &mut self.trans_projected,
                    &mut self.gouraud,
                    &mut self.trans_gouraud,
                    &mut has_sky,
                    &mut any_lit,
                );
            }
        } else {
            for (idx, tri) in tris.iter().enumerate() {
                process_tri_into(
                    idx,
                    tri,
                    &p1,
                    &mut self.projected,
                    &mut self.trans_projected,
                    &mut self.gouraud,
                    &mut self.trans_gouraud,
                    &mut has_sky,
                    &mut any_lit,
                );
            }
        }

        let t2 = Instant::now();
        let pending_clear = self.pending_clear.take();
        let pending_depth_clear = self.pending_depth_clear;
        self.pending_depth_clear = false;
        let clean_clear = self.clean_clear.take();
        let drawn = self.projected.len() + self.trans_projected.len();
        if drawn == 0 {
            if let Some(packed) = pending_clear {
                self.color.fill(packed);
                self.inv_z.fill(0.0);
            } else if pending_depth_clear {
                self.inv_z.fill(0.0);
            }
            return 0;
        }

        if has_sky
            && !use_sky_backdrop
            && let Some(sky_id) = active_sky_tex
        {
            build_sky_lut(
                &mut self.sky_lut,
                sky_id,
                &textures[sky_id as usize],
                cam,
                &pctx,
            );
        }

        // Front-to-back (largest 1/z sum first) so nearer walls reject background overdraw.
        bin_in_depth_order::<false>(
            &self.projected,
            |t| !t.sort_iz.to_bits(),
            &mut self.draw_order,
            &mut self.order_tmp,
            Some(&mut self.projected_bounds),
            &mut self.strip_bins,
        );
        // Back-to-front (smallest 1/z sum first) for proper alpha/additive compositing.
        bin_in_depth_order::<true>(
            &self.trans_projected,
            |t| t.sort_iz.to_bits(),
            &mut self.draw_order,
            &mut self.order_tmp,
            None,
            &mut self.strip_trans_bins,
        );
        let t3 = Instant::now();

        // Phase 2: rasterize L2-sized horizontal strips in place without buffer copies.
        let width = self.width;
        let strip_px = STRIP_ROWS * width;
        let p2_stats = P2Stats::default();
        let pass = StripPass {
            width,
            pending_clear,
            pending_depth_clear,
            was_clean_clear: clean_clear.is_some(),
            hiz_enabled: self.hiz_enabled,
            ctx: RasterCtx {
                projected: &self.projected,
                projected_bounds: &self.projected_bounds,
                trans_projected: &self.trans_projected,
                gouraud: &self.gouraud,
                trans_gouraud: &self.trans_gouraud,
                textures,
                sky_lut: &self.sky_lut,
                sky_backdrop: use_sky_backdrop.then_some(self.sky_backdrop.as_slice()),
                lightmap: lm_view,
                fog,
                spec,
                flashlight,
                point_lights: PointLightsCtx {
                    lights: &self.point_lights_view,
                    inv_focal: 1.0 / focal,
                    cx: wf * 0.5,
                    cy: hf * 0.5,
                },
            },
            stats: &p2_stats,
        };

        let needs_strip_init =
            pass.pending_clear.is_some() || pass.pending_depth_clear || pass.was_clean_clear;
        let active_strips = if needs_strip_init {
            self.strip_bins.len()
        } else {
            self.strip_bins
                .iter()
                .zip(self.strip_trans_bins.iter())
                .filter(|(b, tb)| !b.is_empty() || !tb.is_empty())
                .count()
        };

        let min_mt_tris = if any_lit { MT_TRI_THRESHOLD } else { 32 };
        let active_threads = if self.num_threads <= 1
            || active_strips <= 2
            || (drawn < min_mt_tris && !needs_strip_init && active_strips < 6)
        {
            1
        } else {
            self.num_threads.min(active_strips)
        };

        if active_threads <= 1 || self.pool.is_none() {
            for (strip_idx, ((((color, inv_z), hiz), bin), trans_bin)) in self
                .color
                .chunks_mut(strip_px)
                .zip(self.inv_z.chunks_mut(strip_px))
                .zip(self.strip_hiz.iter_mut())
                .zip(self.strip_bins.iter())
                .zip(self.strip_trans_bins.iter())
                .enumerate()
            {
                let bin_slice = bin.as_slice();
                let trans_slice = trans_bin.as_slice();
                if !needs_strip_init && bin_slice.is_empty() && trans_slice.is_empty() {
                    continue;
                }
                let job = StripJob {
                    y0: strip_idx * STRIP_ROWS,
                    color,
                    inv_z,
                    hiz,
                    bin: bin_slice,
                    trans_bin: trans_slice,
                };
                process_strip(job, pass);
            }
        } else if let Some(pool) = self.pool.as_ref() {
            let mut slots: [Option<StripJob<'_>>; MAX_STRIP_SLOTS] =
                [const { None }; MAX_STRIP_SLOTS];
            let mut count = 0usize;
            for (strip_idx, ((((color, inv_z), hiz), bin), trans_bin)) in self
                .color
                .chunks_mut(strip_px)
                .zip(self.inv_z.chunks_mut(strip_px))
                .zip(self.strip_hiz.iter_mut())
                .zip(self.strip_bins.iter())
                .zip(self.strip_trans_bins.iter())
                .enumerate()
            {
                let bin_slice = bin.as_slice();
                let trans_slice = trans_bin.as_slice();
                if !needs_strip_init && bin_slice.is_empty() && trans_slice.is_empty() {
                    continue;
                }
                let job = StripJob {
                    y0: strip_idx * STRIP_ROWS,
                    color,
                    inv_z,
                    hiz,
                    bin: bin_slice,
                    trans_bin: trans_slice,
                };
                if count < slots.len() {
                    slots[count] = Some(job);
                    count += 1;
                } else {
                    process_strip(job, pass);
                }
            }
            let queue = Mutex::new(StripQueue {
                next: 0,
                count,
                slots,
            });
            let queue_ref = &queue;
            pool.in_place_scope(|s| {
                for _ in 1..active_threads {
                    s.spawn(move |_| {
                        drain_strip_queue(queue_ref, pass);
                    });
                }
                drain_strip_queue(queue_ref, pass);
            });
        }
        let t4 = Instant::now();

        if self.prof_enabled && drawn >= 200 {
            self.prof_frames += 1;
            self.prof_bvh_ns += (t1 - t0).as_nanos() as u64;
            self.prof_p1_ns += (t2 - t1).as_nanos() as u64;
            self.prof_bin_ns += (t3 - t2).as_nanos() as u64;
            self.prof_p2_ns += (t4 - t3).as_nanos() as u64;
            self.prof_cand += cand_count as u64;
            self.prof_drawn += drawn as u64;
            let bin_refs: usize = self.strip_bins.iter().map(Vec::len).sum();
            self.prof_bin_refs += bin_refs as u64;
            self.prof_hiz_cull += p2_stats.hiz_cull.load(Ordering::Relaxed);
            self.prof_hiz_recomp += p2_stats.hiz_recomp.load(Ordering::Relaxed);
            self.prof_span_full += p2_stats.span_full.load(Ordering::Relaxed);
            self.prof_span_part += p2_stats.span_part.load(Ordering::Relaxed);
            self.prof_span_skip += p2_stats.span_skip.load(Ordering::Relaxed);
            if self.prof_frames >= 60 {
                let n = f64::from(self.prof_frames);
                let nu = u64::from(self.prof_frames);
                let to_ms = 1.0 / (n * 1_000_000.0);
                let bvh_ms = self.prof_bvh_ns as f64 * to_ms;
                let p1_ms = self.prof_p1_ns as f64 * to_ms;
                let bin_ms = self.prof_bin_ns as f64 * to_ms;
                let p2_ms = self.prof_p2_ns as f64 * to_ms;
                eprintln!(
                    "[RAST-PROF] bvh {:5.2} | p1 {:5.2} | bin {:5.2} | p2 {:5.2} | tot {:5.2} ms | cand {:5} -> drawn {:5} | refs {:6} | thr {} | hiz c {:5} r {:5} | sp f {:5} p {:5} s {:5}",
                    bvh_ms,
                    p1_ms,
                    bin_ms,
                    p2_ms,
                    bvh_ms + p1_ms + bin_ms + p2_ms,
                    self.prof_cand / nu,
                    self.prof_drawn / nu,
                    self.prof_bin_refs / nu,
                    self.num_threads,
                    self.prof_hiz_cull / nu,
                    self.prof_hiz_recomp / nu,
                    self.prof_span_full / nu,
                    self.prof_span_part / nu,
                    self.prof_span_skip / nu,
                );
                self.prof_frames = 0;
                self.prof_bvh_ns = 0;
                self.prof_p1_ns = 0;
                self.prof_bin_ns = 0;
                self.prof_p2_ns = 0;
                self.prof_cand = 0;
                self.prof_drawn = 0;
                self.prof_bin_refs = 0;
                self.prof_hiz_cull = 0;
                self.prof_hiz_recomp = 0;
                self.prof_span_full = 0;
                self.prof_span_part = 0;
                self.prof_span_skip = 0;
            }
        }

        drawn
    }
}

#[derive(Clone, Copy)]
struct Phase1Ctx<'a> {
    cam: &'a Camera,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    cfg: &'a RenderConfig,
    textures: &'a [Texture],
    pvs_row: Option<&'a [u64]>,
    point_lights: &'a [PointLightSpec],
    tri_light_masks: Option<&'a [u32]>,
    pctx: ProjCtx,
    time_sec: f32,
    use_sky_backdrop: bool,
    active_sky_tex: Option<u16>,
    has_lightmap: bool,
    flashlight_enabled: bool,
    pl_count: usize,
}

#[inline]
fn for_each_slot_slice(
    ranges: &[(u32, u32)],
    mut skip: usize,
    mut take: usize,
    mut f: impl FnMut(usize, usize),
) {
    for &(s, e) in ranges {
        if take == 0 {
            break;
        }
        let len = (e - s) as usize;
        if skip >= len {
            skip -= len;
            continue;
        }
        let a = s as usize + skip;
        let n = (len - skip).min(take);
        f(a, a + n);
        skip = 0;
        take -= n;
    }
}

#[allow(clippy::too_many_arguments)]
fn process_cached_tri_into(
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
fn process_tri_into(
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

/// Fills the strip bins with triangle indices sorted by `key`. `sort_iz` is a sum of positive
/// reciprocals, so its raw bits order the same way as its value.
fn bin_in_depth_order<const EXACT_SORT: bool>(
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
        for (i, t) in tris.iter().enumerate() {
            let b0 = (t.min_y as usize / STRIP_ROWS) as u64;
            let b1 = (t.max_y as usize / STRIP_ROWS) as u64;
            let top16 = u64::from(key(t) >> 16);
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
        let mut counts = [0u32; 256];
        for &e in order.iter() {
            counts[((e >> 48) & 0xFF) as usize] += 1;
        }
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for i in 0..256 {
            offsets[i] = sum;
            sum += counts[i] as usize;
        }
        for &e in order.iter() {
            let b = ((e >> 48) & 0xFF) as usize;
            let dst = offsets[b];
            order_tmp[dst] = e;
            offsets[b] = dst + 1;
        }

        counts.fill(0);
        for &e in order_tmp.iter() {
            counts[(e >> 56) as usize] += 1;
        }
        sum = 0;
        for i in 0..256 {
            offsets[i] = sum;
            sum += counts[i] as usize;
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

#[inline(always)]
fn project_screen_geom(vp0: Vec3, vp1: Vec3, vp2: Vec3, ctx: &ProjCtx) -> Option<ScreenGeom> {
    let iz0 = 1.0 / vp0.z;
    let iz1 = 1.0 / vp1.z;
    let iz2 = 1.0 / vp2.z;

    let sx0 = ctx.cx + vp0.x * iz0 * ctx.focal;
    let sy0 = ctx.cy - vp0.y * iz0 * ctx.focal;
    let sx1 = ctx.cx + vp1.x * iz1 * ctx.focal;
    let sy1 = ctx.cy - vp1.y * iz1 * ctx.focal;
    let sx2 = ctx.cx + vp2.x * iz2 * ctx.focal;
    let sy2 = ctx.cy - vp2.y * iz2 * ctx.focal;

    let area = edge(sx0, sy0, sx1, sy1, sx2, sy2);
    if area <= 0.0 || area.is_nan() {
        return None;
    }

    let min_xf = sx0.min(sx1).min(sx2);
    let max_xf = sx0.max(sx1).max(sx2);
    let min_yf = sy0.min(sy1).min(sy2);
    let max_yf = sy0.max(sy1).max(sy2);

    if max_xf < 0.5 || min_xf > ctx.wf - 0.5 || max_yf < 0.5 || min_yf > ctx.hf - 0.5 {
        return None;
    }

    let min_x = (min_xf - 0.5).ceil().max(0.0) as usize;
    let max_x = ((max_xf - 0.5).floor() as usize).min(ctx.width - 1);
    let min_y = (min_yf - 0.5).ceil().max(0.0) as usize;
    let max_y = ((max_yf - 0.5).floor() as usize).min(ctx.height - 1);
    if min_x > max_x || min_y > max_y {
        return None;
    }

    Some(ScreenGeom {
        iz0,
        iz1,
        iz2,
        sx0,
        sy0,
        sx1,
        sy1,
        sx2,
        sy2,
        area,
        min_xf,
        max_xf,
        min_yf,
        max_yf,
        min_x,
        max_x,
        min_y,
        max_y,
    })
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn finish_project_tri(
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

fn project_tri(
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

fn avg_rows_color(tex: &Texture, y_start: usize, y_end: usize) -> u32 {
    let mut r_sum = 0u64;
    let mut g_sum = 0u64;
    let mut b_sum = 0u64;
    let mut count = 0u64;
    for y in y_start..y_end {
        let off = y * tex.width;
        for &c in &tex.pixels[off..off + tex.width] {
            r_sum += ((c >> 16) & 0xFF) as u64;
            g_sum += ((c >> 8) & 0xFF) as u64;
            b_sum += (c & 0xFF) as u64;
            count += 1;
        }
    }
    if count == 0 {
        return 0;
    }
    let half = count / 2;
    (((r_sum + half) / count) as u32) << 16
        | (((g_sum + half) / count) as u32) << 8
        | (((b_sum + half) / count) as u32)
}

fn build_sky_lut(lut: &mut SkyLut, sky_tex_id: u16, tex: &Texture, cam: &Camera, ctx: &ProjCtx) {
    lut.tex_id = sky_tex_id;
    lut.u_cols.clear();
    lut.u_cols.reserve(ctx.width);
    lut.v_rows.clear();
    lut.v_rows.reserve(ctx.height);

    let inv_focal = 1.0 / ctx.focal;
    let tw = tex.width as i32;

    // Classic Doom maps 1024 sky texels to 360 deg (4x wrap for 256-wide, 2x for 512, 1x for 1024).
    let u_scale = 1024.0 / std::f32::consts::TAU;
    for x in 0..ctx.width {
        let angle_x = cam.yaw + ((x as f32 + 0.5 - ctx.cx) * inv_focal).atan();
        let u = (angle_x * u_scale).floor() as i32;
        lut.u_cols.push(u.rem_euclid(tw) as usize);
    }

    // Horizon at ~100/128 of texture height with classic 4:3 aspect (~136 texels/rad).
    // Fade the top/bottom edges into their average cap color so mouselook never stretches row 0.
    let th_f = tex.height as f32;
    let horizon_v = th_f * (100.0 / 128.0);
    let v_scale = th_f * (136.0 / 128.0);
    let max_v = tex.height - 1;
    let max_v_i = max_v as i32;
    let max_v_f = max_v as f32;

    let cap_rows = (tex.height / 32).clamp(1, 4).min(tex.height);
    let top_cap = avg_rows_color(tex, 0, cap_rows);
    let bot_cap = avg_rows_color(tex, tex.height - cap_rows, tex.height);
    let top_fade = (th_f * 0.22).max(1.0);
    let bot_fade = (th_f * 0.08).max(1.0);

    for y in 0..ctx.height {
        let elev = cam.pitch + ((ctx.cy - (y as f32 + 0.5)) * inv_focal).atan();
        let v_f = horizon_v - elev * v_scale;
        let row = if v_f <= 0.0 {
            SkyRow {
                tex_y: 0,
                cap_color: top_cap,
                fade256: 256,
            }
        } else if v_f < top_fade {
            let t = 1.0 - v_f / top_fade;
            let smooth = t * t * (3.0 - 2.0 * t);
            SkyRow {
                tex_y: (v_f.floor() as i32).clamp(0, max_v_i) as usize,
                cap_color: top_cap,
                fade256: (smooth * 256.0).round().clamp(0.0, 256.0) as u32,
            }
        } else if v_f >= max_v_f {
            SkyRow {
                tex_y: max_v,
                cap_color: bot_cap,
                fade256: 256,
            }
        } else if v_f > max_v_f - bot_fade {
            let t = 1.0 - (max_v_f - v_f) / bot_fade;
            let smooth = t * t * (3.0 - 2.0 * t);
            SkyRow {
                tex_y: (v_f.floor() as i32).clamp(0, max_v_i) as usize,
                cap_color: bot_cap,
                fade256: (smooth * 256.0).round().clamp(0.0, 256.0) as u32,
            }
        } else {
            SkyRow {
                tex_y: (v_f.floor() as i32).clamp(0, max_v_i) as usize,
                cap_color: 0,
                fade256: 0,
            }
        };
        lut.v_rows.push(row);
    }
}

#[inline(always)]
fn scanline_x_range(
    tri: &ProjectedTri,
    e0_row: f32,
    e1_row: f32,
    e2_row: f32,
) -> Option<(usize, usize)> {
    let mut t_min = 0.0_f32;
    let mut t_max = (tri.max_x - tri.min_x) as f32;

    for (e, inv_dx) in [
        (e0_row, tri.inv_dx0),
        (e1_row, tri.inv_dx1),
        (e2_row, tri.inv_dx2),
    ] {
        if inv_dx > 0.0 {
            let t = -e * inv_dx;
            if t > t_min {
                t_min = t;
            }
        } else if inv_dx < 0.0 {
            let t = -e * inv_dx;
            if t < t_max {
                t_max = t;
            }
        } else if e < 0.0 {
            return None;
        }
    }

    if t_min > t_max {
        return None;
    }
    let x0_i = t_min as usize;
    let x0 = x0_i + ((t_min > x0_i as f32) as usize);
    let x1 = t_max as usize;
    let base_x = tri.min_x as usize;
    (x0 <= x1).then_some((base_x + x0, base_x + x1))
}

fn rasterize_band<const USE_HIZ: bool>(
    band: &mut Band<'_>,
    tri_indices: &[u32],
    ctx: RasterCtx<'_>,
) {
    let band_rows = band.color.len() / band.width;
    if band_rows == 0 {
        return;
    }
    let band_y0 = band.y0;
    let band_y1 = band_y0 + band_rows - 1;

    for &tri_idx in tri_indices {
        let ti = tri_idx as usize;
        let (y0, y1) = if USE_HIZ {
            let b = ctx.projected_bounds[ti];
            let y0 = (b.min_y as usize).max(band_y0);
            let y1 = (b.max_y as usize).min(band_y1);
            if band.hiz.is_occluded(
                band.inv_z,
                band.width,
                band_rows,
                b.min_x as usize,
                b.max_x as usize,
                y0 - band_y0,
                y1 - band_y0,
                b.max_iz,
            ) {
                band.stats.hiz_cull += 1;
                continue;
            }
            (y0, y1)
        } else {
            let tri = &ctx.projected[ti];
            (
                (tri.min_y as usize).max(band_y0),
                (tri.max_y as usize).min(band_y1),
            )
        };
        let tri = &ctx.projected[ti];
        let g = if tri.use_gouraud {
            &ctx.gouraud[tri.gouraud_idx as usize]
        } else {
            &GouraudGrads::ZERO
        };

        if tri.tex_id == SKY_TEX {
            if let Some(backdrop) = ctx.sky_backdrop {
                scan_sky_backdrop(band, y0, y1, tri, backdrop);
            } else {
                let tex = &ctx.textures[ctx.sky_lut.tex_id as usize];
                scan_sky(band, y0, y1, tri, tex, ctx.sky_lut);
            }
        } else if tri.tex_id != NO_TEX {
            let tex = &ctx.textures[tri.tex_id as usize];
            if tri.blend == BlendMode::Masked {
                scan_textured_masked(
                    band,
                    y0,
                    y1,
                    tri,
                    g,
                    tex,
                    ctx.lightmap,
                    ctx.fog,
                    ctx.spec,
                    ctx.flashlight,
                    ctx.point_lights,
                );
            } else if tri.use_lightmap {
                dispatch_textured::<true>(band, y0, y1, tri, g, tex, ctx);
            } else {
                dispatch_textured::<false>(band, y0, y1, tri, g, tex, ctx);
            }
        } else if tri.use_lightmap {
            dispatch_solid_lm(band, y0, y1, tri, g, ctx);
        } else {
            macro_rules! call_solid {
                ($f:literal, $g:literal, $s:literal) => {
                    scan_solid::<$f, $g, $s>(
                        band,
                        y0,
                        y1,
                        tri,
                        g,
                        ctx.fog,
                        ctx.spec,
                        ctx.flashlight,
                        ctx.point_lights,
                    )
                };
            }
            match (tri.need_fog, tri.use_gouraud, tri.use_specular) {
                (true, true, true) => call_solid!(true, true, true),
                (false, true, true) => call_solid!(false, true, true),
                (true, false, true) => call_solid!(true, false, true),
                (false, false, true) => call_solid!(false, false, true),
                (true, true, false) => call_solid!(true, true, false),
                (false, true, false) => call_solid!(false, true, false),
                (true, false, false) => call_solid!(true, false, false),
                (false, false, false) => call_solid!(false, false, false),
            }
        }
    }
}

fn rasterize_translucent_band<const USE_HIZ: bool>(
    band: &mut Band<'_>,
    tri_indices: &[u32],
    ctx: RasterCtx<'_>,
) {
    let band_rows = band.color.len() / band.width;
    if band_rows == 0 {
        return;
    }
    let band_y0 = band.y0;
    let band_y1 = band_y0 + band_rows - 1;

    for &tri_idx in tri_indices {
        let tri = &ctx.trans_projected[tri_idx as usize];
        let y0 = (tri.min_y as usize).max(band_y0);
        let y1 = (tri.max_y as usize).min(band_y1);

        if USE_HIZ
            && band.hiz.is_occluded(
                band.inv_z,
                band.width,
                band_rows,
                tri.min_x as usize,
                tri.max_x as usize,
                y0 - band_y0,
                y1 - band_y0,
                tri.max_iz,
            )
        {
            continue;
        }

        let g = if tri.use_gouraud {
            &ctx.trans_gouraud[tri.gouraud_idx as usize]
        } else {
            &GouraudGrads::ZERO
        };
        let tex = (tri.tex_id != NO_TEX).then(|| &ctx.textures[tri.tex_id as usize]);
        scan_translucent(
            band,
            y0,
            y1,
            tri,
            g,
            tex,
            ctx.lightmap,
            ctx.fog,
            ctx.spec,
            ctx.flashlight,
            ctx.point_lights,
        );
    }
}

#[inline(always)]
fn dispatch_textured<const LIGHTMAP: bool>(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    tex: &Texture,
    ctx: RasterCtx<'_>,
) {
    macro_rules! call {
        ($p:literal, $f:literal, $g:literal, $s:literal) => {
            scan_textured::<$p, $f, $g, $s, LIGHTMAP>(
                band,
                y0,
                y1,
                tri,
                g,
                tex,
                ctx.lightmap,
                ctx.fog,
                ctx.spec,
                ctx.flashlight,
                ctx.point_lights,
            )
        };
    }
    match (
        tex.pow2.is_some(),
        tri.need_fog,
        tri.use_gouraud,
        tri.use_specular,
    ) {
        (true, true, true, true) => call!(true, true, true, true),
        (true, false, true, true) => call!(true, false, true, true),
        (false, true, true, true) => call!(false, true, true, true),
        (false, false, true, true) => call!(false, false, true, true),
        (true, true, false, true) => call!(true, true, false, true),
        (true, false, false, true) => call!(true, false, false, true),
        (false, true, false, true) => call!(false, true, false, true),
        (false, false, false, true) => call!(false, false, false, true),
        (true, true, true, false) => call!(true, true, true, false),
        (true, false, true, false) => call!(true, false, true, false),
        (false, true, true, false) => call!(false, true, true, false),
        (false, false, true, false) => call!(false, false, true, false),
        (true, true, false, false) => call!(true, true, false, false),
        (true, false, false, false) => call!(true, false, false, false),
        (false, true, false, false) => call!(false, true, false, false),
        (false, false, false, false) => call!(false, false, false, false),
    }
}

#[inline(always)]
fn dispatch_solid_lm(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    ctx: RasterCtx<'_>,
) {
    let lm = ctx.lightmap.unwrap();
    macro_rules! call {
        ($f:literal, $g:literal, $s:literal) => {
            scan_solid_lm::<$f, $g, $s>(band, y0, y1, tri, g, lm, ctx.fog, ctx.spec, ctx.flashlight)
        };
    }
    match (tri.need_fog, tri.use_gouraud, tri.use_specular) {
        (true, true, true) => call!(true, true, true),
        (false, true, true) => call!(false, true, true),
        (true, false, true) => call!(true, false, true),
        (false, false, true) => call!(false, false, true),
        (true, true, false) => call!(true, true, false),
        (false, true, false) => call!(false, true, false),
        (true, false, false) => call!(true, false, false),
        (false, false, false) => call!(false, false, false),
    }
}

/// Computes the exact covered horizontal pixel range `[x_start, x_end]` for one scanline
/// by intersecting the three linear half-spaces `e_i + dx_i * t >= 0`.
#[inline(always)]
fn make_scanline_light_stepper(
    tri: &ProjectedTri,
    g: &GouraudGrads,
    dy: f32,
    x_start: usize,
    x_end: usize,
) -> LightStepper16 {
    let off0 = (x_start - tri.min_x as usize) as f32;
    let off1 = (x_end - tri.min_x as usize) as f32;
    let r_row = g.r_base + g.dr_dy * dy;
    let g_row = g.g_base + g.dg_dy * dy;
    let b_row = g.b_base + g.db_dy * dy;

    let start = RgbLightFp16 {
        r: ((r_row + g.dr_dx * off0).clamp(0.0, 256.0) * 65536.0) as i32,
        g: ((g_row + g.dg_dx * off0).clamp(0.0, 256.0) * 65536.0) as i32,
        b: ((b_row + g.db_dx * off0).clamp(0.0, 256.0) * 65536.0) as i32,
    };
    let end = RgbLightFp16 {
        r: ((r_row + g.dr_dx * off1).clamp(0.0, 256.0) * 65536.0) as i32,
        g: ((g_row + g.dg_dx * off1).clamp(0.0, 256.0) * 65536.0) as i32,
        b: ((b_row + g.db_dx * off1).clamp(0.0, 256.0) * 65536.0) as i32,
    };
    LightStepper16::new(start, end, (x_end - x_start) as i32)
}

fn scan_sky_backdrop(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    backdrop: &[u32],
) {
    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let iz_row = tri.iz_base + tri.diz_dy * dy;
            let local_row = (y - band.y0) * band.width;
            let full_row = y * band.width;
            let inv_z_slice = &mut band.inv_z[local_row + x_start..=local_row + x_end];
            let color_slice = &mut band.color[local_row + x_start..=local_row + x_end];
            let bg_slice = &backdrop[full_row + x_start..=full_row + x_end];
            let mut iz = iz_row + tri.diz_dx * ((x_start - tri.min_x as usize) as f32);
            let mut wrote = false;
            for ((iz_cell, col_cell), &bg) in inv_z_slice
                .iter_mut()
                .zip(color_slice.iter_mut())
                .zip(bg_slice.iter())
            {
                if iz > *iz_cell {
                    *iz_cell = iz;
                    *col_cell = bg;
                    wrote = true;
                }
                iz += tri.diz_dx;
            }
            if wrote {
                band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
            }
        }
    }
}

fn scan_sky(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    tex: &Texture,
    sky_lut: &SkyLut,
) {
    let tw = tex.width;
    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let iz_row = tri.iz_base + tri.diz_dy * dy;
            let local_row = (y - band.y0) * band.width;
            let inv_z_slice = &mut band.inv_z[local_row + x_start..=local_row + x_end];
            let color_slice = &mut band.color[local_row + x_start..=local_row + x_end];
            let sky_row = sky_lut.v_rows[y];
            let mut iz = iz_row + tri.diz_dx * ((x_start - tri.min_x as usize) as f32);
            let mut wrote = false;

            if sky_row.fade256 >= 256 {
                let cap = sky_row.cap_color;
                for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
                    if iz > *iz_cell {
                        *iz_cell = iz;
                        *col_cell = cap;
                        wrote = true;
                    }
                    iz += tri.diz_dx;
                }
            } else {
                let u_slice = &sky_lut.u_cols[x_start..=x_end];
                let row_off = sky_row.tex_y * tw;
                let row_pixels = &tex.pixels[row_off..row_off + tw];
                if sky_row.fade256 == 0 {
                    for ((iz_cell, col_cell), &tx) in inv_z_slice
                        .iter_mut()
                        .zip(color_slice.iter_mut())
                        .zip(u_slice.iter())
                    {
                        if iz > *iz_cell {
                            *iz_cell = iz;
                            *col_cell = row_pixels[tx];
                            wrote = true;
                        }
                        iz += tri.diz_dx;
                    }
                } else {
                    let cap = sky_row.cap_color;
                    let fade = sky_row.fade256;
                    for ((iz_cell, col_cell), &tx) in inv_z_slice
                        .iter_mut()
                        .zip(color_slice.iter_mut())
                        .zip(u_slice.iter())
                    {
                        if iz > *iz_cell {
                            *iz_cell = iz;
                            *col_cell = lerp_packed(row_pixels[tx], cap, fade);
                            wrote = true;
                        }
                        iz += tri.diz_dx;
                    }
                }
            }
            if wrote {
                band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_solid<const FOG: bool, const GOURAUD: bool, const SPEC: bool>(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) {
    let solid_packed = tri.solid_packed;
    let use_fl = tri.use_flashlight || tri.pl_mask != 0;

    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let mut light_step = if GOURAUD {
                make_scanline_light_stepper(tri, g, dy, x_start, x_end)
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };
            let iz_row = tri.iz_base + tri.diz_dy * dy;
            let local_row = (y - band.y0) * band.width;
            let inv_z_slice = &mut band.inv_z[local_row + x_start..=local_row + x_end];
            let color_slice = &mut band.color[local_row + x_start..=local_row + x_end];
            let mut iz = iz_row + tri.diz_dx * ((x_start - tri.min_x as usize) as f32);
            let mut wrote = false;
            let py = y as f32 + 0.5;
            let mut spec0 = if SPEC {
                eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
            } else {
                0.0
            };
            let mut spec_fp = 0i32;
            let mut dspec_fp = 0i32;
            let mut spec_rem = 0usize;
            let mut fl_rgb0 = if use_fl {
                let z0 = 1.0 / iz.max(1e-7);
                eval_span_dynamic_lights(
                    x_start as f32 + 0.5,
                    py,
                    z0,
                    tri.nv,
                    tri.use_flashlight,
                    tri.pl_mask,
                    fl,
                    pls,
                )
            } else {
                (0, 0, 0)
            };
            let mut fl_step = LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0);
            let mut fl_rem = 0usize;
            let total_end = x_end + 1;
            let mut px_x = x_start;

            for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
                if SPEC && spec_rem == 0 {
                    let remaining = total_end - px_x;
                    let chunk = remaining.min(SPAN_SIZE);
                    let (dspec, next_s) = if remaining > SPAN_SIZE {
                        let s1 =
                            eval_blinn_phong((px_x + SPAN_SIZE) as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) * INV_SPAN_SIZE, s1)
                    } else if chunk > 1 {
                        let s1 =
                            eval_blinn_phong((px_x + chunk - 1) as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) / ((chunk - 1) as f32), s1)
                    } else {
                        (0.0, spec0)
                    };
                    spec_fp = (spec0 * 65536.0) as i32;
                    dspec_fp = (dspec * 65536.0) as i32;
                    spec0 = next_s;
                    spec_rem = chunk;
                }
                if use_fl && fl_rem == 0 {
                    let remaining = total_end - px_x;
                    let chunk = remaining.min(SPAN_SIZE);
                    let (fl_rgb1, span_steps) = if remaining > SPAN_SIZE {
                        let z1 = 1.0 / (iz + tri.diz_dx * (SPAN_SIZE as f32)).max(1e-7);
                        let rgb1 = eval_span_dynamic_lights(
                            (px_x + SPAN_SIZE) as f32 + 0.5,
                            py,
                            z1,
                            tri.nv,
                            tri.use_flashlight,
                            tri.pl_mask,
                            fl,
                            pls,
                        );
                        (rgb1, SPAN_SIZE as i32)
                    } else if chunk > 1 {
                        let steps = (chunk - 1) as f32;
                        let z1 = 1.0 / (iz + tri.diz_dx * steps).max(1e-7);
                        let rgb1 = eval_span_dynamic_lights(
                            (px_x + chunk - 1) as f32 + 0.5,
                            py,
                            z1,
                            tri.nv,
                            tri.use_flashlight,
                            tri.pl_mask,
                            fl,
                            pls,
                        );
                        (rgb1, (chunk - 1) as i32)
                    } else {
                        (fl_rgb0, 0)
                    };
                    fl_step = LightStepper16::new(
                        RgbLightFp16 {
                            r: (fl_rgb0.0 as i32) << 16,
                            g: (fl_rgb0.1 as i32) << 16,
                            b: (fl_rgb0.2 as i32) << 16,
                        },
                        RgbLightFp16 {
                            r: (fl_rgb1.0 as i32) << 16,
                            g: (fl_rgb1.1 as i32) << 16,
                            b: (fl_rgb1.2 as i32) << 16,
                        },
                        span_steps,
                    );
                    fl_rgb0 = fl_rgb1;
                    fl_rem = chunk;
                }
                let (lr, lg, lb) = if GOURAUD {
                    light_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                let (mr, mg, mb) = if use_fl {
                    fl_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                if iz > *iz_cell {
                    *iz_cell = iz;
                    wrote = true;
                    let base = if GOURAUD || use_fl {
                        let (fr, fg, fb) = if GOURAUD {
                            if use_fl {
                                ((lr + mr).min(256), (lg + mg).min(256), (lb + mb).min(256))
                            } else {
                                (lr, lg, lb)
                            }
                        } else {
                            (mr, mg, mb)
                        };
                        let m = modulate_xrgb8888(solid_packed, fr, fg, fb);
                        if SPEC {
                            let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                            add_specular_packed(m, s256, fr, fg, fb)
                        } else {
                            m
                        }
                    } else if SPEC {
                        let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                        add_specular_packed(solid_packed, s256, 256, 256, 256)
                    } else {
                        solid_packed
                    };
                    *col_cell = if FOG {
                        if iz >= fog.iz_near {
                            base
                        } else if iz <= fog.iz_far {
                            fog.packed
                        } else {
                            let t256 = ((fog.iz_near - iz) * fog.inv_iz_span) as u32;
                            lerp_packed(base, fog.packed, t256.min(256))
                        }
                    } else {
                        base
                    };
                }
                iz += tri.diz_dx;
                if SPEC {
                    spec_fp = spec_fp.wrapping_add(dspec_fp);
                    spec_rem -= 1;
                }
                if use_fl {
                    fl_rem -= 1;
                }
                if SPEC || use_fl {
                    px_x += 1;
                }
            }
            if wrote {
                band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_solid_lm<const FOG: bool, const GOURAUD: bool, const SPEC: bool>(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    lm: LightmapView<'_>,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
) {
    let solid_packed = tri.solid_packed;
    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let mut light_step = if GOURAUD {
                make_scanline_light_stepper(tri, g, dy, x_start, x_end)
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };
            let local_row = (y - band.y0) * band.width;
            let off = (x_start - tri.min_x as usize) as f32;
            let mut iz = tri.iz_base + tri.diz_dy * dy + tri.diz_dx * off;
            let mut lmuz = tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off;
            let mut lmvz = tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off;
            let z0 = 1.0 / iz.max(1e-7);
            let py = y as f32 + 0.5;
            let base_rgb0 = sample_lightmap_bilinear(
                lm,
                fast_floor_i64(lmuz * z0 * 65536.0),
                fast_floor_i64(lmvz * z0 * 65536.0),
            );
            let mut lm_rgb0 = if tri.use_flashlight {
                add_rgb256(
                    base_rgb0,
                    eval_flashlight_view(x_start as f32 + 0.5, py, z0, tri.nv, fl),
                )
            } else {
                base_rgb0
            };
            let mut spec0 = if SPEC {
                eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
            } else {
                0.0
            };

            let mut x = x_start;
            let total_end = x_end + 1;
            let mut wrote = false;
            while x < total_end {
                let remaining = total_end - x;
                let chunk = remaining.min(SPAN_SIZE);
                let end_x = x + chunk;
                let mut next_lm = None;
                let (lm_rgb1, span_steps) = if remaining > SPAN_SIZE {
                    let iz_n = iz + tri.diz_dx * (SPAN_SIZE as f32);
                    let lmuz_n = lmuz + tri.dlmuz_dx * (SPAN_SIZE as f32);
                    let lmvz_n = lmvz + tri.dlmvz_dx * (SPAN_SIZE as f32);
                    let z1 = 1.0 / iz_n.max(1e-7);
                    let base1 = sample_lightmap_bilinear(
                        lm,
                        fast_floor_i64(lmuz_n * z1 * 65536.0),
                        fast_floor_i64(lmvz_n * z1 * 65536.0),
                    );
                    let rgb1 = if tri.use_flashlight {
                        add_rgb256(
                            base1,
                            eval_flashlight_view(end_x as f32 + 0.5, py, z1, tri.nv, fl),
                        )
                    } else {
                        base1
                    };
                    next_lm = Some((iz_n, lmuz_n, lmvz_n, rgb1));
                    (rgb1, SPAN_SIZE as i32)
                } else if chunk > 1 {
                    let steps = (chunk - 1) as f32;
                    let z1 = 1.0 / (iz + tri.diz_dx * steps).max(1e-7);
                    let lmu1 = (lmuz + tri.dlmuz_dx * steps) * z1;
                    let lmv1 = (lmvz + tri.dlmvz_dx * steps) * z1;
                    let base1 = sample_lightmap_bilinear(
                        lm,
                        fast_floor_i64(lmu1 * 65536.0),
                        fast_floor_i64(lmv1 * 65536.0),
                    );
                    let rgb1 = if tri.use_flashlight {
                        add_rgb256(
                            base1,
                            eval_flashlight_view((end_x - 1) as f32 + 0.5, py, z1, tri.nv, fl),
                        )
                    } else {
                        base1
                    };
                    (rgb1, (chunk - 1) as i32)
                } else {
                    (lm_rgb0, 0)
                };
                let mut lm_step = LightStepper16::new(
                    RgbLightFp16 {
                        r: (lm_rgb0.0 as i32) << 16,
                        g: (lm_rgb0.1 as i32) << 16,
                        b: (lm_rgb0.2 as i32) << 16,
                    },
                    RgbLightFp16 {
                        r: (lm_rgb1.0 as i32) << 16,
                        g: (lm_rgb1.1 as i32) << 16,
                        b: (lm_rgb1.2 as i32) << 16,
                    },
                    span_steps,
                );
                let (mut spec_fp, dspec_fp, next_spec) = if SPEC {
                    let (dspec, next_s) = if remaining > SPAN_SIZE {
                        let s1 = eval_blinn_phong(end_x as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) * INV_SPAN_SIZE, Some(s1))
                    } else if chunk > 1 {
                        let s1 = eval_blinn_phong((end_x - 1) as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) / ((chunk - 1) as f32), None)
                    } else {
                        (0.0, None)
                    };
                    ((spec0 * 65536.0) as i32, (dspec * 65536.0) as i32, next_s)
                } else {
                    (0, 0, None)
                };

                let inv_z_slice = &mut band.inv_z[local_row + x..local_row + end_x];
                let color_slice = &mut band.color[local_row + x..local_row + end_x];
                let mut cur_iz = iz;

                for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
                    let (lr, lg, lb) = if GOURAUD {
                        light_step.next_rgb()
                    } else {
                        (0, 0, 0)
                    };
                    let (mr, mg, mb) = lm_step.next_rgb();
                    if cur_iz > *iz_cell {
                        *iz_cell = cur_iz;
                        wrote = true;
                        if FOG && cur_iz <= fog.iz_far {
                            *col_cell = fog.packed;
                        } else {
                            let (fr, fg, fb) = if GOURAUD {
                                ((mr + lr).min(256), (mg + lg).min(256), (mb + lb).min(256))
                            } else {
                                (mr, mg, mb)
                            };
                            let m = modulate_xrgb8888(solid_packed, fr, fg, fb);
                            let lit = if SPEC {
                                let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                add_specular_packed(m, s256, fr, fg, fb)
                            } else {
                                m
                            };
                            *col_cell = if FOG && cur_iz < fog.iz_near {
                                let t256 = ((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32;
                                lerp_packed(lit, fog.packed, t256.min(256))
                            } else {
                                lit
                            };
                        }
                    }
                    cur_iz += tri.diz_dx;
                    if SPEC {
                        spec_fp = spec_fp.wrapping_add(dspec_fp);
                    }
                }
                if let Some((iz_n, lmuz_n, lmvz_n, rgb1)) = next_lm {
                    iz = iz_n;
                    lmuz = lmuz_n;
                    lmvz = lmvz_n;
                    lm_rgb0 = rgb1;
                }
                if let Some(s1) = next_spec {
                    spec0 = s1;
                }
                x = end_x;
            }
            if wrote {
                band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_textured<
    const POW2: bool,
    const FOG: bool,
    const GOURAUD: bool,
    const SPEC: bool,
    const LIGHTMAP: bool,
>(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    tex: &Texture,
    lm: Option<LightmapView<'_>>,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) {
    let shade256 = u32::from(tri.shade256);
    let has_dyn_span = tri.use_flashlight || tri.pl_mask != 0;
    let use_span_fl = LIGHTMAP || has_dyn_span;
    let per_px_gouraud = GOURAUD && !LIGHTMAP;
    let fold_gouraud = GOURAUD && LIGHTMAP;
    let tw = tex.width;
    let tw_i32 = tex.width as i32;
    let th_i32 = tex.height as i32;

    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        if let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) {
            let local_row = (y - band.y0) * band.width;
            let off = (x_start - tri.min_x as usize) as f32;
            let mut iz = tri.iz_base + tri.diz_dy * dy + tri.diz_dx * off;

            if x_start == x_end {
                let px_idx = local_row + x_start;
                if iz > band.inv_z[px_idx] {
                    band.inv_z[px_idx] = iz;
                    if FOG && iz <= fog.iz_far {
                        band.color[px_idx] = fog.packed;
                    } else {
                        let z0 = 1.0 / iz.max(1e-7);
                        let u0 = (tri.uz_base + tri.duz_dy * dy + tri.duz_dx * off) * z0;
                        let v0 = (tri.vz_base + tri.dvz_dy * dy + tri.dvz_dx * off) * z0;
                        let texel = if POW2 {
                            let du_dy = (tri.duz_dy - u0 * tri.diz_dy) * z0;
                            let dv_dy = (tri.dvz_dy - v0 * tri.diz_dy) * z0;
                            let rho2 = du_dy * du_dy + dv_dy * dv_dy;
                            let (pixels, w_mask, h_mask, w_shift, actual_mip) =
                                tex.pow2_mip(mip_from_rho2(rho2));
                            let px_mask = pixels.len().wrapping_sub(1);
                            assert!(pixels.len().is_power_of_two());
                            let uv_shift = 16 + actual_mip;
                            let tx = ((fast_floor_i64(u0 * 65536.0) >> uv_shift) as usize) & w_mask;
                            let ty = ((fast_floor_i64(v0 * 65536.0) >> uv_shift) as usize) & h_mask;
                            pixels[((ty << w_shift) | tx) & px_mask]
                        } else {
                            let tx = ((fast_floor_i64(u0 * 65536.0) >> 16) as i32)
                                .rem_euclid(tw_i32) as usize;
                            let ty = ((fast_floor_i64(v0 * 65536.0) >> 16) as i32)
                                .rem_euclid(th_i32) as usize;
                            tex.pixels[ty * tw + tx]
                        };
                        let py = y as f32 + 0.5;
                        let lit = if use_span_fl || GOURAUD {
                            let mut base = if LIGHTMAP {
                                let lmuz = tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off;
                                let lmvz = tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off;
                                sample_lightmap_bilinear(
                                    lm.unwrap(),
                                    fast_floor_nonneg_i64(lmuz * z0 * 65536.0),
                                    fast_floor_nonneg_i64(lmvz * z0 * 65536.0),
                                )
                            } else {
                                (0, 0, 0)
                            };
                            if GOURAUD {
                                let gr = (((g.r_base + g.dr_dy * dy + g.dr_dx * off)
                                    .clamp(0.0, 256.0)
                                    * 65536.0) as i32
                                    >> 16) as u32;
                                let gg = (((g.g_base + g.dg_dy * dy + g.dg_dx * off)
                                    .clamp(0.0, 256.0)
                                    * 65536.0) as i32
                                    >> 16) as u32;
                                let gb = (((g.b_base + g.db_dy * dy + g.db_dx * off)
                                    .clamp(0.0, 256.0)
                                    * 65536.0) as i32
                                    >> 16) as u32;
                                base = add_rgb256(base, (gr, gg, gb));
                            }
                            let (fr, fg, fb) = if has_dyn_span {
                                add_rgb256(
                                    base,
                                    eval_span_dynamic_lights(
                                        x_start as f32 + 0.5,
                                        py,
                                        z0,
                                        tri.nv,
                                        tri.use_flashlight,
                                        tri.pl_mask,
                                        fl,
                                        pls,
                                    ),
                                )
                            } else {
                                base
                            };
                            let m = modulate_xrgb8888(texel, fr, fg, fb);
                            if SPEC {
                                let s256 =
                                    ((eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
                                        * 65536.0) as i32
                                        >> 16)
                                        .clamp(0, 256) as u32;
                                add_specular_packed(m, s256, fr, fg, fb)
                            } else {
                                m
                            }
                        } else {
                            let m = scale_packed(texel, shade256);
                            if SPEC {
                                let s256 =
                                    ((eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
                                        * 65536.0) as i32
                                        >> 16)
                                        .clamp(0, 256) as u32;
                                add_specular_packed(m, s256, shade256, shade256, shade256)
                            } else {
                                m
                            }
                        };
                        band.color[px_idx] = if FOG && iz < fog.iz_near {
                            let t256 = ((fog.iz_near - iz) * fog.inv_iz_span) as u32;
                            lerp_packed(lit, fog.packed, t256.min(256))
                        } else {
                            lit
                        };
                    }
                    band.hiz.mark_row_dirty(y - band.y0, x_start, x_start);
                }
                continue;
            }

            let mut light_step = if per_px_gouraud {
                make_scanline_light_stepper(tri, g, dy, x_start, x_end)
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };
            let (r_row, g_row, b_row) = if fold_gouraud {
                (
                    g.r_base + g.dr_dy * dy,
                    g.g_base + g.dg_dy * dy,
                    g.b_base + g.db_dy * dy,
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            let mut uz = tri.uz_base + tri.duz_dy * dy + tri.duz_dx * off;
            let mut vz = tri.vz_base + tri.dvz_dy * dy + tri.dvz_dx * off;
            let mut lmuz = if LIGHTMAP {
                tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off
            } else {
                0.0
            };
            let mut lmvz = if LIGHTMAP {
                tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off
            } else {
                0.0
            };
            let py = y as f32 + 0.5;

            let mut z0 = 0.0f32;
            let mut u0 = 0.0f32;
            let mut v0 = 0.0f32;
            let mut lm_rgb0 = (0u32, 0u32, 0u32);
            let mut spec0 = 0.0f32;
            let mut start_valid = false;

            let mut x = x_start;
            let total_end = x_end + 1;
            let mut dirty_x0 = usize::MAX;
            let mut dirty_x1 = 0usize;
            while x < total_end {
                let remaining = total_end - x;
                let chunk = remaining.min(SPAN_SIZE);
                let end_x = x + chunk;

                let mut iz_arr = [0.0f32; SPAN_SIZE];
                let mut full_z_pass = false;
                if POW2 && chunk == SPAN_SIZE {
                    let inv_z_16: &mut [f32; SPAN_SIZE] = (&mut band.inv_z
                        [local_row + x..local_row + end_x])
                        .try_into()
                        .unwrap();
                    let mut pass_count = 0u32;
                    for i in 0..SPAN_SIZE {
                        let z = iz + tri.diz_dx * (i as f32);
                        iz_arr[i] = z;
                        pass_count += u32::from(z > inv_z_16[i]);
                    }
                    if pass_count == 0 {
                        band.stats.span_skip += 1;
                        if per_px_gouraud {
                            light_step.advance(SPAN_SIZE as i32);
                        }
                        if remaining > SPAN_SIZE {
                            let step_n = SPAN_SIZE as f32;
                            iz += tri.diz_dx * step_n;
                            uz += tri.duz_dx * step_n;
                            vz += tri.dvz_dx * step_n;
                            if LIGHTMAP {
                                lmuz += tri.dlmuz_dx * step_n;
                                lmvz += tri.dlmvz_dx * step_n;
                            }
                            start_valid = false;
                        }
                        x = end_x;
                        continue;
                    }
                    if pass_count == SPAN_SIZE as u32 {
                        if FOG && iz_arr[0].max(iz_arr[SPAN_SIZE - 1]) <= fog.iz_far {
                            inv_z_16.copy_from_slice(&iz_arr);
                            band.color[local_row + x..local_row + end_x].fill(fog.packed);
                            dirty_x0 = dirty_x0.min(x);
                            dirty_x1 = dirty_x1.max(end_x - 1);
                            band.stats.span_full += 1;
                            if per_px_gouraud {
                                light_step.advance(SPAN_SIZE as i32);
                            }
                            if remaining > SPAN_SIZE {
                                let step_n = SPAN_SIZE as f32;
                                iz += tri.diz_dx * step_n;
                                uz += tri.duz_dx * step_n;
                                vz += tri.dvz_dx * step_n;
                                if LIGHTMAP {
                                    lmuz += tri.dlmuz_dx * step_n;
                                    lmvz += tri.dlmvz_dx * step_n;
                                }
                                start_valid = false;
                            }
                            x = end_x;
                            continue;
                        }
                        full_z_pass = true;
                    }
                } else {
                    let iz_last = iz + tri.diz_dx * ((chunk - 1) as f32);
                    let span_max_iz = iz.max(iz_last) * (1.0 + 1e-4) + 1e-6;
                    if band.inv_z[local_row + x..local_row + end_x]
                        .iter()
                        .all(|&zb| span_max_iz <= zb)
                    {
                        band.stats.span_skip += 1;
                        if per_px_gouraud {
                            light_step.advance(chunk as i32);
                        }
                        if remaining > SPAN_SIZE {
                            let step_n = SPAN_SIZE as f32;
                            iz += tri.diz_dx * step_n;
                            uz += tri.duz_dx * step_n;
                            vz += tri.dvz_dx * step_n;
                            if LIGHTMAP {
                                lmuz += tri.dlmuz_dx * step_n;
                                lmvz += tri.dlmvz_dx * step_n;
                            }
                            start_valid = false;
                        }
                        x = end_x;
                        continue;
                    }
                }

                if !start_valid {
                    z0 = 1.0 / iz.max(1e-7);
                    u0 = uz * z0;
                    v0 = vz * z0;
                    if use_span_fl {
                        let mut base = if LIGHTMAP {
                            sample_lightmap_bilinear(
                                lm.unwrap(),
                                fast_floor_nonneg_i64(lmuz * z0 * 65536.0),
                                fast_floor_nonneg_i64(lmvz * z0 * 65536.0),
                            )
                        } else {
                            (0, 0, 0)
                        };
                        if fold_gouraud {
                            let off_x = (x - tri.min_x as usize) as f32;
                            let gi = (
                                (r_row + g.dr_dx * off_x).clamp(0.0, 256.0) as u32,
                                (g_row + g.dg_dx * off_x).clamp(0.0, 256.0) as u32,
                                (b_row + g.db_dx * off_x).clamp(0.0, 256.0) as u32,
                            );
                            base = add_rgb256(base, gi);
                        }
                        lm_rgb0 = if has_dyn_span {
                            add_rgb256(
                                base,
                                eval_span_dynamic_lights(
                                    x as f32 + 0.5,
                                    py,
                                    z0,
                                    tri.nv,
                                    tri.use_flashlight,
                                    tri.pl_mask,
                                    fl,
                                    pls,
                                ),
                            )
                        } else {
                            base
                        };
                    }
                    if SPEC {
                        spec0 = eval_blinn_phong(x as f32 + 0.5, py, tri.nv, spec);
                    }
                    start_valid = true;
                }

                let (du, dv, z1_span, next_state) = if remaining > SPAN_SIZE {
                    let iz_n = iz + tri.diz_dx * (SPAN_SIZE as f32);
                    let uz_n = uz + tri.duz_dx * (SPAN_SIZE as f32);
                    let vz_n = vz + tri.dvz_dx * (SPAN_SIZE as f32);
                    let z1 = 1.0 / iz_n.max(1e-7);
                    let u1 = uz_n * z1;
                    let v1 = vz_n * z1;
                    (
                        (u1 - u0) * INV_SPAN_SIZE,
                        (v1 - v0) * INV_SPAN_SIZE,
                        z1,
                        Some((iz_n, uz_n, vz_n, z1, u1, v1)),
                    )
                } else if chunk > 1 {
                    let steps = (chunk - 1) as f32;
                    let iz_e = iz + tri.diz_dx * steps;
                    let uz_e = uz + tri.duz_dx * steps;
                    let vz_e = vz + tri.dvz_dx * steps;
                    let z1 = 1.0 / iz_e.max(1e-7);
                    let u1 = uz_e * z1;
                    let v1 = vz_e * z1;
                    let inv_s = INV_STEPS[chunk - 1];
                    ((u1 - u0) * inv_s, (v1 - v0) * inv_s, z1, None)
                } else {
                    (0.0, 0.0, z0, None)
                };

                let mut next_lm = None;
                let mut lm_step = if use_span_fl {
                    let (lm_rgb1, span_steps) = if remaining > SPAN_SIZE {
                        let (lmuz_n, lmvz_n, mut base1) = if LIGHTMAP {
                            let ln = lmuz + tri.dlmuz_dx * (SPAN_SIZE as f32);
                            let vn = lmvz + tri.dlmvz_dx * (SPAN_SIZE as f32);
                            let b1 = sample_lightmap_bilinear(
                                lm.unwrap(),
                                fast_floor_nonneg_i64(ln * z1_span * 65536.0),
                                fast_floor_nonneg_i64(vn * z1_span * 65536.0),
                            );
                            (ln, vn, b1)
                        } else {
                            (0.0, 0.0, (0, 0, 0))
                        };
                        if fold_gouraud {
                            let off_x = (end_x - tri.min_x as usize) as f32;
                            let gi = (
                                (r_row + g.dr_dx * off_x).clamp(0.0, 256.0) as u32,
                                (g_row + g.dg_dx * off_x).clamp(0.0, 256.0) as u32,
                                (b_row + g.db_dx * off_x).clamp(0.0, 256.0) as u32,
                            );
                            base1 = add_rgb256(base1, gi);
                        }
                        let rgb1 = if has_dyn_span {
                            add_rgb256(
                                base1,
                                eval_span_dynamic_lights(
                                    end_x as f32 + 0.5,
                                    py,
                                    z1_span,
                                    tri.nv,
                                    tri.use_flashlight,
                                    tri.pl_mask,
                                    fl,
                                    pls,
                                ),
                            )
                        } else {
                            base1
                        };
                        next_lm = Some((lmuz_n, lmvz_n, rgb1));
                        (rgb1, SPAN_SIZE)
                    } else if chunk > 1 {
                        let mut base1 = if LIGHTMAP {
                            let steps = (chunk - 1) as f32;
                            let lmu1 = (lmuz + tri.dlmuz_dx * steps) * z1_span;
                            let lmv1 = (lmvz + tri.dlmvz_dx * steps) * z1_span;
                            sample_lightmap_bilinear(
                                lm.unwrap(),
                                fast_floor_nonneg_i64(lmu1 * 65536.0),
                                fast_floor_nonneg_i64(lmv1 * 65536.0),
                            )
                        } else {
                            (0, 0, 0)
                        };
                        if fold_gouraud {
                            let off_x = (end_x - 1 - tri.min_x as usize) as f32;
                            let gi = (
                                (r_row + g.dr_dx * off_x).clamp(0.0, 256.0) as u32,
                                (g_row + g.dg_dx * off_x).clamp(0.0, 256.0) as u32,
                                (b_row + g.db_dx * off_x).clamp(0.0, 256.0) as u32,
                            );
                            base1 = add_rgb256(base1, gi);
                        }
                        let rgb1 = if has_dyn_span {
                            add_rgb256(
                                base1,
                                eval_span_dynamic_lights(
                                    (end_x - 1) as f32 + 0.5,
                                    py,
                                    z1_span,
                                    tri.nv,
                                    tri.use_flashlight,
                                    tri.pl_mask,
                                    fl,
                                    pls,
                                ),
                            )
                        } else {
                            base1
                        };
                        (rgb1, chunk - 1)
                    } else {
                        (lm_rgb0, 0)
                    };
                    LightStepper16::new_span_rgb256(lm_rgb0, lm_rgb1, span_steps)
                } else {
                    LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
                };

                let (mut spec_fp, dspec_fp, next_spec) = if SPEC {
                    let (dspec, next_s) = if remaining > SPAN_SIZE {
                        let s1 = eval_blinn_phong(end_x as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) * INV_SPAN_SIZE, Some(s1))
                    } else if chunk > 1 {
                        let s1 = eval_blinn_phong((end_x - 1) as f32 + 0.5, py, tri.nv, spec);
                        ((s1 - spec0) * INV_STEPS[chunk - 1], None)
                    } else {
                        (0.0, None)
                    };
                    ((spec0 * 65536.0) as i32, (dspec * 65536.0) as i32, next_s)
                } else {
                    (0, 0, None)
                };

                let (pixels, w_mask, h_mask, w_shift, uv_shift) = if POW2 {
                    let du_dy = (tri.duz_dy - u0 * tri.diz_dy) * z0;
                    let dv_dy = (tri.dvz_dy - v0 * tri.diz_dy) * z0;
                    let rho2 = (du * du + dv * dv).max(du_dy * du_dy + dv_dy * dv_dy);
                    let mip = mip_from_rho2(rho2);
                    let (px, wm, hm, ws, actual_mip) = tex.pow2_mip(mip);
                    (px, wm, hm, ws, 16 + actual_mip)
                } else {
                    (tex.pixels.as_slice(), 0, 0, 0, 16)
                };

                let px_mask = pixels.len().wrapping_sub(1);
                if POW2 {
                    assert!(pixels.len().is_power_of_two());
                }
                let mut u_fp = fast_floor_i64(u0 * 65536.0);
                let mut v_fp = fast_floor_i64(v0 * 65536.0);
                let du_fp = fast_round_i64(du * 65536.0);
                let dv_fp = fast_round_i64(dv * 65536.0);

                if POW2 && full_z_pass {
                    let inv_z_16: &mut [f32; SPAN_SIZE] = (&mut band.inv_z
                        [local_row + x..local_row + end_x])
                        .try_into()
                        .unwrap();
                    let color_16: &mut [u32; SPAN_SIZE] = (&mut band.color
                        [local_row + x..local_row + end_x])
                        .try_into()
                        .unwrap();
                    inv_z_16.copy_from_slice(&iz_arr);
                    dirty_x0 = dirty_x0.min(x);
                    dirty_x1 = dirty_x1.max(end_x - 1);
                    band.stats.span_full += 1;

                    let mut texels = [0u32; SPAN_SIZE];
                    for slot in &mut texels {
                        let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                        let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                        *slot = pixels[((ty << w_shift) | tx) & px_mask];
                        u_fp = u_fp.wrapping_add(du_fp);
                        v_fp = v_fp.wrapping_add(dv_fp);
                    }

                    let mut fr_arr = [0u32; SPAN_SIZE];
                    let mut fg_arr = [0u32; SPAN_SIZE];
                    let mut fb_arr = [0u32; SPAN_SIZE];
                    if use_span_fl && per_px_gouraud {
                        for i in 0..SPAN_SIZE {
                            let (lr, lg, lb) = light_step.next_rgb();
                            let (mr, mg, mb) = lm_step.next_rgb();
                            fr_arr[i] = (mr + lr).min(256);
                            fg_arr[i] = (mg + lg).min(256);
                            fb_arr[i] = (mb + lb).min(256);
                        }
                    } else if use_span_fl {
                        for i in 0..SPAN_SIZE {
                            let (mr, mg, mb) = lm_step.next_rgb();
                            fr_arr[i] = mr;
                            fg_arr[i] = mg;
                            fb_arr[i] = mb;
                        }
                    } else if per_px_gouraud {
                        for i in 0..SPAN_SIZE {
                            let (lr, lg, lb) = light_step.next_rgb();
                            fr_arr[i] = lr;
                            fg_arr[i] = lg;
                            fb_arr[i] = lb;
                        }
                    }

                    if use_span_fl || per_px_gouraud {
                        for i in 0..SPAN_SIZE {
                            color_16[i] =
                                modulate_xrgb8888(texels[i], fr_arr[i], fg_arr[i], fb_arr[i]);
                        }
                    } else {
                        for (dst, &texel) in color_16.iter_mut().zip(texels.iter()) {
                            *dst = scale_packed(texel, shade256);
                        }
                    }

                    if SPEC {
                        let spec_end =
                            spec_fp.wrapping_add(dspec_fp.wrapping_mul((SPAN_SIZE - 1) as i32));
                        if spec_fp >= 65536 || spec_end >= 65536 {
                            let mut s_fp = spec_fp;
                            if use_span_fl || per_px_gouraud {
                                for i in 0..SPAN_SIZE {
                                    let s256 = (s_fp >> 16).clamp(0, 256) as u32;
                                    color_16[i] = add_specular_packed(
                                        color_16[i],
                                        s256,
                                        fr_arr[i],
                                        fg_arr[i],
                                        fb_arr[i],
                                    );
                                    s_fp = s_fp.wrapping_add(dspec_fp);
                                }
                            } else {
                                for dst in color_16.iter_mut() {
                                    let s256 = (s_fp >> 16).clamp(0, 256) as u32;
                                    *dst = add_specular_packed(
                                        *dst, s256, shade256, shade256, shade256,
                                    );
                                    s_fp = s_fp.wrapping_add(dspec_fp);
                                }
                            }
                        }
                    }

                    if FOG && iz_arr[0].min(iz_arr[SPAN_SIZE - 1]) < fog.iz_near {
                        let fog_packed = fog.packed;
                        let iz_near = fog.iz_near;
                        let inv_iz_span = fog.inv_iz_span;
                        for (dst, &cur_iz) in color_16.iter_mut().zip(iz_arr.iter()) {
                            let t256 = ((iz_near - cur_iz) * inv_iz_span).clamp(0.0, 256.0) as u32;
                            *dst = lerp_packed(*dst, fog_packed, t256);
                        }
                    }
                } else {
                    band.stats.span_part += 1;
                    let inv_z_slice = &mut band.inv_z[local_row + x..local_row + end_x];
                    let color_slice = &mut band.color[local_row + x..local_row + end_x];
                    let mut cur_iz = iz;
                    let mut span_wrote = false;

                    for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
                        let (lr, lg, lb) = if per_px_gouraud {
                            light_step.next_rgb()
                        } else {
                            (0, 0, 0)
                        };
                        let (mr, mg, mb) = if use_span_fl {
                            lm_step.next_rgb()
                        } else {
                            (0, 0, 0)
                        };
                        if cur_iz > *iz_cell {
                            *iz_cell = cur_iz;
                            span_wrote = true;
                            if FOG && cur_iz <= fog.iz_far {
                                *col_cell = fog.packed;
                            } else {
                                let texel = if POW2 {
                                    let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                                    let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                                    pixels[((ty << w_shift) | tx) & px_mask]
                                } else {
                                    let tx = ((u_fp >> 16) as i32).rem_euclid(tw_i32) as usize;
                                    let ty = ((v_fp >> 16) as i32).rem_euclid(th_i32) as usize;
                                    pixels[ty * tw + tx]
                                };
                                let lit = if use_span_fl || per_px_gouraud {
                                    let (fr, fg, fb) = if use_span_fl {
                                        if per_px_gouraud {
                                            (
                                                (mr + lr).min(256),
                                                (mg + lg).min(256),
                                                (mb + lb).min(256),
                                            )
                                        } else {
                                            (mr, mg, mb)
                                        }
                                    } else {
                                        (lr, lg, lb)
                                    };
                                    let m = modulate_xrgb8888(texel, fr, fg, fb);
                                    if SPEC {
                                        let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                        add_specular_packed(m, s256, fr, fg, fb)
                                    } else {
                                        m
                                    }
                                } else {
                                    let m = scale_packed(texel, shade256);
                                    if SPEC {
                                        let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                        add_specular_packed(m, s256, shade256, shade256, shade256)
                                    } else {
                                        m
                                    }
                                };
                                *col_cell = if FOG && cur_iz < fog.iz_near {
                                    let t256 = ((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32;
                                    lerp_packed(lit, fog.packed, t256.min(256))
                                } else {
                                    lit
                                };
                            }
                        }
                        cur_iz += tri.diz_dx;
                        u_fp = u_fp.wrapping_add(du_fp);
                        v_fp = v_fp.wrapping_add(dv_fp);
                        if SPEC {
                            spec_fp = spec_fp.wrapping_add(dspec_fp);
                        }
                    }
                    if span_wrote {
                        dirty_x0 = dirty_x0.min(x);
                        dirty_x1 = dirty_x1.max(end_x - 1);
                    }
                }

                if let Some((iz_n, uz_n, vz_n, z1, u1, v1)) = next_state {
                    iz = iz_n;
                    uz = uz_n;
                    vz = vz_n;
                    z0 = z1;
                    u0 = u1;
                    v0 = v1;
                }
                if let Some((lmuz_n, lmvz_n, rgb1)) = next_lm {
                    lmuz = lmuz_n;
                    lmvz = lmvz_n;
                    lm_rgb0 = rgb1;
                }
                if let Some(s1) = next_spec {
                    spec0 = s1;
                }
                x = end_x;
            }
            if dirty_x0 <= dirty_x1 {
                band.hiz.mark_row_dirty(y - band.y0, dirty_x0, dirty_x1);
            }
        }
    }
}

/// Alpha-tested cutout (`BlendMode::Masked`) scanline rasterizer for grates, fences, and foliage.
/// Writes color and `inv_z` only where texel alpha >= 128 so Hi-Z stays conservative.
#[allow(clippy::too_many_arguments)]
fn scan_textured_masked(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    tex: &Texture,
    lm: Option<LightmapView<'_>>,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) {
    let pow2 = tex.pow2.is_some();
    let use_lm = tri.use_lightmap && lm.is_some();
    let has_dyn_span = tri.use_flashlight || tri.pl_mask != 0;
    let use_span_fl = use_lm || has_dyn_span;
    let use_gouraud = tri.use_gouraud;
    let use_spec = tri.use_specular;
    let need_fog = tri.need_fog;
    let shade256 = u32::from(tri.shade256);
    let tw = tex.width;
    let tw_i32 = tex.width as i32;
    let th_i32 = tex.height as i32;

    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) else {
            continue;
        };

        let mut light_step = if use_gouraud {
            make_scanline_light_stepper(tri, g, dy, x_start, x_end)
        } else {
            LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
        };
        let local_row = (y - band.y0) * band.width;
        let off = (x_start - tri.min_x as usize) as f32;
        let mut iz = tri.iz_base + tri.diz_dy * dy + tri.diz_dx * off;
        let mut uz = tri.uz_base + tri.duz_dy * dy + tri.duz_dx * off;
        let mut vz = tri.vz_base + tri.dvz_dy * dy + tri.dvz_dx * off;
        let mut z0 = 1.0 / iz.max(1e-7);
        let mut u0 = uz * z0;
        let mut v0 = vz * z0;
        let mut lmuz = if use_lm {
            tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off
        } else {
            0.0
        };
        let mut lmvz = if use_lm {
            tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off
        } else {
            0.0
        };
        let py = y as f32 + 0.5;
        let mut lm_rgb0 = if use_span_fl {
            let base = if use_lm {
                sample_lightmap_bilinear(
                    lm.unwrap(),
                    fast_floor_i64(lmuz * z0 * 65536.0),
                    fast_floor_i64(lmvz * z0 * 65536.0),
                )
            } else {
                (0, 0, 0)
            };
            if has_dyn_span {
                add_rgb256(
                    base,
                    eval_span_dynamic_lights(
                        x_start as f32 + 0.5,
                        py,
                        z0,
                        tri.nv,
                        tri.use_flashlight,
                        tri.pl_mask,
                        fl,
                        pls,
                    ),
                )
            } else {
                base
            }
        } else {
            (0, 0, 0)
        };
        let mut spec0 = if use_spec {
            eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
        } else {
            0.0
        };

        let mut x = x_start;
        let total_end = x_end + 1;
        let mut wrote = false;
        while x < total_end {
            let remaining = total_end - x;
            let chunk = remaining.min(SPAN_SIZE);
            let end_x = x + chunk;

            let (du, dv, z1_span, next_state) = if remaining > SPAN_SIZE {
                let iz_n = iz + tri.diz_dx * (SPAN_SIZE as f32);
                let uz_n = uz + tri.duz_dx * (SPAN_SIZE as f32);
                let vz_n = vz + tri.dvz_dx * (SPAN_SIZE as f32);
                let z1 = 1.0 / iz_n.max(1e-7);
                let u1 = uz_n * z1;
                let v1 = vz_n * z1;
                (
                    (u1 - u0) * INV_SPAN_SIZE,
                    (v1 - v0) * INV_SPAN_SIZE,
                    z1,
                    Some((iz_n, uz_n, vz_n, z1, u1, v1)),
                )
            } else if chunk > 1 {
                let steps = (chunk - 1) as f32;
                let z1 = 1.0 / (iz + tri.diz_dx * steps).max(1e-7);
                let u1 = (uz + tri.duz_dx * steps) * z1;
                let v1 = (vz + tri.dvz_dx * steps) * z1;
                let inv_s = 1.0 / steps;
                ((u1 - u0) * inv_s, (v1 - v0) * inv_s, z1, None)
            } else {
                (0.0, 0.0, z0, None)
            };

            let mut next_lm = None;
            let mut lm_step = if use_span_fl {
                let (lm_rgb1, span_steps) = if remaining > SPAN_SIZE {
                    let (lmuz_n, lmvz_n, base1) = if use_lm {
                        let ln = lmuz + tri.dlmuz_dx * (SPAN_SIZE as f32);
                        let vn = lmvz + tri.dlmvz_dx * (SPAN_SIZE as f32);
                        let b1 = sample_lightmap_bilinear(
                            lm.unwrap(),
                            fast_floor_i64(ln * z1_span * 65536.0),
                            fast_floor_i64(vn * z1_span * 65536.0),
                        );
                        (ln, vn, b1)
                    } else {
                        (0.0, 0.0, (0, 0, 0))
                    };
                    let rgb1 = if has_dyn_span {
                        add_rgb256(
                            base1,
                            eval_span_dynamic_lights(
                                end_x as f32 + 0.5,
                                py,
                                z1_span,
                                tri.nv,
                                tri.use_flashlight,
                                tri.pl_mask,
                                fl,
                                pls,
                            ),
                        )
                    } else {
                        base1
                    };
                    next_lm = Some((lmuz_n, lmvz_n, rgb1));
                    (rgb1, SPAN_SIZE as i32)
                } else if chunk > 1 {
                    let base1 = if use_lm {
                        let steps = (chunk - 1) as f32;
                        let lmu1 = (lmuz + tri.dlmuz_dx * steps) * z1_span;
                        let lmv1 = (lmvz + tri.dlmvz_dx * steps) * z1_span;
                        sample_lightmap_bilinear(
                            lm.unwrap(),
                            fast_floor_i64(lmu1 * 65536.0),
                            fast_floor_i64(lmv1 * 65536.0),
                        )
                    } else {
                        (0, 0, 0)
                    };
                    let rgb1 = if has_dyn_span {
                        add_rgb256(
                            base1,
                            eval_span_dynamic_lights(
                                (end_x - 1) as f32 + 0.5,
                                py,
                                z1_span,
                                tri.nv,
                                tri.use_flashlight,
                                tri.pl_mask,
                                fl,
                                pls,
                            ),
                        )
                    } else {
                        base1
                    };
                    (rgb1, (chunk - 1) as i32)
                } else {
                    (lm_rgb0, 0)
                };
                LightStepper16::new(
                    RgbLightFp16 {
                        r: (lm_rgb0.0 as i32) << 16,
                        g: (lm_rgb0.1 as i32) << 16,
                        b: (lm_rgb0.2 as i32) << 16,
                    },
                    RgbLightFp16 {
                        r: (lm_rgb1.0 as i32) << 16,
                        g: (lm_rgb1.1 as i32) << 16,
                        b: (lm_rgb1.2 as i32) << 16,
                    },
                    span_steps,
                )
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };

            let (mut spec_fp, dspec_fp, next_spec) = if use_spec {
                let (dspec, next_s) = if remaining > SPAN_SIZE {
                    let s1 = eval_blinn_phong(end_x as f32 + 0.5, py, tri.nv, spec);
                    ((s1 - spec0) * INV_SPAN_SIZE, Some(s1))
                } else if chunk > 1 {
                    let s1 = eval_blinn_phong((end_x - 1) as f32 + 0.5, py, tri.nv, spec);
                    ((s1 - spec0) / ((chunk - 1) as f32), None)
                } else {
                    (0.0, None)
                };
                ((spec0 * 65536.0) as i32, (dspec * 65536.0) as i32, next_s)
            } else {
                (0, 0, None)
            };

            let (pixels, w_mask, h_mask, w_shift, uv_shift) = if pow2 {
                let du_dy = (tri.duz_dy - u0 * tri.diz_dy) * z0;
                let dv_dy = (tri.dvz_dy - v0 * tri.diz_dy) * z0;
                let rho2 = (du * du + dv * dv).max(du_dy * du_dy + dv_dy * dv_dy);
                let (px, wm, hm, ws, actual_mip) = tex.pow2_mip(mip_from_rho2(rho2));
                (px, wm, hm, ws, 16 + actual_mip)
            } else {
                (tex.pixels.as_slice(), 0, 0, 0, 16)
            };
            let px_mask = pixels.len().wrapping_sub(1);
            let mut u_fp = fast_floor_i64(u0 * 65536.0);
            let mut v_fp = fast_floor_i64(v0 * 65536.0);
            let du_fp = fast_round_i64(du * 65536.0);
            let dv_fp = fast_round_i64(dv * 65536.0);
            let mut cur_iz = iz;

            let inv_z_slice = &mut band.inv_z[local_row + x..local_row + end_x];
            let color_slice = &mut band.color[local_row + x..local_row + end_x];
            for (iz_cell, col_cell) in inv_z_slice.iter_mut().zip(color_slice.iter_mut()) {
                let (lr, lg, lb) = if use_gouraud {
                    light_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                let (mr, mg, mb) = if use_span_fl {
                    lm_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                if cur_iz > *iz_cell {
                    let texel = if pow2 {
                        let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                        let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                        pixels[((ty << w_shift) | tx) & px_mask]
                    } else {
                        let tx = ((u_fp >> 16) as i32).rem_euclid(tw_i32) as usize;
                        let ty = ((v_fp >> 16) as i32).rem_euclid(th_i32) as usize;
                        pixels[ty * tw + tx]
                    };
                    if (texel >> 24) >= 128 {
                        *iz_cell = cur_iz;
                        wrote = true;
                        if need_fog && cur_iz <= fog.iz_far {
                            *col_cell = fog.packed;
                        } else {
                            let lit = if use_span_fl || use_gouraud {
                                let (fr, fg, fb) = if use_span_fl {
                                    if use_gouraud {
                                        ((mr + lr).min(256), (mg + lg).min(256), (mb + lb).min(256))
                                    } else {
                                        (mr, mg, mb)
                                    }
                                } else {
                                    (lr, lg, lb)
                                };
                                let m = modulate_xrgb8888(texel, fr, fg, fb);
                                if use_spec {
                                    let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                    add_specular_packed(m, s256, fr, fg, fb)
                                } else {
                                    m
                                }
                            } else {
                                let m = scale_packed(texel, shade256);
                                if use_spec {
                                    let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                    add_specular_packed(m, s256, shade256, shade256, shade256)
                                } else {
                                    m
                                }
                            };
                            *col_cell = if need_fog && cur_iz < fog.iz_near {
                                let t256 = ((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32;
                                lerp_packed(lit, fog.packed, t256.min(256))
                            } else {
                                lit
                            };
                        }
                    }
                }
                cur_iz += tri.diz_dx;
                u_fp = u_fp.wrapping_add(du_fp);
                v_fp = v_fp.wrapping_add(dv_fp);
                if use_spec {
                    spec_fp = spec_fp.wrapping_add(dspec_fp);
                }
            }

            if let Some((iz_n, uz_n, vz_n, z1, u1, v1)) = next_state {
                iz = iz_n;
                uz = uz_n;
                vz = vz_n;
                z0 = z1;
                u0 = u1;
                v0 = v1;
            }
            if let Some((lmuz_n, lmvz_n, rgb1)) = next_lm {
                lmuz = lmuz_n;
                lmvz = lmvz_n;
                lm_rgb0 = rgb1;
            }
            if let Some(s1) = next_spec {
                spec0 = s1;
            }
            x = end_x;
        }
        if wrote {
            band.hiz.mark_row_dirty(y - band.y0, x_start, x_end);
        }
    }
}

/// Back-to-front translucent (`BlendMode::Translucent`) and additive (`BlendMode::Additive`)
/// scanline rasterizer with read-only Z-testing against `band.inv_z`.
#[allow(clippy::too_many_arguments)]
fn scan_translucent(
    band: &mut Band<'_>,
    y0: usize,
    y1: usize,
    tri: &ProjectedTri,
    g: &GouraudGrads,
    tex: Option<&Texture>,
    lm: Option<LightmapView<'_>>,
    fog: FogParams,
    spec: SpecParams,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) {
    let is_additive = tri.blend == BlendMode::Additive;
    let use_lm = tri.use_lightmap && lm.is_some();
    let has_dyn_span = tri.use_flashlight || tri.pl_mask != 0;
    let use_span_fl = use_lm || has_dyn_span;
    let use_gouraud = tri.use_gouraud;
    let use_spec = tri.use_specular;
    let need_fog = tri.need_fog;
    let shade256 = u32::from(tri.shade256);
    let solid_packed = tri.solid_packed;
    let op256 = u32::from(tri.opacity256);
    let (pow2, tw, tw_i32, th_i32, tex_has_alpha) = match tex {
        Some(t) => (
            t.pow2.is_some(),
            t.width,
            t.width as i32,
            t.height as i32,
            t.has_alpha,
        ),
        None => (false, 0, 0, 0, false),
    };

    for y in y0..=y1 {
        let dy = (y - tri.min_y as usize) as f32;
        let e0_row = tri.e0_base + tri.dy0 * dy;
        let e1_row = tri.e1_base + tri.dy1 * dy;
        let e2_row = tri.e2_base + tri.dy2 * dy;
        let Some((x_start, x_end)) = scanline_x_range(tri, e0_row, e1_row, e2_row) else {
            continue;
        };

        let mut light_step = if use_gouraud {
            make_scanline_light_stepper(tri, g, dy, x_start, x_end)
        } else {
            LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
        };
        let local_row = (y - band.y0) * band.width;
        let off = (x_start - tri.min_x as usize) as f32;
        let mut iz = tri.iz_base + tri.diz_dy * dy + tri.diz_dx * off;
        let mut uz = if tex.is_some() {
            tri.uz_base + tri.duz_dy * dy + tri.duz_dx * off
        } else {
            0.0
        };
        let mut vz = if tex.is_some() {
            tri.vz_base + tri.dvz_dy * dy + tri.dvz_dx * off
        } else {
            0.0
        };
        let mut z0 = 1.0 / iz.max(1e-7);
        let mut u0 = uz * z0;
        let mut v0 = vz * z0;
        let mut lmuz = if use_lm {
            tri.lmuz_base + tri.dlmuz_dy * dy + tri.dlmuz_dx * off
        } else {
            0.0
        };
        let mut lmvz = if use_lm {
            tri.lmvz_base + tri.dlmvz_dy * dy + tri.dlmvz_dx * off
        } else {
            0.0
        };
        let py = y as f32 + 0.5;
        let mut lm_rgb0 = if use_span_fl {
            let base = if use_lm {
                sample_lightmap_bilinear(
                    lm.unwrap(),
                    fast_floor_i64(lmuz * z0 * 65536.0),
                    fast_floor_i64(lmvz * z0 * 65536.0),
                )
            } else {
                (0, 0, 0)
            };
            if has_dyn_span {
                add_rgb256(
                    base,
                    eval_span_dynamic_lights(
                        x_start as f32 + 0.5,
                        py,
                        z0,
                        tri.nv,
                        tri.use_flashlight,
                        tri.pl_mask,
                        fl,
                        pls,
                    ),
                )
            } else {
                base
            }
        } else {
            (0, 0, 0)
        };
        let mut spec0 = if use_spec {
            eval_blinn_phong(x_start as f32 + 0.5, py, tri.nv, spec)
        } else {
            0.0
        };

        let mut x = x_start;
        let total_end = x_end + 1;
        while x < total_end {
            let remaining = total_end - x;
            let chunk = remaining.min(SPAN_SIZE);
            let end_x = x + chunk;

            let (du, dv, z1_span, next_state) = if remaining > SPAN_SIZE {
                let iz_n = iz + tri.diz_dx * (SPAN_SIZE as f32);
                let uz_n = uz + tri.duz_dx * (SPAN_SIZE as f32);
                let vz_n = vz + tri.dvz_dx * (SPAN_SIZE as f32);
                let z1 = 1.0 / iz_n.max(1e-7);
                let u1 = uz_n * z1;
                let v1 = vz_n * z1;
                (
                    (u1 - u0) * INV_SPAN_SIZE,
                    (v1 - v0) * INV_SPAN_SIZE,
                    z1,
                    Some((iz_n, uz_n, vz_n, z1, u1, v1)),
                )
            } else if chunk > 1 {
                let steps = (chunk - 1) as f32;
                let z1 = 1.0 / (iz + tri.diz_dx * steps).max(1e-7);
                let u1 = (uz + tri.duz_dx * steps) * z1;
                let v1 = (vz + tri.dvz_dx * steps) * z1;
                let inv_s = 1.0 / steps;
                ((u1 - u0) * inv_s, (v1 - v0) * inv_s, z1, None)
            } else {
                (0.0, 0.0, z0, None)
            };

            let mut next_lm = None;
            let mut lm_step = if use_span_fl {
                let (lm_rgb1, span_steps) = if remaining > SPAN_SIZE {
                    let (lmuz_n, lmvz_n, base1) = if use_lm {
                        let ln = lmuz + tri.dlmuz_dx * (SPAN_SIZE as f32);
                        let vn = lmvz + tri.dlmvz_dx * (SPAN_SIZE as f32);
                        let b1 = sample_lightmap_bilinear(
                            lm.unwrap(),
                            fast_floor_i64(ln * z1_span * 65536.0),
                            fast_floor_i64(vn * z1_span * 65536.0),
                        );
                        (ln, vn, b1)
                    } else {
                        (0.0, 0.0, (0, 0, 0))
                    };
                    let rgb1 = if has_dyn_span {
                        add_rgb256(
                            base1,
                            eval_span_dynamic_lights(
                                end_x as f32 + 0.5,
                                py,
                                z1_span,
                                tri.nv,
                                tri.use_flashlight,
                                tri.pl_mask,
                                fl,
                                pls,
                            ),
                        )
                    } else {
                        base1
                    };
                    next_lm = Some((lmuz_n, lmvz_n, rgb1));
                    (rgb1, SPAN_SIZE as i32)
                } else if chunk > 1 {
                    let base1 = if use_lm {
                        let steps = (chunk - 1) as f32;
                        let lmu1 = (lmuz + tri.dlmuz_dx * steps) * z1_span;
                        let lmv1 = (lmvz + tri.dlmvz_dx * steps) * z1_span;
                        sample_lightmap_bilinear(
                            lm.unwrap(),
                            fast_floor_i64(lmu1 * 65536.0),
                            fast_floor_i64(lmv1 * 65536.0),
                        )
                    } else {
                        (0, 0, 0)
                    };
                    let rgb1 = if has_dyn_span {
                        add_rgb256(
                            base1,
                            eval_span_dynamic_lights(
                                (end_x - 1) as f32 + 0.5,
                                py,
                                z1_span,
                                tri.nv,
                                tri.use_flashlight,
                                tri.pl_mask,
                                fl,
                                pls,
                            ),
                        )
                    } else {
                        base1
                    };
                    (rgb1, (chunk - 1) as i32)
                } else {
                    (lm_rgb0, 0)
                };
                LightStepper16::new(
                    RgbLightFp16 {
                        r: (lm_rgb0.0 as i32) << 16,
                        g: (lm_rgb0.1 as i32) << 16,
                        b: (lm_rgb0.2 as i32) << 16,
                    },
                    RgbLightFp16 {
                        r: (lm_rgb1.0 as i32) << 16,
                        g: (lm_rgb1.1 as i32) << 16,
                        b: (lm_rgb1.2 as i32) << 16,
                    },
                    span_steps,
                )
            } else {
                LightStepper16::new(RgbLightFp16::FULL, RgbLightFp16::FULL, 0)
            };

            let (mut spec_fp, dspec_fp, next_spec) = if use_spec {
                let (dspec, next_s) = if remaining > SPAN_SIZE {
                    let s1 = eval_blinn_phong(end_x as f32 + 0.5, py, tri.nv, spec);
                    ((s1 - spec0) * INV_SPAN_SIZE, Some(s1))
                } else if chunk > 1 {
                    let s1 = eval_blinn_phong((end_x - 1) as f32 + 0.5, py, tri.nv, spec);
                    ((s1 - spec0) / ((chunk - 1) as f32), None)
                } else {
                    (0.0, None)
                };
                ((spec0 * 65536.0) as i32, (dspec * 65536.0) as i32, next_s)
            } else {
                (0, 0, None)
            };

            let (pixels, w_mask, h_mask, w_shift, uv_shift) = match tex {
                Some(t) if pow2 => {
                    let du_dy = (tri.duz_dy - u0 * tri.diz_dy) * z0;
                    let dv_dy = (tri.dvz_dy - v0 * tri.diz_dy) * z0;
                    let rho2 = (du * du + dv * dv).max(du_dy * du_dy + dv_dy * dv_dy);
                    let (px, wm, hm, ws, actual_mip) = t.pow2_mip(mip_from_rho2(rho2));
                    (px, wm, hm, ws, 16 + actual_mip)
                }
                Some(t) => (t.pixels.as_slice(), 0, 0, 0, 16),
                None => (&[][..], 0, 0, 0, 16),
            };
            let px_mask = pixels.len().wrapping_sub(1);
            let mut u_fp = fast_floor_i64(u0 * 65536.0);
            let mut v_fp = fast_floor_i64(v0 * 65536.0);
            let du_fp = fast_round_i64(du * 65536.0);
            let dv_fp = fast_round_i64(dv * 65536.0);
            let mut cur_iz = iz;

            let inv_z_slice = &band.inv_z[local_row + x..local_row + end_x];
            let color_slice = &mut band.color[local_row + x..local_row + end_x];
            for (&iz_cell, col_cell) in inv_z_slice.iter().zip(color_slice.iter_mut()) {
                let (lr, lg, lb) = if use_gouraud {
                    light_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                let (mr, mg, mb) = if use_span_fl {
                    lm_step.next_rgb()
                } else {
                    (0, 0, 0)
                };
                if cur_iz > iz_cell {
                    let (base_col, alpha256) = if tex.is_some() {
                        let texel = if pow2 {
                            let tx = ((u_fp >> uv_shift) as usize) & w_mask;
                            let ty = ((v_fp >> uv_shift) as usize) & h_mask;
                            pixels[((ty << w_shift) | tx) & px_mask]
                        } else {
                            let tx = ((u_fp >> 16) as i32).rem_euclid(tw_i32) as usize;
                            let ty = ((v_fp >> 16) as i32).rem_euclid(th_i32) as usize;
                            pixels[ty * tw + tx]
                        };
                        let a256 = if tex_has_alpha {
                            let ta = (texel >> 24) + ((texel >> 31) & 1);
                            (op256 * ta) >> 8
                        } else {
                            op256
                        };
                        (texel & 0x00FF_FFFF, a256)
                    } else {
                        (solid_packed, op256)
                    };

                    if alpha256 > 0 {
                        let lit = if use_span_fl || use_gouraud {
                            let (fr, fg, fb) = if use_span_fl {
                                if use_gouraud {
                                    ((mr + lr).min(256), (mg + lg).min(256), (mb + lb).min(256))
                                } else {
                                    (mr, mg, mb)
                                }
                            } else {
                                (lr, lg, lb)
                            };
                            let m = modulate_xrgb8888(base_col, fr, fg, fb);
                            if use_spec {
                                let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                add_specular_packed(m, s256, fr, fg, fb)
                            } else {
                                m
                            }
                        } else if tex.is_some() {
                            let m = scale_packed(base_col, shade256);
                            if use_spec {
                                let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                                add_specular_packed(m, s256, shade256, shade256, shade256)
                            } else {
                                m
                            }
                        } else if use_spec {
                            let s256 = (spec_fp >> 16).clamp(0, 256) as u32;
                            add_specular_packed(base_col, s256, 256, 256, 256)
                        } else {
                            base_col
                        };

                        if is_additive {
                            let eff_a = if need_fog && cur_iz < fog.iz_near {
                                if cur_iz <= fog.iz_far {
                                    0
                                } else {
                                    let t256 = (((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32)
                                        .min(256);
                                    (alpha256 * (256 - t256)) >> 8
                                }
                            } else {
                                alpha256
                            };
                            if eff_a > 0 {
                                *col_cell = add_packed_scaled(*col_cell, lit, eff_a);
                            }
                        } else {
                            let src = if need_fog && cur_iz < fog.iz_near {
                                if cur_iz <= fog.iz_far {
                                    fog.packed
                                } else {
                                    let t256 = (((fog.iz_near - cur_iz) * fog.inv_iz_span) as u32)
                                        .min(256);
                                    lerp_packed(lit, fog.packed, t256)
                                }
                            } else {
                                lit
                            };
                            *col_cell = lerp_packed(*col_cell, src, alpha256);
                        }
                    }
                }
                cur_iz += tri.diz_dx;
                u_fp = u_fp.wrapping_add(du_fp);
                v_fp = v_fp.wrapping_add(dv_fp);
                if use_spec {
                    spec_fp = spec_fp.wrapping_add(dspec_fp);
                }
            }

            if let Some((iz_n, uz_n, vz_n, z1, u1, v1)) = next_state {
                iz = iz_n;
                uz = uz_n;
                vz = vz_n;
                z0 = z1;
                u0 = u1;
                v0 = v1;
            }
            if let Some((lmuz_n, lmvz_n, rgb1)) = next_lm {
                lmuz = lmuz_n;
                lmvz = lmvz_n;
                lm_rgb0 = rgb1;
            }
            if let Some(s1) = next_spec {
                spec0 = s1;
            }
            x = end_x;
        }
    }
}

/// Evaluates Blinn-Phong + grazing Fresnel specular intensity in `0.0..=256.0` for one pixel.
#[inline(always)]
fn eval_blinn_phong(px: f32, py: f32, nv: [f32; 3], sp: SpecParams) -> f32 {
    const SPEC_GAIN: f32 = 1.15;

    let rx = (px - sp.cx) * sp.inv_focal;
    let ry = (sp.cy - py) * sp.inv_focal;
    let inv_r = 1.0 / (rx * rx + ry * ry + 1.0).sqrt();
    let vx = -rx * inv_r;
    let vy = -ry * inv_r;
    let vz = -inv_r;

    let hx = sp.l_view[0] + vx;
    let hy = sp.l_view[1] + vy;
    let hz = sp.l_view[2] + vz;
    let h_len2 = hx * hx + hy * hy + hz * hz;
    if h_len2 <= 1e-8 {
        return 0.0;
    }
    let ndh = (nv[0] * hx + nv[1] * hy + nv[2] * hz) / h_len2.sqrt();
    if ndh <= 0.0 {
        return 0.0;
    }

    let s2 = ndh * ndh;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let s16 = s8 * s8;

    let ndv = (nv[0] * vx + nv[1] * vy + nv[2] * vz).clamp(0.0, 1.0);
    let one_m = 1.0 - ndv;
    let fresnel = 0.30 + 0.70 * (one_m * one_m * one_m);

    (s16 * fresnel * SPEC_GAIN * 256.0).min(256.0)
}

#[inline(always)]
fn add_specular_packed(lit: u32, spec256: u32, lr: u32, lg: u32, lb: u32) -> u32 {
    if spec256 == 0 {
        return lit;
    }
    let r = ((lit >> 16) & 0xFF) + ((spec256 * ((lr * lr) >> 8)) >> 8);
    let g = ((lit >> 8) & 0xFF) + ((spec256 * ((lg * lg) >> 8)) >> 8);
    let b = (lit & 0xFF) + ((spec256 * ((lb * lb) >> 8)) >> 8);
    (r.min(255) << 16) | (g.min(255) << 8) | b.min(255)
}

/// Bilinear lookup into a power-of-two lightmap atlas using `16.16` luxel coordinates.
#[inline(always)]
fn sample_lightmap_bilinear(lm: LightmapView<'_>, u_fp: i64, v_fp: i64) -> (u32, u32, u32) {
    let su = u_fp - 32768;
    let sv = v_fp - 32768;
    let x0 = (su >> 16).clamp(0, lm.max_x as i64) as usize;
    let y0 = (sv >> 16).clamp(0, lm.max_y as i64) as usize;
    let x1 = (x0 + 1).min(lm.max_x);
    let y1 = (y0 + 1).min(lm.max_y);
    let fx = ((su >> 8) & 0xFF) as u32;
    let fy = ((sv >> 8) & 0xFF) as u32;
    let row0 = y0 << lm.w_shift;
    let row1 = y1 << lm.w_shift;
    let c0 = lerp_packed(lm.luxels[row0 + x0], lm.luxels[row0 + x1], fx);
    let c1 = lerp_packed(lm.luxels[row1 + x0], lm.luxels[row1 + x1], fx);
    let c = lerp_packed(c0, c1, fy);
    let r = ((c >> 16) & 0xFF) + ((c >> 23) & 1);
    let g = ((c >> 8) & 0xFF) + ((c >> 15) & 1);
    let b = (c & 0xFF) + ((c >> 7) & 1);
    (r, g, b)
}

/// Bilinear lookup into a `16x16` shadow decal mask (`16.16` coordinates in `[0, 16]`), returning `0..=256`.
#[inline(always)]
fn sample_shadow_mask_bilinear(mask: &[u8; 256], u_fp: i64, v_fp: i64) -> u32 {
    let su = (u_fp - 32768).clamp(0, 15 << 16);
    let sv = (v_fp - 32768).clamp(0, 15 << 16);
    let x0 = (su >> 16) as usize;
    let y0 = (sv >> 16) as usize;
    let x1 = (x0 + 1).min(15);
    let y1 = (y0 + 1).min(15);
    let fx = ((su >> 8) & 0xFF) as u32;
    let fy = ((sv >> 8) & 0xFF) as u32;
    let r0 = y0 << 4;
    let r1 = y1 << 4;
    let top = (u32::from(mask[r0 + x0]) * (256 - fx) + u32::from(mask[r0 + x1]) * fx) >> 8;
    let bot = (u32::from(mask[r1 + x0]) * (256 - fx) + u32::from(mask[r1 + x1]) * fx) >> 8;
    let v = (top * (256 - fy) + bot * fy) >> 8;
    v + (v >> 7)
}

#[inline(always)]
fn add_rgb256(a: (u32, u32, u32), b: (u32, u32, u32)) -> (u32, u32, u32) {
    (
        (a.0 + b.0).min(256),
        (a.1 + b.1).min(256),
        (a.2 + b.2).min(256),
    )
}

#[inline(always)]
fn soft_compress_256(raw: f32) -> u32 {
    const THRESH: f32 = 0.85;
    const M: f32 = 1.0 - THRESH;
    let comp = if raw <= THRESH {
        raw
    } else {
        let x = raw - THRESH;
        THRESH + M * (x / (x + M))
    };
    (comp.clamp(0.0, 1.0) * 256.0) as u32
}

#[inline(always)]
fn point_aabb_dist_sq_v(p: Vec3, min: Vec3, max: Vec3) -> f32 {
    let dx = (min.x - p.x).max(0.0).max(p.x - max.x);
    let dy = (min.y - p.y).max(0.0).max(p.y - max.y);
    let dz = (min.z - p.z).max(0.0).max(p.z - max.z);
    dx * dx + dy * dy + dz * dz
}

#[inline(always)]
fn eval_flashlight_linear(
    rx: f32,
    ry: f32,
    z: f32,
    nv: [f32; 3],
    fl: FlashlightParams,
) -> (f32, f32, f32) {
    let r2_unit = rx * rx + ry * ry + 1.0;
    let d2 = z * z * r2_unit;
    if d2 >= fl.range_sq {
        return (0.0, 0.0, 0.0);
    }

    let cdz = z + 1.5;
    let cd2 = d2 + 3.0 * z + 2.25;
    if fl.cos_outer > 0.0 && cdz * cdz <= fl.cos_outer_sq * cd2 {
        return (0.0, 0.0, 0.0);
    }

    let ndl_unnorm = -(nv[0] * rx + nv[1] * ry + nv[2]);
    if ndl_unnorm <= 0.0 {
        return (0.0, 0.0, 0.0);
    }

    let align = cdz / cd2.sqrt();
    if align <= fl.cos_outer {
        return (0.0, 0.0, 0.0);
    }
    let ndl = ndl_unnorm / r2_unit.sqrt();
    let t = ((align - fl.cos_outer) * fl.inv_cone_span).clamp(0.0, 1.0);
    let cone = t * t * (3.0 - 2.0 * t);
    let raw_atten = 1.0 / (1.0 + fl.falloff_k * d2);
    let atten = ((raw_atten - fl.f_range) * fl.inv_range_span).clamp(0.0, 1.0);
    let facing = ndl.min(1.0).sqrt();
    let spot = fl.intensity * atten * cone * facing;
    if spot <= 0.002 {
        return (0.0, 0.0, 0.0);
    }
    (fl.color[0] * spot, fl.color[1] * spot, fl.color[2] * spot)
}

/// Evaluates the camera-mounted spotlight in view space at span endpoint `(px, py, z)`.
#[inline(always)]
fn eval_flashlight_view(
    px: f32,
    py: f32,
    z: f32,
    nv: [f32; 3],
    fl: FlashlightParams,
) -> (u32, u32, u32) {
    let rx = (px - fl.cx) * fl.inv_focal;
    let ry = (fl.cy - py) * fl.inv_focal;
    let (r, g, b) = eval_flashlight_linear(rx, ry, z, nv, fl);
    if r <= 0.0 && g <= 0.0 && b <= 0.0 {
        return (0, 0, 0);
    }
    (
        soft_compress_256(r),
        soft_compress_256(g),
        soft_compress_256(b),
    )
}

/// Evaluates the flashlight and/or active dynamic point lights in view space at a 16 px span endpoint.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_span_dynamic_lights(
    px: f32,
    py: f32,
    z: f32,
    nv: [f32; 3],
    use_fl: bool,
    pl_mask: u32,
    fl: FlashlightParams,
    pls: PointLightsCtx<'_>,
) -> (u32, u32, u32) {
    if pl_mask == 0 {
        return if use_fl {
            eval_flashlight_view(px, py, z, nv, fl)
        } else {
            (0, 0, 0)
        };
    }

    let rx = (px - pls.cx) * pls.inv_focal;
    let ry = (pls.cy - py) * pls.inv_focal;
    let vx = rx * z;
    let vy = ry * z;

    let (mut rr, mut rg, mut rb) = if use_fl {
        eval_flashlight_linear(rx, ry, z, nv, fl)
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut mask = pl_mask;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let pl = &pls.lights[idx];
        let dx = pl.pos[0] - vx;
        let dy = pl.pos[1] - vy;
        let dz = pl.pos[2] - z;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 >= pl.range_sq {
            continue;
        }
        let (ndl, dist) = if d2 > 1e-8 {
            let dist = d2.sqrt();
            ((nv[0] * dx + nv[1] * dy + nv[2] * dz) / dist, dist)
        } else {
            (1.0, 0.0)
        };
        if ndl <= 0.0 {
            continue;
        }
        let lin = (1.0 - dist * pl.inv_range).max(0.0);
        let s = (lin * lin) * ndl;
        rr += pl.color_int[0] * s;
        rg += pl.color_int[1] * s;
        rb += pl.color_int[2] * s;
    }

    if rr <= 1e-4 && rg <= 1e-4 && rb <= 1e-4 {
        return (0, 0, 0);
    }
    (
        soft_compress_256(rr),
        soft_compress_256(rg),
        soft_compress_256(rb),
    )
}

#[inline(always)]
fn fast_floor_i64(x: f32) -> i64 {
    let i = x as i64;
    i - ((x < i as f32) as i64)
}

#[inline(always)]
fn fast_floor_nonneg_i64(x: f32) -> i64 {
    x.max(0.0) as i64
}

#[inline(always)]
fn fast_round_i64(x: f32) -> i64 {
    if x >= 0.0 {
        (x + 0.5) as i64
    } else {
        (x - 0.5) as i64
    }
}

/// Fast `floor(log2(sqrt(rho2)))` using IEEE-754 exponent bits (zero transcendental calls).
#[inline(always)]
fn mip_from_rho2(rho2: f32) -> usize {
    if rho2 <= 1.0 || !rho2.is_finite() {
        return 0;
    }
    let exp = ((rho2.to_bits() >> 23) & 0xFF) as i32 - 127;
    (exp >> 1).max(0) as usize
}

#[inline(always)]
fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

#[inline(always)]
fn vlight_to_f32(rgb: [u8; 3]) -> [f32; 3] {
    [
        (rgb[0] as u32 + (rgb[0] as u32 >> 7)) as f32,
        (rgb[1] as u32 + (rgb[1] as u32 >> 7)) as f32,
        (rgb[2] as u32 + (rgb[2] as u32 >> 7)) as f32,
    ]
}

#[inline(always)]
fn intersect_near(a: ClipVert, b: ClipVert, near: f32) -> ClipVert {
    let t = (near - a.pos.z) / (b.pos.z - a.pos.z);
    let mut pos = a.pos.lerp(b.pos, t);
    pos.z = near;
    let uv = [
        a.uv[0] + (b.uv[0] - a.uv[0]) * t,
        a.uv[1] + (b.uv[1] - a.uv[1]) * t,
    ];
    let lm_uv = [
        a.lm_uv[0] + (b.lm_uv[0] - a.lm_uv[0]) * t,
        a.lm_uv[1] + (b.lm_uv[1] - a.lm_uv[1]) * t,
    ];
    let rgb = [
        a.rgb[0] + (b.rgb[0] - a.rgb[0]) * t,
        a.rgb[1] + (b.rgb[1] - a.rgb[1]) * t,
        a.rgb[2] + (b.rgb[2] - a.rgb[2]) * t,
    ];
    ClipVert {
        pos,
        uv,
        lm_uv,
        rgb,
    }
}

/// Clips a view-space triangle against the near plane (z = near), interpolating UVs.
fn clip_near(
    v0: ClipVert,
    v1: ClipVert,
    v2: ClipVert,
    near: f32,
) -> ([(ClipVert, ClipVert, ClipVert); 2], usize) {
    let i0 = v0.pos.z >= near;
    let i1 = v1.pos.z >= near;
    let i2 = v2.pos.z >= near;
    let inside = i0 as usize + i1 as usize + i2 as usize;

    let z = ClipVert {
        pos: Vec3::ZERO,
        uv: [0.0, 0.0],
        lm_uv: [-1.0, -1.0],
        rgb: [0.0; 3],
    };
    let dummy = (z, z, z);
    match inside {
        0 => ([dummy, dummy], 0),
        3 => ([(v0, v1, v2), dummy], 1),
        1 => {
            let (a, b, c) = if i0 {
                (v0, v1, v2)
            } else if i1 {
                (v1, v2, v0)
            } else {
                (v2, v0, v1)
            };
            let ab = intersect_near(a, b, near);
            let ac = intersect_near(a, c, near);
            ([(a, ab, ac), dummy], 1)
        }
        _ => {
            // Two vertices inside: rotate so `c` is the clipped vertex
            let (a, b, c) = if !i2 {
                (v0, v1, v2)
            } else if !i0 {
                (v1, v2, v0)
            } else {
                (v2, v0, v1)
            };
            let bc = intersect_near(b, c, near);
            let ac = intersect_near(a, c, near);
            ([(a, b, bc), (a, bc, ac)], 2)
        }
    }
}

#[inline(always)]
fn scale_rgb(c: [u8; 3], k: f32) -> [u8; 3] {
    [
        (c[0] as f32 * k).clamp(0.0, 255.0) as u8,
        (c[1] as f32 * k).clamp(0.0, 255.0) as u8,
        (c[2] as f32 * k).clamp(0.0, 255.0) as u8,
    ]
}

/// Scales a packed 0x00RRGGBB color by `shade256` in 0..=256 using integer arithmetic.
#[inline(always)]
fn scale_packed(c: u32, shade256: u32) -> u32 {
    let rb = (((c & 0x00FF_00FF) * shade256) >> 8) & 0x00FF_00FF;
    let g = (((c & 0x0000_FF00) * shade256) >> 8) & 0x0000_FF00;
    rb | g
}

/// Blends two packed 0x00RRGGBB colors with t256 in 0..=256 using integer arithmetic.
#[inline(always)]
fn lerp_packed(a: u32, b: u32, t256: u32) -> u32 {
    let inv = 256 - t256;
    let rb = (((a & 0x00FF_00FF) * inv + (b & 0x00FF_00FF) * t256) >> 8) & 0x00FF_00FF;
    let g = (((a & 0x0000_FF00) * inv + (b & 0x0000_FF00) * t256) >> 8) & 0x0000_FF00;
    rb | g
}

/// Saturating additive blend of `src * (alpha256 / 256)` onto `dst` (`0x00RRGGBB`).
#[inline(always)]
fn add_packed_scaled(dst: u32, src: u32, alpha256: u32) -> u32 {
    let r = (((dst >> 16) & 0xFF) + ((((src >> 16) & 0xFF) * alpha256) >> 8)).min(255);
    let g = (((dst >> 8) & 0xFF) + ((((src >> 8) & 0xFF) * alpha256) >> 8)).min(255);
    let b = ((dst & 0xFF) + (((src & 0xFF) * alpha256) >> 8)).min(255);
    (r << 16) | (g << 8) | b
}

#[inline(always)]
fn pack_rgb(r: u8, g: u8, b: u8) -> u32 {
    ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

#[cfg(test)]
mod tests {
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
            let drawn_cached = fb_cached.draw_triangles_bvh_cached(
                &tris,
                &bvh,
                &cache,
                &[],
                None,
                None,
                &cam,
                &cfg,
            );

            assert_eq!(drawn_ref, drawn_cached);
            assert_eq!(fb_ref.color, fb_cached.color);
            assert_eq!(fb_ref.inv_z, fb_cached.inv_z);
        }
    }
}
