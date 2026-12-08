//! Dynamic scene entities (moving props, platforms, doors) decoupled from static baked geometry.

use crate::raster::Camera;
use crate::scene::Tri;
use sliver_math::Vec3;

const SHADOW_GRID: usize = 5;
const SHADOW_RES: usize = 16;
const SHADOW_PIXELS: usize = SHADOW_RES * SHADOW_RES;
pub(crate) const SHADOW_MARGIN: f32 = 1.5;

/// Smooth orthonormal basis `(t, b)` perpendicular to unit vector `n` (Duff et al. 2017, Y-up).
/// Continuous across the entire upper hemisphere (`n.y >= 0`) with no pole singularity at `+Y`.
#[inline]
pub fn shadow_basis(n: Vec3) -> (Vec3, Vec3) {
    let sign = if n.y >= 0.0 { 1.0f32 } else { -1.0f32 };
    let a = -1.0 / (sign + n.y);
    let b = n.x * n.z * a;
    let t = Vec3::new(1.0 + sign * n.x * n.x * a, -sign * n.x, sign * b);
    let bitan = Vec3::new(b, -n.z, sign + n.z * n.z * a);
    (t, bitan)
}

#[inline]
fn oct_encode(d: Vec3) -> [f32; 2] {
    let inv_l1 = 1.0 / (d.x.abs() + d.y.abs() + d.z.abs()).max(1e-6);
    let mut ox = d.x * inv_l1;
    let mut oy = d.z * inv_l1;
    if d.y < 0.0 {
        let nx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ny = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = nx;
        oy = ny;
    }
    [ox, oy]
}

#[inline]
fn oct_decode(ox: f32, oy: f32) -> Vec3 {
    let y = 1.0 - ox.abs() - oy.abs();
    let (x, z) = if y < 0.0 {
        (
            (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 },
            (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 },
        )
    } else {
        (ox, oy)
    };
    Vec3::new(x, y, z).normalize()
}

/// Precomputed bilinear lookup indices and weights for one entity's current local light direction.
#[derive(Clone, Copy, Debug)]
pub struct ShadowSlice {
    indices: [usize; 4],
    weights: [f32; 4],
}

/// Octahedral table of precomputed `16x16` soft silhouette masks shared across instances of a mesh.
#[derive(Clone, Debug)]
pub struct ShadowMaskAtlas {
    masks: Vec<u8>,
}

impl ShadowMaskAtlas {
    pub fn build(tris: &[Tri], local_radius: f32) -> Self {
        let total = SHADOW_GRID * SHADOW_GRID * SHADOW_PIXELS;
        let mut masks = vec![0u8; total];
        if tris.is_empty() || local_radius <= 1e-4 {
            return Self { masks };
        }
        let inv_r = 1.0 / local_radius;
        let span = SHADOW_RES as f32 - 2.0 * SHADOW_MARGIN;
        let mut raw = [0u8; SHADOW_PIXELS];

        for gy in 0..SHADOW_GRID {
            let oy = -1.0 + 2.0 * (gy as f32 / (SHADOW_GRID - 1) as f32);
            for gx in 0..SHADOW_GRID {
                let ox = -1.0 + 2.0 * (gx as f32 / (SHADOW_GRID - 1) as f32);
                let dir = oct_decode(ox, oy);
                let (t_axis, b_axis) = shadow_basis(dir);
                raw.fill(0);

                for tri in tris {
                    let proj = |p: Vec3| -> (f32, f32) {
                        let u = p.dot(t_axis) * inv_r;
                        let v = p.dot(b_axis) * inv_r;
                        (
                            SHADOW_MARGIN + (u * 0.5 + 0.5) * span,
                            SHADOW_MARGIN + (v * 0.5 + 0.5) * span,
                        )
                    };
                    let (x0, y0) = proj(tri.p0);
                    let (x1, y1) = proj(tri.p1);
                    let (x2, y2) = proj(tri.p2);
                    let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
                    if area.abs() < 1e-5 {
                        continue;
                    }
                    let min_x = (x0.min(x1).min(x2).floor() as isize)
                        .clamp(0, SHADOW_RES as isize - 1) as usize;
                    let max_x = (x0.max(x1).max(x2).ceil() as isize)
                        .clamp(0, SHADOW_RES as isize - 1) as usize;
                    let min_y = (y0.min(y1).min(y2).floor() as isize)
                        .clamp(0, SHADOW_RES as isize - 1) as usize;
                    let max_y = (y0.max(y1).max(y2).ceil() as isize)
                        .clamp(0, SHADOW_RES as isize - 1) as usize;

                    for py in min_y..=max_y {
                        let sy = py as f32 + 0.5;
                        for px in min_x..=max_x {
                            let sx = px as f32 + 0.5;
                            let e0 = (x1 - x0) * (sy - y0) - (y1 - y0) * (sx - x0);
                            let e1 = (x2 - x1) * (sy - y1) - (y2 - y1) * (sx - x1);
                            let e2 = (x0 - x2) * (sy - y2) - (y0 - y2) * (sx - x2);
                            if (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0)
                                || (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0)
                            {
                                raw[py * SHADOW_RES + px] = 255;
                            }
                        }
                    }
                }

                // One 3x3 Gaussian-weighted blur pass for soft penumbra edges.
                let dst = &mut masks[(gy * SHADOW_GRID + gx) * SHADOW_PIXELS..][..SHADOW_PIXELS];
                for y in 0..SHADOW_RES {
                    let y0 = y.saturating_sub(1);
                    let y2 = (y + 1).min(SHADOW_RES - 1);
                    for x in 0..SHADOW_RES {
                        if x == 0 || y == 0 || x == SHADOW_RES - 1 || y == SHADOW_RES - 1 {
                            dst[y * SHADOW_RES + x] = 0;
                            continue;
                        }
                        let x0 = x.saturating_sub(1);
                        let x2 = (x + 1).min(SHADOW_RES - 1);
                        let sum = u32::from(raw[y0 * SHADOW_RES + x0])
                            + 2 * u32::from(raw[y0 * SHADOW_RES + x])
                            + u32::from(raw[y0 * SHADOW_RES + x2])
                            + 2 * u32::from(raw[y * SHADOW_RES + x0])
                            + 4 * u32::from(raw[y * SHADOW_RES + x])
                            + 2 * u32::from(raw[y * SHADOW_RES + x2])
                            + u32::from(raw[y2 * SHADOW_RES + x0])
                            + 2 * u32::from(raw[y2 * SHADOW_RES + x])
                            + u32::from(raw[y2 * SHADOW_RES + x2]);
                        dst[y * SHADOW_RES + x] = ((sum + 8) >> 4) as u8;
                    }
                }
            }
        }
        Self { masks }
    }

    /// Resolves the 4 octahedral neighbor masks and bilinear weights for `local_to_light`.
    #[inline]
    pub fn prepare_slice(&self, local_to_light: Vec3) -> ShadowSlice {
        let [ox, oy] = oct_encode(local_to_light);
        let max_g = (SHADOW_GRID - 1) as f32;
        let gx = ((ox * 0.5 + 0.5) * max_g).clamp(0.0, max_g);
        let gy = ((oy * 0.5 + 0.5) * max_g).clamp(0.0, max_g);
        let ix0 = (gx.floor() as usize).min(SHADOW_GRID - 1);
        let iy0 = (gy.floor() as usize).min(SHADOW_GRID - 1);
        let ix1 = (ix0 + 1).min(SHADOW_GRID - 1);
        let iy1 = (iy0 + 1).min(SHADOW_GRID - 1);
        let fx = gx - ix0 as f32;
        let fy = gy - iy0 as f32;
        ShadowSlice {
            indices: [
                (iy0 * SHADOW_GRID + ix0) * SHADOW_PIXELS,
                (iy0 * SHADOW_GRID + ix1) * SHADOW_PIXELS,
                (iy1 * SHADOW_GRID + ix0) * SHADOW_PIXELS,
                (iy1 * SHADOW_GRID + ix1) * SHADOW_PIXELS,
            ],
            weights: [
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            ],
        }
    }

    /// Samples shadow opacity in `[0.0, 1.0]` for normalized plane coordinates `su, sv in (-1, 1)`.
    #[inline]
    pub fn sample(&self, slice: &ShadowSlice, su: f32, sv: f32) -> f32 {
        let span = SHADOW_RES as f32 - 2.0 * SHADOW_MARGIN;
        let max_p = (SHADOW_RES - 1) as f32;
        let fx = (SHADOW_MARGIN + (su * 0.5 + 0.5) * span - 0.5).clamp(0.0, max_p);
        let fy = (SHADOW_MARGIN + (sv * 0.5 + 0.5) * span - 0.5).clamp(0.0, max_p);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(SHADOW_RES - 1);
        let y1 = (y0 + 1).min(SHADOW_RES - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let o00 = y0 * SHADOW_RES + x0;
        let o10 = y0 * SHADOW_RES + x1;
        let o01 = y1 * SHADOW_RES + x0;
        let o11 = y1 * SHADOW_RES + x1;

        let mut acc = 0.0f32;
        for k in 0..4 {
            let w = slice.weights[k];
            if w <= 1e-5 {
                continue;
            }
            let base = slice.indices[k];
            let v = f32::from(self.masks[base + o00]) * w00
                + f32::from(self.masks[base + o10]) * w10
                + f32::from(self.masks[base + o01]) * w01
                + f32::from(self.masks[base + o11]) * w11;
            acc += v * w;
        }
        acc * (1.0 / 255.0)
    }

    /// Blends the 4 octahedral neighbor masks for `local_to_light` into a `16x16` decal mask.
    pub fn bake_mask(&self, local_to_light: Vec3) -> [u8; SHADOW_PIXELS] {
        let slice = self.prepare_slice(local_to_light);
        let mut out = [0u8; SHADOW_PIXELS];
        for (i, dst) in out.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for k in 0..4 {
                let w = slice.weights[k];
                if w > 1e-5 {
                    acc += f32::from(self.masks[slice.indices[k] + i]) * w;
                }
            }
            *dst = acc.round().clamp(0.0, 255.0) as u8;
        }
        out
    }
}

/// Rigid transform from local mesh space to world space (`scale -> pitch -> yaw -> translate`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub pos: Vec3,
    /// Rotation around +Y in radians (matches `Vec3::rotate_y`).
    pub yaw: f32,
    /// Rotation around local +X in radians.
    pub pitch: f32,
    pub scale: f32,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            scale: 1.0,
        }
    }
}

impl Transform {
    pub fn from_pos(pos: Vec3) -> Self {
        Self {
            pos,
            ..Self::default()
        }
    }

    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let mut v = p * self.scale;
        if self.pitch != 0.0 {
            let (sp, cp) = self.pitch.sin_cos();
            v = Vec3::new(v.x, v.y * cp - v.z * sp, v.y * sp + v.z * cp);
        }
        if self.yaw != 0.0 {
            v = v.rotate_y(self.yaw);
        }
        self.pos + v
    }

    /// Rotates a local-space direction vector into world space (pitch then yaw).
    #[inline]
    pub fn rotate_dir(&self, mut v: Vec3) -> Vec3 {
        if self.pitch != 0.0 {
            let (sp, cp) = self.pitch.sin_cos();
            v = Vec3::new(v.x, v.y * cp - v.z * sp, v.y * sp + v.z * cp);
        }
        if self.yaw != 0.0 {
            v = v.rotate_y(self.yaw);
        }
        v
    }

    /// Rotates a world-space direction vector into the entity's local frame (inverse of pitch+yaw).
    #[inline]
    pub fn inv_rotate_dir(&self, mut v: Vec3) -> Vec3 {
        if self.yaw != 0.0 {
            v = v.rotate_y(-self.yaw);
        }
        if self.pitch != 0.0 {
            let (sp, cp) = (-self.pitch).sin_cos();
            v = Vec3::new(v.x, v.y * cp - v.z * sp, v.y * sp + v.z * cp);
        }
        v
    }
}

/// Reusable local-space triangle mesh shared by one or more `Entity` instances.
#[derive(Clone, Debug)]
pub struct DynamicMesh {
    pub tris: Vec<Tri>,
    /// Bounding sphere radius around the local origin `(0, 0, 0)`.
    pub local_radius: f32,
    pub shadow_masks: ShadowMaskAtlas,
}

impl DynamicMesh {
    pub fn from_tris(tris: Vec<Tri>) -> Self {
        let mut max_r2 = 0.0f32;
        for t in &tris {
            for p in [t.p0, t.p1, t.p2] {
                max_r2 = max_r2.max(p.dot(p));
            }
        }
        let local_radius = max_r2.sqrt();
        let shadow_masks = ShadowMaskAtlas::build(&tris, local_radius);
        Self {
            tris,
            local_radius,
            shadow_masks,
        }
    }

    /// Outward-facing CCW box centered at the local origin.
    pub fn box_mesh(half_extents: Vec3, color: [u8; 3]) -> Self {
        let (hx, hy, hz) = (half_extents.x, half_extents.y, half_extents.z);
        let mut tris = Vec::with_capacity(12);
        let mut quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
            tris.push(Tri::new(a, b, c, color));
            tris.push(Tri::new(a, c, d, color));
        };

        // +Z / -Z
        quad(
            Vec3::new(-hx, -hy, hz),
            Vec3::new(hx, -hy, hz),
            Vec3::new(hx, hy, hz),
            Vec3::new(-hx, hy, hz),
        );
        quad(
            Vec3::new(hx, -hy, -hz),
            Vec3::new(-hx, -hy, -hz),
            Vec3::new(-hx, hy, -hz),
            Vec3::new(hx, hy, -hz),
        );
        // +X / -X
        quad(
            Vec3::new(hx, -hy, hz),
            Vec3::new(hx, -hy, -hz),
            Vec3::new(hx, hy, -hz),
            Vec3::new(hx, hy, hz),
        );
        quad(
            Vec3::new(-hx, -hy, -hz),
            Vec3::new(-hx, -hy, hz),
            Vec3::new(-hx, hy, hz),
            Vec3::new(-hx, hy, -hz),
        );
        // +Y / -Y
        quad(
            Vec3::new(-hx, hy, -hz),
            Vec3::new(-hx, hy, hz),
            Vec3::new(hx, hy, hz),
            Vec3::new(hx, hy, -hz),
        );
        quad(
            Vec3::new(-hx, -hy, -hz),
            Vec3::new(hx, -hy, -hz),
            Vec3::new(hx, -hy, hz),
            Vec3::new(-hx, -hy, hz),
        );

        Self::from_tris(tris)
    }

    /// Two-tone octahedron centered at the local origin.
    pub fn octahedron(radius: f32, half_height: f32, c1: [u8; 3], c2: [u8; 3]) -> Self {
        let top = Vec3::new(0.0, half_height, 0.0);
        let bot = Vec3::new(0.0, -half_height, 0.0);
        let r = [
            Vec3::new(radius, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -radius),
            Vec3::new(-radius, 0.0, 0.0),
            Vec3::new(0.0, 0.0, radius),
        ];
        let tris = vec![
            Tri::new(r[0], r[1], top, c1),
            Tri::new(r[1], r[2], top, c2),
            Tri::new(r[2], r[3], top, c1),
            Tri::new(r[3], r[0], top, c2),
            Tri::new(r[1], r[0], bot, c2),
            Tri::new(r[2], r[1], bot, c1),
            Tri::new(r[3], r[2], bot, c2),
            Tri::new(r[0], r[3], bot, c1),
        ];
        Self::from_tris(tris)
    }
}

/// Built-in deterministic motion controllers for dynamic entities.
#[derive(Clone, Copy, Debug)]
pub enum EntityMotion {
    Static,
    Spin {
        yaw_speed: f32,
        bob_amp: f32,
        bob_freq: f32,
        base_y: f32,
    },
    /// Smooth sinusoidal shuttle between `start` and `end`.
    PingPong {
        start: Vec3,
        end: Vec3,
        speed: f32,
        phase: f32,
    },
    /// Interactive sliding door or lift between `closed_pos` and `open_pos`.
    Door {
        closed_pos: Vec3,
        open_pos: Vec3,
        speed: f32,
        open_t: f32,
        target_open: bool,
        auto_close_delay: f32,
        open_hold: f32,
    },
}

/// One active dynamic object in the world.
#[derive(Clone, Copy, Debug)]
pub struct Entity {
    pub mesh_id: usize,
    pub transform: Transform,
    pub motion: EntityMotion,
    pub solid: bool,
    pub visible: bool,
    pub casts_shadow: bool,
}

impl Entity {
    pub fn new(mesh_id: usize, transform: Transform, motion: EntityMotion, solid: bool) -> Self {
        Self {
            mesh_id,
            transform,
            motion,
            solid,
            visible: true,
            casts_shadow: true,
        }
    }

    #[inline]
    pub fn world_radius(&self, mesh: &DynamicMesh) -> f32 {
        mesh.local_radius * self.transform.scale.abs()
    }

    pub fn update(&mut self, dt: f32, elapsed: f32) {
        match &mut self.motion {
            EntityMotion::Static => {}
            EntityMotion::Spin {
                yaw_speed,
                bob_amp,
                bob_freq,
                base_y,
            } => {
                self.transform.yaw += *yaw_speed * dt;
                if *bob_amp != 0.0 {
                    self.transform.pos.y = *base_y + (elapsed * *bob_freq).sin() * *bob_amp;
                }
            }
            EntityMotion::PingPong {
                start,
                end,
                speed,
                phase,
            } => {
                let u = 0.5 - 0.5 * (elapsed * *speed + *phase).cos();
                self.transform.pos = *start + (*end - *start) * u;
            }
            EntityMotion::Door {
                closed_pos,
                open_pos,
                speed,
                open_t,
                target_open,
                auto_close_delay,
                open_hold,
            } => {
                if *target_open {
                    *open_t = (*open_t + *speed * dt).min(1.0);
                    if *open_t >= 1.0 && *auto_close_delay > 0.0 {
                        *open_hold += dt;
                        if *open_hold >= *auto_close_delay {
                            *target_open = false;
                            *open_hold = 0.0;
                        }
                    }
                } else {
                    *open_hold = 0.0;
                    *open_t = (*open_t - *speed * dt).max(0.0);
                }
                let t = *open_t;
                let smooth = t * t * (3.0 - 2.0 * t);
                self.transform.pos = *closed_pos + (*open_pos - *closed_pos) * smooth;
            }
        }
    }

    /// Toggles a `Door` entity's target state; returns `true` if this entity is a door.
    pub fn trigger_door(&mut self) -> bool {
        if let EntityMotion::Door {
            target_open,
            open_hold,
            ..
        } = &mut self.motion
        {
            *target_open = !*target_open;
            *open_hold = 0.0;
            true
        } else {
            false
        }
    }
}

/// Slice range inside the engine's reusable dynamic triangle buffer for one visible entity.
#[derive(Clone, Copy, Debug)]
pub struct EntityDrawSpan {
    pub start: usize,
    pub end: usize,
    pub center: Vec3,
}

/// Container for dynamic meshes and active entities.
#[derive(Default)]
pub struct EntityWorld {
    pub meshes: Vec<DynamicMesh>,
    pub entities: Vec<Entity>,
}

impl EntityWorld {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.meshes.clear();
        self.entities.clear();
    }

    pub fn add_mesh(&mut self, mesh: DynamicMesh) -> usize {
        let id = self.meshes.len();
        self.meshes.push(mesh);
        id
    }

    pub fn spawn(&mut self, entity: Entity) -> usize {
        let id = self.entities.len();
        self.entities.push(entity);
        id
    }

    pub fn update(&mut self, dt: f32, elapsed: f32) {
        for e in &mut self.entities {
            e.update(dt, elapsed);
        }
    }

    /// Triggers the closest `Door` entity within `max_dist` of `pos`.
    pub fn trigger_nearest_door(&mut self, pos: Vec3, max_dist: f32) -> bool {
        let max_d2 = max_dist * max_dist;
        let mut best = None;
        let mut best_d2 = max_d2;
        for (idx, e) in self.entities.iter().enumerate() {
            if matches!(e.motion, EntityMotion::Door { .. }) {
                let d = e.transform.pos - pos;
                let d2 = d.dot(d);
                if d2 <= best_d2 {
                    best_d2 = d2;
                    best = Some(idx);
                }
            }
        }
        best.is_some_and(|i| self.entities[i].trigger_door())
    }

    /// Collects world-space triangles of solid entities whose bounding sphere intersects
    /// `(center, radius)`, writing `(tri_start, tri_end, entity_idx)` ranges to `out_spans`.
    pub fn emit_solid_tris_near(
        &self,
        center: Vec3,
        radius: f32,
        out_tris: &mut Vec<Tri>,
        out_spans: &mut Vec<(usize, usize, usize)>,
    ) {
        out_tris.clear();
        out_spans.clear();
        for (eid, e) in self.entities.iter().enumerate() {
            if !e.solid {
                continue;
            }
            let Some(mesh) = self.meshes.get(e.mesh_id) else {
                continue;
            };
            let sum_r = e.world_radius(mesh) + radius;
            let d = e.transform.pos - center;
            if d.dot(d) > sum_r * sum_r {
                continue;
            }
            let start = out_tris.len();
            for &src in &mesh.tris {
                let mut tri = src;
                tri.p0 = e.transform.transform_point(src.p0);
                tri.p1 = e.transform.transform_point(src.p1);
                tri.p2 = e.transform.transform_point(src.p2);
                out_tris.push(tri);
            }
            out_spans.push((start, out_tris.len(), eid));
        }
    }

    /// Frustum-culls entities against `cam` (with stereo IPD slack) and writes transformed
    /// world-space triangles into reusable `out_tris` and `out_spans` buffers.
    pub fn emit_visible_tris(
        &self,
        cam: &Camera,
        width: usize,
        height: usize,
        out_tris: &mut Vec<Tri>,
        out_spans: &mut Vec<EntityDrawSpan>,
    ) {
        out_tris.clear();
        out_spans.clear();
        if self.entities.is_empty() || width == 0 || height == 0 {
            return;
        }

        let (right, up, forward) = cam.basis();
        let tan_y = (cam.fov_y_rad * 0.5).tan();
        let tan_x = tan_y * (width as f32 / height as f32);
        let inv_nx = 1.0 / (1.0 + tan_x * tan_x).sqrt();
        let inv_ny = 1.0 / (1.0 + tan_y * tan_y).sqrt();
        // Extra radial slack ensures neither eye in SBS mode pops an entity at the screen edge.
        const SBS_MARGIN: f32 = 0.20;

        for e in &self.entities {
            if !e.visible {
                continue;
            }
            let Some(mesh) = self.meshes.get(e.mesh_id) else {
                continue;
            };
            let r = e.world_radius(mesh) + SBS_MARGIN;
            let vc = cam.world_to_view(e.transform.pos, right, up, forward);
            if vc.z + r < cam.near {
                continue;
            }
            if (vc.z * tan_x - vc.x) * inv_nx < -r || (vc.z * tan_x + vc.x) * inv_nx < -r {
                continue;
            }
            if (vc.z * tan_y - vc.y) * inv_ny < -r || (vc.z * tan_y + vc.y) * inv_ny < -r {
                continue;
            }

            let start = out_tris.len();
            for &src in &mesh.tris {
                let mut tri = src;
                tri.p0 = e.transform.transform_point(src.p0);
                tri.p1 = e.transform.transform_point(src.p1);
                tri.p2 = e.transform.transform_point(src.p2);
                tri.lm_uv = [[-1.0, -1.0]; 3];
                out_tris.push(tri);
            }
            let shade_center = match e.motion {
                EntityMotion::Door { closed_pos, .. } => closed_pos,
                _ => e.transform.pos,
            };
            out_spans.push(EntityDrawSpan {
                start,
                end: out_tris.len(),
                center: shade_center,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_culling_keeps_front_entity_and_skips_behind_camera() {
        let mut world = EntityWorld::new();
        let box_id = world.add_mesh(DynamicMesh::box_mesh(
            Vec3::new(0.5, 0.5, 0.5),
            [200, 120, 80],
        ));
        world.spawn(Entity::new(
            box_id,
            Transform::from_pos(Vec3::new(0.0, 0.0, -5.0)),
            EntityMotion::Static,
            true,
        ));
        world.spawn(Entity::new(
            box_id,
            Transform::from_pos(Vec3::new(0.0, 0.0, 5.0)),
            EntityMotion::Static,
            true,
        ));

        let cam = Camera {
            pos: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            fov_y_rad: 68.0_f32.to_radians(),
            near: 0.12,
        };
        let mut tris = Vec::new();
        let mut spans = Vec::new();
        world.emit_visible_tris(&cam, 320, 180, &mut tris, &mut spans);

        assert_eq!(spans.len(), 1);
        assert_eq!(tris.len(), 12);
        assert!((spans[0].center.z + 5.0).abs() < 1e-5);
    }

    #[test]
    fn door_opens_holds_and_auto_closes() {
        let mut world = EntityWorld::new();
        let mesh_id = world.add_mesh(DynamicMesh::box_mesh(
            Vec3::new(1.0, 1.5, 0.15),
            [140, 140, 150],
        ));
        let closed = Vec3::new(0.0, 1.5, 0.0);
        let open = Vec3::new(0.0, 4.0, 0.0);
        world.spawn(Entity::new(
            mesh_id,
            Transform::from_pos(closed),
            EntityMotion::Door {
                closed_pos: closed,
                open_pos: open,
                speed: 2.0,
                open_t: 0.0,
                target_open: false,
                auto_close_delay: 1.0,
                open_hold: 0.0,
            },
            true,
        ));

        assert!(world.trigger_nearest_door(Vec3::new(0.0, 1.5, 1.0), 3.0));
        world.update(0.6, 0.6);
        assert!((world.entities[0].transform.pos.y - open.y).abs() < 1e-4);

        // Hold past auto_close_delay and let it close back down.
        world.update(1.1, 1.7);
        world.update(0.6, 2.3);
        assert!((world.entities[0].transform.pos.y - closed.y).abs() < 1e-4);
    }

    #[test]
    fn octahedral_shadow_mask_captures_box_silhouette_and_roundtrips_directions() {
        for dir in [
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.6, 0.8, 0.0),
            Vec3::new(-0.3, 0.7, 0.648).normalize(),
            Vec3::new(0.4, -0.5, -0.768).normalize(),
        ] {
            let enc = oct_encode(dir);
            let dec = oct_decode(enc[0], enc[1]);
            assert!(
                (dec - dir).len() < 1e-4,
                "roundtrip mismatch for {dir:?}: {dec:?}"
            );
        }

        let mesh = DynamicMesh::box_mesh(Vec3::new(0.5, 0.5, 0.5), [180, 180, 180]);
        let slice = mesh.shadow_masks.prepare_slice(Vec3::new(0.0, 1.0, 0.0));
        assert!(mesh.shadow_masks.sample(&slice, 0.0, 0.0) > 0.85);
        assert!(mesh.shadow_masks.sample(&slice, 0.98, 0.98) < 0.25);
    }
}
