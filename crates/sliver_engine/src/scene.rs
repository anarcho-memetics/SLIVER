use sliver_math::{ChordSliver, Vec3};
use std::fs;
use std::path::Path;

pub const NO_TEX: u16 = u16::MAX;
pub const SKY_TEX: u16 = u16::MAX - 1;

/// Bitflags describing UE1-style surface material behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaterialFlags(pub u8);

impl MaterialFlags {
    pub const NONE: Self = Self(0);
    pub const UNLIT: Self = Self(1 << 0);
    pub const TWO_SIDED: Self = Self(1 << 1);
    pub const MASKED: Self = Self(1 << 2);
    pub const TRANSLUCENT: Self = Self(1 << 3);
    pub const ADDITIVE: Self = Self(1 << 4);
    pub const SCROLL_UV: Self = Self(1 << 5);
    pub const EMISSIVE: Self = Self(1 << 6);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// Scene material metadata parsed from `.mtl` (used by `.obj` maps and upcoming 4.3B render passes).
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub diffuse: [u8; 3],
    pub emissive: [f32; 3],
    pub opacity: f32,
    pub tex_id: u16,
    pub flags: MaterialFlags,
    pub scroll_speed: [f32; 2],
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".into(),
            diffuse: [168, 178, 190],
            emissive: [0.0; 3],
            opacity: 1.0,
            tex_id: NO_TEX,
            flags: MaterialFlags::NONE,
            scroll_speed: [0.0, 0.0],
        }
    }
}
/// Encodes UV scroll velocity (texture wraps per second) into compact `i8` fixed-point (`1/32` steps).
#[inline]
pub fn encode_scroll_speed(speed: [f32; 2]) -> [i8; 2] {
    [
        (speed[0] * 32.0).round().clamp(-127.0, 127.0) as i8,
        (speed[1] * 32.0).round().clamp(-127.0, 127.0) as i8,
    ]
}

/// Unreal 1-style 3D Skybox (`SkyZoneInfo`) rendered before the main world pass.
#[derive(Clone, Debug)]
pub struct Skybox3D {
    pub tris: Vec<Tri>,
    pub textures: Vec<Texture>,
    /// Reference camera origin inside the skybox room.
    pub origin: Vec3,
    /// World-to-skybox position parallax (`0.0` = infinite sky, `0.01..0.05` = subtle depth).
    pub parallax: f32,
    /// Slow sky rotation speed around +Y in radians/sec.
    pub yaw_speed: f32,
}

impl Skybox3D {
    /// Built-in twilight 3D skybox with distant mountains, moon glow, and two scrolling cloud layers.
    pub fn procedural_dusk() -> Self {
        let mut cloud_px = Vec::with_capacity(64 * 64);
        for y in 0..64 {
            let fy = (y as f32) * (std::f32::consts::TAU / 64.0);
            for x in 0..64 {
                let fx = (x as f32) * (std::f32::consts::TAU / 64.0);
                let v = 0.50
                    + 0.24 * (fx + (fy * 2.0).sin() * 0.6).sin()
                    + 0.18 * (fy * 2.0 - fx).cos()
                    + 0.12 * (fx * 3.0 + fy * 2.0).sin()
                    + 0.08 * (fx * 2.0 - fy * 4.0).cos();
                let density = ((v - 0.50) * 2.4).clamp(0.0, 1.0);
                let alpha = (density * density * 190.0).round() as u32;
                let base = (190.0 + 55.0 * density).round() as u32;
                let r = base.min(255);
                let g = (base * 88 / 100).min(255);
                let b = (base * 95 / 100).min(255);
                cloud_px.push((alpha << 24) | (r << 16) | (g << 8) | b);
            }
        }
        let textures = vec![Texture::new_with_alpha(64, 64, cloud_px)];

        let mut tris = Vec::new();
        let mut push_unlit = |p0: Vec3, p1: Vec3, p2: Vec3, col: [u8; 3]| {
            let mut t = Tri::new(p0, p1, p2, col);
            t.mat_flags = MaterialFlags::UNLIT;
            tris.push(t);
        };

        // 1) Inward-facing twilight sky dome (16 segments, 5 elevation bands + caps).
        const SEGS: usize = 16;
        const R: f32 = 42.0;
        let rings: [(f32, [u8; 3]); 5] = [
            (-25.0_f32.to_radians(), [18, 22, 34]),
            (0.0_f32.to_radians(), [62, 54, 82]),
            (16.0_f32.to_radians(), [44, 48, 86]),
            (42.0_f32.to_radians(), [22, 32, 64]),
            (70.0_f32.to_radians(), [12, 18, 42]),
        ];
        let ring_pt = |seg: usize, elev: f32| -> Vec3 {
            let a = (seg % SEGS) as f32 * (std::f32::consts::TAU / SEGS as f32);
            let ce = elev.cos();
            Vec3::new(R * ce * a.cos(), R * elev.sin(), R * ce * a.sin())
        };
        for band in 0..rings.len() - 1 {
            let (e0, c0) = rings[band];
            let (e1, c1) = rings[band + 1];
            let col = [
                ((u16::from(c0[0]) + u16::from(c1[0])) / 2) as u8,
                ((u16::from(c0[1]) + u16::from(c1[1])) / 2) as u8,
                ((u16::from(c0[2]) + u16::from(c1[2])) / 2) as u8,
            ];
            for s in 0..SEGS {
                let p0 = ring_pt(s, e0);
                let p1 = ring_pt(s + 1, e0);
                let p2 = ring_pt(s + 1, e1);
                let p3 = ring_pt(s, e1);
                push_unlit(p0, p1, p2, col);
                push_unlit(p0, p2, p3, col);
            }
        }
        let zenith = Vec3::new(0.0, R, 0.0);
        let nadir = Vec3::new(0.0, -R, 0.0);
        for s in 0..SEGS {
            push_unlit(
                ring_pt(s, rings[4].0),
                ring_pt(s + 1, rings[4].0),
                zenith,
                [10, 14, 34],
            );
            push_unlit(
                ring_pt(s + 1, rings[0].0),
                ring_pt(s, rings[0].0),
                nadir,
                [14, 16, 26],
            );
        }

        // 2) Distant mountain ridge silhouette ring.
        const M_SEGS: usize = 20;
        const MR: f32 = 30.0;
        for s in 0..M_SEGS {
            let a0 = s as f32 * (std::f32::consts::TAU / M_SEGS as f32);
            let a1 = (s + 1) as f32 * (std::f32::consts::TAU / M_SEGS as f32);
            let am = 0.5 * (a0 + a1);
            let peak_h =
                3.2 + 3.4 * ((s as f32 * 1.73).sin().abs()) + 1.4 * ((s as f32 * 3.1).cos().abs());
            let p0 = Vec3::new(MR * a0.cos(), -5.0, MR * a0.sin());
            let p1 = Vec3::new(MR * a1.cos(), -5.0, MR * a1.sin());
            let pk = Vec3::new(MR * am.cos(), peak_h, MR * am.sin());
            let shade = 20 + ((s * 7) % 10) as u8;
            push_unlit(p0, p1, pk, [shade, shade + 4, shade + 14]);
        }

        // 3) Glowing moon disc (additive unlit quad).
        let moon_dir = Vec3::new(0.42, 0.44, -0.79).normalize();
        let moon_c = moon_dir * 35.0;
        let right = moon_dir.cross(Vec3::new(0.0, 1.0, 0.0)).normalize();
        let up = right.cross(moon_dir);
        let hs = 2.6;
        let m0 = moon_c - right * hs - up * hs;
        let m1 = moon_c + right * hs - up * hs;
        let m2 = moon_c + right * hs + up * hs;
        let m3 = moon_c - right * hs + up * hs;
        for (a, b, c) in [(m0, m1, m2), (m0, m2, m3)] {
            let mut t = Tri::new(a, b, c, [255, 224, 178]);
            t.mat_flags = MaterialFlags(MaterialFlags::UNLIT.0 | MaterialFlags::ADDITIVE.0);
            t.opacity = 210;
            tris.push(t);
        }

        // 4) Two scrolling translucent cloud layers overhead.
        let layers = [
            (17.5_f32, 180u8, [3i8, 1i8], 192.0_f32),
            (13.5_f32, 145u8, [7i8, -2i8], 256.0_f32),
        ];
        for (cy, op, scroll, uv_span) in layers {
            let ext = 36.0;
            let a = Vec3::new(-ext, cy, -ext);
            let b = Vec3::new(ext, cy, -ext);
            let c = Vec3::new(ext, cy, ext);
            let d = Vec3::new(-ext, cy, ext);
            for (p0, p1, p2, uv0, uv1, uv2) in [
                (a, b, c, [0.0, 0.0], [uv_span, 0.0], [uv_span, uv_span]),
                (a, c, d, [0.0, 0.0], [uv_span, uv_span], [0.0, uv_span]),
            ] {
                let mut t = Tri::new_textured(p0, p1, p2, uv0, uv1, uv2, [255, 255, 255], 0, 255);
                t.mat_flags = MaterialFlags(
                    MaterialFlags::TRANSLUCENT.0
                        | MaterialFlags::UNLIT.0
                        | MaterialFlags::SCROLL_UV.0,
                );
                t.opacity = op;
                t.scroll_uv = scroll;
                tris.push(t);
            }
        }

        Self {
            tris,
            textures,
            origin: Vec3::ZERO,
            parallax: 0.02,
            yaw_speed: 0.008,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MipLevel {
    pub w_mask: usize,
    pub h_mask: usize,
    pub w_shift: u32,
    pub pixels: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct Texture {
    pub width: usize,
    pub height: usize,
    /// Packed `0x00RRGGBB` (opaque) or `0xAARRGGBB` (when `has_alpha`) texels in row-major order.
    pub pixels: Vec<u32>,
    /// `(width - 1, height - 1, width.trailing_zeros())` when both dimensions are powers of two.
    pub pow2: Option<(usize, usize, u32)>,
    /// Downsampled mip chain (levels 1..=N) for power-of-two textures.
    pub mips: Vec<MipLevel>,
    /// True when the top 8 bits of each texel hold an alpha channel (`0..=255`).
    pub has_alpha: bool,
}

impl Texture {
    pub fn new(width: usize, height: usize, pixels: Vec<u32>) -> Self {
        Self::from_pixels(width, height, pixels, false)
    }

    pub fn new_with_alpha(width: usize, height: usize, pixels: Vec<u32>) -> Self {
        Self::from_pixels(width, height, pixels, true)
    }

    fn from_pixels(width: usize, height: usize, pixels: Vec<u32>, has_alpha: bool) -> Self {
        debug_assert_eq!(pixels.len(), width * height);
        let pow2 = if width > 0 && height > 0 && width.is_power_of_two() && height.is_power_of_two()
        {
            Some((width - 1, height - 1, width.trailing_zeros()))
        } else {
            None
        };

        let mut mips: Vec<MipLevel> = Vec::new();
        if pow2.is_some() {
            let mut prev_w = width;
            let mut prev_h = height;
            // Stop once either side hits 1 so U and V scale uniformly by 2^-mip.
            while prev_w > 1 && prev_h > 1 {
                let nw = prev_w >> 1;
                let nh = prev_h >> 1;
                let next_pixels = {
                    let src: &[u32] = match mips.last() {
                        Some(lvl) => &lvl.pixels,
                        None => &pixels,
                    };
                    let mut out = Vec::with_capacity(nw * nh);
                    for y in 0..nh {
                        let r0 = (y * 2) * prev_w;
                        let r1 = r0 + prev_w;
                        for x in 0..nw {
                            let x0 = x * 2;
                            out.push(avg4_packed(
                                src[r0 + x0],
                                src[r0 + x0 + 1],
                                src[r1 + x0],
                                src[r1 + x0 + 1],
                            ));
                        }
                    }
                    out
                };
                mips.push(MipLevel {
                    w_mask: nw - 1,
                    h_mask: nh - 1,
                    w_shift: nw.trailing_zeros(),
                    pixels: next_pixels,
                });
                prev_w = nw;
                prev_h = nh;
            }
        }

        Self {
            width,
            height,
            pixels,
            pow2,
            mips,
            has_alpha,
        }
    }

    /// Returns `(pixels, w_mask, h_mask, w_shift, actual_mip)` for a power-of-two texture.
    #[inline(always)]
    pub fn pow2_mip(&self, requested: usize) -> (&[u32], usize, usize, u32, u32) {
        if requested == 0 || self.mips.is_empty() {
            let (wm, hm, ws) = self.pow2.unwrap_or((0, 0, 0));
            (&self.pixels, wm, hm, ws, 0)
        } else {
            let idx = (requested - 1).min(self.mips.len() - 1);
            let m = &self.mips[idx];
            (&m.pixels, m.w_mask, m.h_mask, m.w_shift, (idx + 1) as u32)
        }
    }
}

/// Nearest power of two to `n` in log space (compares `n` with the geometric mean).
fn nearest_pow2(n: usize) -> usize {
    let lo = if n.is_power_of_two() {
        n
    } else {
        n.next_power_of_two() >> 1
    };
    if n * n > 2 * lo * lo { lo * 2 } else { lo }
}

impl Texture {
    /// Bilinear resample to `nw x nh` with wrap-around, so tiling textures stay seamless.
    fn resampled(&self, nw: usize, nh: usize) -> Self {
        let (w, h) = (self.width, self.height);
        let mut out = Vec::with_capacity(nw * nh);
        for y in 0..nh {
            let fy = (y as f32 + 0.5) * h as f32 / nh as f32 - 0.5;
            let y0 = fy.floor();
            let wy = ((fy - y0) * 256.0) as u32;
            let y0 = (y0 as isize).rem_euclid(h as isize) as usize;
            let y1 = (y0 + 1) % h;
            for x in 0..nw {
                let fx = (x as f32 + 0.5) * w as f32 / nw as f32 - 0.5;
                let x0 = fx.floor();
                let wx = ((fx - x0) * 256.0) as u32;
                let x0 = (x0 as isize).rem_euclid(w as isize) as usize;
                let x1 = (x0 + 1) % w;
                let (a, b) = (self.pixels[y0 * w + x0], self.pixels[y0 * w + x1]);
                let (c, d) = (self.pixels[y1 * w + x0], self.pixels[y1 * w + x1]);
                let mut texel = 0u32;
                for shift in [0u32, 8, 16, 24] {
                    let ch = |t: u32| (t >> shift) & 0xFF;
                    let top = ch(a) * (256 - wx) + ch(b) * wx;
                    let bot = ch(c) * (256 - wx) + ch(d) * wx;
                    let v = (top * (256 - wy) + bot * wy + (1 << 15)) >> 16;
                    texel |= v.min(255) << shift;
                }
                out.push(texel);
            }
        }
        Self::from_pixels(nw, nh, out, self.has_alpha)
    }
}

/// Resamples every non-power-of-two texture to the nearest power of two and rescales the texel
/// space UVs of `tris` to match. Power-of-two textures get mipmaps and the fast sampling path;
/// the others pay two integer divisions per pixel and always read the full-resolution image.
/// Returns how many textures changed.
pub fn make_textures_pow2(textures: &mut [Texture], tris: &mut [Tri]) -> usize {
    let mut scale: Vec<Option<[f32; 2]>> = vec![None; textures.len()];
    let mut changed = 0;
    for (tex, slot) in textures.iter_mut().zip(scale.iter_mut()) {
        if tex.pow2.is_some() || tex.width == 0 || tex.height == 0 {
            continue;
        }
        let (nw, nh) = (nearest_pow2(tex.width), nearest_pow2(tex.height));
        *slot = Some([nw as f32 / tex.width as f32, nh as f32 / tex.height as f32]);
        *tex = tex.resampled(nw, nh);
        changed += 1;
    }
    if changed > 0 {
        for tri in tris.iter_mut() {
            if let Some(Some([su, sv])) = scale.get(usize::from(tri.tex_id)) {
                for uv in [&mut tri.uv0, &mut tri.uv1, &mut tri.uv2] {
                    uv[0] *= su;
                    uv[1] *= sv;
                }
            }
        }
    }
    changed
}

#[inline]
fn avg4_packed(a: u32, b: u32, c: u32, d: u32) -> u32 {
    let al =
        (((a >> 24) & 0xFF) + ((b >> 24) & 0xFF) + ((c >> 24) & 0xFF) + ((d >> 24) & 0xFF) + 2)
            >> 2;
    let r = (((a >> 16) & 0xFF) + ((b >> 16) & 0xFF) + ((c >> 16) & 0xFF) + ((d >> 16) & 0xFF) + 2)
        >> 2;
    let g =
        (((a >> 8) & 0xFF) + ((b >> 8) & 0xFF) + ((c >> 8) & 0xFF) + ((d >> 8) & 0xFF) + 2) >> 2;
    let bl = ((a & 0xFF) + (b & 0xFF) + (c & 0xFF) + (d & 0xFF) + 2) >> 2;
    (al << 24) | (r << 16) | (g << 8) | bl
}

#[derive(Clone, Copy, Debug)]
pub struct Tri {
    pub p0: Vec3,
    pub p1: Vec3,
    pub p2: Vec3,
    /// Texture coordinates in texel space (`(u, v)` per vertex).
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
    /// Static lightmap atlas coordinates in luxel space (`[-1.0, -1.0]` when unmapped).
    pub lm_uv: [[f32; 2]; 3],
    pub color: [u8; 3],
    /// Per-vertex RGB light (`0..=255`) for Variant 7A Gouraud shading (`[p0, p1, p2]`).
    pub vlight: [[u8; 3]; 3],
    /// Per-triangle light level (`0..=255`, used to modulate textured surfaces).
    pub light: u8,
    /// Index into the scene texture table, or `NO_TEX` for solid-colored triangles.
    pub tex_id: u16,
    pub is_sliver: bool,
    /// UE1-style surface material flags (`UNLIT`, `MASKED`, `TRANSLUCENT`, `ADDITIVE`, etc.).
    pub mat_flags: MaterialFlags,
    /// Surface opacity (`255` = opaque, `0` = invisible) for translucent/additive materials.
    pub opacity: u8,
    /// Quantized UV scroll velocity (`1/32` texture wraps per second) when `MaterialFlags::SCROLL_UV` is set.
    pub scroll_uv: [i8; 2],
}

impl Tri {
    pub fn new(p0: Vec3, p1: Vec3, p2: Vec3, color: [u8; 3]) -> Self {
        Self {
            p0,
            p1,
            p2,
            uv0: [0.0, 0.0],
            uv1: [0.0, 0.0],
            uv2: [0.0, 0.0],
            lm_uv: [[-1.0, -1.0]; 3],
            color,
            vlight: [[255, 255, 255]; 3],
            light: 255,
            tex_id: NO_TEX,
            is_sliver: false,
            mat_flags: MaterialFlags::NONE,
            opacity: 255,
            scroll_uv: [0, 0],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_textured(
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        uv0: [f32; 2],
        uv1: [f32; 2],
        uv2: [f32; 2],
        color: [u8; 3],
        tex_id: u16,
        light: u8,
    ) -> Self {
        Self {
            p0,
            p1,
            p2,
            uv0,
            uv1,
            uv2,
            lm_uv: [[-1.0, -1.0]; 3],
            color,
            vlight: [[light, light, light]; 3],
            light,
            tex_id,
            is_sliver: false,
            mat_flags: MaterialFlags::NONE,
            opacity: 255,
            scroll_uv: [0, 0],
        }
    }

    #[inline]
    pub fn normal(&self) -> Vec3 {
        (self.p1 - self.p0).cross(self.p2 - self.p0).normalize()
    }
}

/// Evaluates the entire mesh with ChordSliver and returns the number of slivers found.
pub fn tag_slivers(tris: &mut [Tri], limit_deg: f32) -> usize {
    let det = ChordSliver::from_degrees(limit_deg);
    let mut count = 0;
    for t in tris.iter_mut() {
        let s = det.is_sliver_points(t.p0, t.p1, t.p2);
        t.is_sliver = s;
        count += s as usize;
    }
    count
}

/// Appends a quad with counter-clockwise (CCW) front-face winding.
fn push_quad(out: &mut Vec<Tri>, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: [u8; 3]) {
    out.push(Tri::new(a, b, c, color));
    out.push(Tri::new(a, c, d, color));
}

/// Appends an axis-aligned box with outward-facing normals.
fn push_box(out: &mut Vec<Tri>, min: Vec3, max: Vec3, color: [u8; 3]) {
    let (x0, y0, z0) = (min.x, min.y, min.z);
    let (x1, y1, z1) = (max.x, max.y, max.z);

    // +Z (front)
    push_quad(
        out,
        Vec3::new(x0, y0, z1),
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x0, y1, z1),
        color,
    );
    // -Z (back)
    push_quad(
        out,
        Vec3::new(x1, y0, z0),
        Vec3::new(x0, y0, z0),
        Vec3::new(x0, y1, z0),
        Vec3::new(x1, y1, z0),
        color,
    );
    // +X (right)
    push_quad(
        out,
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x1, y1, z1),
        color,
    );
    // -X (left)
    push_quad(
        out,
        Vec3::new(x0, y0, z0),
        Vec3::new(x0, y0, z1),
        Vec3::new(x0, y1, z1),
        Vec3::new(x0, y1, z0),
        color,
    );
    // +Y (top)
    push_quad(
        out,
        Vec3::new(x0, y1, z0),
        Vec3::new(x0, y1, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x1, y1, z0),
        color,
    );
    // -Y (bottom)
    push_quad(
        out,
        Vec3::new(x0, y0, z0),
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y0, z1),
        Vec3::new(x0, y0, z1),
        color,
    );
}

/// Appends a straight staircase rising toward +X: `steps` treads, each `tread` deep and `rise` higher
/// than the previous one. Each step is a solid box from the floor up, so there are no gaps under treads.
fn push_stairs(
    out: &mut Vec<Tri>,
    origin: Vec3,
    width_z: f32,
    steps: usize,
    tread: f32,
    rise: f32,
    color: [u8; 3],
) {
    for i in 0..steps {
        let x0 = origin.x + i as f32 * tread;
        push_box(
            out,
            Vec3::new(x0, origin.y, origin.z),
            Vec3::new(
                x0 + tread,
                origin.y + rise * (i + 1) as f32,
                origin.z + width_z,
            ),
            color,
        );
    }
}

/// Appends an enclosed room with inward-facing normals.
fn push_room(
    out: &mut Vec<Tri>,
    min: Vec3,
    max: Vec3,
    floor: [u8; 3],
    wall: [u8; 3],
    ceil: [u8; 3],
) {
    let (x0, y0, z0) = (min.x, min.y, min.z);
    let (x1, y1, z1) = (max.x, max.y, max.z);

    // Subdivided checkerboard floor (+Y normal) to keep floor triangles well-conditioned
    let nx = 6;
    let nz = 8;
    let dx = (x1 - x0) / nx as f32;
    let dz = (z1 - z0) / nz as f32;
    for ix in 0..nx {
        for iz in 0..nz {
            let ax = x0 + ix as f32 * dx;
            let bx = ax + dx;
            let az = z0 + iz as f32 * dz;
            let bz = az + dz;
            let col = if (ix + iz) % 2 == 0 {
                floor
            } else {
                [
                    floor[0].saturating_sub(14),
                    floor[1].saturating_sub(14),
                    floor[2].saturating_sub(14),
                ]
            };
            push_quad(
                out,
                Vec3::new(ax, y0, az),
                Vec3::new(ax, y0, bz),
                Vec3::new(bx, y0, bz),
                Vec3::new(bx, y0, az),
                col,
            );
        }
    }

    // Ceiling (-Y normal)
    push_quad(
        out,
        Vec3::new(x0, y1, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x1, y1, z1),
        Vec3::new(x0, y1, z1),
        ceil,
    );
    // North wall (-Z, normal +Z)
    push_quad(
        out,
        Vec3::new(x0, y0, z0),
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x0, y1, z0),
        wall,
    );
    // South wall (+Z, normal -Z)
    push_quad(
        out,
        Vec3::new(x1, y0, z1),
        Vec3::new(x0, y0, z1),
        Vec3::new(x0, y1, z1),
        Vec3::new(x1, y1, z1),
        wall,
    );
    // West wall (-X, normal +X)
    push_quad(
        out,
        Vec3::new(x0, y0, z1),
        Vec3::new(x0, y0, z0),
        Vec3::new(x0, y1, z0),
        Vec3::new(x0, y1, z1),
        wall,
    );
    // East wall (+X, normal -X)
    push_quad(
        out,
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x1, y1, z0),
        wall,
    );
}

/// Builds a retro 3D test room with pillars, steps, and intentional sliver trims for F1/F2 testing.
pub fn build_demo_room() -> Vec<Tri> {
    let mut tris = Vec::new();

    // Main hall: 12 x 5 x 16 units
    push_room(
        &mut tris,
        Vec3::new(-6.0, 0.0, -10.0),
        Vec3::new(6.0, 5.0, 6.0),
        [92, 102, 114],  // stone floor
        [124, 134, 146], // concrete walls
        [68, 76, 86],    // dark ceiling
    );
    // Warm terracotta west wall & cool teal east wall for visible radiosity color bleeding.
    for t in &mut tris {
        let n = t.normal();
        if n.x > 0.9 {
            t.color = [182, 82, 64];
        } else if n.x < -0.9 {
            t.color = [64, 138, 178];
        }
    }

    // 4 symmetric pillars
    let pillar_col = [156, 148, 132];
    for &px in &[-3.6, 3.6] {
        for &pz in &[-6.5, -1.5] {
            push_box(
                &mut tris,
                Vec3::new(px - 0.45, 0.0, pz - 0.45),
                Vec3::new(px + 0.45, 5.0, pz + 0.45),
                pillar_col,
            );
        }
    }

    // Back platform and step
    push_box(
        &mut tris,
        Vec3::new(-4.0, 0.0, -9.8),
        Vec3::new(4.0, 0.7, -7.2),
        [116, 128, 142],
    );
    push_box(
        &mut tris,
        Vec3::new(-2.2, 0.0, -7.2),
        Vec3::new(2.2, 0.35, -6.3),
        [130, 140, 152],
    );

    // Central pedestal
    push_box(
        &mut tris,
        Vec3::new(-0.9, 0.0, -4.9),
        Vec3::new(0.9, 1.0, -3.1),
        [138, 148, 160],
    );
    // Test staircase on the east side: 5 steps, 0.40 m deep and 0.20 m high each (top at 1.0 m).
    // It sits at x 3.4..5.4, z 1.2..2.8: clear of the pillars, the platform and every coordinate used
    // by the existing collision, controller and raycast tests.
    push_stairs(
        &mut tris,
        Vec3::new(3.4, 0.0, 1.2),
        1.6,
        5,
        0.4,
        0.2,
        [140, 150, 162],
    );

    // --- Intentional slivers to verify sliver_math live detection (F1 / F2) ---
    // 1) Long thin emissive light bar on the north wall: 11.8 x 0.32 -> min angle ~1.55 deg
    let trim_start = tris.len();
    push_quad(
        &mut tris,
        Vec3::new(-5.9, 3.8, -9.95),
        Vec3::new(5.9, 3.8, -9.95),
        Vec3::new(5.9, 4.12, -9.95),
        Vec3::new(-5.9, 4.12, -9.95),
        [255, 210, 130],
    );
    for t in &mut tris[trim_start..] {
        t.mat_flags.insert(MaterialFlags::UNLIT);
        t.mat_flags.insert(MaterialFlags::EMISSIVE);
    }
    // 2) Ultra-thin baseboard on the west wall: 15.6 x 0.14 -> min angle ~0.51 deg
    push_quad(
        &mut tris,
        Vec3::new(-5.95, 0.05, 5.8),
        Vec3::new(-5.95, 0.05, -9.8),
        Vec3::new(-5.95, 0.19, -9.8),
        Vec3::new(-5.95, 0.19, 5.8),
        [150, 140, 120],
    );
    // 3) Medium strip on the east wall: 10.0 x 1.2 -> min angle ~6.84 deg
    push_quad(
        &mut tris,
        Vec3::new(5.95, 1.6, -8.5),
        Vec3::new(5.95, 1.6, 1.5),
        Vec3::new(5.95, 2.8, 1.5),
        Vec3::new(5.95, 2.8, -8.5),
        [118, 144, 162],
    );

    tris
}

/// Spinning octahedron above the central pedestal.
pub fn build_spinner(angle: f32, center: Vec3) -> [Tri; 8] {
    let top = center + Vec3::new(0.0, 1.15, 0.0);
    let bot = center + Vec3::new(0.0, -1.15, 0.0);
    let r = 0.65;
    let ring = [
        center + Vec3::new(r, 0.0, 0.0).rotate_y(angle),
        center + Vec3::new(0.0, 0.0, -r).rotate_y(angle),
        center + Vec3::new(-r, 0.0, 0.0).rotate_y(angle),
        center + Vec3::new(0.0, 0.0, r).rotate_y(angle),
    ];
    let c1 = [86, 172, 224];
    let c2 = [62, 134, 189];
    [
        Tri::new(ring[0], ring[1], top, c1),
        Tri::new(ring[1], ring[2], top, c2),
        Tri::new(ring[2], ring[3], top, c1),
        Tri::new(ring[3], ring[0], top, c2),
        Tri::new(ring[1], ring[0], bot, c2),
        Tri::new(ring[2], ring[1], bot, c1),
        Tri::new(ring[3], ring[2], bot, c2),
        Tri::new(ring[0], ring[3], bot, c1),
    ]
}

/// Minimal Wavefront .obj loader (parses v and f with fan triangulation) with auto-centering and scaling.
pub fn load_obj(path: &Path) -> Result<Vec<Tri>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Failed to read {:?}: {e}", path))?;
    let mut verts = Vec::new();
    let mut raw_faces: Vec<(usize, usize, usize)> = Vec::new();

    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("v ") {
            let mut nums = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok());
            if let (Some(x), Some(y), Some(z)) = (nums.next(), nums.next(), nums.next()) {
                verts.push(Vec3::new(x, y, z));
            }
        } else if let Some(rest) = line.strip_prefix("f ") {
            let mut idx = Vec::new();
            for tok in rest.split_whitespace() {
                if let Some(first) = tok.split('/').next()
                    && let Ok(raw) = first.parse::<isize>()
                {
                    let resolved = if raw > 0 {
                        (raw - 1) as usize
                    } else {
                        verts.len().saturating_sub((-raw) as usize)
                    };
                    if resolved < verts.len() {
                        idx.push(resolved);
                    }
                }
            }
            for k in 1..idx.len().saturating_sub(1) {
                raw_faces.push((idx[0], idx[k], idx[k + 1]));
            }
        }
    }

    if verts.is_empty() || raw_faces.is_empty() {
        return Err("The .obj file contains no valid vertices or faces.".into());
    }

    // Center at the origin and normalize maximum extent to ~6 world units
    let mut vmin = verts[0];
    let mut vmax = verts[0];
    for &v in &verts {
        vmin.x = vmin.x.min(v.x);
        vmin.y = vmin.y.min(v.y);
        vmin.z = vmin.z.min(v.z);
        vmax.x = vmax.x.max(v.x);
        vmax.y = vmax.y.max(v.y);
        vmax.z = vmax.z.max(v.z);
    }
    let center = (vmin + vmax) * 0.5;
    let extent = (vmax.x - vmin.x)
        .max(vmax.y - vmin.y)
        .max(vmax.z - vmin.z)
        .max(1e-5);
    let scale = 6.0 / extent;
    for v in &mut verts {
        *v = (*v - center) * scale;
    }

    let mut tris = Vec::with_capacity(raw_faces.len());
    for (i0, i1, i2) in raw_faces {
        tris.push(Tri::new(verts[i0], verts[i1], verts[i2], [168, 178, 190]));
    }
    Ok(tris)
}

/// Large 80x80 m test arena for high-speed sprinting, long stairs, jump gaps, and wall impacts.
pub fn build_playground() -> Vec<Tri> {
    let mut tris = Vec::new();

    // Tiled floor (80x80 m in 10 m tiles) for clear visual speed reference.
    for ix in -4..4 {
        for iz in -4..4 {
            let x0 = ix as f32 * 10.0;
            let z0 = iz as f32 * 10.0;
            let x1 = x0 + 10.0;
            let z1 = z0 + 10.0;
            let color = if (ix + iz) & 1 == 0 {
                [76, 82, 92]
            } else {
                [66, 72, 82]
            };
            let a = Vec3::new(x0, 0.0, z0);
            let b = Vec3::new(x0, 0.0, z1);
            let c = Vec3::new(x1, 0.0, z1);
            let d = Vec3::new(x1, 0.0, z0);
            tris.push(Tri::new(a, b, c, color));
            tris.push(Tri::new(a, c, d, color));
        }
    }

    // Perimeter walls (height 6 m).
    let wall_col = [95, 102, 114];
    push_box(
        &mut tris,
        Vec3::new(-40.5, 0.0, -40.5),
        Vec3::new(40.5, 6.0, -40.0),
        wall_col,
    );
    push_box(
        &mut tris,
        Vec3::new(-40.5, 0.0, 40.0),
        Vec3::new(40.5, 6.0, 40.5),
        wall_col,
    );
    push_box(
        &mut tris,
        Vec3::new(-40.5, 0.0, -40.0),
        Vec3::new(-40.0, 6.0, 40.0),
        wall_col,
    );
    push_box(
        &mut tris,
        Vec3::new(40.0, 0.0, -40.0),
        Vec3::new(40.5, 6.0, 40.0),
        wall_col,
    );

    // Sprint runway markers along -Z (pillars every 10 m on both sides of the central lane).
    for i in -3..=3 {
        let z = i as f32 * 10.0;
        push_box(
            &mut tris,
            Vec3::new(-6.0, 0.0, z - 0.3),
            Vec3::new(-5.4, 3.0, z + 0.3),
            [130, 140, 155],
        );
        push_box(
            &mut tris,
            Vec3::new(5.4, 0.0, z - 0.3),
            Vec3::new(6.0, 3.0, z + 0.3),
            [130, 140, 155],
        );
    }

    // Long staircase (+X): 10 steps (0.45 m deep x 0.20 m high -> top at 2.0 m) + upper deck.
    push_stairs(
        &mut tris,
        Vec3::new(8.0, 0.0, -4.0),
        4.0,
        10,
        0.45,
        0.20,
        [140, 150, 162],
    );
    push_box(
        &mut tris,
        Vec3::new(12.5, 0.0, -4.0),
        Vec3::new(22.0, 2.0, 0.0),
        [122, 132, 146],
    );

    // Jump gap course off the upper deck (+Z): gaps of 2.0 m, 3.2 m, and 4.5 m.
    push_box(
        &mut tris,
        Vec3::new(14.0, 0.0, 2.0),
        Vec3::new(20.0, 2.0, 6.0),
        [122, 132, 146],
    );
    push_box(
        &mut tris,
        Vec3::new(14.0, 0.0, 9.2),
        Vec3::new(20.0, 2.0, 13.2),
        [122, 132, 146],
    );
    push_box(
        &mut tris,
        Vec3::new(14.0, 0.0, 17.7),
        Vec3::new(20.0, 2.0, 22.0),
        [122, 132, 146],
    );

    // Obstacle test line on the west side (-X):
    // 1) Climbable curb (0.20 m)
    push_box(
        &mut tris,
        Vec3::new(-14.0, 0.0, -10.0),
        Vec3::new(-10.0, 0.20, -6.0),
        [110, 145, 120],
    );
    // 2) Blocking ledge (0.55 m — above max_step_height, should stop without climbing)
    push_box(
        &mut tris,
        Vec3::new(-14.0, 0.0, -2.0),
        Vec3::new(-10.0, 0.55, 2.0),
        [165, 130, 95],
    );
    // 3) Tall impact wall (3.0 m — full sprint bounce test)
    push_box(
        &mut tris,
        Vec3::new(-14.0, 0.0, 6.0),
        Vec3::new(-10.0, 3.0, 12.0),
        [160, 100, 100],
    );

    // Low ceiling over a 0.20 m step (clearance 0.60 m: body of diameter 0.70 m cannot climb).
    push_box(
        &mut tris,
        Vec3::new(-22.0, 0.0, -4.0),
        Vec3::new(-18.0, 0.20, 2.0),
        [135, 135, 150],
    );
    push_box(
        &mut tris,
        Vec3::new(-22.0, 0.80, -4.0),
        Vec3::new(-18.0, 1.40, 2.0),
        [115, 115, 130],
    );

    tris
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow2_conversion_keeps_uv_mapping_and_skips_pow2() {
        // 3x5 texture with a horizontal gradient; UV (1.5, 2.5) is the texture center.
        let px: Vec<u32> = (0..15).map(|i| ((i % 3) as u32 * 100) << 16).collect();
        let mut textures = vec![Texture::new(3, 5, px), Texture::new(4, 4, vec![7; 16])];
        let tri = Tri::new_textured(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            [1.5, 2.5],
            [3.0, 5.0],
            [0.0, 0.0],
            [255, 255, 255],
            0,
            255,
        );
        let mut other = tri;
        other.tex_id = 1;
        let mut tris = [tri, other];
        assert_eq!(make_textures_pow2(&mut textures, &mut tris), 1);
        assert_eq!((textures[0].width, textures[0].height), (4, 4)); // 3 -> 4 and 5 -> 4
        assert!(textures[0].pow2.is_some() && !textures[0].mips.is_empty());
        // Full wrap range still maps to the full texture, and the pow2 texture is untouched.
        assert_eq!(tris[0].uv0, [2.0, 2.0]);
        assert_eq!(tris[0].uv1, [4.0, 4.0]);
        assert_eq!(tris[1].uv1, [3.0, 5.0]);
        assert_eq!(textures[1].pixels, vec![7; 16]);
    }

    #[test]
    fn generates_uniform_pow2_mipmap_chain() {
        // 4x4 checkerboard of black (0x000000) and white (0xFFFFFF) -> mip 1 averages to 0x808080.
        let mut pixels = Vec::with_capacity(16);
        for y in 0..4 {
            for x in 0..4 {
                pixels.push(if (x + y) % 2 == 0 {
                    0x00FF_FFFF
                } else {
                    0x0000_0000
                });
            }
        }
        let tex = Texture::new(4, 4, pixels);
        assert_eq!(tex.mips.len(), 2); // 2x2 and 1x1
        let (m1, wm1, hm1, ws1, lvl1) = tex.pow2_mip(1);
        assert_eq!((wm1, hm1, ws1, lvl1), (1, 1, 1, 1));
        assert_eq!(m1, &[0x0080_8080; 4]);
        let (m2, wm2, hm2, ws2, lvl2) = tex.pow2_mip(9);
        assert_eq!((wm2, hm2, ws2, lvl2), (0, 0, 0, 2));
        assert_eq!(m2, &[0x0080_8080]);
    }

    #[test]
    fn non_pow2_texture_skips_mipmaps() {
        let tex = Texture::new(12, 6, vec![0x0011_2233; 72]);
        assert!(tex.pow2.is_none());
        assert!(tex.mips.is_empty());
    }
}
