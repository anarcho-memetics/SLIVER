//! Variant 7A fixed-point `16.16` RGB Gouraud interpolation and branchless pixel modulation.
//!
//! Invariant: vertex light values (`0..=255`) map into `0..=256` in `16.16` fixed-point
//! (`0..=(256 << 16)`). Because integer division truncates toward zero, stepping from `start`
//! to `end` over `span_len` pixels stays strictly inside `[min(start, end), max(start, end)]`,
//! guaranteeing `(texel * light) >> 8 <= 255` with zero clamping branches in the inner loop.

/// Fractional bit count for `16.16` fixed-point light accumulators.
pub const FP_SHIFT: u32 = 16;

/// Upper bound of integer light multiplier (`256` yields lossless full-bright `255 -> 255`).
pub const MAX_LIGHT_U32: u32 = 256;

/// Upper bound in `16.16` fixed-point (`256 << 16 = 16_777_216`).
pub const MAX_LIGHT_FP16: i32 = (MAX_LIGHT_U32 as i32) << FP_SHIFT;

/// Maps quantized `u8` light (`0..=255`) to `16.16` fixed-point in `0..=256`.
///
/// Uses `v + (v >> 7)` so `0 -> 0` and `255 -> 256` without branches or division.
#[inline(always)]
pub const fn light_u8_to_fp16(v: u8) -> i32 {
    let n = v as i32;
    (n + (n >> 7)) << FP_SHIFT
}

/// Per-channel RGB light in `16.16` fixed-point (`0..=MAX_LIGHT_FP16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RgbLightFp16 {
    pub r: i32,
    pub g: i32,
    pub b: i32,
}

impl RgbLightFp16 {
    pub const ZERO: Self = Self { r: 0, g: 0, b: 0 };

    pub const FULL: Self = Self {
        r: MAX_LIGHT_FP16,
        g: MAX_LIGHT_FP16,
        b: MAX_LIGHT_FP16,
    };

    #[inline(always)]
    pub const fn from_u8(rgb: [u8; 3]) -> Self {
        Self {
            r: light_u8_to_fp16(rgb[0]),
            g: light_u8_to_fp16(rgb[1]),
            b: light_u8_to_fp16(rgb[2]),
        }
    }

    #[inline(always)]
    pub fn clamped(self) -> Self {
        Self {
            r: self.r.clamp(0, MAX_LIGHT_FP16),
            g: self.g.clamp(0, MAX_LIGHT_FP16),
            b: self.b.clamp(0, MAX_LIGHT_FP16),
        }
    }
}

/// Exact reciprocal multipliers `ceil(2^32 / k)` for `k in 1..=16`.
/// For `|d| <= 256`, `((|d| as u64) * RECIP[k]) >> 16 == ((|d| << 16) / k)` identically.
const INV_STEP_RECIP: [u64; 17] = [
    0,
    1u64 << 32,
    (1u64 << 32) / 2,
    (1u64 << 32).div_ceil(3),
    (1u64 << 32) / 4,
    (1u64 << 32).div_ceil(5),
    (1u64 << 32).div_ceil(6),
    (1u64 << 32).div_ceil(7),
    (1u64 << 32) / 8,
    (1u64 << 32).div_ceil(9),
    (1u64 << 32).div_ceil(10),
    (1u64 << 32).div_ceil(11),
    (1u64 << 32).div_ceil(12),
    (1u64 << 32).div_ceil(13),
    (1u64 << 32).div_ceil(14),
    (1u64 << 32).div_ceil(15),
    (1u64 << 32) / 16,
];

#[inline(always)]
fn step_delta_rgb256(s: u32, e: u32, recip: u64) -> i32 {
    if e >= s {
        (((e - s) as u64 * recip) >> 16) as i32
    } else {
        -((((s - e) as u64 * recip) >> 16) as i32)
    }
}

/// Zero-allocation `16.16` fixed-point linear stepper for triangle edges (along Y)
/// and horizontal raster spans (along X).
#[derive(Debug, Clone, Copy)]
pub struct LightStepper16 {
    r: i32,
    g: i32,
    b: i32,
    dr: i32,
    dg: i32,
    db: i32,
}

impl LightStepper16 {
    /// Initializes a linear stepper from `start` to `end` over `steps` increments.
    ///
    /// Clamping happens once here (outside the pixel loop), preserving the `[0, 256]`
    /// invariant for every step `k in 0..=steps`.
    #[inline]
    pub fn new(start: RgbLightFp16, end: RgbLightFp16, steps: i32) -> Self {
        let s = start.clamped();
        let e = end.clamped();
        let (dr, dg, db) = if steps > 0 {
            (
                (e.r - s.r) / steps,
                (e.g - s.g) / steps,
                (e.b - s.b) / steps,
            )
        } else {
            (0, 0, 0)
        };
        Self {
            r: s.r,
            g: s.g,
            b: s.b,
            dr,
            dg,
            db,
        }
    }

    /// Division-free linear stepper for `0..=256` RGB span endpoints over `steps <= 16`.
    /// Matches `LightStepper16::new` bit-for-bit without executing integer divisions.
    #[inline(always)]
    pub fn new_span_rgb256(start: (u32, u32, u32), end: (u32, u32, u32), steps: usize) -> Self {
        let sr = start.0.min(MAX_LIGHT_U32);
        let sg = start.1.min(MAX_LIGHT_U32);
        let sb = start.2.min(MAX_LIGHT_U32);
        let (dr, dg, db) = if steps == 16 {
            let er = end.0.min(MAX_LIGHT_U32) as i32;
            let eg = end.1.min(MAX_LIGHT_U32) as i32;
            let eb = end.2.min(MAX_LIGHT_U32) as i32;
            (
                (er - sr as i32) << 12,
                (eg - sg as i32) << 12,
                (eb - sb as i32) << 12,
            )
        } else if steps > 0 && steps < INV_STEP_RECIP.len() {
            let er = end.0.min(MAX_LIGHT_U32);
            let eg = end.1.min(MAX_LIGHT_U32);
            let eb = end.2.min(MAX_LIGHT_U32);
            let recip = INV_STEP_RECIP[steps];
            (
                step_delta_rgb256(sr, er, recip),
                step_delta_rgb256(sg, eg, recip),
                step_delta_rgb256(sb, eb, recip),
            )
        } else if steps > 0 {
            let er = (end.0.min(MAX_LIGHT_U32) as i32) << FP_SHIFT;
            let eg = (end.1.min(MAX_LIGHT_U32) as i32) << FP_SHIFT;
            let eb = (end.2.min(MAX_LIGHT_U32) as i32) << FP_SHIFT;
            let st = steps as i32;
            (
                (er - ((sr as i32) << FP_SHIFT)) / st,
                (eg - ((sg as i32) << FP_SHIFT)) / st,
                (eb - ((sb as i32) << FP_SHIFT)) / st,
            )
        } else {
            (0, 0, 0)
        };
        Self {
            r: (sr as i32) << FP_SHIFT,
            g: (sg as i32) << FP_SHIFT,
            b: (sb as i32) << FP_SHIFT,
            dr,
            dg,
            db,
        }
    }

    /// Advances `count` pixels (e.g. when left-clipping a span to `x = 0`), clamping
    /// once so out-of-range callers cannot break the inner-loop ceiling.
    #[inline]
    pub fn advance(&mut self, count: i32) {
        if count <= 0 {
            return;
        }
        self.r = (self.r + self.dr.saturating_mul(count)).clamp(0, MAX_LIGHT_FP16);
        self.g = (self.g + self.dg.saturating_mul(count)).clamp(0, MAX_LIGHT_FP16);
        self.b = (self.b + self.db.saturating_mul(count)).clamp(0, MAX_LIGHT_FP16);
    }

    /// Returns the current `16.16` value (useful for edge steppers feeding span setup).
    #[inline(always)]
    pub const fn current_fp16(&self) -> RgbLightFp16 {
        RgbLightFp16 {
            r: self.r,
            g: self.g,
            b: self.b,
        }
    }

    /// Returns current integer `(r, g, b)` multipliers in `0..=256` and advances one step.
    #[inline(always)]
    pub fn next_rgb(&mut self) -> (u32, u32, u32) {
        let lr = (self.r >> FP_SHIFT) as u32;
        let lg = (self.g >> FP_SHIFT) as u32;
        let lb = (self.b >> FP_SHIFT) as u32;
        self.r += self.dr;
        self.g += self.dg;
        self.b += self.db;
        (lr, lg, lb)
    }

    /// Advances by one step without extracting integer channels.
    #[inline(always)]
    pub fn step_once(&mut self) {
        self.r += self.dr;
        self.g += self.dg;
        self.b += self.db;
    }
}

/// Branchless RGB modulation for `[r, g, b]` texels (`lr, lg, lb` in `0..=256`).
#[inline(always)]
pub const fn modulate_rgb_u8(texel: [u8; 3], lr: u32, lg: u32, lb: u32) -> [u8; 3] {
    [
        (((texel[0] as u32) * lr) >> 8) as u8,
        (((texel[1] as u32) * lg) >> 8) as u8,
        (((texel[2] as u32) * lb) >> 8) as u8,
    ]
}

/// Branchless modulation for packed `0xAARRGGBB` framebuffers (desktop / softbuffer).
#[inline(always)]
pub const fn modulate_xrgb8888(texel: u32, lr: u32, lg: u32, lb: u32) -> u32 {
    let a = texel & 0xFF00_0000;
    let r = (((texel >> 16) & 0xFF) * lr) >> 8;
    let g = (((texel >> 8) & 0xFF) * lg) >> 8;
    let b = ((texel & 0xFF) * lb) >> 8;
    a | (r << 16) | (g << 8) | b
}

/// Branchless modulation for packed `0xAABBGGRR` framebuffers (Android `WINDOW_FORMAT_RGBA_8888`).
#[inline(always)]
pub const fn modulate_abgr8888(texel: u32, lr: u32, lg: u32, lb: u32) -> u32 {
    let a = texel & 0xFF00_0000;
    let b = (((texel >> 16) & 0xFF) * lb) >> 8;
    let g = (((texel >> 8) & 0xFF) * lg) >> 8;
    let r = ((texel & 0xFF) * lr) >> 8;
    a | (b << 16) | (g << 8) | r
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }
    }

    #[test]
    fn endpoints_map_exactly_to_zero_and_lossless_full_bright() {
        assert_eq!(light_u8_to_fp16(0), 0);
        assert_eq!(light_u8_to_fp16(255), MAX_LIGHT_FP16);

        let white = 0xFF_FF_FF_FF;
        assert_eq!(modulate_xrgb8888(white, 256, 256, 256), white);
        assert_eq!(modulate_abgr8888(white, 256, 256, 256), white);
        assert_eq!(
            modulate_rgb_u8([255, 255, 255], 256, 256, 256),
            [255, 255, 255]
        );
        assert_eq!(modulate_xrgb8888(white, 0, 0, 0), 0xFF_00_00_00);
    }

    #[test]
    fn packed_modulation_matches_channel_order_without_bleeding() {
        // XRGB: R=0xFF, G=0x80, B=0x40
        let xrgb = 0xAA_FF_80_40;
        let out_x = modulate_xrgb8888(xrgb, 256, 128, 64);
        assert_eq!(out_x, 0xAA_FF_40_10);

        // ABGR: B=0x40, G=0x80, R=0xFF
        let abgr = 0xAA_40_80_FF;
        let out_a = modulate_abgr8888(abgr, 256, 128, 64);
        assert_eq!(out_a, 0xAA_10_40_FF);
    }

    #[test]
    fn stepper_never_exceeds_256_or_underflows_across_random_spans() {
        let mut rng = Lcg(0xC0DE_7A01);

        for _ in 0..500 {
            let s = RgbLightFp16::from_u8([
                rng.next_u32() as u8,
                rng.next_u32() as u8,
                rng.next_u32() as u8,
            ]);
            let e = RgbLightFp16::from_u8([
                rng.next_u32() as u8,
                rng.next_u32() as u8,
                rng.next_u32() as u8,
            ]);
            let span_len = 1 + (rng.next_u32() % 2048) as i32;

            let mut stepper = LightStepper16::new(s, e, span_len);
            for _ in 0..=span_len {
                let (lr, lg, lb) = stepper.next_rgb();
                assert!(lr <= MAX_LIGHT_U32);
                assert!(lg <= MAX_LIGHT_U32);
                assert!(lb <= MAX_LIGHT_U32);
                let px = modulate_xrgb8888(0xFF_FF_FF_FF, lr, lg, lb);
                assert_eq!(px >> 24, 0xFF);
            }
        }
    }

    #[test]
    fn two_level_edge_to_span_interpolation_preserves_ceiling() {
        let top = RgbLightFp16::from_u8([255, 0, 128]);
        let left_bot = RgbLightFp16::from_u8([0, 255, 255]);
        let right_bot = RgbLightFp16::from_u8([255, 255, 0]);

        let height = 240;
        let mut left_edge = LightStepper16::new(top, left_bot, height);
        let mut right_edge = LightStepper16::new(top, right_bot, height);

        for y in 0..=height {
            let span_w = (y * 2).max(1);
            let mut span =
                LightStepper16::new(left_edge.current_fp16(), right_edge.current_fp16(), span_w);
            for _ in 0..=span_w {
                let (lr, lg, lb) = span.next_rgb();
                assert!(lr <= MAX_LIGHT_U32 && lg <= MAX_LIGHT_U32 && lb <= MAX_LIGHT_U32);
            }
            left_edge.step_once();
            right_edge.step_once();
        }
    }

    #[test]
    fn new_span_rgb256_matches_new_bit_for_bit() {
        let samples = [0u32, 1, 7, 64, 127, 128, 255, 256];
        for steps in 0..=16usize {
            for &s in &samples {
                for &e in &samples {
                    let ref_step = LightStepper16::new(
                        RgbLightFp16 {
                            r: (s as i32) << FP_SHIFT,
                            g: (e as i32) << FP_SHIFT,
                            b: (s as i32) << FP_SHIFT,
                        },
                        RgbLightFp16 {
                            r: (e as i32) << FP_SHIFT,
                            g: (s as i32) << FP_SHIFT,
                            b: (e as i32) << FP_SHIFT,
                        },
                        steps as i32,
                    );
                    let fast_step = LightStepper16::new_span_rgb256((s, e, s), (e, s, e), steps);
                    assert_eq!(
                        (
                            ref_step.r,
                            ref_step.g,
                            ref_step.b,
                            ref_step.dr,
                            ref_step.dg,
                            ref_step.db
                        ),
                        (
                            fast_step.r,
                            fast_step.g,
                            fast_step.b,
                            fast_step.dr,
                            fast_step.dg,
                            fast_step.db
                        ),
                        "mismatch for steps={steps}, s={s}, e={e}"
                    );
                }
            }
        }
    }
}
