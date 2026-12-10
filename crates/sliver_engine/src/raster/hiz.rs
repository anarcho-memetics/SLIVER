//! Part of the rasterizer (see `mod.rs`).

use super::*;

/// Lazy 8x8 hierarchical-Z grid local to one horizontal band.
/// Stores the minimum `inv_z` (`1/z`, farthest pixel) per tile so any triangle with
/// `max_iz <= min_iz` across all covered tiles is provably occluded.
pub(super) struct BandHiZ {
    pub(super) tiles_x: usize,
    pub(super) min_iz: Vec<f32>,
    pub(super) dirty: Vec<u8>,
    pub(super) recomp_count: u64,
}

impl BandHiZ {
    pub(super) fn new(width: usize, band_rows: usize) -> Self {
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
    pub(super) fn reset_clear(&mut self) {
        self.min_iz.fill(0.0);
        self.dirty.fill(0);
        self.recomp_count = 0;
    }

    #[inline]
    pub(super) fn mark_all_dirty(&mut self) {
        self.dirty.fill(1);
        self.recomp_count = 0;
    }

    #[inline]
    pub(super) fn mark_row_dirty(&mut self, local_y: usize, x_start: usize, x_end: usize) {
        let ty = local_y >> HIZ_SHIFT;
        let row_off = ty * self.tiles_x;
        let tx0 = x_start >> HIZ_SHIFT;
        let tx1 = x_end >> HIZ_SHIFT;
        self.dirty[row_off + tx0..=row_off + tx1].fill(1);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn is_occluded(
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

        let mut has_dirty = false;
        for ty in ty0..=ty1 {
            let row_off = ty * self.tiles_x;
            for tx in tx0..=tx1 {
                let tidx = row_off + tx;
                if tri_max_iz > self.min_iz[tidx] {
                    if self.dirty[tidx] == 0 {
                        return false;
                    }
                    has_dirty = true;
                }
            }
        }
        if !has_dirty {
            return true;
        }

        for ty in ty0..=ty1 {
            let row_off = ty * self.tiles_x;
            for tx in tx0..=tx1 {
                let tidx = row_off + tx;
                if tri_max_iz > self.min_iz[tidx] && self.dirty[tidx] != 0 {
                    self.recompute_tile(inv_z, width, band_rows, tx, ty, tidx);
                    if tri_max_iz > self.min_iz[tidx] {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(super) fn recompute_tile(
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
