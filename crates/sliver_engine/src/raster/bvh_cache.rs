//! Part of the rasterizer (see `mod.rs`).

use super::*;

#[derive(Clone, Copy)]
pub(super) struct BvhTriHot {
    pub(super) p0: Vec3,
    pub(super) p1: Vec3,
    pub(super) p2: Vec3,
    pub(super) raw_n: Vec3,
    pub(super) orig_idx: u32,
}

#[derive(Clone, Copy)]
pub(super) struct BvhTriCold {
    pub(super) uv0: [f32; 2],
    pub(super) uv1: [f32; 2],
    pub(super) uv2: [f32; 2],
    pub(super) lm_uv: [[f32; 2]; 3],
    pub(super) normal: Vec3,
    pub(super) color: [u8; 3],
    pub(super) light: u8,
    pub(super) tex_id: u16,
    pub(super) is_sliver: bool,
    pub(super) mat_flags: MaterialFlags,
    pub(super) opacity: u8,
    pub(super) scroll_uv: [i8; 2],
    pub(super) upward_spec: bool,
}

/// BVH-leaf-ordered hot/cold triangle cache for sequential Phase 1 culling and setup.
/// Keeps `world_tris` indices untouched so `PvsData`, `SceneLighting`, and `.slvg` stay valid.
pub struct BvhTriCache {
    pub(super) hot: Vec<BvhTriHot>,
    pub(super) cold: Vec<BvhTriCold>,
    pub(super) vlight: Vec<[[u8; 3]; 3]>,
    orig_to_slot: Vec<u32>,
}

impl BvhTriCache {
    pub fn build(tris: &[Tri], bvh: &Bvh) -> Self {
        let indices = bvh.prim_indices();
        let n = indices.len();
        let mut hot = Vec::with_capacity(n);
        let mut cold = Vec::with_capacity(n);
        let mut vlight = Vec::with_capacity(n);
        let mut orig_to_slot = vec![u32::MAX; tris.len()];
        for (slot, &orig) in indices.iter().enumerate() {
            if (orig as usize) < orig_to_slot.len() {
                orig_to_slot[orig as usize] = slot as u32;
            }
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
            vlight.push(t.vlight);
        }
        Self {
            hot,
            cold,
            vlight,
            orig_to_slot,
        }
    }

    pub fn sync_vlights(&mut self, tris: &[Tri], tri_indices: &[u32]) {
        for &orig in tri_indices {
            let orig_usize = orig as usize;
            if let Some(&slot) = self.orig_to_slot.get(orig_usize)
                && slot != u32::MAX
                && let Some(tri) = tris.get(orig_usize)
            {
                self.vlight[slot as usize] = tri.vlight;
            }
        }
    }

    pub fn sync_all_vlights(&mut self, tris: &[Tri]) {
        for (slot, h) in self.hot.iter().enumerate() {
            if let Some(tri) = tris.get(h.orig_idx as usize) {
                self.vlight[slot] = tri.vlight;
            }
        }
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
