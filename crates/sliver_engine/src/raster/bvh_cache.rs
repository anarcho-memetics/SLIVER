//! Part of the rasterizer (see `mod.rs`).

use super::*;
use sliver_baker::cluster::{
    ClusterData, ClusterDesc, ClusterTriInput, DEFAULT_CLUSTER_TRIS, build_clusters,
};
use sliver_math::Aabb;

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

/// 1-bit-per-cluster projection of `PvsData` for early whole-cluster occlusion rejection.
struct ClusterPvs {
    row_words: usize,
    active_cells: usize,
    bitsets: Vec<u64>,
}

impl ClusterPvs {
    fn from_pvs(pvs: &PvsData, clusters: &[ClusterDesc], tri_order: &[u32]) -> Self {
        let row_words = clusters.len().div_ceil(64);
        let active_cells = pvs.active_cells as usize;
        let mut bitsets = vec![0u64; active_cells * row_words];

        for cell_row in 0..active_cells {
            let tri_row_start = cell_row * pvs.row_words;
            let tri_row = &pvs.bitsets[tri_row_start..tri_row_start + pvs.row_words];
            let dst_row = &mut bitsets[cell_row * row_words..(cell_row + 1) * row_words];

            for (ci, c) in clusters.iter().enumerate() {
                let s = c.tri_start as usize;
                let e = s + usize::from(c.tri_count);
                if tri_order[s..e]
                    .iter()
                    .any(|&orig| PvsData::is_tri_visible(tri_row, orig as usize))
                {
                    dst_row[ci >> 6] |= 1u64 << (ci & 63);
                }
            }
        }

        Self {
            row_words,
            active_cells,
            bitsets,
        }
    }

    #[inline(always)]
    fn row_for_pvs_slice(&self, pvs: &PvsData, pvs_row: &[u64]) -> Option<&[u64]> {
        let byte_stride = pvs.row_words.checked_mul(std::mem::size_of::<u64>())?;
        if byte_stride == 0 || self.row_words == 0 {
            return None;
        }
        let base = pvs.bitsets.as_ptr() as usize;
        let ptr = pvs_row.as_ptr() as usize;
        if ptr < base {
            return None;
        }
        let off = ptr - base;
        if !off.is_multiple_of(byte_stride) {
            return None;
        }
        let row_idx = off / byte_stride;
        if row_idx >= self.active_cells {
            return None;
        }
        let start = row_idx * self.row_words;
        Some(&self.bitsets[start..start + self.row_words])
    }

    #[inline(always)]
    fn is_cluster_visible(row: &[u64], cluster_idx: usize) -> bool {
        ((row[cluster_idx >> 6] >> (cluster_idx & 63)) & 1) != 0
    }
}

/// Cluster- or BVH-leaf-ordered hot/cold triangle cache for sequential Phase 1 culling and setup.
/// Keeps `world_tris` indices untouched so `PvsData`, `SceneLighting`, and `.slvg` stay valid.
pub struct BvhTriCache {
    pub(super) hot: Vec<BvhTriHot>,
    pub(super) cold: Vec<BvhTriCold>,
    pub(super) vlight: Vec<[[u8; 3]; 3]>,
    orig_to_slot: Vec<u32>,
    clusters: Vec<ClusterDesc>,
    cluster_bvh: Bvh,
    cluster_pvs: Option<ClusterPvs>,
}

impl BvhTriCache {
    pub fn build(tris: &[Tri], bvh: &Bvh) -> Self {
        Self::from_order(tris, bvh.prim_indices(), Vec::new(), Bvh::default(), None)
    }

    /// Builds a cluster-ordered cache with coarse cluster BVH, normal cones, and optional block PVS.
    /// When `prebaked` is `None` (legacy `.slvg` without `CLST`), clusters are built on the fly.
    pub fn build_clustered(
        tris: &[Tri],
        prebaked: Option<ClusterData>,
        pvs: Option<&PvsData>,
    ) -> Self {
        if tris.is_empty() {
            return Self::from_order(tris, &[], Vec::new(), Bvh::default(), None);
        }

        let data = prebaked
            .filter(|d| d.validate(tris.len()).is_ok())
            .unwrap_or_else(|| {
                let inputs: Vec<ClusterTriInput> = tris
                    .iter()
                    .map(|t| ClusterTriInput {
                        p: [
                            [t.p0.x, t.p0.y, t.p0.z],
                            [t.p1.x, t.p1.y, t.p1.z],
                            [t.p2.x, t.p2.y, t.p2.z],
                        ],
                        two_sided: t.mat_flags.contains(MaterialFlags::TWO_SIDED),
                    })
                    .collect();
                build_clusters(&inputs, DEFAULT_CLUSTER_TRIS)
            });

        let bounds: Vec<Aabb> = data
            .clusters
            .iter()
            .map(|c| Aabb::new(Vec3::from_array(c.aabb_min), Vec3::from_array(c.aabb_max)))
            .collect();
        let cluster_bvh = Bvh::build_with_leaf_size(&bounds, 2);
        let cluster_pvs = pvs
            .filter(|p| p.tri_count as usize == tris.len())
            .map(|p| ClusterPvs::from_pvs(p, &data.clusters, &data.tri_order));

        Self::from_order(
            tris,
            &data.tri_order,
            data.clusters,
            cluster_bvh,
            cluster_pvs,
        )
    }

    fn from_order(
        tris: &[Tri],
        indices: &[u32],
        clusters: Vec<ClusterDesc>,
        cluster_bvh: Bvh,
        cluster_pvs: Option<ClusterPvs>,
    ) -> Self {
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
            clusters,
            cluster_bvh,
            cluster_pvs,
        }
    }

    #[inline(always)]
    pub(super) fn has_clusters(&self) -> bool {
        !self.clusters.is_empty() && !self.cluster_bvh.is_empty()
    }

    /// Frustum + block-PVS + normal-cone cluster culling; outputs coalesced `[start, end)` slot ranges.
    pub(super) fn query_frustum_cluster_ranges(
        &self,
        frustum: &Frustum,
        cam_pos: Vec3,
        pvs: Option<&PvsData>,
        pvs_row: Option<&[u64]>,
        out: &mut Vec<(u32, u32)>,
    ) -> usize {
        out.clear();
        let cam_arr = cam_pos.to_array();
        let c_pvs_row = match (self.cluster_pvs.as_ref(), pvs, pvs_row) {
            (Some(cp), Some(p), Some(row)) => cp.row_for_pvs_slice(p, row),
            _ => None,
        };

        let mut total = 0usize;
        self.cluster_bvh.query_frustum_leaves(frustum, |leaf| {
            for &ci_u32 in leaf {
                let ci = ci_u32 as usize;
                if let Some(row) = c_pvs_row
                    && !ClusterPvs::is_cluster_visible(row, ci)
                {
                    continue;
                }
                let c = &self.clusters[ci];
                if c.is_backfacing(cam_arr) {
                    continue;
                }
                let start = c.tri_start;
                let count = u32::from(c.tri_count);
                let end = start + count;
                total += count as usize;
                if let Some(last) = out.last_mut()
                    && last.1 == start
                {
                    last.1 = end;
                    continue;
                }
                out.push((start, end));
            }
        });
        total
    }

    /// Stereo variant: keeps any cluster visible and front-facing to at least one eye.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn query_frustum_cluster_ranges_stereo(
        &self,
        frustum: &Frustum,
        cam_l: Vec3,
        cam_r: Vec3,
        pvs: Option<&PvsData>,
        pvs_l: Option<&[u64]>,
        pvs_r: Option<&[u64]>,
        out: &mut Vec<(u32, u32)>,
    ) -> usize {
        out.clear();
        let cl_arr = cam_l.to_array();
        let cr_arr = cam_r.to_array();
        let c_pvs_l = match (self.cluster_pvs.as_ref(), pvs, pvs_l) {
            (Some(cp), Some(p), Some(row)) => cp.row_for_pvs_slice(p, row),
            _ => None,
        };
        let c_pvs_r = match (self.cluster_pvs.as_ref(), pvs, pvs_r) {
            (Some(cp), Some(p), Some(row)) => cp.row_for_pvs_slice(p, row),
            _ => None,
        };

        let mut total = 0usize;
        self.cluster_bvh.query_frustum_leaves(frustum, |leaf| {
            for &ci_u32 in leaf {
                let ci = ci_u32 as usize;
                let vis_l = c_pvs_l.is_none_or(|row| ClusterPvs::is_cluster_visible(row, ci));
                let vis_r = c_pvs_r.is_none_or(|row| ClusterPvs::is_cluster_visible(row, ci));
                if !vis_l && !vis_r {
                    continue;
                }
                let c = &self.clusters[ci];
                let front_l = vis_l && !c.is_backfacing(cl_arr);
                let front_r = vis_r && !c.is_backfacing(cr_arr);
                if !front_l && !front_r {
                    continue;
                }
                let start = c.tri_start;
                let count = u32::from(c.tri_count);
                let end = start + count;
                total += count as usize;
                if let Some(last) = out.last_mut()
                    && last.1 == start
                {
                    last.1 = end;
                    continue;
                }
                out.push((start, end));
            }
        });
        total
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
