//! Part of the rasterizer (see `mod.rs`).

use super::*;

#[derive(Default)]
pub(super) struct BandStats {
    pub(super) hiz_cull: u64,
    pub(super) span_full: u64,
    pub(super) span_part: u64,
    pub(super) span_skip: u64,
}

#[derive(Default)]
pub(super) struct P2Stats {
    pub(super) hiz_cull: AtomicU64,
    pub(super) hiz_recomp: AtomicU64,
    pub(super) span_full: AtomicU64,
    pub(super) span_part: AtomicU64,
    pub(super) span_skip: AtomicU64,
}

pub(super) struct Band<'a> {
    pub(super) color: &'a mut [u32],
    pub(super) inv_z: &'a mut [f32],
    pub(super) hiz: &'a mut BandHiZ,
    pub(super) width: usize,
    pub(super) y0: usize,
    pub(super) stats: BandStats,
}

#[derive(Clone, Copy)]
pub(super) struct LightmapView<'a> {
    pub(super) luxels: &'a [u32],
    pub(super) w_shift: u32,
    pub(super) max_x: usize,
    pub(super) max_y: usize,
}

#[derive(Clone, Copy)]
pub(super) struct RasterCtx<'a> {
    pub(super) projected: &'a [ProjectedTri],
    pub(super) projected_bounds: &'a [TriBounds],
    pub(super) trans_projected: &'a [ProjectedTri],
    pub(super) gouraud: &'a [GouraudGrads],
    pub(super) trans_gouraud: &'a [GouraudGrads],
    pub(super) textures: &'a [Texture],
    pub(super) sky_lut: &'a SkyLut,
    pub(super) sky_backdrop: Option<&'a [u32]>,
    pub(super) lightmap: Option<LightmapView<'a>>,
    pub(super) fog: FogParams,
    pub(super) spec: SpecParams,
    pub(super) flashlight: FlashlightParams,
    pub(super) point_lights: PointLightsCtx<'a>,
}

pub(super) struct StripJob<'a> {
    pub(super) y0: usize,
    pub(super) color: &'a mut [u32],
    pub(super) inv_z: &'a mut [f32],
    pub(super) hiz: &'a mut BandHiZ,
    pub(super) bin: &'a [u32],
    pub(super) trans_bin: &'a [u32],
}

#[derive(Clone, Copy)]
pub(super) struct StripPass<'a> {
    pub(super) width: usize,
    pub(super) pending_clear: Option<u32>,
    pub(super) pending_depth_clear: bool,
    pub(super) was_clean_clear: bool,
    pub(super) hiz_enabled: bool,
    pub(super) ctx: RasterCtx<'a>,
    pub(super) stats: &'a P2Stats,
}

pub(super) fn process_strip(job: StripJob<'_>, pass: StripPass<'_>) {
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

pub(super) struct StripQueue<'a> {
    pub(super) next: usize,
    pub(super) count: usize,
    pub(super) slots: [Option<StripJob<'a>>; MAX_STRIP_SLOTS],
}

pub(super) fn drain_strip_queue(queue: &Mutex<StripQueue<'_>>, pass: StripPass<'_>) {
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
