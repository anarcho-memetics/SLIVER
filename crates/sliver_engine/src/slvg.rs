//! Scene-level `.slvg` v1 persistence (`BakedScene`, `save_slvg`, `load_slvg`).
//! Eliminates runtime subdivision and `SceneLighting::bake` on startup.

use crate::controller::WalkConfig;
use crate::engine::World;
use crate::lighting::{GraphEnv, SceneLighting, demo_room_lights, lights_from_wad_hints};
use crate::motion::ContactResponse;
use crate::scene::{MaterialFlags, NO_TEX, SKY_TEX, Skybox3D, Texture, Tri};
use crate::wad::WadDoor;
use sliver_baker::cluster::{ClusterData, ClusterTriInput, DEFAULT_CLUSTER_TRIS, build_clusters};
use sliver_baker::pvs::{PvsConfig, PvsData, PvsTriInput, bake_pvs};
use sliver_baker::simplify::{SimplifyConfig, SimplifyTri, simplify_coplanar};
use sliver_baker::slvg::{
    CHUNK_BAKE, CHUNK_CLST, CHUNK_COLL, CHUNK_GEOM, CHUNK_LGPH, CHUNK_LMAP, CHUNK_META, CHUNK_PVS,
    CHUNK_TEXS, SlvgArchive, SlvgArchiveWriter, SlvgError, SlvgReader, SlvgWriter,
    decode_baked_tris, decode_clusters, decode_light_graph, decode_lightmap, decode_pvs,
    encode_baked_tris, encode_clusters, encode_light_graph, encode_lightmap, encode_pvs,
};
use sliver_math::Vec3;
use std::path::Path;

/// Optional chunk storing dynamic sliding doors extracted from WAD sectors.
const CHUNK_DOOR: [u8; 4] = *b"DOOR";
/// Optional chunk storing per-triangle material flags and opacity (`Phase 4.3B`).
const CHUNK_TMAT: [u8; 4] = *b"TMAT";
/// Optional chunk storing alpha channels for RGBA textures (`Phase 4.3B`).
const CHUNK_TEXA: [u8; 4] = *b"TEXA";
/// Optional chunk storing per-triangle quantized UV scroll velocities (`Phase 4.3C`).
const CHUNK_TSCR: [u8; 4] = *b"TSCR";
/// Optional chunk storing an Unreal-style 3D skybox (`Phase 4.3C`).
const CHUNK_SKY3: [u8; 4] = *b"SKY3";
/// Optional chunk storing 6-face `LightGraph` node environment signatures (`Reactive GI`).
const CHUNK_GENV: [u8; 4] = *b"GENV";

/// Ready-to-run scene produced either by baking a `World` or by loading a `.slvg` archive.
pub struct BakedScene {
    pub name: String,
    pub collision_tris: Vec<Tri>,
    pub world_tris: Vec<Tri>,
    pub textures: Vec<Texture>,
    pub sky_tex_id: Option<u16>,
    pub skybox: Option<Skybox3D>,
    pub is_external_map: bool,
    pub body_start: Vec3,
    pub start_yaw: f32,
    pub default_fog_end: f32,
    pub eye_height: f32,
    pub walk_cfg: WalkConfig,
    pub lighting: Option<SceneLighting>,
    pub pvs: Option<PvsData>,
    pub clusters: Option<ClusterData>,
    pub doors: Vec<WadDoor>,
}

impl BakedScene {
    /// Subdivides and bakes lighting for `world` using the engine's standard profiles.
    pub fn from_world(world: World) -> Self {
        let collision_tris = world.tris;
        let render_base = if world.is_external_map {
            let simplified = simplify_external_tris(&collision_tris);
            if simplified.len() < collision_tris.len() {
                let saved = collision_tris.len() - simplified.len();
                let pct = (saved as f64 * 100.0) / collision_tris.len().max(1) as f64;
                eprintln!(
                    "[SIMPLIFY] '{}': {} -> {} tris (-{} tris, -{pct:.1}%)",
                    world.name,
                    collision_tris.len(),
                    simplified.len(),
                    saved
                );
            }
            simplified
        } else {
            collision_tris.clone()
        };
        let (world_tris, lighting) = if !world.is_external_map {
            let (lights, seeds) = demo_room_lights();
            let (rt, st) = SceneLighting::bake(
                &render_base,
                &world.textures,
                &lights,
                &seeds,
                0.03,
                6.0,
                false,
            );
            (rt, Some(st))
        } else if !world.light_hints.is_empty() || !world.light_seeds.is_empty() {
            let (lights, seeds) = lights_from_wad_hints(&world.light_hints, &world.light_seeds);
            let (rt, st) = SceneLighting::bake(
                &render_base,
                &world.textures,
                &lights,
                &seeds,
                0.02,
                8.0,
                true,
            );
            (rt, Some(st))
        } else {
            (render_base, None)
        };

        let pvs = lighting.as_ref().map(|st| {
            let mut pvs_seeds = Vec::with_capacity(st.graph.num_nodes() + 1);
            let eye_y = world.body_start.y + (world.eye_height - world.walk_cfg.radius);
            pvs_seeds.push([world.body_start.x, eye_y, world.body_start.z]);
            for i in 0..st.graph.num_nodes() {
                pvs_seeds.push([st.graph.pos_x[i], st.graph.pos_y[i], st.graph.pos_z[i]]);
            }
            let pvs_tris: Vec<PvsTriInput> = world_tris
                .iter()
                .map(|t| {
                    let n = t.normal();
                    PvsTriInput {
                        p: [
                            [t.p0.x, t.p0.y, t.p0.z],
                            [t.p1.x, t.p1.y, t.p1.z],
                            [t.p2.x, t.p2.y, t.p2.z],
                        ],
                        normal: [n.x, n.y, n.z],
                        is_sky: t.tex_id == SKY_TEX,
                        is_occluder: !t.mat_flags.contains(MaterialFlags::MASKED)
                            && !t.mat_flags.contains(MaterialFlags::TRANSLUCENT)
                            && !t.mat_flags.contains(MaterialFlags::ADDITIVE),
                    }
                })
                .collect();
            bake_pvs(&pvs_tris, &pvs_seeds, PvsConfig::default())
        });

        let clusters = (!world_tris.is_empty()).then(|| {
            let cluster_inputs: Vec<ClusterTriInput> = world_tris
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
            build_clusters(&cluster_inputs, DEFAULT_CLUSTER_TRIS)
        });

        Self {
            name: world.name,
            collision_tris,
            world_tris,
            textures: world.textures,
            sky_tex_id: world.sky_tex_id,
            skybox: world.skybox,
            is_external_map: world.is_external_map,
            body_start: world.body_start,
            start_yaw: world.start_yaw,
            default_fog_end: world.default_fog_end,
            eye_height: world.eye_height,
            walk_cfg: world.walk_cfg,
            lighting,
            pvs,
            clusters,
            doors: world.doors,
        }
    }
}

fn simplify_external_tris(tris: &[Tri]) -> Vec<Tri> {
    let input: Vec<SimplifyTri> = tris
        .iter()
        .map(|t| SimplifyTri {
            p: [
                [t.p0.x, t.p0.y, t.p0.z],
                [t.p1.x, t.p1.y, t.p1.z],
                [t.p2.x, t.p2.y, t.p2.z],
            ],
            uv: [t.uv0, t.uv1, t.uv2],
            color: t.color,
            vlight: t.vlight,
            light: t.light,
            tex_id: t.tex_id,
            mat_flags: t.mat_flags.0,
            opacity: t.opacity,
            scroll_uv: t.scroll_uv,
            skip: t.tex_id == SKY_TEX,
        })
        .collect();
    let simplified = simplify_coplanar(&input, SimplifyConfig::default());
    simplified
        .into_iter()
        .map(|st| {
            let mut t = Tri::new_textured(
                Vec3::new(st.p[0][0], st.p[0][1], st.p[0][2]),
                Vec3::new(st.p[1][0], st.p[1][1], st.p[1][2]),
                Vec3::new(st.p[2][0], st.p[2][1], st.p[2][2]),
                st.uv[0],
                st.uv[1],
                st.uv[2],
                st.color,
                st.tex_id,
                st.light,
            );
            t.vlight = st.vlight;
            t.mat_flags = MaterialFlags(st.mat_flags);
            t.opacity = st.opacity;
            t.scroll_uv = st.scroll_uv;
            t
        })
        .collect()
}

/// Serializes a `BakedScene` into a self-verifying `.slvg` v1 byte buffer.
pub fn save_slvg(scene: &BakedScene) -> Result<Vec<u8>, SlvgError> {
    let mut aw = SlvgArchiveWriter::new(0);
    aw.push_chunk(CHUNK_META, &encode_meta(scene)?)?;
    aw.push_chunk(CHUNK_TEXS, &encode_textures(&scene.textures)?)?;
    aw.push_chunk(CHUNK_GEOM, &encode_render_tris(&scene.world_tris)?)?;
    aw.push_chunk(CHUNK_COLL, &encode_collision_tris(&scene.collision_tris)?)?;

    if let Some(lighting) = scene.lighting.as_ref() {
        let lgph = encode_light_graph(&lighting.graph)?;
        let bake = encode_baked_tris(lighting.baked_tris(), lighting.graph.num_nodes())?;
        aw.push_chunk(CHUNK_LGPH, &lgph)?;
        aw.push_chunk(CHUNK_BAKE, &bake)?;
        if let Some(lm) = lighting.lightmap.as_ref() {
            let lmap = encode_lightmap(lm)?;
            aw.push_chunk(CHUNK_LMAP, &lmap)?;
        }
        if !lighting.graph_env().is_empty() {
            aw.push_chunk(CHUNK_GENV, &encode_graph_env(lighting.graph_env())?)?;
        }
    }
    if let Some(pvs) = scene.pvs.as_ref() {
        let pvs_bytes = encode_pvs(pvs)?;
        aw.push_chunk(CHUNK_PVS, &pvs_bytes)?;
    }
    if let Some(clusters) = scene.clusters.as_ref() {
        aw.push_chunk(CHUNK_CLST, &encode_clusters(clusters)?)?;
    }
    if !scene.doors.is_empty() {
        aw.push_chunk(CHUNK_DOOR, &encode_doors(&scene.doors)?)?;
    }
    if scene
        .world_tris
        .iter()
        .any(|t| t.mat_flags != MaterialFlags::NONE || t.opacity != 255)
    {
        aw.push_chunk(CHUNK_TMAT, &encode_tri_materials(&scene.world_tris)?)?;
    }
    if scene.textures.iter().any(|t| t.has_alpha) {
        aw.push_chunk(CHUNK_TEXA, &encode_texture_alphas(&scene.textures)?)?;
    }
    if scene.world_tris.iter().any(|t| t.scroll_uv != [0, 0]) {
        aw.push_chunk(CHUNK_TSCR, &encode_tri_scrolls(&scene.world_tris)?)?;
    }
    if let Some(sb) = scene.skybox.as_ref() {
        aw.push_chunk(CHUNK_SKY3, &encode_skybox3d(sb)?)?;
    }

    Ok(aw.finish())
}

/// Parses and validates a `.slvg` v1 byte buffer into a `BakedScene` ready for `Engine::from_baked`.
pub fn load_slvg(bytes: &[u8]) -> Result<BakedScene, SlvgError> {
    let archive = SlvgArchive::parse(bytes)?;
    let meta = decode_meta(archive.require_chunk(CHUNK_META)?)?;
    let mut textures = decode_textures(archive.require_chunk(CHUNK_TEXS)?)?;
    if let Some(texa_bytes) = archive.chunk(CHUNK_TEXA) {
        apply_texture_alphas(texa_bytes, &mut textures)?;
    }
    if let Some(id) = meta.sky_tex_id
        && usize::from(id) >= textures.len()
    {
        return Err(SlvgError::InvalidData("sky_tex_id out of bounds"));
    }

    let mut world_tris = decode_render_tris(archive.require_chunk(CHUNK_GEOM)?)?;
    if let Some(tmat_bytes) = archive.chunk(CHUNK_TMAT) {
        apply_tri_materials(tmat_bytes, &mut world_tris)?;
    }
    if let Some(tscr_bytes) = archive.chunk(CHUNK_TSCR) {
        apply_tri_scrolls(tscr_bytes, &mut world_tris)?;
    }
    let collision_tris = decode_collision_tris(archive.require_chunk(CHUNK_COLL)?)?;
    let lightmap = match archive.chunk(CHUNK_LMAP) {
        Some(lmap_bytes) => Some(decode_lightmap(lmap_bytes)?),
        None => None,
    };
    let lighting = match (archive.chunk(CHUNK_LGPH), archive.chunk(CHUNK_BAKE)) {
        (Some(lgph_bytes), Some(bake_bytes)) => {
            let graph = decode_light_graph(lgph_bytes)?;
            let baked_tris = decode_baked_tris(bake_bytes, graph.num_nodes())?;
            let env = match archive.chunk(CHUNK_GENV) {
                Some(genv_bytes) => Some(decode_graph_env(genv_bytes, graph.num_nodes())?),
                None => None,
            };
            let state = SceneLighting::from_baked(
                &mut world_tris,
                &textures,
                graph,
                baked_tris,
                lightmap,
                env,
            )
            .map_err(SlvgError::InvalidData)?;
            Some(state)
        }
        (None, None) => None,
        (Some(_), None) => return Err(SlvgError::MissingChunk(CHUNK_BAKE)),
        (None, Some(_)) => return Err(SlvgError::MissingChunk(CHUNK_LGPH)),
    };
    let pvs = match archive.chunk(CHUNK_PVS) {
        Some(pvs_bytes) => {
            let decoded = decode_pvs(pvs_bytes)?;
            if decoded.tri_count as usize != world_tris.len() {
                return Err(SlvgError::InvalidData("PVS tri_count does not match GEOM"));
            }
            Some(decoded)
        }
        None => None,
    };
    let doors = match archive.chunk(CHUNK_DOOR) {
        Some(door_bytes) => {
            let decoded = decode_doors(door_bytes)?;
            for d in &decoded {
                for t in &d.tris {
                    if t.tex_id != NO_TEX
                        && t.tex_id != SKY_TEX
                        && usize::from(t.tex_id) >= textures.len()
                    {
                        return Err(SlvgError::InvalidData("door tex_id out of bounds"));
                    }
                }
            }
            decoded
        }
        None => Vec::new(),
    };
    let clusters = match archive.chunk(CHUNK_CLST) {
        Some(clst_bytes) => Some(decode_clusters(clst_bytes, world_tris.len())?),
        None => None,
    };
    let skybox = match archive.chunk(CHUNK_SKY3) {
        Some(sky_bytes) => Some(decode_skybox3d(sky_bytes)?),
        None => None,
    };

    Ok(BakedScene {
        name: meta.name,
        collision_tris,
        world_tris,
        textures,
        sky_tex_id: meta.sky_tex_id,
        skybox,
        is_external_map: meta.is_external_map,
        body_start: meta.body_start,
        start_yaw: meta.start_yaw,
        default_fog_end: meta.default_fog_end,
        eye_height: meta.eye_height,
        walk_cfg: meta.walk_cfg,
        lighting,
        pvs,
        clusters,
        doors,
    })
}

pub fn save_slvg_file(path: &Path, scene: &BakedScene) -> Result<usize, String> {
    let bytes = save_slvg(scene).map_err(|e| format!("Failed to encode .slvg: {e}"))?;
    std::fs::write(path, &bytes).map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
    Ok(bytes.len())
}

pub fn load_slvg_file(path: &Path) -> Result<BakedScene, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    load_slvg(&bytes).map_err(|e| format!("Failed to parse {}: {e}", path.display()))
}

struct SceneMeta {
    name: String,
    sky_tex_id: Option<u16>,
    is_external_map: bool,
    body_start: Vec3,
    start_yaw: f32,
    default_fog_end: f32,
    eye_height: f32,
    walk_cfg: WalkConfig,
}

fn write_vec3(w: &mut SlvgWriter, v: Vec3) {
    w.write_f32(v.x);
    w.write_f32(v.y);
    w.write_f32(v.z);
}

fn read_vec3(r: &mut SlvgReader<'_>) -> Result<Vec3, SlvgError> {
    Ok(Vec3::new(r.read_f32()?, r.read_f32()?, r.read_f32()?))
}

fn write_contact_response(w: &mut SlvgWriter, c: ContactResponse) {
    w.write_f32(c.friction);
    w.write_f32(c.restitution);
    w.write_f32(c.bounce_threshold);
    w.write_f32(c.max_bounce);
}

fn read_contact_response(r: &mut SlvgReader<'_>) -> Result<ContactResponse, SlvgError> {
    Ok(ContactResponse {
        friction: r.read_f32()?,
        restitution: r.read_f32()?,
        bounce_threshold: r.read_f32()?,
        max_bounce: r.read_f32()?,
    })
}

fn encode_meta(scene: &BakedScene) -> Result<Vec<u8>, SlvgError> {
    let mut w = SlvgWriter::with_capacity(128);
    w.write_str(&scene.name)?;
    match scene.sky_tex_id {
        Some(id) => {
            w.write_u8(1);
            w.write_u16(id);
        }
        None => {
            w.write_u8(0);
            w.write_u16(0);
        }
    }
    w.write_u8(u8::from(scene.is_external_map));
    write_vec3(&mut w, scene.body_start);
    w.write_f32(scene.start_yaw);
    w.write_f32(scene.default_fog_end);
    w.write_f32(scene.eye_height);

    let cfg = scene.walk_cfg;
    w.write_f32(cfg.radius);
    w.write_f32(cfg.jump_windup);
    w.write_f32(cfg.gravity);
    w.write_f32(cfg.jump_speed);
    w.write_f32(cfg.max_speed);
    w.write_f32(cfg.sprint_speed);
    w.write_f32(cfg.accel);
    w.write_f32(cfg.decel);
    w.write_f32(cfg.air_accel);
    w.write_f32(cfg.walkable_normal_y);
    w.write_f32(cfg.max_step_height);
    w.write_f32(cfg.step_speed_loss_per_meter);
    write_contact_response(&mut w, cfg.wall);
    write_contact_response(&mut w, cfg.floor);

    Ok(w.into_bytes())
}

fn decode_meta(bytes: &[u8]) -> Result<SceneMeta, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let name = r.read_str()?;
    let has_sky = r.read_u8()?;
    let sky_raw = r.read_u16()?;
    let sky_tex_id = match has_sky {
        0 => None,
        1 => Some(sky_raw),
        _ => return Err(SlvgError::InvalidData("invalid sky_tex_id tag")),
    };
    let is_external_map = match r.read_u8()? {
        0 => false,
        1 => true,
        _ => return Err(SlvgError::InvalidData("invalid is_external_map flag")),
    };
    let body_start = read_vec3(&mut r)?;
    let start_yaw = r.read_f32()?;
    let default_fog_end = r.read_f32()?;
    let eye_height = r.read_f32()?;

    let walk_cfg = WalkConfig {
        radius: r.read_f32()?,
        jump_windup: r.read_f32()?,
        gravity: r.read_f32()?,
        jump_speed: r.read_f32()?,
        max_speed: r.read_f32()?,
        sprint_speed: r.read_f32()?,
        accel: r.read_f32()?,
        decel: r.read_f32()?,
        air_accel: r.read_f32()?,
        walkable_normal_y: r.read_f32()?,
        max_step_height: r.read_f32()?,
        step_speed_loss_per_meter: r.read_f32()?,
        wall: read_contact_response(&mut r)?,
        floor: read_contact_response(&mut r)?,
    };

    r.finish()?;
    Ok(SceneMeta {
        name,
        sky_tex_id,
        is_external_map,
        body_start,
        start_yaw,
        default_fog_end,
        eye_height,
        walk_cfg,
    })
}

fn encode_textures(textures: &[Texture]) -> Result<Vec<u8>, SlvgError> {
    let count =
        u32::try_from(textures.len()).map_err(|_| SlvgError::InvalidData("too many textures"))?;
    let total_px: usize = textures.iter().map(|t| t.pixels.len()).sum();
    let mut w = SlvgWriter::with_capacity(4 + textures.len() * 4 + total_px * 3);
    w.write_u32(count);

    for tex in textures {
        if tex.pixels.len() != tex.width * tex.height {
            return Err(SlvgError::InvalidData(
                "texture pixel buffer length mismatch",
            ));
        }
        let tw = u16::try_from(tex.width)
            .map_err(|_| SlvgError::InvalidData("texture width exceeds u16::MAX"))?;
        let th = u16::try_from(tex.height)
            .map_err(|_| SlvgError::InvalidData("texture height exceeds u16::MAX"))?;
        w.write_u16(tw);
        w.write_u16(th);
        for &px in &tex.pixels {
            w.write_u8(((px >> 16) & 0xFF) as u8);
            w.write_u8(((px >> 8) & 0xFF) as u8);
            w.write_u8((px & 0xFF) as u8);
        }
    }
    Ok(w.into_bytes())
}

fn decode_textures(bytes: &[u8]) -> Result<Vec<Texture>, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let count = r.read_u32()? as usize;
    let min_bytes = count.checked_mul(4).ok_or(SlvgError::UnexpectedEof)?;
    if r.remaining() < min_bytes {
        return Err(SlvgError::UnexpectedEof);
    }

    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let tw = usize::from(r.read_u16()?);
        let th = usize::from(r.read_u16()?);
        let px_count = tw.checked_mul(th).ok_or(SlvgError::UnexpectedEof)?;
        let byte_len = px_count.checked_mul(3).ok_or(SlvgError::UnexpectedEof)?;
        let raw = r.read_exact(byte_len)?;
        let mut pixels = Vec::with_capacity(px_count);
        for &rgb in raw.as_chunks::<3>().0 {
            pixels.push((u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]));
        }
        out.push(Texture::new(tw, th, pixels));
    }
    r.finish()?;
    Ok(out)
}

const RENDER_TRI_BYTES: usize = 75;

fn write_render_tris(w: &mut SlvgWriter, tris: &[Tri]) -> Result<(), SlvgError> {
    let count =
        u32::try_from(tris.len()).map_err(|_| SlvgError::InvalidData("too many render tris"))?;
    w.write_u32(count);
    for t in tris {
        write_vec3(w, t.p0);
        write_vec3(w, t.p1);
        write_vec3(w, t.p2);
        w.write_f32(t.uv0[0]);
        w.write_f32(t.uv0[1]);
        w.write_f32(t.uv1[0]);
        w.write_f32(t.uv1[1]);
        w.write_f32(t.uv2[0]);
        w.write_f32(t.uv2[1]);
        w.write_bytes(&t.color);
        for rgb in &t.vlight {
            w.write_bytes(rgb);
        }
        w.write_u8(t.light);
        w.write_u16(t.tex_id);
    }
    Ok(())
}

fn encode_render_tris(tris: &[Tri]) -> Result<Vec<u8>, SlvgError> {
    let mut w = SlvgWriter::with_capacity(4 + tris.len() * RENDER_TRI_BYTES);
    write_render_tris(&mut w, tris)?;
    Ok(w.into_bytes())
}

fn read_render_tris(r: &mut SlvgReader<'_>) -> Result<Vec<Tri>, SlvgError> {
    let count = r.read_u32()? as usize;
    let min_bytes = count
        .checked_mul(RENDER_TRI_BYTES)
        .ok_or(SlvgError::UnexpectedEof)?;
    if r.remaining() < min_bytes {
        return Err(SlvgError::UnexpectedEof);
    }

    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let p0 = read_vec3(r)?;
        let p1 = read_vec3(r)?;
        let p2 = read_vec3(r)?;
        let uv0 = [r.read_f32()?, r.read_f32()?];
        let uv1 = [r.read_f32()?, r.read_f32()?];
        let uv2 = [r.read_f32()?, r.read_f32()?];
        let c = r.read_exact(3)?;
        let vl = r.read_exact(9)?;
        let light = r.read_u8()?;
        let tex_id = r.read_u16()?;

        out.push(Tri {
            p0,
            p1,
            p2,
            uv0,
            uv1,
            uv2,
            lm_uv: [[-1.0, -1.0]; 3],
            color: [c[0], c[1], c[2]],
            vlight: [
                [vl[0], vl[1], vl[2]],
                [vl[3], vl[4], vl[5]],
                [vl[6], vl[7], vl[8]],
            ],
            light,
            tex_id,
            is_sliver: false,
            mat_flags: MaterialFlags::NONE,
            opacity: 255,
            scroll_uv: [0, 0],
        });
    }
    Ok(out)
}

fn decode_render_tris(bytes: &[u8]) -> Result<Vec<Tri>, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let out = read_render_tris(&mut r)?;
    r.finish()?;
    Ok(out)
}

fn encode_tri_materials(tris: &[Tri]) -> Result<Vec<u8>, SlvgError> {
    let count =
        u32::try_from(tris.len()).map_err(|_| SlvgError::InvalidData("too many tri materials"))?;
    let mut w = SlvgWriter::with_capacity(4 + tris.len() * 2);
    w.write_u32(count);
    for t in tris {
        w.write_u8(t.mat_flags.0);
        w.write_u8(t.opacity);
    }
    Ok(w.into_bytes())
}

fn apply_tri_materials(bytes: &[u8], tris: &mut [Tri]) -> Result<(), SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let count = r.read_u32()? as usize;
    if count != tris.len() {
        return Err(SlvgError::InvalidData("TMAT count does not match GEOM"));
    }
    let raw = r.read_exact(count.checked_mul(2).ok_or(SlvgError::UnexpectedEof)?)?;
    let (pairs, _) = raw.as_chunks::<2>();
    for (tri, &[flags, opacity]) in tris.iter_mut().zip(pairs) {
        tri.mat_flags = MaterialFlags(flags);
        tri.opacity = opacity;
    }
    r.finish()?;
    Ok(())
}

fn encode_tri_scrolls(tris: &[Tri]) -> Result<Vec<u8>, SlvgError> {
    let count =
        u32::try_from(tris.len()).map_err(|_| SlvgError::InvalidData("too many tri scrolls"))?;
    let mut w = SlvgWriter::with_capacity(4 + tris.len() * 2);
    w.write_u32(count);
    for t in tris {
        w.write_u8(t.scroll_uv[0] as u8);
        w.write_u8(t.scroll_uv[1] as u8);
    }
    Ok(w.into_bytes())
}

fn apply_tri_scrolls(bytes: &[u8], tris: &mut [Tri]) -> Result<(), SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let count = r.read_u32()? as usize;
    if count != tris.len() {
        return Err(SlvgError::InvalidData("TSCR count does not match GEOM"));
    }
    let raw = r.read_exact(count.checked_mul(2).ok_or(SlvgError::UnexpectedEof)?)?;
    let (pairs, _) = raw.as_chunks::<2>();
    for (tri, &[su, sv]) in tris.iter_mut().zip(pairs) {
        tri.scroll_uv = [su as i8, sv as i8];
    }
    r.finish()?;
    Ok(())
}

fn encode_graph_env(env: &GraphEnv) -> Result<Vec<u8>, SlvgError> {
    let count =
        u32::try_from(env.len()).map_err(|_| SlvgError::InvalidData("too many GraphEnv nodes"))?;
    let mut w = SlvgWriter::with_capacity(4 + env.len() * 24);
    w.write_u32(count);
    for (albs, dists) in env.face_albedo.iter().zip(env.face_dist.iter()) {
        for rgb in albs {
            w.write_bytes(rgb);
        }
        w.write_bytes(dists);
    }
    Ok(w.into_bytes())
}

fn decode_graph_env(bytes: &[u8], expected_nodes: usize) -> Result<GraphEnv, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let count = r.read_u32()? as usize;
    if count != expected_nodes {
        return Err(SlvgError::InvalidData(
            "GENV node count does not match LGPH",
        ));
    }
    let byte_len = count.checked_mul(24).ok_or(SlvgError::UnexpectedEof)?;
    let raw = r.read_exact(byte_len)?;
    let mut face_albedo = Vec::with_capacity(count);
    let mut face_dist = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<24>().0 {
        let mut albs = [[0u8; 3]; 6];
        for (f, dst) in albs.iter_mut().enumerate() {
            let base = f * 3;
            *dst = [chunk[base], chunk[base + 1], chunk[base + 2]];
        }
        let dists = [
            chunk[18], chunk[19], chunk[20], chunk[21], chunk[22], chunk[23],
        ];
        face_albedo.push(albs);
        face_dist.push(dists);
    }
    r.finish()?;
    Ok(GraphEnv {
        face_albedo,
        face_dist,
    })
}

fn write_blob(w: &mut SlvgWriter, bytes: &[u8]) -> Result<(), SlvgError> {
    let len = u32::try_from(bytes.len()).map_err(|_| SlvgError::InvalidData("blob too large"))?;
    w.write_u32(len);
    w.write_bytes(bytes);
    Ok(())
}

fn encode_skybox3d(sb: &Skybox3D) -> Result<Vec<u8>, SlvgError> {
    let tex_bytes = encode_textures(&sb.textures)?;
    let texa_bytes = encode_texture_alphas(&sb.textures)?;
    let geom_bytes = encode_render_tris(&sb.tris)?;
    let tmat_bytes = encode_tri_materials(&sb.tris)?;
    let tscr_bytes = encode_tri_scrolls(&sb.tris)?;
    let mut w = SlvgWriter::with_capacity(
        40 + tex_bytes.len()
            + texa_bytes.len()
            + geom_bytes.len()
            + tmat_bytes.len()
            + tscr_bytes.len(),
    );
    write_vec3(&mut w, sb.origin);
    w.write_f32(sb.parallax);
    w.write_f32(sb.yaw_speed);
    write_blob(&mut w, &tex_bytes)?;
    write_blob(&mut w, &texa_bytes)?;
    write_blob(&mut w, &geom_bytes)?;
    write_blob(&mut w, &tmat_bytes)?;
    write_blob(&mut w, &tscr_bytes)?;
    Ok(w.into_bytes())
}

fn read_blob<'a>(r: &mut SlvgReader<'a>) -> Result<&'a [u8], SlvgError> {
    let len = r.read_u32()? as usize;
    r.read_exact(len)
}

fn decode_skybox3d(bytes: &[u8]) -> Result<Skybox3D, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let origin = read_vec3(&mut r)?;
    let parallax = r.read_f32()?;
    let yaw_speed = r.read_f32()?;
    let mut textures = decode_textures(read_blob(&mut r)?)?;
    apply_texture_alphas(read_blob(&mut r)?, &mut textures)?;
    let mut tris = decode_render_tris(read_blob(&mut r)?)?;
    apply_tri_materials(read_blob(&mut r)?, &mut tris)?;
    apply_tri_scrolls(read_blob(&mut r)?, &mut tris)?;
    r.finish()?;
    Ok(Skybox3D {
        tris,
        textures,
        origin,
        parallax,
        yaw_speed,
    })
}

fn encode_texture_alphas(textures: &[Texture]) -> Result<Vec<u8>, SlvgError> {
    let alpha_count = textures.iter().filter(|t| t.has_alpha).count();
    let count = u32::try_from(alpha_count)
        .map_err(|_| SlvgError::InvalidData("too many alpha textures"))?;
    let mut w = SlvgWriter::with_capacity(4 + alpha_count * 64);
    w.write_u32(count);
    for (idx, tex) in textures.iter().enumerate() {
        if !tex.has_alpha {
            continue;
        }
        let idx_u16 = u16::try_from(idx)
            .map_err(|_| SlvgError::InvalidData("alpha texture index exceeds u16::MAX"))?;
        w.write_u16(idx_u16);
        for &px in &tex.pixels {
            w.write_u8(((px >> 24) & 0xFF) as u8);
        }
    }
    Ok(w.into_bytes())
}

fn apply_texture_alphas(bytes: &[u8], textures: &mut [Texture]) -> Result<(), SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let count = r.read_u32()? as usize;
    for _ in 0..count {
        let idx = usize::from(r.read_u16()?);
        let Some(tex) = textures.get_mut(idx) else {
            return Err(SlvgError::InvalidData("TEXA texture index out of bounds"));
        };
        let raw = r.read_exact(tex.pixels.len())?;
        let argb: Vec<u32> = tex
            .pixels
            .iter()
            .zip(raw.iter())
            .map(|(&rgb, &a)| (u32::from(a) << 24) | (rgb & 0x00FF_FFFF))
            .collect();
        *tex = Texture::new_with_alpha(tex.width, tex.height, argb);
    }
    r.finish()?;
    Ok(())
}

fn encode_doors(doors: &[WadDoor]) -> Result<Vec<u8>, SlvgError> {
    let count = u32::try_from(doors.len()).map_err(|_| SlvgError::InvalidData("too many doors"))?;
    let tri_total: usize = doors.iter().map(|d| d.tris.len()).sum();
    let mut w = SlvgWriter::with_capacity(4 + doors.len() * 36 + tri_total * RENDER_TRI_BYTES);
    w.write_u32(count);
    for d in doors {
        write_vec3(&mut w, d.closed_pos);
        write_vec3(&mut w, d.open_pos);
        w.write_f32(d.speed);
        w.write_f32(d.auto_close_delay);
        write_render_tris(&mut w, &d.tris)?;
    }
    Ok(w.into_bytes())
}

fn decode_doors(bytes: &[u8]) -> Result<Vec<WadDoor>, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let count = r.read_u32()? as usize;
    let min_bytes = count.checked_mul(36).ok_or(SlvgError::UnexpectedEof)?;
    if r.remaining() < min_bytes {
        return Err(SlvgError::UnexpectedEof);
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let closed_pos = read_vec3(&mut r)?;
        let open_pos = read_vec3(&mut r)?;
        let speed = r.read_f32()?;
        let auto_close_delay = r.read_f32()?;
        let tris = read_render_tris(&mut r)?;
        out.push(WadDoor {
            tris,
            closed_pos,
            open_pos,
            speed,
            auto_close_delay,
        });
    }
    r.finish()?;
    Ok(out)
}

const COLL_TRI_BYTES: usize = 36;

fn encode_collision_tris(tris: &[Tri]) -> Result<Vec<u8>, SlvgError> {
    let count =
        u32::try_from(tris.len()).map_err(|_| SlvgError::InvalidData("too many collision tris"))?;
    let mut w = SlvgWriter::with_capacity(4 + tris.len() * COLL_TRI_BYTES);
    w.write_u32(count);

    for t in tris {
        write_vec3(&mut w, t.p0);
        write_vec3(&mut w, t.p1);
        write_vec3(&mut w, t.p2);
    }
    Ok(w.into_bytes())
}

fn decode_collision_tris(bytes: &[u8]) -> Result<Vec<Tri>, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let count = r.read_u32()? as usize;
    let min_bytes = count
        .checked_mul(COLL_TRI_BYTES)
        .ok_or(SlvgError::UnexpectedEof)?;
    if r.remaining() < min_bytes {
        return Err(SlvgError::UnexpectedEof);
    }

    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let p0 = read_vec3(&mut r)?;
        let p1 = read_vec3(&mut r)?;
        let p2 = read_vec3(&mut r)?;
        out.push(Tri::new(p0, p1, p2, [0, 0, 0]));
    }
    r.finish()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, InputState};

    #[test]
    fn demo_room_slvg_renders_bit_exact_against_live_bake() {
        let baked = BakedScene::from_world(World::demo_room());
        let bytes = save_slvg(&baked).expect("save_slvg should succeed");

        let mut eng_live = Engine::from_baked(320, 240, baked);
        let mut eng_slvg =
            Engine::from_slvg_bytes(320, 240, &bytes).expect("load_slvg should succeed");
        eng_live.perf.hud_enabled = false;
        eng_slvg.perf.hud_enabled = false;

        // Frame 1: flashlight ON (tests LightGraph + BakedVertex + dynamic BFS + raycast BVH).
        let input = InputState {
            move_forward: 0.4,
            yaw_delta: 0.15,
            ..InputState::default()
        };
        eng_live.step(1.0 / 60.0, input);
        eng_slvg.step(1.0 / 60.0, input);
        assert_eq!(
            eng_live.framebuffer(),
            eng_slvg.framebuffer(),
            "flashlight-ON frame must match bit-for-bit"
        );

        // Frame 2: flashlight OFF (tests static_u8 restoration).
        eng_live.toggle_flashlight();
        eng_slvg.toggle_flashlight();
        eng_live.step(1.0 / 60.0, InputState::default());
        eng_slvg.step(1.0 / 60.0, InputState::default());
        assert_eq!(
            eng_live.framebuffer(),
            eng_slvg.framebuffer(),
            "flashlight-OFF frame must match bit-for-bit"
        );
    }

    #[test]
    fn slvg_roundtrips_wad_doors() {
        let mut baked = BakedScene::from_world(World::demo_room());
        baked.doors.push(WadDoor {
            tris: vec![Tri::new(
                Vec3::new(-0.5, -1.0, 0.0),
                Vec3::new(0.5, -1.0, 0.0),
                Vec3::new(0.5, 1.0, 0.0),
                [140, 150, 160],
            )],
            closed_pos: Vec3::new(1.0, 1.0, -2.0),
            open_pos: Vec3::new(1.0, 3.0, -2.0),
            speed: 1.25,
            auto_close_delay: 4.0,
        });
        let bytes = save_slvg(&baked).expect("save_slvg with doors should succeed");
        let loaded = load_slvg(&bytes).expect("load_slvg with doors should succeed");
        assert_eq!(loaded.doors.len(), 1);
        assert_eq!(loaded.doors[0].closed_pos, baked.doors[0].closed_pos);
        assert_eq!(loaded.doors[0].open_pos, baked.doors[0].open_pos);
        assert_eq!(loaded.doors[0].tris.len(), 1);
    }

    #[test]
    fn slvg_roundtrips_material_flags_and_texture_alpha() {
        let mut baked = BakedScene::from_world(World::demo_room());
        baked.textures.push(Texture::new_with_alpha(
            2,
            2,
            vec![0xFFAA_BBCC, 0x0000_0000, 0x8011_2233, 0xFF44_5566],
        ));
        baked.world_tris[0].mat_flags = MaterialFlags::TRANSLUCENT;
        baked.world_tris[0].opacity = 128;

        let bytes = save_slvg(&baked).expect("save_slvg with TMAT/TEXA should succeed");
        let loaded = load_slvg(&bytes).expect("load_slvg with TMAT/TEXA should succeed");
        assert_eq!(loaded.world_tris[0].mat_flags, MaterialFlags::TRANSLUCENT);
        assert_eq!(loaded.world_tris[0].opacity, 128);
        assert!(loaded.textures[0].has_alpha);
        assert_eq!(loaded.textures[0].pixels, baked.textures[0].pixels);
    }

    #[test]
    fn slvg_roundtrips_scroll_uv_and_skybox3d() {
        let mut baked = BakedScene::from_world(World::demo_room());
        baked.world_tris[0].mat_flags = MaterialFlags::SCROLL_UV;
        baked.world_tris[0].scroll_uv = [12, -4];
        baked.skybox = Some(Skybox3D::procedural_dusk());

        let bytes = save_slvg(&baked).expect("save_slvg with TSCR/SKY3 should succeed");
        let loaded = load_slvg(&bytes).expect("load_slvg with TSCR/SKY3 should succeed");
        assert_eq!(loaded.world_tris[0].scroll_uv, [12, -4]);
        let sb = loaded.skybox.expect("3D skybox should roundtrip");
        assert_eq!(sb.tris.len(), baked.skybox.as_ref().unwrap().tris.len());
        assert_eq!(sb.textures.len(), 1);
        assert!(sb.textures[0].has_alpha);
        assert!((sb.parallax - 0.02).abs() < 1e-6);
    }
}
