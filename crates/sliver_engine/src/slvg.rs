//! Scene-level `.slvg` v1 persistence (`BakedScene`, `save_slvg`, `load_slvg`).
//! Eliminates runtime subdivision and `SceneLighting::bake` on startup.

use crate::controller::WalkConfig;
use crate::engine::World;
use crate::lighting::{SceneLighting, demo_room_lights, lights_from_wad_hints};
use crate::motion::ContactResponse;
use crate::scene::{NO_TEX, SKY_TEX, Texture, Tri};
use crate::wad::WadDoor;
use sliver_baker::pvs::{PvsConfig, PvsData, PvsTriInput, bake_pvs};
use sliver_baker::slvg::{
    CHUNK_BAKE, CHUNK_COLL, CHUNK_GEOM, CHUNK_LGPH, CHUNK_LMAP, CHUNK_META, CHUNK_PVS, CHUNK_TEXS,
    SlvgArchive, SlvgArchiveWriter, SlvgError, SlvgReader, SlvgWriter, decode_baked_tris,
    decode_light_graph, decode_lightmap, decode_pvs, encode_baked_tris, encode_light_graph,
    encode_lightmap, encode_pvs,
};
use sliver_math::Vec3;
use std::path::Path;

/// Optional chunk storing dynamic sliding doors extracted from WAD sectors.
const CHUNK_DOOR: [u8; 4] = *b"DOOR";

/// Ready-to-run scene produced either by baking a `World` or by loading a `.slvg` archive.
pub struct BakedScene {
    pub name: String,
    pub collision_tris: Vec<Tri>,
    pub world_tris: Vec<Tri>,
    pub textures: Vec<Texture>,
    pub sky_tex_id: Option<u16>,
    pub is_external_map: bool,
    pub body_start: Vec3,
    pub start_yaw: f32,
    pub default_fog_end: f32,
    pub eye_height: f32,
    pub walk_cfg: WalkConfig,
    pub lighting: Option<SceneLighting>,
    pub pvs: Option<PvsData>,
    pub doors: Vec<WadDoor>,
}

impl BakedScene {
    /// Subdivides and bakes lighting for `world` using the engine's standard profiles.
    pub fn from_world(world: World) -> Self {
        let collision_tris = world.tris;
        let (world_tris, lighting) = if !world.is_external_map {
            let (lights, seeds) = demo_room_lights();
            let (rt, st) = SceneLighting::bake(
                &collision_tris,
                &world.textures,
                &lights,
                &seeds,
                0.06,
                6.0,
                false,
            );
            (rt, Some(st))
        } else if !world.light_hints.is_empty() || !world.light_seeds.is_empty() {
            let (lights, seeds) = lights_from_wad_hints(&world.light_hints, &world.light_seeds);
            let (rt, st) = SceneLighting::bake(
                &collision_tris,
                &world.textures,
                &lights,
                &seeds,
                0.04,
                8.0,
                true,
            );
            (rt, Some(st))
        } else {
            (collision_tris.clone(), None)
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
                    }
                })
                .collect();
            bake_pvs(&pvs_tris, &pvs_seeds, PvsConfig::default())
        });

        Self {
            name: world.name,
            collision_tris,
            world_tris,
            textures: world.textures,
            sky_tex_id: world.sky_tex_id,
            is_external_map: world.is_external_map,
            body_start: world.body_start,
            start_yaw: world.start_yaw,
            default_fog_end: world.default_fog_end,
            eye_height: world.eye_height,
            walk_cfg: world.walk_cfg,
            lighting,
            pvs,
            doors: world.doors,
        }
    }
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
    }
    if let Some(pvs) = scene.pvs.as_ref() {
        let pvs_bytes = encode_pvs(pvs)?;
        aw.push_chunk(CHUNK_PVS, &pvs_bytes)?;
    }
    if !scene.doors.is_empty() {
        aw.push_chunk(CHUNK_DOOR, &encode_doors(&scene.doors)?)?;
    }

    Ok(aw.finish())
}

/// Parses and validates a `.slvg` v1 byte buffer into a `BakedScene` ready for `Engine::from_baked`.
pub fn load_slvg(bytes: &[u8]) -> Result<BakedScene, SlvgError> {
    let archive = SlvgArchive::parse(bytes)?;
    let meta = decode_meta(archive.require_chunk(CHUNK_META)?)?;
    let textures = decode_textures(archive.require_chunk(CHUNK_TEXS)?)?;
    if let Some(id) = meta.sky_tex_id
        && usize::from(id) >= textures.len()
    {
        return Err(SlvgError::InvalidData("sky_tex_id out of bounds"));
    }

    let mut world_tris = decode_render_tris(archive.require_chunk(CHUNK_GEOM)?)?;
    let collision_tris = decode_collision_tris(archive.require_chunk(CHUNK_COLL)?)?;
    let lightmap = match archive.chunk(CHUNK_LMAP) {
        Some(lmap_bytes) => Some(decode_lightmap(lmap_bytes)?),
        None => None,
    };
    let lighting = match (archive.chunk(CHUNK_LGPH), archive.chunk(CHUNK_BAKE)) {
        (Some(lgph_bytes), Some(bake_bytes)) => {
            let graph = decode_light_graph(lgph_bytes)?;
            let baked_tris = decode_baked_tris(bake_bytes, graph.num_nodes())?;
            let state = SceneLighting::from_baked(&mut world_tris, graph, baked_tris, lightmap)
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

    Ok(BakedScene {
        name: meta.name,
        collision_tris,
        world_tris,
        textures,
        sky_tex_id: meta.sky_tex_id,
        is_external_map: meta.is_external_map,
        body_start: meta.body_start,
        start_yaw: meta.start_yaw,
        default_fog_end: meta.default_fog_end,
        eye_height: meta.eye_height,
        walk_cfg: meta.walk_cfg,
        lighting,
        pvs,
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
}
