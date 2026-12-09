//! Minimal Doom IWAD/PWAD map and texture loader (zero dependencies, pure safe Rust).
//!
//! Parses classic Doom map lumps (`THINGS`, `LINEDEFS`, `SIDEDEFS`, `VERTEXES`, `SEGS`,
//! `SSECTORS`, `NODES`, `SECTORS`) plus `PLAYPAL`, flats (`F_START..F_END`), `PNAMES`,
//! and `TEXTURE1`/`TEXTURE2`, converting them into `Vec<Tri>`, `Vec<Texture>`, and Player 1 spawn.

use crate::scene::{MaterialFlags, NO_TEX, SKY_TEX, Texture, Tri};
use sliver_math::Vec3;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Scale from Doom map units to Sliver meters (~36 units = 1 m).
const DOOM_SCALE: f32 = 1.0 / 36.0;
/// Classic Doom stretched 320x200 to 4:3 CRT, making pixels 1.2x taller than wide.
const DOOM_Y_SCALE: f32 = DOOM_SCALE * 1.2;
const NO_SIDEDEF: u16 = 0xFFFF;
const SUBSECTOR_BIT: u16 = 0x8000;
const ML_DONTPEGTOP: u16 = 0x0008;
const ML_DONTPEGBOTTOM: u16 = 0x0010;
const SKY_FALLBACK_COLOR: [u8; 3] = [104, 140, 184];
/// Small inward recess (Doom units, ~1.4 cm) so rising door faces never Z-fight static upper trims.
const DOOR_INSET_DOOM: f32 = 0.5;
/// Target cell size (Doom units) for subdividing dynamic door faces for smooth Gouraud flashlight shading.
const DOOR_SUBDIV_DOOM: f32 = 24.0;

/// Static light source extracted from untouched WAD geometry/things (read-only).
#[derive(Clone, Copy, Debug)]
pub struct WadLightHint {
    pub pos: Vec3,
    pub dir: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub is_spot: bool,
    /// Priority lights (e.g. floor lamps, torches) are preserved over generic sector fills.
    pub priority: bool,
}

/// Interactive sliding door extracted from a zero-height Doom door sector.
#[derive(Clone, Debug)]
pub struct WadDoor {
    /// Local-space door triangles centered around `closed_pos`.
    pub tris: Vec<Tri>,
    pub closed_pos: Vec3,
    pub open_pos: Vec3,
    pub speed: f32,
    pub auto_close_delay: f32,
}

#[derive(Debug)]
pub struct WadMap {
    pub name: String,
    pub tris: Vec<Tri>,
    pub textures: Vec<Texture>,
    /// Index into `textures` for the map's panoramic sky (`SKY1`..`SKY4`), if present.
    pub sky_tex_id: Option<u16>,
    /// Floor position (x, floor_y, z) of Player 1 in Sliver coordinates.
    pub spawn_pos: Vec3,
    /// Initial camera yaw (radians) matching Sliver's `fwd = (sin(yaw), 0, -cos(yaw))`.
    pub spawn_yaw: f32,
    /// Static light candidates derived from lamps, emissive flats, sky, and bright sectors.
    pub lights: Vec<WadLightHint>,
    /// Walkable subsector centroids used to seed the `LightGraph`.
    pub seed_points: Vec<Vec3>,
    /// Interactive vertical doors extracted from manual door sectors.
    pub doors: Vec<WadDoor>,
}

#[derive(Clone, Copy)]
struct Lump<'a> {
    name: [u8; 8],
    data: &'a [u8],
}

#[derive(Clone, Copy)]
struct Thing {
    x: i16,
    y: i16,
    angle: i16,
    kind: i16,
}

#[derive(Clone, Copy)]
struct Linedef {
    v1: u16,
    v2: u16,
    flags: u16,
    special: u16,
    front: u16,
    back: u16,
}

#[derive(Clone, Copy)]
struct Sidedef {
    x_off: i16,
    y_off: i16,
    upper_tex: [u8; 8],
    lower_tex: [u8; 8],
    mid_tex: [u8; 8],
    sector: u16,
}

#[derive(Clone, Copy)]
struct Seg {
    linedef: u16,
    direction: i16,
}

#[derive(Clone, Copy)]
struct Subsector {
    num_segs: u16,
    first_seg: u16,
}

#[derive(Clone, Copy)]
struct Node {
    x: i16,
    y: i16,
    dx: i16,
    dy: i16,
    right_child: u16,
    left_child: u16,
}

#[derive(Clone, Copy)]
struct Sector {
    floor_h: i16,
    ceil_h: i16,
    floor_tex: [u8; 8],
    ceil_tex: [u8; 8],
    light: i16,
}

#[derive(Clone, Copy)]
struct DoorSectorInfo {
    floor_h: i16,
    open_h: i16,
    stay_open: bool,
}

#[derive(Clone)]
struct WallPatchRef {
    origin_x: i16,
    origin_y: i16,
    patch_idx: u16,
}

#[derive(Clone)]
struct WallTexDef {
    width: u16,
    height: u16,
    patches: Vec<WallPatchRef>,
}

struct TexLoader<'a> {
    palette: Option<[u32; 256]>,
    flat_lumps: HashMap<[u8; 8], &'a [u8]>,
    patch_lumps: HashMap<[u8; 8], &'a [u8]>,
    pnames: Vec<[u8; 8]>,
    wall_defs: HashMap<[u8; 8], WallTexDef>,
    flat_cache: HashMap<[u8; 8], u16>,
    wall_cache: HashMap<[u8; 8], (u16, u16)>,
    textures: Vec<Texture>,
}

impl<'a> TexLoader<'a> {
    fn from_lumps(lumps: &[Lump<'a>]) -> Self {
        let mut palette = None;
        let mut flat_lumps = HashMap::new();
        let mut patch_lumps = HashMap::new();
        let mut pnames_data: Option<&'a [u8]> = None;
        let mut tex1_data: Option<&'a [u8]> = None;
        let mut tex2_data: Option<&'a [u8]> = None;

        let mut in_flats = false;
        for lump in lumps {
            let n = name_str(&lump.name);
            if n == "F_START" || n == "FF_START" {
                in_flats = true;
                continue;
            }
            if n == "F_END" || n == "FF_END" {
                in_flats = false;
                continue;
            }
            if in_flats {
                if lump.data.len() == 4096 {
                    flat_lumps.insert(lump.name, lump.data);
                }
                continue;
            }
            if n == "PLAYPAL" && lump.data.len() >= 768 {
                let mut pal = [0u32; 256];
                for (i, slot) in pal.iter_mut().enumerate() {
                    let r = lump.data[i * 3] as u32;
                    let g = lump.data[i * 3 + 1] as u32;
                    let b = lump.data[i * 3 + 2] as u32;
                    *slot = (r << 16) | (g << 8) | b;
                }
                palette = Some(pal);
            } else if n == "PNAMES" {
                pnames_data = Some(lump.data);
            } else if n == "TEXTURE1" {
                tex1_data = Some(lump.data);
            } else if n == "TEXTURE2" {
                tex2_data = Some(lump.data);
            }
            if !lump.data.is_empty() {
                patch_lumps.insert(lump.name, lump.data);
            }
        }

        let mut pnames = Vec::new();
        if let Some(b) = pnames_data
            && b.len() >= 4
        {
            let count = read_i32(b, 0).max(0) as usize;
            let max_entries = (b.len() - 4) / 8;
            for i in 0..count.min(max_entries) {
                pnames.push(read_name8(b, 4 + i * 8));
            }
        }

        let mut wall_defs = HashMap::new();
        if let Some(b) = tex1_data {
            parse_texture_lump(b, &mut wall_defs);
        }
        if let Some(b) = tex2_data {
            parse_texture_lump(b, &mut wall_defs);
        }

        Self {
            palette,
            flat_lumps,
            patch_lumps,
            pnames,
            wall_defs,
            flat_cache: HashMap::new(),
            wall_cache: HashMap::new(),
            textures: Vec::new(),
        }
    }

    fn get_flat(&mut self, name: &[u8; 8]) -> u16 {
        if let Some(&id) = self.flat_cache.get(name) {
            return id;
        }
        let (Some(pal), Some(&raw)) = (self.palette, self.flat_lumps.get(name)) else {
            return NO_TEX;
        };
        if self.textures.len() >= SKY_TEX as usize {
            return NO_TEX;
        }
        let pixels: Vec<u32> = raw.iter().map(|&idx| pal[idx as usize]).collect();
        let id = self.textures.len() as u16;
        self.textures.push(Texture::new(64, 64, pixels));
        self.flat_cache.insert(*name, id);
        id
    }

    /// Returns `(tex_id, tex_height)` for a wall texture, composing its patches on demand.
    fn get_wall(&mut self, name: &[u8; 8]) -> (u16, f32) {
        if name_str(name) == "-" || name_str(name).is_empty() {
            return (NO_TEX, 128.0);
        }
        if let Some(&(id, h)) = self.wall_cache.get(name) {
            return (id, h as f32);
        }
        let (Some(pal), Some(def)) = (self.palette, self.wall_defs.get(name).cloned()) else {
            return (NO_TEX, 128.0);
        };
        if def.width == 0 || def.height == 0 || self.textures.len() >= SKY_TEX as usize {
            return (NO_TEX, 128.0);
        }

        let w = def.width as usize;
        let h = def.height as usize;
        let mut pixels = vec![0x0018_1818u32; w * h];

        for p in &def.patches {
            let Some(pname) = self.pnames.get(p.patch_idx as usize) else {
                continue;
            };
            let Some(&pdata) = self.patch_lumps.get(pname) else {
                continue;
            };
            blit_patch(
                pdata,
                &pal,
                p.origin_x as i32,
                p.origin_y as i32,
                w,
                h,
                &mut pixels,
            );
        }

        let id = self.textures.len() as u16;
        self.textures.push(Texture::new(w, h, pixels));
        self.wall_cache.insert(*name, (id, def.height));
        (id, def.height as f32)
    }
}

fn parse_texture_lump(b: &[u8], out: &mut HashMap<[u8; 8], WallTexDef>) {
    if b.len() < 4 {
        return;
    }
    let count = read_i32(b, 0).max(0) as usize;
    let max_offsets = (b.len() - 4) / 4;
    for i in 0..count.min(max_offsets) {
        let off_raw = read_i32(b, 4 + i * 4);
        if off_raw < 0 {
            continue;
        }
        let off = off_raw as usize;
        if off + 22 > b.len() {
            continue;
        }
        let name = read_name8(b, off);
        let width = read_u16(b, off + 12);
        let height = read_u16(b, off + 14);
        let patch_count = read_u16(b, off + 20) as usize;
        let mut patches = Vec::with_capacity(patch_count);
        for k in 0..patch_count {
            let po = off + 22 + k * 10;
            if po + 10 > b.len() {
                break;
            }
            patches.push(WallPatchRef {
                origin_x: read_i16(b, po),
                origin_y: read_i16(b, po + 2),
                patch_idx: read_u16(b, po + 4),
            });
        }
        out.insert(
            name,
            WallTexDef {
                width,
                height,
                patches,
            },
        );
    }
}

fn blit_patch(
    patch: &[u8],
    pal: &[u32; 256],
    origin_x: i32,
    origin_y: i32,
    dst_w: usize,
    dst_h: usize,
    dst: &mut [u32],
) {
    if patch.len() < 8 {
        return;
    }
    let pw = read_u16(patch, 0) as usize;
    if 8 + pw * 4 > patch.len() {
        return;
    }
    let dst_wi = dst_w as i32;
    let dst_hi = dst_h as i32;

    for col in 0..pw {
        let dst_x = origin_x + col as i32;
        if dst_x < 0 || dst_x >= dst_wi {
            continue;
        }
        let mut pos = read_u32(patch, 8 + col * 4) as usize;
        while pos < patch.len() {
            let topdelta = patch[pos];
            if topdelta == 0xFF {
                break;
            }
            if pos + 2 >= patch.len() {
                break;
            }
            let len = patch[pos + 1] as usize;
            let data_start = pos + 3;
            let data_end = data_start.saturating_add(len);
            if data_end > patch.len() {
                break;
            }
            for (row, &pal_idx) in patch[data_start..data_end].iter().enumerate() {
                let dst_y = origin_y + topdelta as i32 + row as i32;
                if dst_y >= 0 && dst_y < dst_hi {
                    dst[(dst_y as usize) * dst_w + (dst_x as usize)] = pal[pal_idx as usize];
                }
            }
            pos = data_end.saturating_add(1);
        }
    }
}

fn read_i16(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_i32(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_name8(b: &[u8], off: usize) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (dst, &src) in out.iter_mut().zip(&b[off..off + 8]) {
        *dst = src.to_ascii_uppercase();
    }
    out
}

fn name8(s: &str) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (dst, &src) in out.iter_mut().zip(s.as_bytes()) {
        *dst = src.to_ascii_uppercase();
    }
    out
}

fn name_str(name: &[u8; 8]) -> &str {
    let len = name.iter().position(|&c| c == 0).unwrap_or(8);
    std::str::from_utf8(&name[..len]).unwrap_or("")
}

fn is_sky(name: &[u8; 8]) -> bool {
    name_str(name) == "F_SKY1"
}

fn sky_texture_name(map_name: &str) -> [u8; 8] {
    let up = map_name.to_ascii_uppercase();
    if let Some(rest) = up.strip_prefix("MAP") {
        if let Ok(num) = rest.parse::<u32>() {
            return match num {
                1..=11 => name8("SKY1"),
                12..=20 => name8("SKY2"),
                _ => name8("SKY3"),
            };
        }
    } else if up.starts_with("E2") {
        return name8("SKY2");
    } else if up.starts_with("E3") {
        return name8("SKY3");
    } else if up.starts_with("E4") {
        return name8("SKY4");
    }
    name8("SKY1")
}

fn is_manual_door_special(special: u16) -> bool {
    matches!(special, 1 | 26 | 27 | 28 | 31 | 32 | 33 | 34 | 117 | 118)
}

fn is_stay_open_door_special(special: u16) -> bool {
    matches!(special, 31 | 32 | 33 | 34 | 118)
}

#[inline]
fn doom_to_sliver(dx: f32, dy: f32, dz: f32) -> Vec3 {
    Vec3::new(dx * DOOM_SCALE, dz * DOOM_Y_SCALE, -dy * DOOM_SCALE)
}

fn parse_directory(bytes: &[u8]) -> Result<Vec<Lump<'_>>, String> {
    if bytes.len() < 12 {
        return Err("WAD file is too short to contain a header.".into());
    }
    let magic = &bytes[0..4];
    if magic != b"IWAD" && magic != b"PWAD" {
        return Err("Invalid WAD header (expected IWAD or PWAD).".into());
    }
    let num_lumps = read_i32(bytes, 4);
    let dir_off = read_i32(bytes, 8);
    if num_lumps < 0 || dir_off < 0 {
        return Err("Negative lump count or directory offset in WAD header.".into());
    }
    let num_lumps = num_lumps as usize;
    let dir_off = dir_off as usize;
    let dir_end = dir_off
        .checked_add(num_lumps.checked_mul(16).ok_or("WAD directory overflow.")?)
        .ok_or("WAD directory overflow.")?;
    if dir_end > bytes.len() {
        return Err("WAD directory extends past end of file.".into());
    }

    let mut lumps = Vec::with_capacity(num_lumps);
    for i in 0..num_lumps {
        let off = dir_off + i * 16;
        let filepos = read_i32(bytes, off);
        let size = read_i32(bytes, off + 4);
        let name = read_name8(bytes, off + 8);
        if filepos < 0 || size < 0 {
            return Err(format!("Invalid lump bounds for '{}'.", name_str(&name)));
        }
        let start = filepos as usize;
        let end = start
            .checked_add(size as usize)
            .ok_or("WAD lump size overflow.")?;
        if end > bytes.len() {
            return Err(format!(
                "Lump '{}' extends past end of file.",
                name_str(&name)
            ));
        }
        lumps.push(Lump {
            name,
            data: &bytes[start..end],
        });
    }
    Ok(lumps)
}

fn find_map_index(lumps: &[Lump<'_>], requested: Option<&str>) -> Result<usize, String> {
    let target = requested.map(|s| s.to_ascii_uppercase());
    for i in 0..lumps.len().saturating_sub(1) {
        if name_str(&lumps[i + 1].name) != "THINGS" {
            continue;
        }
        let map_name = name_str(&lumps[i].name);
        match &target {
            Some(want) if want == map_name => return Ok(i),
            None => return Ok(i),
            _ => {}
        }
    }
    match target {
        Some(want) => Err(format!("Map '{want}' not found in WAD.")),
        None => Err("No Doom maps found in WAD.".into()),
    }
}

fn find_map_lump<'a>(lumps: &[Lump<'a>], map_idx: usize, want: &str) -> Result<&'a [u8], String> {
    let limit = (map_idx + 12).min(lumps.len());
    for lump in &lumps[map_idx + 1..limit] {
        if name_str(&lump.name) == want {
            return Ok(lump.data);
        }
    }
    Err(format!("Missing required lump '{want}' in map."))
}

/// Loads a map from a Doom `.wad` file (`map_name` defaults to the first map, e.g. `E1M1`).
pub fn load_wad_map(path: &Path, map_name: Option<&str>) -> Result<WadMap, String> {
    let bytes = fs::read(path).map_err(|e| format!("Failed to read {:?}: {e}", path))?;
    load_wad_map_bytes(&bytes, map_name)
}

/// Parses a Doom map directly from WAD bytes (used by both the file loader and unit tests).
pub fn load_wad_map_bytes(bytes: &[u8], map_name: Option<&str>) -> Result<WadMap, String> {
    let lumps = parse_directory(bytes)?;
    let map_idx = find_map_index(&lumps, map_name)?;
    let resolved_name = name_str(&lumps[map_idx].name).to_string();

    let mut tex_loader = TexLoader::from_lumps(&lumps);
    let sky_name = sky_texture_name(&resolved_name);
    let (mut sky_id, _) = tex_loader.get_wall(&sky_name);
    if sky_id == NO_TEX && sky_name != name8("SKY1") {
        sky_id = tex_loader.get_wall(&name8("SKY1")).0;
    }
    let sky_tex_id = (sky_id != NO_TEX).then_some(sky_id);

    let things_b = find_map_lump(&lumps, map_idx, "THINGS")?;
    let linedefs_b = find_map_lump(&lumps, map_idx, "LINEDEFS")?;
    let sidedefs_b = find_map_lump(&lumps, map_idx, "SIDEDEFS")?;
    let vertexes_b = find_map_lump(&lumps, map_idx, "VERTEXES")?;
    let segs_b = find_map_lump(&lumps, map_idx, "SEGS")?;
    let ssectors_b = find_map_lump(&lumps, map_idx, "SSECTORS")?;
    let nodes_b = find_map_lump(&lumps, map_idx, "NODES")?;
    let sectors_b = find_map_lump(&lumps, map_idx, "SECTORS")?;

    let things: Vec<Thing> = things_b
        .as_chunks::<10>()
        .0
        .iter()
        .map(|c| Thing {
            x: read_i16(c, 0),
            y: read_i16(c, 2),
            angle: read_i16(c, 4),
            kind: read_i16(c, 6),
        })
        .collect();

    let verts: Vec<(f32, f32)> = vertexes_b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| (read_i16(c, 0) as f32, read_i16(c, 2) as f32))
        .collect();

    let linedefs: Vec<Linedef> = linedefs_b
        .as_chunks::<14>()
        .0
        .iter()
        .map(|c| Linedef {
            v1: read_u16(c, 0),
            v2: read_u16(c, 2),
            flags: read_u16(c, 4),
            special: read_u16(c, 6),
            front: read_u16(c, 10),
            back: read_u16(c, 12),
        })
        .collect();

    let sidedefs: Vec<Sidedef> = sidedefs_b
        .as_chunks::<30>()
        .0
        .iter()
        .map(|c| Sidedef {
            x_off: read_i16(c, 0),
            y_off: read_i16(c, 2),
            upper_tex: read_name8(c, 4),
            lower_tex: read_name8(c, 12),
            mid_tex: read_name8(c, 20),
            sector: read_u16(c, 28),
        })
        .collect();

    let segs: Vec<Seg> = segs_b
        .as_chunks::<12>()
        .0
        .iter()
        .map(|c| Seg {
            linedef: read_u16(c, 6),
            direction: read_i16(c, 8),
        })
        .collect();

    let ssectors: Vec<Subsector> = ssectors_b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| Subsector {
            num_segs: read_u16(c, 0),
            first_seg: read_u16(c, 2),
        })
        .collect();

    let nodes: Vec<Node> = nodes_b
        .as_chunks::<28>()
        .0
        .iter()
        .map(|c| Node {
            x: read_i16(c, 0),
            y: read_i16(c, 2),
            dx: read_i16(c, 4),
            dy: read_i16(c, 6),
            right_child: read_u16(c, 24),
            left_child: read_u16(c, 26),
        })
        .collect();

    let mut sectors: Vec<Sector> = sectors_b
        .as_chunks::<26>()
        .0
        .iter()
        .map(|c| Sector {
            floor_h: read_i16(c, 0),
            ceil_h: read_i16(c, 2),
            floor_tex: read_name8(c, 4),
            ceil_tex: read_name8(c, 12),
            light: read_i16(c, 20),
        })
        .collect();

    if verts.is_empty() || sectors.is_empty() {
        return Err(format!("Map '{resolved_name}' has no vertices or sectors."));
    }

    // Open zero-height manual doors in static geometry (so lightmaps & PVS stay clear) and track them for entities.
    let door_sectors = open_manual_doors(&linedefs, &sidedefs, &mut sectors);

    let mut tris = Vec::with_capacity(linedefs.len() * 4 + ssectors.len() * 6);
    let mut door_tris: HashMap<usize, Vec<Tri>> = HashMap::with_capacity(door_sectors.len());

    // 1) Walls from linedefs.
    for ld in &linedefs {
        let (Some(&p1), Some(&p2)) = (verts.get(ld.v1 as usize), verts.get(ld.v2 as usize)) else {
            continue;
        };
        if ld.front == NO_SIDEDEF {
            continue;
        }
        let Some(f_sd) = sidedefs.get(ld.front as usize) else {
            continue;
        };
        let Some(&f_sec) = sectors.get(f_sd.sector as usize) else {
            continue;
        };

        let dont_peg_top = (ld.flags & ML_DONTPEGTOP) != 0;
        let dont_peg_bot = (ld.flags & ML_DONTPEGBOTTOM) != 0;
        let wall_len = (p2.0 - p1.0).hypot(p2.1 - p1.1);

        if ld.back == NO_SIDEDEF {
            // One-sided solid wall facing the front (right) sector.
            if f_sec.ceil_h > f_sec.floor_h {
                let (tex_id, tex_h) = tex_loader.get_wall(&f_sd.mid_tex);
                let y_bot = f_sec.floor_h as f32;
                let y_top = f_sec.ceil_h as f32;
                let (v_top, v_bot) = if dont_peg_bot {
                    let vb = tex_h + f_sd.y_off as f32;
                    (vb - (y_top - y_bot), vb)
                } else {
                    let vt = f_sd.y_off as f32;
                    (vt, vt + (y_top - y_bot))
                };
                let col = shade_surface(SurfaceKind::Wall, &f_sd.mid_tex, f_sec.light);
                push_wall(
                    &mut tris,
                    p1,
                    p2,
                    y_bot,
                    y_top,
                    f_sd.x_off as f32,
                    f_sd.x_off as f32 + wall_len,
                    v_top,
                    v_bot,
                    col,
                    tex_id,
                    f_sec.light.clamp(0, 255) as u8,
                );
            }
        } else if let Some(b_sd) = sidedefs.get(ld.back as usize) {
            let Some(&b_sec) = sectors.get(b_sd.sector as usize) else {
                continue;
            };
            let f_idx = f_sd.sector as usize;
            let b_idx = b_sd.sector as usize;
            let both_sky = is_sky(&f_sec.ceil_tex) && is_sky(&b_sec.ceil_tex);
            let f_light = f_sec.light.clamp(0, 255) as u8;
            let b_light = b_sec.light.clamp(0, 255) as u8;

            // Front upper trim (or sky occluder when both sectors have F_SKY1).
            if f_sec.ceil_h > b_sec.ceil_h {
                let y_bot = b_sec.ceil_h as f32;
                let y_top = f_sec.ceil_h as f32;
                if both_sky {
                    push_wall(
                        &mut tris,
                        p1,
                        p2,
                        y_bot,
                        y_top,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        SKY_FALLBACK_COLOR,
                        SKY_TEX,
                        255,
                    );
                } else {
                    let (tex_id, tex_h) = tex_loader.get_wall(&f_sd.upper_tex);
                    let (v_top, v_bot) = if dont_peg_top {
                        let vt = f_sd.y_off as f32;
                        (vt, vt + (y_top - y_bot))
                    } else {
                        let vb = tex_h + f_sd.y_off as f32;
                        (vb - (y_top - y_bot), vb)
                    };
                    let col = shade_surface(SurfaceKind::Trim, &f_sd.upper_tex, f_sec.light);
                    push_wall(
                        &mut tris,
                        p1,
                        p2,
                        y_bot,
                        y_top,
                        f_sd.x_off as f32,
                        f_sd.x_off as f32 + wall_len,
                        v_top,
                        v_bot,
                        col,
                        tex_id,
                        f_light,
                    );
                }
            }
            if b_sec.floor_h > f_sec.floor_h {
                let (tex_id, _) = tex_loader.get_wall(&f_sd.lower_tex);
                let y_bot = f_sec.floor_h as f32;
                let y_top = b_sec.floor_h as f32;
                let (v_top, v_bot) = if dont_peg_bot {
                    let anchor = f_sec.ceil_h as f32;
                    (
                        (anchor - y_top) + f_sd.y_off as f32,
                        (anchor - y_bot) + f_sd.y_off as f32,
                    )
                } else {
                    let vt = f_sd.y_off as f32;
                    (vt, vt + (y_top - y_bot))
                };
                let col = shade_surface(SurfaceKind::Trim, &f_sd.lower_tex, f_sec.light);
                push_wall(
                    &mut tris,
                    p1,
                    p2,
                    y_bot,
                    y_top,
                    f_sd.x_off as f32,
                    f_sd.x_off as f32 + wall_len,
                    v_top,
                    v_bot,
                    col,
                    tex_id,
                    f_light,
                );
            }

            // Back upper trim (or sky occluder when both sectors have F_SKY1).
            if b_sec.ceil_h > f_sec.ceil_h {
                let y_bot = f_sec.ceil_h as f32;
                let y_top = b_sec.ceil_h as f32;
                if both_sky {
                    push_wall(
                        &mut tris,
                        p2,
                        p1,
                        y_bot,
                        y_top,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        SKY_FALLBACK_COLOR,
                        SKY_TEX,
                        255,
                    );
                } else {
                    let (tex_id, tex_h) = tex_loader.get_wall(&b_sd.upper_tex);
                    let (v_top, v_bot) = if dont_peg_top {
                        let vt = b_sd.y_off as f32;
                        (vt, vt + (y_top - y_bot))
                    } else {
                        let vb = tex_h + b_sd.y_off as f32;
                        (vb - (y_top - y_bot), vb)
                    };
                    let col = shade_surface(SurfaceKind::Trim, &b_sd.upper_tex, b_sec.light);
                    push_wall(
                        &mut tris,
                        p2,
                        p1,
                        y_bot,
                        y_top,
                        b_sd.x_off as f32,
                        b_sd.x_off as f32 + wall_len,
                        v_top,
                        v_bot,
                        col,
                        tex_id,
                        b_light,
                    );
                }
            }
            if f_sec.floor_h > b_sec.floor_h {
                let (tex_id, _) = tex_loader.get_wall(&b_sd.lower_tex);
                let y_bot = b_sec.floor_h as f32;
                let y_top = f_sec.floor_h as f32;
                let (v_top, v_bot) = if dont_peg_bot {
                    let anchor = b_sec.ceil_h as f32;
                    (
                        (anchor - y_top) + b_sd.y_off as f32,
                        (anchor - y_bot) + b_sd.y_off as f32,
                    )
                } else {
                    let vt = b_sd.y_off as f32;
                    (vt, vt + (y_top - y_bot))
                };
                let col = shade_surface(SurfaceKind::Trim, &b_sd.lower_tex, b_sec.light);
                push_wall(
                    &mut tris,
                    p2,
                    p1,
                    y_bot,
                    y_top,
                    b_sd.x_off as f32,
                    b_sd.x_off as f32 + wall_len,
                    v_top,
                    v_bot,
                    col,
                    tex_id,
                    b_light,
                );
            }

            // Emit recessed dynamic door faces for manual door sectors.
            if f_idx != b_idx {
                if let Some(&dinfo) = door_sectors.get(&b_idx)
                    && !door_sectors.contains_key(&f_idx)
                {
                    push_door_face(
                        door_tris.entry(b_idx).or_default(),
                        &mut tex_loader,
                        p1,
                        p2,
                        wall_len,
                        dinfo.floor_h as f32,
                        dinfo.open_h as f32,
                        dont_peg_top,
                        f_sd,
                        f_sec.light,
                    );
                }
                if let Some(&dinfo) = door_sectors.get(&f_idx)
                    && !door_sectors.contains_key(&b_idx)
                {
                    push_door_face(
                        door_tris.entry(f_idx).or_default(),
                        &mut tex_loader,
                        p2,
                        p1,
                        wall_len,
                        dinfo.floor_h as f32,
                        dinfo.open_h as f32,
                        dont_peg_top,
                        b_sd,
                        b_sec.light,
                    );
                }
            }
        }
    }

    // 2) Floors and ceilings by clipping the map bbox through the BSP tree and each subsector's segs.
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(vx, vy) in &verts {
        min_x = min_x.min(vx as f64);
        max_x = max_x.max(vx as f64);
        min_y = min_y.min(vy as f64);
        max_y = max_y.max(vy as f64);
    }
    let pad = 64.0;
    let root_poly = vec![
        (min_x - pad, min_y - pad),
        (max_x + pad, min_y - pad),
        (max_x + pad, max_y + pad),
        (min_x - pad, max_y + pad),
    ];

    let mut lights = Vec::new();
    let mut seed_points = Vec::new();

    // Extract static lamp/torch THINGS before flat fills so they take dedup priority.
    for t in &things {
        if let Some((color, intensity, range, h_off)) = thing_light_spec(t.kind) {
            let fz = find_floor_height(
                t.x as f64, t.y as f64, &nodes, &ssectors, &segs, &linedefs, &sidedefs, &sectors,
            );
            let pos = doom_to_sliver(t.x as f32, t.y as f32, fz + h_off);
            lights.push(WadLightHint {
                pos,
                dir: Vec3::new(0.0, -1.0, 0.0),
                color,
                intensity,
                range,
                is_spot: false,
                priority: true,
            });
            seed_points.push(pos);
        }
    }

    let mut ctx = BspBuildCtx {
        verts: &verts,
        linedefs: &linedefs,
        sidedefs: &sidedefs,
        segs: &segs,
        ssectors: &ssectors,
        nodes: &nodes,
        sectors: &sectors,
        door_sectors: &door_sectors,
        tex_loader: &mut tex_loader,
        tris: &mut tris,
        door_tris: &mut door_tris,
        lights: &mut lights,
        seed_points: &mut seed_points,
    };

    if let Some(root_idx) = nodes.len().checked_sub(1) {
        emit_bsp_flats(&mut ctx, root_idx as u16, root_poly);
    } else if !ssectors.is_empty() {
        emit_subsector_flats(&mut ctx, 0, root_poly);
    }

    // 3) Player 1 spawn (thing type 1) with exact floor height from the BSP tree.
    let (spawn_x, spawn_y, spawn_angle) = things
        .iter()
        .find(|t| t.kind == 1)
        .map(|t| (t.x as f32, t.y as f32, t.angle as f32))
        .unwrap_or((
            (min_x + max_x) as f32 * 0.5,
            (min_y + max_y) as f32 * 0.5,
            90.0,
        ));
    let floor_z = find_floor_height(
        spawn_x as f64,
        spawn_y as f64,
        &nodes,
        &ssectors,
        &segs,
        &linedefs,
        &sidedefs,
        &sectors,
    );

    dedup_wad_lights(&mut lights, 2.6);
    let spawn_pos = doom_to_sliver(spawn_x, spawn_y, floor_z);
    seed_points.insert(0, spawn_pos + Vec3::new(0.0, 1.1, 0.0));

    // Assemble centered dynamic door definitions in deterministic sector order.
    let mut door_sec_ids: Vec<usize> = door_sectors.keys().copied().collect();
    door_sec_ids.sort_unstable();
    let mut doors = Vec::with_capacity(door_sec_ids.len());
    for sec_idx in door_sec_ids {
        let Some(mut dtris) = door_tris.remove(&sec_idx) else {
            continue;
        };
        if dtris.is_empty() {
            continue;
        }
        let dinfo = door_sectors[&sec_idx];
        let travel_y = (dinfo.open_h - dinfo.floor_h) as f32 * DOOM_Y_SCALE;
        if travel_y <= 0.1 {
            continue;
        }
        let mut bmin = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut bmax = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for t in &dtris {
            for p in [t.p0, t.p1, t.p2] {
                bmin = bmin.min_comp(p);
                bmax = bmax.max_comp(p);
            }
        }
        let closed_pos = (bmin + bmax) * 0.5;
        for t in &mut dtris {
            t.p0 = t.p0 - closed_pos;
            t.p1 = t.p1 - closed_pos;
            t.p2 = t.p2 - closed_pos;
        }
        doors.push(WadDoor {
            tris: dtris,
            closed_pos,
            open_pos: closed_pos + Vec3::new(0.0, travel_y, 0.0),
            speed: (2.2 / travel_y.max(0.5)).clamp(0.45, 1.8),
            auto_close_delay: if dinfo.stay_open { 1_000_000.0 } else { 4.0 },
        });
    }

    Ok(WadMap {
        name: resolved_name,
        tris,
        textures: tex_loader.textures,
        sky_tex_id,
        spawn_pos,
        spawn_yaw: (90.0 - spawn_angle).to_radians(),
        lights,
        seed_points,
        doors,
    })
}

fn open_manual_doors(
    linedefs: &[Linedef],
    sidedefs: &[Sidedef],
    sectors: &mut [Sector],
) -> HashMap<usize, DoorSectorInfo> {
    let mut door_target: HashMap<usize, (i16, bool)> = HashMap::new();
    for ld in linedefs {
        if ld.front == NO_SIDEDEF || ld.back == NO_SIDEDEF {
            continue;
        }
        let (Some(fsd), Some(bsd)) = (
            sidedefs.get(ld.front as usize),
            sidedefs.get(ld.back as usize),
        ) else {
            continue;
        };
        let (f_idx, b_idx) = (fsd.sector as usize, bsd.sector as usize);
        if f_idx >= sectors.len() || b_idx >= sectors.len() || f_idx == b_idx {
            continue;
        }
        if is_manual_door_special(ld.special) {
            let stay = is_stay_open_door_special(ld.special);
            if sectors[b_idx].ceil_h <= sectors[b_idx].floor_h {
                door_target
                    .entry(b_idx)
                    .and_modify(|e| e.1 &= stay)
                    .or_insert((i16::MAX, stay));
            }
            if sectors[f_idx].ceil_h <= sectors[f_idx].floor_h {
                door_target
                    .entry(f_idx)
                    .and_modify(|e| e.1 &= stay)
                    .or_insert((i16::MAX, stay));
            }
        }
    }
    if door_target.is_empty() {
        return HashMap::new();
    }
    // Doom's EV_VerticalDoor opens a door to (lowest neighboring ceiling - 4).
    for ld in linedefs {
        if ld.front == NO_SIDEDEF || ld.back == NO_SIDEDEF {
            continue;
        }
        let (Some(fsd), Some(bsd)) = (
            sidedefs.get(ld.front as usize),
            sidedefs.get(ld.back as usize),
        ) else {
            continue;
        };
        let (f_idx, b_idx) = (fsd.sector as usize, bsd.sector as usize);
        if f_idx >= sectors.len() || b_idx >= sectors.len() || f_idx == b_idx {
            continue;
        }
        if let Some(best) = door_target.get_mut(&f_idx) {
            best.0 = best.0.min(sectors[b_idx].ceil_h);
        }
        if let Some(best) = door_target.get_mut(&b_idx) {
            best.0 = best.0.min(sectors[f_idx].ceil_h);
        }
    }
    let mut opened = HashMap::with_capacity(door_target.len());
    for (sec_idx, (min_adj_ceil, stay_open)) in door_target {
        let open_h = min_adj_ceil.saturating_sub(4);
        let floor_h = sectors[sec_idx].floor_h;
        if open_h > floor_h {
            sectors[sec_idx].ceil_h = open_h;
            opened.insert(
                sec_idx,
                DoorSectorInfo {
                    floor_h,
                    open_h,
                    stay_open,
                },
            );
        }
    }
    opened
}

#[allow(clippy::too_many_arguments)]
fn push_door_face(
    out: &mut Vec<Tri>,
    tex_loader: &mut TexLoader<'_>,
    qa: (f32, f32),
    qb: (f32, f32),
    wall_len: f32,
    y_bot: f32,
    y_top: f32,
    dont_peg_top: bool,
    sd: &Sidedef,
    adj_light: i16,
) {
    if y_top <= y_bot || wall_len <= 1e-4 {
        return;
    }
    let inv_len = 1.0 / wall_len;
    let in_x = -(qb.1 - qa.1) * inv_len * DOOR_INSET_DOOM;
    let in_y = (qb.0 - qa.0) * inv_len * DOOR_INSET_DOOM;
    let dp1 = (qa.0 + in_x, qa.1 + in_y);
    let dp2 = (qb.0 + in_x, qb.1 + in_y);
    let (tex_id, tex_h) = tex_loader.get_wall(&sd.upper_tex);
    let (v_top, v_bot) = if dont_peg_top {
        let vt = sd.y_off as f32;
        (vt, vt + (y_top - y_bot))
    } else {
        let vb = tex_h + sd.y_off as f32;
        (vb - (y_top - y_bot), vb)
    };
    let col = shade_surface(SurfaceKind::Trim, &sd.upper_tex, adj_light);
    let light_u8 = adj_light.clamp(0, 255) as u8;
    let u0_all = sd.x_off as f32;
    let u1_all = u0_all + wall_len;
    let cols = (wall_len / DOOR_SUBDIV_DOOM).ceil().clamp(1.0, 6.0) as usize;
    let rows = ((y_top - y_bot) / DOOR_SUBDIV_DOOM).ceil().clamp(1.0, 6.0) as usize;

    for r in 0..rows {
        let ty0 = r as f32 / rows as f32;
        let ty1 = (r + 1) as f32 / rows as f32;
        let cy_bot = y_bot + (y_top - y_bot) * ty0;
        let cy_top = y_bot + (y_top - y_bot) * ty1;
        let cv_bot = v_bot + (v_top - v_bot) * ty0;
        let cv_top = v_bot + (v_top - v_bot) * ty1;
        for c in 0..cols {
            let tx0 = c as f32 / cols as f32;
            let tx1 = (c + 1) as f32 / cols as f32;
            let cp1 = (dp1.0 + (dp2.0 - dp1.0) * tx0, dp1.1 + (dp2.1 - dp1.1) * tx0);
            let cp2 = (dp1.0 + (dp2.0 - dp1.0) * tx1, dp1.1 + (dp2.1 - dp1.1) * tx1);
            let cu0 = u0_all + (u1_all - u0_all) * tx0;
            let cu1 = u0_all + (u1_all - u0_all) * tx1;
            push_wall(
                out, cp1, cp2, cy_bot, cy_top, cu0, cu1, cv_top, cv_bot, col, tex_id, light_u8,
            );
        }
    }
}

struct BspBuildCtx<'a, 'b> {
    verts: &'a [(f32, f32)],
    linedefs: &'a [Linedef],
    sidedefs: &'a [Sidedef],
    segs: &'a [Seg],
    ssectors: &'a [Subsector],
    nodes: &'a [Node],
    sectors: &'a [Sector],
    door_sectors: &'a HashMap<usize, DoorSectorInfo>,
    tex_loader: &'a mut TexLoader<'b>,
    tris: &'a mut Vec<Tri>,
    door_tris: &'a mut HashMap<usize, Vec<Tri>>,
    lights: &'a mut Vec<WadLightHint>,
    seed_points: &'a mut Vec<Vec3>,
}

fn emit_bsp_flats(ctx: &mut BspBuildCtx<'_, '_>, child: u16, poly: Vec<(f64, f64)>) {
    if poly.len() < 3 {
        return;
    }
    if (child & SUBSECTOR_BIT) != 0 {
        emit_subsector_flats(ctx, (child & !SUBSECTOR_BIT) as usize, poly);
        return;
    }
    let Some(&node) = ctx.nodes.get(child as usize) else {
        return;
    };
    let (ax, ay) = (node.x as f64, node.y as f64);
    let (dx, dy) = (node.dx as f64, node.dy as f64);

    let right_poly = clip_poly_halfplane(&poly, ax, ay, dx, dy, true);
    let left_poly = clip_poly_halfplane(&poly, ax, ay, dx, dy, false);

    emit_bsp_flats(ctx, node.right_child, right_poly);
    emit_bsp_flats(ctx, node.left_child, left_poly);
}

fn subsector_sector(
    ss: Subsector,
    segs: &[Seg],
    linedefs: &[Linedef],
    sidedefs: &[Sidedef],
) -> Option<usize> {
    let start = ss.first_seg as usize;
    let end = start.saturating_add(ss.num_segs as usize).min(segs.len());
    for seg in &segs[start..end] {
        let ld = linedefs.get(seg.linedef as usize)?;
        let sd_idx = if seg.direction == 0 {
            ld.front
        } else {
            ld.back
        };
        if sd_idx != NO_SIDEDEF
            && let Some(sd) = sidedefs.get(sd_idx as usize)
        {
            return Some(sd.sector as usize);
        }
    }
    None
}

fn emit_subsector_flats(ctx: &mut BspBuildCtx<'_, '_>, ss_idx: usize, mut poly: Vec<(f64, f64)>) {
    let Some(&ss) = ctx.ssectors.get(ss_idx) else {
        return;
    };
    let Some(sec_idx) = subsector_sector(ss, ctx.segs, ctx.linedefs, ctx.sidedefs) else {
        return;
    };
    let Some(&sec) = ctx.sectors.get(sec_idx) else {
        return;
    };

    let start = ss.first_seg as usize;
    let end = start
        .saturating_add(ss.num_segs as usize)
        .min(ctx.segs.len());
    let ss_segs = &ctx.segs[start..end];

    // Clip the node polygon only by one-sided walls (void boundaries), using the parent
    // linedef's unrounded vertices instead of DoomBSP's i16-rounded split seg vertices.
    // Internal boundaries between subsectors are already partitioned watertightly by `NODES`.
    for seg in ss_segs {
        let Some(ld) = ctx.linedefs.get(seg.linedef as usize) else {
            continue;
        };
        if ld.back != NO_SIDEDEF && (ld.back as usize) < ctx.sidedefs.len() {
            continue;
        }
        let (v_start, v_end) = if seg.direction == 0 {
            (ld.v1, ld.v2)
        } else {
            (ld.v2, ld.v1)
        };
        let (Some(&a), Some(&b)) = (
            ctx.verts.get(v_start as usize),
            ctx.verts.get(v_end as usize),
        ) else {
            continue;
        };
        poly = clip_poly_halfplane(
            &poly,
            a.0 as f64,
            a.1 as f64,
            (b.0 - a.0) as f64,
            (b.1 - a.1) as f64,
            true,
        );
        if poly.len() < 3 {
            return;
        }
    }

    // Ensure CCW order in Doom 2D (+X right, +Y north) so fan triangles produce +Y floor normals.
    let area2 = poly_signed_area2(&poly);
    if area2.abs() < 1.0 {
        return;
    }
    if area2 < 0.0 {
        poly.reverse();
    }

    let area = area2.abs() * 0.5;
    let inv_n = 1.0 / (poly.len() as f64);
    let (mut cx, mut cy) = (0.0, 0.0);
    for &(px, py) in &poly {
        cx += px;
        cy += py;
    }
    cx *= inv_n;
    cy *= inv_n;

    if area > 1024.0 && sec.ceil_h - sec.floor_h >= 48 {
        ctx.seed_points.push(
            doom_to_sliver(cx as f32, cy as f32, sec.floor_h as f32) + Vec3::new(0.0, 1.1, 0.0),
        );
    }

    if sec.ceil_h > sec.floor_h {
        let ceil_name = name_str(&sec.ceil_tex);
        let floor_name = name_str(&sec.floor_tex);

        if ceil_name == "F_SKY1" {
            // Open-sky sectors receive baked directional sun + sky hemisphere fill in `sliver_baker`.
        } else if let Some((col, inten)) = emissive_ceil_spec(ceil_name) {
            ctx.lights.push(WadLightHint {
                pos: doom_to_sliver(cx as f32, cy as f32, (sec.ceil_h as f32) - 8.0),
                dir: Vec3::new(0.0, -1.0, 0.0),
                color: col,
                intensity: inten,
                range: 9.5,
                is_spot: true,
                priority: true,
            });
        } else if sec.light >= 176 && area > 6144.0 {
            let t = ((sec.light - 160) as f32 / 95.0).clamp(0.0, 1.0);
            ctx.lights.push(WadLightHint {
                pos: doom_to_sliver(cx as f32, cy as f32, (sec.ceil_h as f32) - 10.0),
                dir: Vec3::new(0.0, -1.0, 0.0),
                color: [0.95, 0.94, 0.90],
                intensity: 0.35 + 0.42 * t,
                range: 9.0,
                is_spot: false,
                priority: false,
            });
        }

        if area > 1024.0 {
            if floor_name.starts_with("NUKAGE") || floor_name.starts_with("SLIME0") {
                ctx.lights.push(WadLightHint {
                    pos: doom_to_sliver(cx as f32, cy as f32, (sec.floor_h as f32) + 14.0),
                    dir: Vec3::new(0.0, 1.0, 0.0),
                    color: [0.24, 1.0, 0.30],
                    intensity: 0.80,
                    range: 7.5,
                    is_spot: false,
                    priority: false,
                });
            } else if floor_name.starts_with("LAVA") || floor_name.starts_with("BLOOD") {
                ctx.lights.push(WadLightHint {
                    pos: doom_to_sliver(cx as f32, cy as f32, (sec.floor_h as f32) + 14.0),
                    dir: Vec3::new(0.0, 1.0, 0.0),
                    color: [1.0, 0.36, 0.16],
                    intensity: 0.85,
                    range: 8.0,
                    is_spot: false,
                    priority: false,
                });
            }
        }
    }

    let sec_light = sec.light.clamp(0, 255) as u8;
    let (floor_tex_id, floor_col, floor_light) = if is_sky(&sec.floor_tex) {
        (SKY_TEX, SKY_FALLBACK_COLOR, 255)
    } else {
        (
            ctx.tex_loader.get_flat(&sec.floor_tex),
            shade_surface(SurfaceKind::Floor, &sec.floor_tex, sec.light),
            sec_light,
        )
    };
    let floor_name_str = name_str(&sec.floor_tex);
    let floor_emissive = floor_name_str.starts_with("NUKAGE")
        || floor_name_str.starts_with("SLIME0")
        || floor_name_str.starts_with("LAVA");
    let floor_start = ctx.tris.len();
    let fy = sec.floor_h as f32;
    let p0_f = doom_to_sliver(poly[0].0 as f32, poly[0].1 as f32, fy);
    let uv0 = [poly[0].0 as f32, -(poly[0].1 as f32)];
    for i in 1..poly.len() - 1 {
        let p1 = doom_to_sliver(poly[i].0 as f32, poly[i].1 as f32, fy);
        let p2 = doom_to_sliver(poly[i + 1].0 as f32, poly[i + 1].1 as f32, fy);
        let uv1 = [poly[i].0 as f32, -(poly[i].1 as f32)];
        let uv2 = [poly[i + 1].0 as f32, -(poly[i + 1].1 as f32)];
        push_if_non_degenerate(
            ctx.tris,
            p0_f,
            p1,
            p2,
            uv0,
            uv1,
            uv2,
            floor_col,
            floor_tex_id,
            floor_light,
        );
    }
    if floor_emissive {
        for t in &mut ctx.tris[floor_start..] {
            t.mat_flags.insert(MaterialFlags::UNLIT);
            t.mat_flags.insert(MaterialFlags::EMISSIVE);
        }
    }

    if sec.ceil_h > sec.floor_h {
        let ceil_emissive = emissive_ceil_spec(name_str(&sec.ceil_tex)).is_some();
        let (ceil_tex_id, ceil_col, ceil_light) = if is_sky(&sec.ceil_tex) {
            (SKY_TEX, SKY_FALLBACK_COLOR, 255)
        } else {
            (
                ctx.tex_loader.get_flat(&sec.ceil_tex),
                shade_surface(SurfaceKind::Ceiling, &sec.ceil_tex, sec.light),
                sec_light,
            )
        };
        let ceil_start = ctx.tris.len();
        let cy = sec.ceil_h as f32;
        let p0_c = doom_to_sliver(poly[0].0 as f32, poly[0].1 as f32, cy);
        for i in 1..poly.len() - 1 {
            let p1 = doom_to_sliver(poly[i + 1].0 as f32, poly[i + 1].1 as f32, cy);
            let p2 = doom_to_sliver(poly[i].0 as f32, poly[i].1 as f32, cy);
            let uv1 = [poly[i + 1].0 as f32, -(poly[i + 1].1 as f32)];
            let uv2 = [poly[i].0 as f32, -(poly[i].1 as f32)];
            push_if_non_degenerate(
                ctx.tris,
                p0_c,
                p1,
                p2,
                uv0,
                uv1,
                uv2,
                ceil_col,
                ceil_tex_id,
                ceil_light,
            );
        }
        if ceil_emissive {
            for t in &mut ctx.tris[ceil_start..] {
                t.mat_flags.insert(MaterialFlags::UNLIT);
                t.mat_flags.insert(MaterialFlags::EMISSIVE);
            }
        }

        if let Some(&dinfo) = ctx.door_sectors.get(&sec_idx) {
            let cap_y = dinfo.floor_h as f32 + 0.25;
            let (cap_tex_id, cap_col, cap_light) = if is_sky(&sec.ceil_tex) {
                (
                    NO_TEX,
                    shade_surface(SurfaceKind::Ceiling, &sec.ceil_tex, sec.light),
                    sec_light,
                )
            } else {
                (ceil_tex_id, ceil_col, ceil_light)
            };
            let p0_d = doom_to_sliver(poly[0].0 as f32, poly[0].1 as f32, cap_y);
            let d_out = ctx.door_tris.entry(sec_idx).or_default();
            for i in 1..poly.len() - 1 {
                let p1 = doom_to_sliver(poly[i + 1].0 as f32, poly[i + 1].1 as f32, cap_y);
                let p2 = doom_to_sliver(poly[i].0 as f32, poly[i].1 as f32, cap_y);
                let uv1 = [poly[i + 1].0 as f32, -(poly[i + 1].1 as f32)];
                let uv2 = [poly[i].0 as f32, -(poly[i].1 as f32)];
                push_if_non_degenerate(
                    d_out, p0_d, p1, p2, uv0, uv1, uv2, cap_col, cap_tex_id, cap_light,
                );
            }
        }
    }
}

/// Sutherland-Hodgman 2D half-plane clip in Doom coordinates.
/// When `keep_right == true`, keeps points on the right side of `(ax, ay) + t*(dx, dy)`.
fn clip_poly_halfplane(
    poly: &[(f64, f64)],
    ax: f64,
    ay: f64,
    dx: f64,
    dy: f64,
    keep_right: bool,
) -> Vec<(f64, f64)> {
    let len = (dx * dx + dy * dy).sqrt();
    if poly.len() < 3 || len < 1e-9 {
        return poly.to_vec();
    }
    let inv_len = 1.0 / len;
    let sign = if keep_right { -1.0 } else { 1.0 };
    let dist = |p: (f64, f64)| -> f64 {
        let cross = dx * (p.1 - ay) - dy * (p.0 - ax);
        sign * cross * inv_len
    };

    const EPS: f64 = 1e-3;
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut prev = *poly.last().unwrap();
    let mut d_prev = dist(prev);

    for &curr in poly {
        let d_curr = dist(curr);
        let prev_in = d_prev >= -EPS;
        let curr_in = d_curr >= -EPS;

        if prev_in != curr_in {
            let denom = d_prev - d_curr;
            if denom.abs() > 1e-12 {
                let t = (d_prev / denom).clamp(0.0, 1.0);
                let inter = (
                    prev.0 + (curr.0 - prev.0) * t,
                    prev.1 + (curr.1 - prev.1) * t,
                );
                push_dedup(&mut out, inter);
            }
        }
        if curr_in {
            push_dedup(&mut out, curr);
        }
        prev = curr;
        d_prev = d_curr;
    }

    if out.len() >= 2 {
        let first = out[0];
        let last = *out.last().unwrap();
        if (first.0 - last.0).hypot(first.1 - last.1) < 1e-2 {
            out.pop();
        }
    }
    out
}

fn push_dedup(out: &mut Vec<(f64, f64)>, p: (f64, f64)) {
    if let Some(&last) = out.last()
        && (p.0 - last.0).hypot(p.1 - last.1) < 1e-2
    {
        return;
    }
    out.push(p);
}

fn poly_signed_area2(poly: &[(f64, f64)]) -> f64 {
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a.0 * b.1 - b.0 * a.1;
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn find_floor_height(
    px: f64,
    py: f64,
    nodes: &[Node],
    ssectors: &[Subsector],
    segs: &[Seg],
    linedefs: &[Linedef],
    sidedefs: &[Sidedef],
    sectors: &[Sector],
) -> f32 {
    let ss_idx = if let Some(root) = nodes.len().checked_sub(1) {
        let mut child = root as u16;
        let mut guard = 0usize;
        while (child & SUBSECTOR_BIT) == 0 && guard < nodes.len() + 1 {
            guard += 1;
            let Some(&n) = nodes.get(child as usize) else {
                return sectors[0].floor_h as f32;
            };
            let cross = (n.dx as f64) * (py - n.y as f64) - (n.dy as f64) * (px - n.x as f64);
            child = if cross <= 0.0 {
                n.right_child
            } else {
                n.left_child
            };
        }
        (child & !SUBSECTOR_BIT) as usize
    } else {
        0
    };

    ssectors
        .get(ss_idx)
        .and_then(|&ss| subsector_sector(ss, segs, linedefs, sidedefs))
        .and_then(|sec_idx| sectors.get(sec_idx))
        .map(|s| s.floor_h as f32)
        .unwrap_or(sectors[0].floor_h as f32)
}

#[allow(clippy::too_many_arguments)]
fn push_wall(
    out: &mut Vec<Tri>,
    p1: (f32, f32),
    p2: (f32, f32),
    y_bot: f32,
    y_top: f32,
    u0: f32,
    u1: f32,
    v_top: f32,
    v_bot: f32,
    color: [u8; 3],
    tex_id: u16,
    light: u8,
) {
    if y_top <= y_bot {
        return;
    }
    let a = doom_to_sliver(p1.0, p1.1, y_bot);
    let b = doom_to_sliver(p2.0, p2.1, y_bot);
    let c = doom_to_sliver(p2.0, p2.1, y_top);
    let d = doom_to_sliver(p1.0, p1.1, y_top);
    push_if_non_degenerate(
        out,
        a,
        b,
        c,
        [u0, v_bot],
        [u1, v_bot],
        [u1, v_top],
        color,
        tex_id,
        light,
    );
    push_if_non_degenerate(
        out,
        a,
        c,
        d,
        [u0, v_bot],
        [u1, v_top],
        [u0, v_top],
        color,
        tex_id,
        light,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_if_non_degenerate(
    out: &mut Vec<Tri>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    color: [u8; 3],
    tex_id: u16,
    light: u8,
) {
    let area2 = (p1 - p0).cross(p2 - p0).len();
    if area2 > 1e-6 {
        out.push(Tri::new_textured(
            p0, p1, p2, uv0, uv1, uv2, color, tex_id, light,
        ));
    }
}

#[derive(Clone, Copy)]
enum SurfaceKind {
    Floor,
    Ceiling,
    Wall,
    Trim,
}

fn shade_surface(kind: SurfaceKind, tex: &[u8; 8], light: i16) -> [u8; 3] {
    let name = name_str(tex);
    let base: [i32; 3] = if name.starts_with("NUKAGE") || name.starts_with("SLIME0") {
        [72, 148, 76]
    } else if name.starts_with("LAVA") || name.starts_with("BLOOD") {
        [168, 76, 56]
    } else if name.starts_with("FWATER") {
        [68, 108, 156]
    } else {
        match kind {
            SurfaceKind::Floor => [118, 114, 108],
            SurfaceKind::Ceiling => [88, 92, 98],
            SurfaceKind::Wall => [146, 142, 134],
            SurfaceKind::Trim => [130, 116, 102],
        }
    };

    // Small deterministic tint from the texture name so architectural materials stay distinct.
    let mut h: u32 = 2_166_136_261;
    for &b in tex {
        h ^= b as u32;
        h = h.wrapping_mul(16_777_619);
    }
    let dr = ((h & 0x1F) as i32) - 16;
    let dg = (((h >> 5) & 0x1F) as i32) - 16;
    let db = (((h >> 10) & 0x1F) as i32) - 16;

    let light_norm = (light.clamp(0, 255) as f32) / 255.0;
    let scale = 0.25 + 0.75 * light_norm;

    let ch = |v: i32| -> u8 {
        ((v.clamp(24, 240) as f32) * scale)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    [ch(base[0] + dr), ch(base[1] + dg), ch(base[2] + db)]
}

fn thing_light_spec(kind: i16) -> Option<([f32; 3], f32, f32, f32)> {
    match kind {
        2028 => Some(([1.0, 0.94, 0.80], 0.95, 9.5, 40.0)), // Floor lamp
        85 | 86 => Some(([0.84, 0.93, 1.0], 0.90, 9.0, 44.0)), // Techno lamps
        34 | 35 => Some(([1.0, 0.78, 0.45], 0.65, 6.5, 24.0)), // Candles / candelabra
        44 | 55 => Some(([0.35, 0.65, 1.0], 0.85, 8.5, 42.0)), // Blue torches
        45 | 56 => Some(([0.35, 1.0, 0.45], 0.85, 8.5, 42.0)), // Green torches
        46 | 57 => Some(([1.0, 0.40, 0.25], 0.85, 8.5, 42.0)), // Red torches
        _ => None,
    }
}

fn emissive_ceil_spec(name: &str) -> Option<([f32; 3], f32)> {
    if name.starts_with("TLITE6_") || name == "FLAT2" || name == "FLAT17" {
        Some(([1.0, 0.95, 0.86], 0.95))
    } else if matches!(name, "CEIL1_2" | "CEIL1_3" | "CEIL3_4" | "CEIL3_6") {
        Some(([0.98, 0.94, 0.84], 0.85))
    } else if name == "GRNLITE1" {
        Some(([0.52, 1.0, 0.58], 0.90))
    } else {
        None
    }
}

fn dedup_wad_lights(lights: &mut Vec<WadLightHint>, min_dist: f32) {
    let min_sq = min_dist * min_dist;
    let mut kept: Vec<WadLightHint> = Vec::with_capacity(lights.len());
    // Keep priority lights first, then non-priority fills if far enough from existing lights.
    for &pass_priority in &[true, false] {
        for &l in lights.iter().filter(|l| l.priority == pass_priority) {
            let threshold_sq = if l.priority { min_sq * 0.25 } else { min_sq };
            let too_close = kept.iter().any(|k| {
                let d = k.pos - l.pos;
                d.dot(d) < threshold_sq
            });
            if !too_close {
                kept.push(l);
            }
        }
    }
    *lights = kept;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_name(buf: &mut Vec<u8>, s: &str) {
        let mut raw = [0u8; 8];
        for (dst, &src) in raw.iter_mut().zip(s.as_bytes()) {
            *dst = src;
        }
        buf.extend_from_slice(&raw);
    }

    fn build_wad(lumps: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"IWAD");
        out.extend_from_slice(&(lumps.len() as i32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes()); // patched later

        let mut dir = Vec::new();
        for (name, data) in lumps {
            let pos = out.len() as i32;
            out.extend_from_slice(data);
            dir.extend_from_slice(&pos.to_le_bytes());
            dir.extend_from_slice(&(data.len() as i32).to_le_bytes());
            push_name(&mut dir, name);
        }
        let dir_off = out.len() as i32;
        out[8..12].copy_from_slice(&dir_off.to_le_bytes());
        out.extend_from_slice(&dir);
        out
    }

    fn synthetic_box_lumps(ceil_tex: &str) -> Vec<(&'static str, Vec<u8>)> {
        let mut things = Vec::new();
        for v in [0i16, 0, 90, 1, 7] {
            things.extend_from_slice(&v.to_le_bytes());
        }

        let mut verts = Vec::new();
        for (x, y) in [(-128i16, -128i16), (-128, 128), (128, 128), (128, -128)] {
            verts.extend_from_slice(&x.to_le_bytes());
            verts.extend_from_slice(&y.to_le_bytes());
        }

        let mut linedefs = Vec::new();
        for i in 0..4u16 {
            let next = (i + 1) % 4;
            for v in [i, next, 1u16, 0, 0, 0, NO_SIDEDEF] {
                linedefs.extend_from_slice(&v.to_le_bytes());
            }
        }

        let mut sidedefs = Vec::new();
        sidedefs.extend_from_slice(&0i16.to_le_bytes());
        sidedefs.extend_from_slice(&0i16.to_le_bytes());
        push_name(&mut sidedefs, "-");
        push_name(&mut sidedefs, "-");
        push_name(&mut sidedefs, "STARTAN3");
        sidedefs.extend_from_slice(&0u16.to_le_bytes());

        let mut segs = Vec::new();
        for i in 0..4u16 {
            let next = (i + 1) % 4;
            for v in [i, next, 0, i, 0, 0] {
                segs.extend_from_slice(&v.to_le_bytes());
            }
        }

        let mut ssectors = Vec::new();
        ssectors.extend_from_slice(&4u16.to_le_bytes());
        ssectors.extend_from_slice(&0u16.to_le_bytes());

        let mut sectors = Vec::new();
        sectors.extend_from_slice(&0i16.to_le_bytes());
        sectors.extend_from_slice(&128i16.to_le_bytes());
        push_name(&mut sectors, "FLOOR4_8");
        push_name(&mut sectors, ceil_tex);
        sectors.extend_from_slice(&192i16.to_le_bytes());
        sectors.extend_from_slice(&0i16.to_le_bytes());
        sectors.extend_from_slice(&0i16.to_le_bytes());

        vec![
            ("E1M1", Vec::new()),
            ("THINGS", things),
            ("LINEDEFS", linedefs),
            ("SIDEDEFS", sidedefs),
            ("VERTEXES", verts),
            ("SEGS", segs),
            ("SSECTORS", ssectors),
            ("NODES", Vec::new()),
            ("SECTORS", sectors),
        ]
    }

    #[test]
    fn loads_synthetic_room_with_inward_normals_and_spawn() {
        let wad = build_wad(&synthetic_box_lumps("CEIL3_5"));
        let map = load_wad_map_bytes(&wad, None).expect("synthetic WAD should parse");
        assert_eq!(map.name, "E1M1");
        assert_eq!(map.tris.len(), 12);
        assert!(map.spawn_pos.len() < 1e-4);
        assert!(map.spawn_yaw.abs() < 1e-4);

        let floor_tris = map.tris.iter().filter(|t| t.normal().y > 0.99).count();
        let ceil_tris = map.tris.iter().filter(|t| t.normal().y < -0.99).count();
        let wall_tris = map
            .tris
            .iter()
            .filter(|t| t.normal().y.abs() < 0.01)
            .count();
        assert_eq!(floor_tris, 2);
        assert_eq!(ceil_tris, 2);
        assert_eq!(wall_tris, 8);
    }

    #[test]
    fn sky_ceiling_emits_sky_tagged_triangles() {
        let wad = build_wad(&synthetic_box_lumps("F_SKY1"));
        let map = load_wad_map_bytes(&wad, Some("e1m1")).expect("sky WAD should parse");
        let ceil_tris: Vec<_> = map.tris.iter().filter(|t| t.normal().y < -0.99).collect();
        assert_eq!(ceil_tris.len(), 2);
        assert!(ceil_tris.iter().all(|t| t.tex_id == SKY_TEX));
        assert_eq!(map.tris.len(), 12);
    }

    #[test]
    fn sky_texture_name_matches_doom_episodes_and_doom2() {
        assert_eq!(name_str(&sky_texture_name("E1M1")), "SKY1");
        assert_eq!(name_str(&sky_texture_name("E2M2")), "SKY2");
        assert_eq!(name_str(&sky_texture_name("E3M6")), "SKY3");
        assert_eq!(name_str(&sky_texture_name("E4M1")), "SKY4");
        assert_eq!(name_str(&sky_texture_name("MAP01")), "SKY1");
        assert_eq!(name_str(&sky_texture_name("MAP15")), "SKY2");
        assert_eq!(name_str(&sky_texture_name("MAP30")), "SKY3");
    }

    #[test]
    fn decodes_palette_and_flat_texture() {
        let mut lumps = synthetic_box_lumps("F_SKY1");
        let mut playpal = vec![0u8; 768];
        // Palette index 42 -> (10, 200, 30)
        playpal[42 * 3] = 10;
        playpal[42 * 3 + 1] = 200;
        playpal[42 * 3 + 2] = 30;
        lumps.push(("PLAYPAL", playpal));
        lumps.push(("F_START", Vec::new()));
        lumps.push(("FLOOR4_8", vec![42u8; 4096]));
        lumps.push(("F_END", Vec::new()));

        let wad = build_wad(&lumps);
        let map = load_wad_map_bytes(&wad, None).expect("textured synthetic WAD should parse");
        assert_eq!(map.textures.len(), 1);
        assert_eq!(map.textures[0].width, 64);
        assert_eq!(map.textures[0].height, 64);
        assert_eq!(map.textures[0].pixels[0], 0x000A_C81E);
        assert!(
            map.tris
                .iter()
                .any(|t| t.normal().y > 0.99 && t.tex_id == 0)
        );
    }

    #[test]
    fn rejects_invalid_header() {
        let err = load_wad_map_bytes(b"NOPE00000000", None).unwrap_err();
        assert!(err.contains("Invalid WAD header"));
    }

    #[test]
    fn rounded_two_sided_seg_does_not_open_floor_wedge() {
        let mut things = Vec::new();
        for v in [0i16, 0, 90, 1, 7] {
            things.extend_from_slice(&v.to_le_bytes());
        }

        // 256x256 room plus vertex 4 rounded off the diagonal (-128,-128)->(128,128).
        let mut verts = Vec::new();
        for (x, y) in [
            (-128i16, -128i16),
            (-128, 128),
            (128, 128),
            (128, -128),
            (0, -2),
        ] {
            verts.extend_from_slice(&x.to_le_bytes());
            verts.extend_from_slice(&y.to_le_bytes());
        }

        let mut linedefs = Vec::new();
        for i in 0..4u16 {
            let next = (i + 1) % 4;
            for v in [i, next, 1u16, 0, 0, 0, NO_SIDEDEF] {
                linedefs.extend_from_slice(&v.to_le_bytes());
            }
        }
        // Linedef 4: internal two-sided diagonal 0 -> 2.
        for v in [0u16, 2, 4, 0, 0, 0, 0] {
            linedefs.extend_from_slice(&v.to_le_bytes());
        }

        let mut sidedefs = Vec::new();
        sidedefs.extend_from_slice(&0i16.to_le_bytes());
        sidedefs.extend_from_slice(&0i16.to_le_bytes());
        push_name(&mut sidedefs, "-");
        push_name(&mut sidedefs, "-");
        push_name(&mut sidedefs, "STARTAN3");
        sidedefs.extend_from_slice(&0u16.to_le_bytes());

        // Subsector 0 (right of diagonal): walls 2, 3 + rounded two-sided seg 0->4.
        // Subsector 1 (left of diagonal): walls 0, 1 + rounded two-sided seg 2->4.
        let mut segs = Vec::new();
        for &(v1, v2, ld, dir) in &[
            (2u16, 3u16, 2u16, 0u16),
            (3, 0, 3, 0),
            (0, 4, 4, 0),
            (0, 1, 0, 0),
            (1, 2, 1, 0),
            (2, 4, 4, 1),
        ] {
            for v in [v1, v2, 0, ld, dir, 0] {
                segs.extend_from_slice(&v.to_le_bytes());
            }
        }

        let mut ssectors = Vec::new();
        for &(count, first) in &[(3u16, 0u16), (3, 3)] {
            ssectors.extend_from_slice(&count.to_le_bytes());
            ssectors.extend_from_slice(&first.to_le_bytes());
        }

        let mut nodes = Vec::new();
        for v in [-128i16, -128, 256, 256] {
            nodes.extend_from_slice(&v.to_le_bytes());
        }
        nodes.extend_from_slice(&[0u8; 16]); // bboxes unused
        nodes.extend_from_slice(&(SUBSECTOR_BIT).to_le_bytes());
        nodes.extend_from_slice(&(SUBSECTOR_BIT | 1).to_le_bytes());

        let mut sectors = Vec::new();
        sectors.extend_from_slice(&0i16.to_le_bytes());
        sectors.extend_from_slice(&128i16.to_le_bytes());
        push_name(&mut sectors, "FLOOR4_8");
        push_name(&mut sectors, "F_SKY1");
        sectors.extend_from_slice(&192i16.to_le_bytes());
        sectors.extend_from_slice(&0i16.to_le_bytes());
        sectors.extend_from_slice(&0i16.to_le_bytes());

        let wad = build_wad(&[
            ("E1M1", Vec::new()),
            ("THINGS", things),
            ("LINEDEFS", linedefs),
            ("SIDEDEFS", sidedefs),
            ("VERTEXES", verts),
            ("SEGS", segs),
            ("SSECTORS", ssectors),
            ("NODES", nodes),
            ("SECTORS", sectors),
        ]);
        let map = load_wad_map_bytes(&wad, None).expect("split WAD should parse");
        let floor_area: f32 = map
            .tris
            .iter()
            .filter(|t| t.normal().y > 0.99)
            .map(|t| 0.5 * (t.p1 - t.p0).cross(t.p2 - t.p0).len())
            .sum();
        let expected = (256.0 * DOOM_SCALE) * (256.0 * DOOM_SCALE);
        assert!(
            (floor_area - expected).abs() < 1e-3,
            "floor area {floor_area} != expected {expected}"
        );
    }

    #[test]
    fn extracts_manual_door_sector_as_dynamic_entity() {
        let mut things = Vec::new();
        for v in [-64i16, 0, 0, 1, 7] {
            things.extend_from_slice(&v.to_le_bytes());
        }

        let mut verts = Vec::new();
        for (x, y) in [
            (-128i16, -64i16),
            (-128, 64),
            (-16, -64),
            (-16, 64),
            (16, -64),
            (16, 64),
            (128, -64),
            (128, 64),
        ] {
            verts.extend_from_slice(&x.to_le_bytes());
            verts.extend_from_slice(&y.to_le_bytes());
        }

        // Two rooms (sectors 0 and 2, ceil 128) joined by closed door sector 1 (ceil 0).
        let mut linedefs = Vec::new();
        for &(v1, v2, flags, special, front, back) in &[
            (0u16, 1u16, 1u16, 0u16, 0u16, NO_SIDEDEF),
            (1, 3, 1, 0, 0, NO_SIDEDEF),
            (2, 0, 1, 0, 0, NO_SIDEDEF),
            (3, 2, 4, 1, 0, 1), // west door face (DR)
            (3, 5, 1, 0, 1, NO_SIDEDEF),
            (4, 2, 1, 0, 1, NO_SIDEDEF),
            (4, 5, 4, 1, 2, 1), // east door face (DR)
            (5, 7, 1, 0, 2, NO_SIDEDEF),
            (7, 6, 1, 0, 2, NO_SIDEDEF),
            (6, 4, 1, 0, 2, NO_SIDEDEF),
        ] {
            for v in [v1, v2, flags, special, 0u16, front, back] {
                linedefs.extend_from_slice(&v.to_le_bytes());
            }
        }

        let mut sidedefs = Vec::new();
        for &(upper, mid, sec) in &[
            ("BIGDOOR2", "STARTAN3", 0u16),
            ("-", "DOORTRAK", 1u16),
            ("BIGDOOR2", "STARTAN3", 2u16),
        ] {
            sidedefs.extend_from_slice(&0i16.to_le_bytes());
            sidedefs.extend_from_slice(&0i16.to_le_bytes());
            push_name(&mut sidedefs, upper);
            push_name(&mut sidedefs, "-");
            push_name(&mut sidedefs, mid);
            sidedefs.extend_from_slice(&sec.to_le_bytes());
        }

        let mut segs = Vec::new();
        for &(v1, v2, ld) in &[
            (0u16, 1u16, 0u16),
            (1, 3, 1),
            (2, 0, 2),
            (3, 5, 4),
            (4, 2, 5),
            (5, 7, 7),
            (7, 6, 8),
            (6, 4, 9),
        ] {
            for v in [v1, v2, 0, ld, 0, 0] {
                segs.extend_from_slice(&v.to_le_bytes());
            }
        }

        let mut ssectors = Vec::new();
        for &(count, first) in &[(3u16, 0u16), (2, 3), (3, 5)] {
            ssectors.extend_from_slice(&count.to_le_bytes());
            ssectors.extend_from_slice(&first.to_le_bytes());
        }

        let mut nodes = Vec::new();
        // Node 0: x = 16 (+Y), right = east room (ss2), left = door (ss1).
        for v in [16i16, -64, 0, 128] {
            nodes.extend_from_slice(&v.to_le_bytes());
        }
        nodes.extend_from_slice(&[0u8; 16]);
        nodes.extend_from_slice(&(SUBSECTOR_BIT | 2).to_le_bytes());
        nodes.extend_from_slice(&(SUBSECTOR_BIT | 1).to_le_bytes());
        // Node 1 (root): x = -16 (-Y), right = west room (ss0), left = Node 0.
        for v in [-16i16, 64, 0, -128] {
            nodes.extend_from_slice(&v.to_le_bytes());
        }
        nodes.extend_from_slice(&[0u8; 16]);
        nodes.extend_from_slice(&(SUBSECTOR_BIT).to_le_bytes());
        nodes.extend_from_slice(&0u16.to_le_bytes());

        let mut sectors = Vec::new();
        for &(fl, cl) in &[(0i16, 128i16), (0, 0), (0, 128)] {
            sectors.extend_from_slice(&fl.to_le_bytes());
            sectors.extend_from_slice(&cl.to_le_bytes());
            push_name(&mut sectors, "FLOOR4_8");
            push_name(&mut sectors, "FLAT20");
            sectors.extend_from_slice(&192i16.to_le_bytes());
            sectors.extend_from_slice(&0i16.to_le_bytes());
            sectors.extend_from_slice(&0i16.to_le_bytes());
        }

        let wad = build_wad(&[
            ("E1M1", Vec::new()),
            ("THINGS", things),
            ("LINEDEFS", linedefs),
            ("SIDEDEFS", sidedefs),
            ("VERTEXES", verts),
            ("SEGS", segs),
            ("SSECTORS", ssectors),
            ("NODES", nodes),
            ("SECTORS", sectors),
        ]);
        let map = load_wad_map_bytes(&wad, None).expect("door WAD should parse");
        assert_eq!(map.doors.len(), 1);
        let door = &map.doors[0];
        assert_eq!(
            door.tris.len(),
            6 * 6 * 2 * 2 + 2,
            "subdivided 6x6 front/back faces + 2 bottom cap tris"
        );
        assert!(door.tris.iter().any(|t| t.normal().x < -0.99));
        assert!(door.tris.iter().any(|t| t.normal().x > 0.99));
        assert!(door.tris.iter().any(|t| t.normal().y < -0.99));
        assert!((door.open_pos.y - door.closed_pos.y - 124.0 * DOOM_Y_SCALE).abs() < 1e-3);
    }
}
