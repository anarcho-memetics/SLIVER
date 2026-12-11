//! Extended Wavefront `.obj` + `.mtl` + `.slvmap` loader for 3D maps and props (Phase 4.3A).

use crate::scene::{
    Material, MaterialFlags, NO_TEX, SKY_TEX, Skybox3D, Texture, Tri, encode_scroll_speed,
};
use crate::wad::WadLightHint;
use sliver_math::Vec3;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Parsed 3D scene from a Wavefront `.obj`, its `.mtl` material libraries, and optional `.slvmap`.
#[derive(Debug)]
pub struct ObjMap {
    pub name: String,
    pub tris: Vec<Tri>,
    pub textures: Vec<Texture>,
    pub materials: Vec<Material>,
    pub sky_tex_id: Option<u16>,
    pub skybox: Option<Skybox3D>,
    pub spawn_pos: Vec3,
    pub spawn_yaw: f32,
    pub default_fog_end: f32,
    pub lights: Vec<WadLightHint>,
    pub seed_points: Vec<Vec3>,
}

struct SkyboxSpec {
    target: String,
    origin: Vec3,
    parallax: f32,
    yaw_speed: f32,
}

#[derive(Default)]
struct SidecarMeta {
    scale: Option<f32>,
    z_up: bool,
    fog_end: Option<f32>,
    spawn: Option<(Vec3, f32)>,
    sky_path: Option<String>,
    skybox: Option<SkyboxSpec>,
    lights: Vec<WadLightHint>,
    seeds: Vec<Vec3>,
    scrolls: Vec<(String, [f32; 2])>,
}

#[derive(Clone, Debug)]
struct RawMtl {
    name: String,
    diffuse: [u8; 3],
    emissive: [f32; 3],
    opacity: f32,
    map_kd: Option<String>,
    flags: MaterialFlags,
    scroll_speed: [f32; 2],
}

impl RawMtl {
    fn new(name: String) -> Self {
        let mut flags = MaterialFlags::NONE;
        let mut scroll_speed = [0.0, 0.0];
        let lower = name.to_ascii_lowercase();
        if lower.contains("unlit") {
            flags.insert(MaterialFlags::UNLIT);
        }
        if lower.contains("2sided") || lower.contains("twosided") || lower.contains("double") {
            flags.insert(MaterialFlags::TWO_SIDED);
        }
        if lower.contains("masked")
            || lower.contains("cutout")
            || lower.contains("grate")
            || lower.contains("fence")
        {
            flags.insert(MaterialFlags::MASKED);
        }
        if lower.contains("additive") || lower.contains("_add") {
            flags.insert(MaterialFlags::ADDITIVE);
        }
        if lower.contains("translucent") || lower.contains("glass") || lower.contains("water") {
            flags.insert(MaterialFlags::TRANSLUCENT);
        }
        if lower.contains("scroll") {
            flags.insert(MaterialFlags::SCROLL_UV);
            scroll_speed = [0.25, 0.0];
        }
        if lower.contains("emissive") || lower.contains("glow") {
            flags.insert(MaterialFlags::EMISSIVE);
            flags.insert(MaterialFlags::UNLIT);
        }
        Self {
            name,
            diffuse: [204, 204, 204],
            emissive: [0.0; 3],
            opacity: 1.0,
            map_kd: None,
            flags,
            scroll_speed,
        }
    }

    fn is_sky_name(&self) -> bool {
        let lower = self.name.to_ascii_lowercase();
        lower == "sky" || lower == "f_sky1" || lower.contains("skybox") || lower.starts_with("sky_")
    }
}

struct ImageCache {
    by_path: HashMap<PathBuf, (u16, bool, bool)>,
    textures: Vec<Texture>,
}

impl ImageCache {
    fn new() -> Self {
        Self {
            by_path: HashMap::new(),
            textures: Vec::new(),
        }
    }

    /// Loads an image file into `textures`, returning `(tex_id, has_cutout, has_semi_alpha)`.
    fn load(&mut self, base_dir: &Path, rel_path: &str) -> Option<(u16, bool, bool)> {
        let normalized = rel_path.trim().replace('\\', "/");
        if normalized.is_empty() {
            return None;
        }
        let full_path = base_dir.join(&normalized);
        if let Some(&cached) = self.by_path.get(&full_path) {
            return Some(cached);
        }
        if self.textures.len() >= SKY_TEX as usize {
            return None;
        }
        let img = match image::open(&full_path) {
            Ok(i) => i,
            Err(e) => {
                eprintln!(
                    "Warning: could not load texture '{}': {e}",
                    full_path.display()
                );
                return None;
            }
        };
        let rgba = img.to_rgba8();
        let w = rgba.width() as usize;
        let h = rgba.height() as usize;
        if w == 0 || h == 0 {
            return None;
        }
        let mut has_cutout = false;
        let mut has_semi_alpha = false;
        for px in rgba.pixels() {
            let a = px[3];
            if a < 128 {
                has_cutout = true;
            }
            if a > 15 && a < 240 {
                has_semi_alpha = true;
            }
        }
        let has_alpha = has_cutout || has_semi_alpha;
        let mut pixels = Vec::with_capacity(w * h);
        for px in rgba.pixels() {
            let rgb = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
            if has_alpha {
                pixels.push((u32::from(px[3]) << 24) | rgb);
            } else {
                pixels.push(rgb);
            }
        }
        let id = self.textures.len() as u16;
        let tex = if has_alpha {
            Texture::new_with_alpha(w, h, pixels)
        } else {
            Texture::new(w, h, pixels)
        };
        self.textures.push(tex);
        let entry = (id, has_cutout, has_semi_alpha);
        self.by_path.insert(full_path, entry);
        Some(entry)
    }
}

/// Loads a Wavefront `.obj` map along with referenced `.mtl` libraries, textures, and optional `.slvmap`.
pub fn load_obj_map(path: &Path) -> Result<ObjMap, String> {
    load_obj_map_inner(path, true)
}

fn load_obj_map_inner(path: &Path, allow_skybox: bool) -> Result<ObjMap, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Failed to read {:?}: {e}", path))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("scene.obj")
        .to_string();

    let sidecar_path = path.with_extension("slvmap");
    let sidecar = if sidecar_path.is_file() {
        let s_text = fs::read_to_string(&sidecar_path)
            .map_err(|e| format!("Failed to read {:?}: {e}", sidecar_path))?;
        parse_slvmap(&s_text)
    } else {
        SidecarMeta::default()
    };

    let mut img_cache = ImageCache::new();
    let sky_tex_id = sidecar
        .sky_path
        .as_deref()
        .and_then(|p| img_cache.load(base_dir, p))
        .map(|(id, _, _)| id);

    // Collect `mtllib` references first so materials resolve regardless of line order.
    let mut raw_mtls: HashMap<String, RawMtl> = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("mtllib ") {
            let mtl_rel = rest.trim().replace('\\', "/");
            let mtl_path = base_dir.join(mtl_rel);
            match fs::read_to_string(&mtl_path) {
                Ok(mtl_text) => {
                    for mtl in parse_mtl_str(&mtl_text) {
                        raw_mtls.insert(mtl.name.clone(), mtl);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "Warning: could not read mtllib '{}': {e}",
                        mtl_path.display()
                    );
                }
            }
        }
    }

    let mut materials = vec![Material::default()];
    let mut mat_lookup: HashMap<String, usize> = HashMap::new();
    let mut raw_names: Vec<String> = raw_mtls.keys().cloned().collect();
    raw_names.sort();
    for mname in raw_names {
        let raw = &raw_mtls[&mname];
        let mut flags = raw.flags;
        let mut scroll_speed = raw.scroll_speed;
        let tex_id = if raw.is_sky_name() {
            SKY_TEX
        } else if let Some(ref map_kd) = raw.map_kd {
            match img_cache.load(base_dir, map_kd) {
                Some((id, has_cutout, has_semi_alpha)) => {
                    if !flags.contains(MaterialFlags::ADDITIVE) {
                        if has_semi_alpha && !flags.contains(MaterialFlags::MASKED) {
                            flags.insert(MaterialFlags::TRANSLUCENT);
                        } else if has_cutout && !flags.contains(MaterialFlags::TRANSLUCENT) {
                            flags.insert(MaterialFlags::MASKED);
                        }
                    }
                    id
                }
                None => NO_TEX,
            }
        } else {
            NO_TEX
        };
        if raw.opacity < 0.99
            && !flags.contains(MaterialFlags::MASKED)
            && !flags.contains(MaterialFlags::ADDITIVE)
        {
            flags.insert(MaterialFlags::TRANSLUCENT);
        }
        let lower_m = mname.to_ascii_lowercase();
        for (pat, spd) in &sidecar.scrolls {
            if pat == "*" || lower_m.contains(pat.as_str()) {
                flags.insert(MaterialFlags::SCROLL_UV);
                scroll_speed = *spd;
            }
        }
        let idx = materials.len();
        materials.push(Material {
            name: raw.name.clone(),
            diffuse: raw.diffuse,
            emissive: raw.emissive,
            opacity: raw.opacity,
            tex_id,
            flags,
            scroll_speed,
        });
        mat_lookup.insert(mname, idx);
    }

    let skybox = if allow_skybox {
        sidecar.skybox.as_ref().and_then(|spec| {
            let lower = spec.target.to_ascii_lowercase();
            if lower == "builtin" || lower == "dusk" {
                let mut sb = Skybox3D::procedural_dusk();
                sb.origin = spec.origin;
                sb.parallax = spec.parallax;
                sb.yaw_speed = spec.yaw_speed;
                Some(sb)
            } else {
                let sb_path = base_dir.join(spec.target.replace('\\', "/"));
                match load_obj_map_inner(&sb_path, false) {
                    Ok(sb_map) => Some(Skybox3D {
                        tris: sb_map.tris,
                        textures: sb_map.textures,
                        origin: spec.origin,
                        parallax: spec.parallax,
                        yaw_speed: spec.yaw_speed,
                    }),
                    Err(e) => {
                        eprintln!(
                            "Warning: could not load 3D skybox '{}': {e}",
                            sb_path.display()
                        );
                        None
                    }
                }
            }
        })
    } else {
        None
    };

    let mut map = build_obj_map(
        name,
        &text,
        materials,
        &mat_lookup,
        img_cache.textures,
        sky_tex_id,
        skybox,
        sidecar,
    )?;
    crate::scene::make_textures_pow2(&mut map.textures, &mut map.tris);
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
fn build_obj_map(
    name: String,
    obj_text: &str,
    materials: Vec<Material>,
    mat_lookup: &HashMap<String, usize>,
    textures: Vec<Texture>,
    sky_tex_id: Option<u16>,
    skybox: Option<Skybox3D>,
    sidecar: SidecarMeta,
) -> Result<ObjMap, String> {
    let scale = sidecar.scale.unwrap_or(1.0).max(1e-4);
    let z_up = sidecar.z_up;
    let mut verts: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut tris: Vec<Tri> = Vec::new();
    let mut emissive_lights: Vec<WadLightHint> = Vec::new();
    let mut active_mat = 0usize;

    for line in obj_text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("v ") {
            let mut nums = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok());
            if let (Some(x), Some(y), Some(z)) = (nums.next(), nums.next(), nums.next()) {
                let v = if z_up {
                    Vec3::new(x * scale, z * scale, -y * scale)
                } else {
                    Vec3::new(x * scale, y * scale, z * scale)
                };
                verts.push(v);
            }
        } else if let Some(rest) = line.strip_prefix("vt ") {
            let mut nums = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok());
            if let (Some(u), Some(v)) = (nums.next(), nums.next()) {
                uvs.push([u, v]);
            }
        } else if let Some(rest) = line.strip_prefix("usemtl ") {
            let mname = rest.trim();
            active_mat = mat_lookup.get(mname).copied().unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("f ") {
            let mut corners: Vec<(usize, Option<usize>)> = Vec::new();
            for tok in rest.split_whitespace() {
                let mut parts = tok.split('/');
                let Some(v_tok) = parts.next() else {
                    continue;
                };
                let Ok(raw_v) = v_tok.parse::<isize>() else {
                    continue;
                };
                let Some(vi) = resolve_obj_index(raw_v, verts.len()) else {
                    continue;
                };
                let vti = parts
                    .next()
                    .filter(|s| !s.is_empty())
                    .and_then(|s| s.parse::<isize>().ok())
                    .and_then(|raw_vt| resolve_obj_index(raw_vt, uvs.len()));
                corners.push((vi, vti));
            }
            if corners.len() < 3 {
                continue;
            }
            let mat = &materials[active_mat];
            let tex_dims = if mat.tex_id != NO_TEX
                && mat.tex_id != SKY_TEX
                && usize::from(mat.tex_id) < textures.len()
            {
                let t = &textures[usize::from(mat.tex_id)];
                Some((t.width as f32, t.height as f32))
            } else {
                None
            };
            let is_emissive = mat.emissive[0].max(mat.emissive[1]).max(mat.emissive[2]) > 0.05
                || mat.flags.contains(MaterialFlags::EMISSIVE);
            let mut tri_flags = mat.flags;
            let mut tri_color = mat.diffuse;
            if is_emissive {
                tri_flags.insert(MaterialFlags::EMISSIVE);
                tri_flags.insert(MaterialFlags::UNLIT);
                if mat.tex_id == NO_TEX
                    && tri_color[0].max(tri_color[1]).max(tri_color[2]) < 16
                    && mat.emissive[0].max(mat.emissive[1]).max(mat.emissive[2]) > 0.05
                {
                    let peak = mat.emissive[0].max(mat.emissive[1]).max(mat.emissive[2]);
                    let inv = 255.0 / peak.max(1e-4);
                    tri_color = [
                        (mat.emissive[0] * inv).round().clamp(0.0, 255.0) as u8,
                        (mat.emissive[1] * inv).round().clamp(0.0, 255.0) as u8,
                        (mat.emissive[2] * inv).round().clamp(0.0, 255.0) as u8,
                    ];
                }
            }
            let light_u8 = if tri_flags.contains(MaterialFlags::UNLIT) || mat.tex_id == SKY_TEX {
                255
            } else {
                200
            };
            let opacity_u8 = (mat.opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
            let scroll_uv = encode_scroll_speed(mat.scroll_speed);

            for k in 1..corners.len() - 1 {
                let (i0, t0) = corners[0];
                let (i1, t1) = corners[k];
                let (i2, t2) = corners[k + 1];
                let (p0, p1, p2) = (verts[i0], verts[i1], verts[i2]);
                let cross = (p1 - p0).cross(p2 - p0);
                let area2 = cross.len();
                if area2 <= 1e-6 {
                    continue;
                }
                let n = cross * (1.0 / area2);
                let (uv0, uv1, uv2) = match (tex_dims, t0, t1, t2) {
                    (Some((tw, th)), Some(a), Some(b), Some(c)) => (
                        [uvs[a][0] * tw, (1.0 - uvs[a][1]) * th],
                        [uvs[b][0] * tw, (1.0 - uvs[b][1]) * th],
                        [uvs[c][0] * tw, (1.0 - uvs[c][1]) * th],
                    ),
                    (Some((tw, th)), _, _, _) => box_project_uvs(p0, p1, p2, n, tw, th),
                    (None, _, _, _) => ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0]),
                };

                let mut tri =
                    Tri::new_textured(p0, p1, p2, uv0, uv1, uv2, tri_color, mat.tex_id, light_u8);
                tri.mat_flags = tri_flags;
                tri.opacity = opacity_u8;
                tri.scroll_uv = scroll_uv;
                tris.push(tri);
                if tri_flags.contains(MaterialFlags::TWO_SIDED) {
                    let mut back = Tri::new_textured(
                        p0, p2, p1, uv0, uv2, uv1, tri_color, mat.tex_id, light_u8,
                    );
                    back.mat_flags = tri_flags;
                    back.opacity = opacity_u8;
                    back.scroll_uv = scroll_uv;
                    tris.push(back);
                }

                if is_emissive {
                    let peak = mat.emissive[0].max(mat.emissive[1]).max(mat.emissive[2]);
                    let inv_peak = 1.0 / peak.max(1e-4);
                    let color = [
                        (mat.emissive[0] * inv_peak).clamp(0.0, 1.0),
                        (mat.emissive[1] * inv_peak).clamp(0.0, 1.0),
                        (mat.emissive[2] * inv_peak).clamp(0.0, 1.0),
                    ];
                    let centroid = (p0 + p1 + p2) * (1.0 / 3.0) + n * 0.16;
                    emissive_lights.push(WadLightHint {
                        pos: centroid,
                        dir: n,
                        color,
                        intensity: (peak * 0.85).clamp(0.35, 1.6),
                        range: 10.0,
                        is_spot: false,
                        priority: true,
                    });
                }
            }
        }
    }

    if tris.is_empty() {
        return Err("The .obj file contains no valid triangles.".into());
    }

    let mut bmin = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut bmax = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut has_sky = false;
    for t in &tris {
        if t.tex_id == SKY_TEX {
            has_sky = true;
        }
        for p in [t.p0, t.p1, t.p2] {
            bmin = bmin.min_comp(p);
            bmax = bmax.max_comp(p);
        }
    }
    let center = (bmin + bmax) * 0.5;
    let extent = (bmax.x - bmin.x)
        .max(bmax.y - bmin.y)
        .max(bmax.z - bmin.z)
        .max(1.0);
    if extent > 250.0 {
        eprintln!(
            "Warning: '{name}' bounds are {:.1}x{:.1}x{:.1} m; add a .slvmap with `scale` if this map is in game units.",
            bmax.x - bmin.x,
            bmax.y - bmin.y,
            bmax.z - bmin.z
        );
    }

    // Collect walkable floor centroids for LightGraph/PVS seeding and fallback spawn placement.
    let mut walkable_floors: Vec<Vec3> = Vec::new();
    for t in &tris {
        if t.tex_id == SKY_TEX {
            continue;
        }
        let area = 0.5 * (t.p1 - t.p0).cross(t.p2 - t.p0).len();
        if area >= 0.35 && t.normal().y > 0.72 {
            walkable_floors.push((t.p0 + t.p1 + t.p2) * (1.0 / 3.0));
        }
    }

    let (spawn_pos, spawn_yaw) = if let Some((pos, yaw)) = sidecar.spawn {
        (pos, yaw)
    } else if !walkable_floors.is_empty() {
        let best_floor = walkable_floors
            .iter()
            .copied()
            .min_by(|a, b| {
                let da = (a.x - center.x).hypot(a.z - center.z);
                let db = (b.x - center.x).hypot(b.z - center.z);
                da.total_cmp(&db)
            })
            .unwrap();
        (best_floor, 0.0)
    } else {
        (
            Vec3::new(center.x, bmin.y, bmax.z + extent * 0.65 + 1.5),
            0.0,
        )
    };

    let mut lights = sidecar.lights;
    lights.extend(emissive_lights);
    dedup_lights(&mut lights, 2.0);
    if lights.is_empty() && !has_sky {
        // No light source in the model (e.g. a Quake map converted to .obj): scatter omni
        // lights over the walkable floors so the map is not pitch black.
        const SPACING: f32 = 6.5;
        const LIFT: f32 = 1.7;
        const MAX_AUTO_LIGHTS: usize = 192;
        let mut auto: Vec<WadLightHint> = Vec::new();
        for f in &walkable_floors {
            if auto.len() >= MAX_AUTO_LIGHTS {
                break;
            }
            let pos = *f + Vec3::new(0.0, LIFT, 0.0);
            if auto.iter().all(|l| (l.pos - pos).len() >= SPACING) {
                auto.push(WadLightHint {
                    pos,
                    dir: Vec3::new(0.0, -1.0, 0.0),
                    color: [1.0, 0.93, 0.8],
                    intensity: 0.85,
                    range: SPACING * 1.8,
                    is_spot: false,
                    priority: false,
                });
            }
        }
        eprintln!(
            "[OBJ] '{name}': no lights found, added {} automatic lights",
            auto.len()
        );
        lights.extend(auto);
    }
    if lights.is_empty() && !has_sky {
        let light_y = (bmax.y - 0.35).max(bmin.y + 0.5);
        lights.push(WadLightHint {
            pos: Vec3::new(center.x, light_y, center.z),
            dir: Vec3::new(0.0, -1.0, 0.0),
            color: [0.96, 0.96, 0.98],
            intensity: 0.95,
            range: (extent * 1.35).clamp(10.0, 60.0),
            is_spot: false,
            priority: true,
        });
    }

    let mut seed_points = Vec::with_capacity(sidecar.seeds.len() + 32);
    seed_points.push(spawn_pos + Vec3::new(0.0, 1.1, 0.0));
    seed_points.extend(sidecar.seeds);
    dedup_points(
        &mut seed_points,
        walkable_floors
            .into_iter()
            .map(|p| p + Vec3::new(0.0, 1.1, 0.0)),
        2.5,
        256,
    );

    let default_fog_end = sidecar
        .fog_end
        .unwrap_or_else(|| (extent * 1.4).clamp(24.0, 120.0));

    Ok(ObjMap {
        name,
        tris,
        textures,
        materials,
        sky_tex_id,
        skybox,
        spawn_pos,
        spawn_yaw,
        default_fog_end,
        lights,
        seed_points,
    })
}

fn parse_mtl_str(text: &str) -> Vec<RawMtl> {
    let mut out = Vec::new();
    let mut cur: Option<RawMtl> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut split = line.splitn(2, char::is_whitespace);
        let key = split.next().unwrap_or("");
        let rest = split.next().unwrap_or("").trim();

        match key {
            "newmtl" if !rest.is_empty() => {
                if let Some(prev) = cur.take() {
                    out.push(prev);
                }
                cur = Some(RawMtl::new(rest.to_string()));
            }
            "Kd" => {
                if let Some(m) = cur.as_mut()
                    && let Some(rgb) = parse_rgb3(rest)
                {
                    m.diffuse = [
                        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    ];
                }
            }
            "Ke" => {
                if let Some(m) = cur.as_mut()
                    && let Some(rgb) = parse_rgb3(rest)
                {
                    m.emissive = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
                    if m.emissive[0].max(m.emissive[1]).max(m.emissive[2]) > 0.05 {
                        m.flags.insert(MaterialFlags::EMISSIVE);
                        m.flags.insert(MaterialFlags::UNLIT);
                    }
                }
            }
            "d" => {
                if let Some(m) = cur.as_mut()
                    && let Ok(val) = rest.split_whitespace().next().unwrap_or("").parse::<f32>()
                {
                    m.opacity = val.clamp(0.0, 1.0);
                }
            }
            "Tr" => {
                if let Some(m) = cur.as_mut()
                    && let Ok(val) = rest.split_whitespace().next().unwrap_or("").parse::<f32>()
                {
                    m.opacity = (1.0 - val).clamp(0.0, 1.0);
                }
            }
            "map_Kd" => {
                if let Some(m) = cur.as_mut() {
                    let tex_path = extract_mtl_tex_path(rest);
                    if !tex_path.is_empty() {
                        m.map_kd = Some(tex_path.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(last) = cur {
        out.push(last);
    }
    out
}

fn parse_slvmap(text: &str) -> SidecarMeta {
    let mut meta = SidecarMeta::default();
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };
        let nums = |it: &mut std::str::SplitWhitespace<'_>, count: usize| -> Option<Vec<f32>> {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(it.next()?.parse::<f32>().ok()?);
            }
            Some(v)
        };

        match cmd {
            "scale" => {
                if let Some(v) = nums(&mut parts, 1) {
                    meta.scale = Some(v[0]);
                }
            }
            "up" => {
                if let Some(axis) = parts.next() {
                    meta.z_up = axis.eq_ignore_ascii_case("z");
                }
            }
            "fog_end" => {
                if let Some(v) = nums(&mut parts, 1) {
                    meta.fog_end = Some(v[0]);
                }
            }
            "sky" => {
                let rest = line.strip_prefix("sky").unwrap_or("").trim();
                if !rest.is_empty() {
                    meta.sky_path = Some(rest.to_string());
                }
            }
            "skybox" => {
                // skybox <path.obj|builtin> [ox oy oz [parallax [yaw_speed_deg]]]
                if let Some(target) = parts.next() {
                    let ox = parts
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    let oy = parts
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    let oz = parts
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    let parallax = parts
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.02);
                    let yaw_deg = parts
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    meta.skybox = Some(SkyboxSpec {
                        target: target.to_string(),
                        origin: Vec3::new(ox, oy, oz),
                        parallax: parallax.clamp(0.0, 1.0),
                        yaw_speed: yaw_deg.to_radians(),
                    });
                }
            }
            "scroll" => {
                // scroll <material_substring> <u_wraps_per_sec> <v_wraps_per_sec>
                if let Some(pat) = parts.next()
                    && let Some(v) = nums(&mut parts, 2)
                {
                    meta.scrolls.push((pat.to_ascii_lowercase(), [v[0], v[1]]));
                }
            }
            "spawn" => {
                if let Some(v) = nums(&mut parts, 3) {
                    let yaw_deg = parts
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    meta.spawn = Some((Vec3::new(v[0], v[1], v[2]), yaw_deg.to_radians()));
                }
            }
            "light" => {
                // light x y z r g b intensity range
                if let Some(v) = nums(&mut parts, 8) {
                    meta.lights.push(WadLightHint {
                        pos: Vec3::new(v[0], v[1], v[2]),
                        dir: Vec3::new(0.0, -1.0, 0.0),
                        color: [v[3], v[4], v[5]],
                        intensity: v[6],
                        range: v[7],
                        is_spot: false,
                        priority: true,
                    });
                }
            }
            "spot" => {
                // spot x y z dx dy dz r g b intensity range
                if let Some(v) = nums(&mut parts, 11) {
                    meta.lights.push(WadLightHint {
                        pos: Vec3::new(v[0], v[1], v[2]),
                        dir: Vec3::new(v[3], v[4], v[5]).normalize(),
                        color: [v[6], v[7], v[8]],
                        intensity: v[9],
                        range: v[10],
                        is_spot: true,
                        priority: true,
                    });
                }
            }
            "seed" => {
                if let Some(v) = nums(&mut parts, 3) {
                    meta.seeds.push(Vec3::new(v[0], v[1], v[2]));
                }
            }
            _ => {}
        }
    }
    meta
}

fn parse_rgb3(rest: &str) -> Option<[f32; 3]> {
    let mut it = rest
        .split_whitespace()
        .filter_map(|s| s.parse::<f32>().ok());
    let r = it.next()?;
    let g = it.next().unwrap_or(r);
    let b = it.next().unwrap_or(g);
    Some([r, g, b])
}

fn extract_mtl_tex_path(rest: &str) -> &str {
    let trimmed = rest.trim();
    if !trimmed.starts_with('-') {
        return trimmed;
    }
    trimmed.split_whitespace().last().unwrap_or("")
}

fn resolve_obj_index(raw: isize, len: usize) -> Option<usize> {
    if raw > 0 {
        let idx = (raw - 1) as usize;
        (idx < len).then_some(idx)
    } else if raw < 0 {
        len.checked_sub((-raw) as usize)
    } else {
        None
    }
}

fn box_project_uvs(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    n: Vec3,
    tw: f32,
    th: f32,
) -> ([f32; 2], [f32; 2], [f32; 2]) {
    let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
    let scale_u = tw * 0.5;
    let scale_v = th * 0.5;
    let map = |p: Vec3| -> [f32; 2] {
        if ay >= ax && ay >= az {
            [p.x * scale_u, p.z * scale_v]
        } else if ax >= az {
            [p.z * scale_u, -p.y * scale_v]
        } else {
            [p.x * scale_u, -p.y * scale_v]
        }
    };
    (map(p0), map(p1), map(p2))
}

fn dedup_lights(lights: &mut Vec<WadLightHint>, min_dist: f32) {
    let min_sq = min_dist * min_dist;
    let mut kept: Vec<WadLightHint> = Vec::with_capacity(lights.len());
    for &l in lights.iter() {
        let too_close = kept.iter().any(|k| {
            let d = k.pos - l.pos;
            d.dot(d) < min_sq
        });
        if !too_close {
            kept.push(l);
        }
    }
    *lights = kept;
}

fn dedup_points(
    dst: &mut Vec<Vec3>,
    candidates: impl IntoIterator<Item = Vec3>,
    min_dist: f32,
    max_total: usize,
) {
    let min_sq = min_dist * min_dist;
    for p in candidates {
        if dst.len() >= max_total {
            break;
        }
        let too_close = dst.iter().any(|&k| {
            let d = k - p;
            d.dot(d) < min_sq
        });
        if !too_close {
            dst.push(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mtl_flags_emissive_and_two_sided_quad() {
        let mtl = r#"
newmtl floor_stone
Kd 0.5 0.6 0.7

newmtl neon_panel_2sided_unlit
Kd 1.0 0.8 0.2
Ke 1.0 0.6 0.1
d 0.85
"#;
        let parsed = parse_mtl_str(mtl);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].diffuse, [128, 153, 179]);
        assert!(parsed[1].flags.contains(MaterialFlags::TWO_SIDED));
        assert!(parsed[1].flags.contains(MaterialFlags::UNLIT));
        assert!((parsed[1].opacity - 0.85).abs() < 1e-5);

        let obj = r#"
v -2.0 0.0 -2.0
v -2.0 0.0 2.0
v 2.0 0.0 2.0
v 2.0 0.0 -2.0
usemtl floor_stone
f 1 2 3 4
usemtl neon_panel_2sided_unlit
f -4 -3 -2 -1
"#;
        let mut materials = vec![Material::default()];
        let mut lookup = HashMap::new();
        for m in parsed {
            let idx = materials.len();
            lookup.insert(m.name.clone(), idx);
            materials.push(Material {
                name: m.name,
                diffuse: m.diffuse,
                emissive: m.emissive,
                opacity: m.opacity,
                tex_id: NO_TEX,
                flags: m.flags,
                scroll_speed: m.scroll_speed,
            });
        }
        let map = build_obj_map(
            "test.obj".into(),
            obj,
            materials,
            &lookup,
            Vec::new(),
            None,
            None,
            SidecarMeta::default(),
        )
        .expect("OBJ should parse");

        // 2 tris for floor + 4 tris for two-sided neon quad = 6 tris.
        assert_eq!(map.tris.len(), 6);
        assert_eq!(map.tris[0].color, [128, 153, 179]);
        assert!(
            !map.lights.is_empty(),
            "emissive material should spawn light hint"
        );
        assert!(!map.seed_points.is_empty());
    }

    #[test]
    fn parses_slvmap_sidecar_fields() {
        let src = r#"
# Test Unreal-style room sidecar
scale 2.0
fog_end 42.0
spawn 1.0 0.5 3.0 90.0
sky sky_dome.png
light 0.0 4.0 0.0 1.0 0.9 0.8 1.2 14.0
spot 0.0 4.5 -5.0 0.0 -1.0 0.0 0.3 0.7 1.0 1.0 11.0
seed 0.0 1.2 -2.0
"#;
        let meta = parse_slvmap(src);
        assert_eq!(meta.scale, Some(2.0));
        assert_eq!(meta.fog_end, Some(42.0));
        let (pos, yaw) = meta.spawn.expect("spawn present");
        assert_eq!(pos, Vec3::new(1.0, 0.5, 3.0));
        assert!((yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert_eq!(meta.sky_path.as_deref(), Some("sky_dome.png"));
        assert_eq!(meta.lights.len(), 2);
        assert!(!meta.lights[0].is_spot);
        assert!(meta.lights[1].is_spot);
        assert_eq!(meta.seeds.len(), 1);
    }

    #[test]
    fn loads_obj_mtl_png_with_alpha_cutout_and_texel_uvs() {
        let dir = std::env::temp_dir().join(format!("sliver_obj_43a_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let img = image::RgbaImage::from_fn(4, 4, |x, y| {
            if (x + y) % 2 == 0 {
                image::Rgba([200, 100, 50, 255])
            } else {
                image::Rgba([0, 0, 0, 0])
            }
        });
        img.save(dir.join("grate.png")).expect("save png");

        fs::write(
            dir.join("room.mtl"),
            "newmtl grate_mat\nKd 1.0 1.0 1.0\nmap_Kd grate.png\n",
        )
        .expect("write mtl");
        fs::write(
            dir.join("room.obj"),
            "mtllib room.mtl\n\
             v 0 0 0\nv 2 0 0\nv 2 2 0\n\
             vt 0.0 0.0\nvt 1.0 0.0\nvt 1.0 1.0\n\
             usemtl grate_mat\n\
             f 1/1 2/2 3/3\n",
        )
        .expect("write obj");
        fs::write(dir.join("room.slvmap"), "spawn 1.0 0.0 2.5 0.0\n").expect("write slvmap");

        let map = load_obj_map(&dir.join("room.obj")).expect("load_obj_map should succeed");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(map.textures.len(), 1);
        assert_eq!(map.textures[0].width, 4);
        assert!(map.textures[0].has_alpha);
        assert_eq!(map.tris.len(), 1);
        assert_eq!(map.tris[0].tex_id, 0);
        assert!(map.tris[0].mat_flags.contains(MaterialFlags::MASKED));
        // vt (0,0) maps to bottom (v = 4.0) and vt (1,1) maps to top (u = 4.0, v = 0.0).
        assert_eq!(map.tris[0].uv0, [0.0, 4.0]);
        assert_eq!(map.tris[0].uv2, [4.0, 0.0]);
        assert!(map.materials[1].flags.contains(MaterialFlags::MASKED));
        assert_eq!(map.spawn_pos, Vec3::new(1.0, 0.0, 2.5));
    }
}
