use sliver_baker::slvg::SlvgArchive;
use sliver_engine::engine::World;
use sliver_engine::scene::make_textures_pow2;
use sliver_engine::slvg::{BakedScene, load_slvg, load_slvg_file, save_slvg};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn usage() {
    eprintln!("Usage:");
    eprintln!("  sliver_bake <DOOM.WAD> <MAP_NAME> <output.slvg>");
    eprintln!("  sliver_bake <model.obj> <output.slvg>");
    eprintln!("  sliver_bake --demo <output.slvg>");
    eprintln!(
        "  sliver_bake --pow2 <input.slvg> <output.slvg>   (resample textures to powers of two)"
    );
}

fn convert_pow2(input: &str, out: &str) -> Result<(), String> {
    let mut scene = load_slvg_file(Path::new(input))?;
    let n = make_textures_pow2(&mut scene.textures, &mut scene.world_tris);
    let bytes = save_slvg(&scene).map_err(|e| format!("encode error: {e}"))?;
    load_slvg(&bytes).map_err(|e| format!("verification load failed: {e}"))?;
    std::fs::write(out, &bytes).map_err(|e| format!("failed to write {out}: {e}"))?;
    println!(
        "Resampled {n} textures -> {out} ({:.2} MB)",
        bytes.len() as f64 / 1048576.0
    );
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [flag, input, out] = args.as_slice()
        && flag == "--pow2"
    {
        return convert_pow2(input, out);
    }
    let (world, out_path): (World, &str) = match args.as_slice() {
        [flag, out] if flag == "--demo" => (World::demo_room(), out.as_str()),
        [obj, out] => (World::from_obj_file(Path::new(obj))?, out.as_str()),
        [wad, map, out] => (
            World::from_wad_file(Path::new(wad), Some(map.as_str()))?,
            out.as_str(),
        ),
        _ => {
            usage();
            return Err("invalid arguments".into());
        }
    };

    let map_name = world.name.clone();
    let raw_tris = world.tris.len();

    let t_bake = Instant::now();
    let baked = BakedScene::from_world(world);
    let bake_ms = t_bake.elapsed().as_secs_f64() * 1000.0;

    let t_enc = Instant::now();
    let bytes = save_slvg(&baked).map_err(|e| format!("encode error: {e}"))?;
    std::fs::write(out_path, &bytes).map_err(|e| format!("failed to write {out_path}: {e}"))?;
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    let t_load = Instant::now();
    let _verified = load_slvg(&bytes).map_err(|e| format!("verification load failed: {e}"))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let archive = SlvgArchive::parse(&bytes).map_err(|e| e.to_string())?;
    println!(
        "Baked '{}' -> {} ({:.2} MB)",
        map_name,
        out_path,
        bytes.len() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  tris: {} raw -> {} subdivided | textures: {}",
        raw_tris,
        baked.world_tris.len(),
        baked.textures.len()
    );

    if let Some(pvs) = baked.pvs.as_ref() {
        let pct = if baked.world_tris.is_empty() {
            0.0
        } else {
            pvs.avg_visible_tris() * 100.0 / baked.world_tris.len() as f32
        };
        println!(
            "  pvs:  {} active cells ({}x{}x{}) | avg {:.0}/{} visible tris ({:.1}%)",
            pvs.active_cells,
            pvs.dims[0],
            pvs.dims[1],
            pvs.dims[2],
            pvs.avg_visible_tris(),
            baked.world_tris.len(),
            pct
        );
    }

    println!("  time: bake {bake_ms:.1} ms | save {enc_ms:.1} ms | verify-load {load_ms:.1} ms");
    for (tag, body) in archive.chunks() {
        let name = std::str::from_utf8(tag).unwrap_or("????");
        println!("  chunk {name}: {:>10} bytes", body.len());
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("sliver_bake: {e}");
            ExitCode::FAILURE
        }
    }
}
