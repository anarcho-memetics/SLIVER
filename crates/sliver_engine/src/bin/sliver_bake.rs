use sliver_baker::slvg::SlvgArchive;
use sliver_engine::engine::World;
use sliver_engine::slvg::{BakedScene, load_slvg, save_slvg};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn usage() {
    eprintln!("Usage:");
    eprintln!("  sliver_bake <DOOM.WAD> <MAP_NAME> <output.slvg>");
    eprintln!("  sliver_bake <model.obj> <output.slvg>");
    eprintln!("  sliver_bake --demo <output.slvg>");
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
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
