#![forbid(unsafe_code)]

use sliver_engine::engine::{Engine, InputState, World};
use sliver_engine::game::Game;
use std::collections::HashSet;
use std::env;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const W: usize = 1366;
const H: usize = 768;
const MOUSE_SENS: f32 = 0.0035;

struct DisplayState {
    // Field order matters: surface drops before context, and context before window.
    surface: softbuffer::Surface<Arc<Window>, Arc<Window>>,
    _context: softbuffer::Context<Arc<Window>>,
    window: Arc<Window>,
    surf_w: u32,
    surf_h: u32,
}

struct App {
    engine: Engine,
    scale_2x: bool,
    display: Option<DisplayState>,
    keys_down: HashSet<KeyCode>,
    mouse_left: bool,
    mouse_right: bool,
    last_mouse: Option<(f32, f32)>,
    pending_yaw: f32,
    pending_pitch: f32,
    pending_jump: bool,
    last: Instant,
    fps_cap: Option<u32>,
    next_frame: Instant,
    fps_timer: f32,
    fps_frames: u32,
    render_ms_acc: f32,
}

impl App {
    fn new(engine: Engine, scale_2x: bool, fps_cap: Option<u32>) -> Self {
        let now = Instant::now();
        Self {
            engine,
            scale_2x,
            display: None,
            keys_down: HashSet::new(),
            mouse_left: false,
            mouse_right: false,
            last_mouse: None,
            pending_yaw: 0.0,
            pending_pitch: 0.0,
            pending_jump: false,
            last: now,
            fps_cap,
            next_frame: now,
            fps_timer: 0.0,
            fps_frames: 0,
            render_ms_acc: 0.0,
        }
    }

    fn handle_key_press(&mut self, event_loop: &ActiveEventLoop, code: KeyCode, repeat: bool) {
        // Repeatable controls
        match code {
            KeyCode::BracketLeft => {
                let ipd = self.engine.adjust_ipd(-0.002);
                println!("IPD: {:.1} mm", ipd * 1000.0);
                return;
            }
            KeyCode::BracketRight => {
                let ipd = self.engine.adjust_ipd(0.002);
                println!("IPD: {:.1} mm", ipd * 1000.0);
                return;
            }
            _ => {}
        }

        if repeat {
            return;
        }

        match code {
            KeyCode::Escape => event_loop.exit(),
            KeyCode::Space => self.pending_jump = true,
            KeyCode::F1 => self.engine.toggle_sliver_debug(),
            KeyCode::F2 => self.engine.cycle_sliver_threshold(),
            KeyCode::F3 => self.engine.toggle_fog(),
            KeyCode::F4 => match self.engine.raycast_center() {
                Some((i, t, front)) => {
                    println!("Hit tri #{i} at {t:.2} units (front face: {front})")
                }
                None => println!("No hit"),
            },
            KeyCode::F5 => self.engine.toggle_playground(),
            KeyCode::F6 => {
                let on = self.engine.toggle_slow_mo();
                println!("Slow motion: {}", if on { "ON" } else { "OFF" });
            }
            KeyCode::F7 => self.engine.toggle_textures(),
            KeyCode::F8 => {
                let on = self.engine.toggle_sbs();
                println!("Cardboard SBS: {}", if on { "ON" } else { "OFF" });
            }
            KeyCode::KeyL => {
                let on = self.engine.toggle_lighting();
                println!("Gouraud 7A lighting: {}", if on { "ON" } else { "OFF" });
            }
            KeyCode::KeyP => {
                let on = self.engine.toggle_pvs();
                println!("PVS culling: {}", if on { "ON" } else { "OFF" });
            }
            KeyCode::KeyF => {
                let on = self.engine.toggle_flashlight();
                println!("Flashlight: {}", if on { "ON" } else { "OFF" });
            }
            KeyCode::KeyX => {
                if let Some(name) = self
                    .engine
                    .with_gameplay(|g: &mut Game, _| g.cycle_weapon())
                {
                    println!("Weapon: {name}");
                }
            }
            KeyCode::KeyB => {
                if let Some(state) = self
                    .engine
                    .with_gameplay(|g: &mut Game, w| g.toggle_companion(w))
                {
                    println!("Companion: {state}");
                }
            }
            KeyCode::Tab => {
                if let Some(view) = self
                    .engine
                    .with_gameplay(|g: &mut Game, _| g.toggle_bot_cam())
                {
                    println!("Camera: {view}");
                }
            }
            KeyCode::KeyG => {
                if let Some((count, name)) = self.engine.drop_test_light() {
                    println!("Dynamic light #{count} ({name})");
                }
            }
            KeyCode::KeyI => {
                let mode = self.engine.cycle_gi_mode();
                let (_, nodes, active, tris) = self.engine.gi_stats();
                println!("Reactive GI: {mode} (nodes={nodes}, active={active}, tris={tris})");
            }
            KeyCode::KeyC => {
                self.engine.clear_point_lights();
                println!("Dynamic lights cleared");
            }
            KeyCode::F10 => {
                let mode = self.engine.cycle_sbs_distortion();
                println!("SBS lens warp: {mode}");
            }
            KeyCode::KeyR | KeyCode::Enter => {
                if self.engine.trigger_nearby_door() {
                    println!("Door triggered");
                }
            }
            KeyCode::F9 => {
                let on = self.engine.toggle_perf();
                println!("Perf monitor: {}", if on { "ON" } else { "OFF" });
            }
            KeyCode::KeyV => {
                self.fps_cap = match self.fps_cap {
                    Some(60) => Some(120),
                    Some(_) => None,
                    None => Some(60),
                };
                self.next_frame = Instant::now();
                match self.fps_cap {
                    Some(cap) => println!("FPS cap: {cap}"),
                    None => println!("FPS cap: UNCAPPED"),
                }
            }
            KeyCode::F11 => {
                self.scale_2x = !self.scale_2x;
                if let Some(display) = &self.display {
                    let tw = if self.scale_2x { W * 2 } else { W } as u32;
                    let th = if self.scale_2x { H * 2 } else { H } as u32;
                    display.window.set_decorations(!self.scale_2x);
                    display.window.set_resizable(!self.scale_2x);
                    let _ = display.window.request_inner_size(PhysicalSize::new(tw, th));
                    if self.scale_2x {
                        display
                            .window
                            .set_outer_position(PhysicalPosition::new(0i32, 0i32));
                    }
                }
                self.last_mouse = None;
            }
            _ => {}
        }
    }

    fn render_frame(&mut self) {
        let Some(display) = &mut self.display else {
            return;
        };

        let size = display.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }

        let now = Instant::now();
        let raw_dt = now.duration_since(self.last).as_secs_f32();
        let dt = raw_dt.min(0.05);
        self.last = now;

        let mut yaw_delta = self.pending_yaw;
        let mut pitch_delta = self.pending_pitch;
        self.pending_yaw = 0.0;
        self.pending_pitch = 0.0;

        let turn_speed = 2.0 * dt;
        if self.keys_down.contains(&KeyCode::ArrowLeft) || self.keys_down.contains(&KeyCode::KeyQ) {
            yaw_delta -= turn_speed;
        }
        if self.keys_down.contains(&KeyCode::ArrowRight) || self.keys_down.contains(&KeyCode::KeyE)
        {
            yaw_delta += turn_speed;
        }
        if self.keys_down.contains(&KeyCode::ArrowUp) {
            pitch_delta += turn_speed * 0.75;
        }
        if self.keys_down.contains(&KeyCode::ArrowDown) {
            pitch_delta -= turn_speed * 0.75;
        }

        let move_forward = (self.keys_down.contains(&KeyCode::KeyW) as i32
            - self.keys_down.contains(&KeyCode::KeyS) as i32) as f32;
        let move_right = (self.keys_down.contains(&KeyCode::KeyD) as i32
            - self.keys_down.contains(&KeyCode::KeyA) as i32) as f32;

        if self.keys_down.contains(&KeyCode::KeyZ) {
            self.engine
                .with_gameplay(|g: &mut Game, w| g.fire_weapon(w));
        }

        let jump_pressed = self.pending_jump;
        self.pending_jump = false;

        let input = InputState {
            move_forward,
            move_right,
            yaw_delta,
            pitch_delta,
            sprint: self.keys_down.contains(&KeyCode::ShiftLeft)
                || self.keys_down.contains(&KeyCode::ShiftRight),
            jump_pressed,
        };

        let report = self.engine.step(raw_dt, input);
        self.render_ms_acc += report.render_ms;

        let t_pres = Instant::now();
        if size.width != display.surf_w || size.height != display.surf_h {
            if let (Some(nw), Some(nh)) =
                (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
            {
                display
                    .surface
                    .resize(nw, nh)
                    .expect("Failed to resize softbuffer surface");
                display.surf_w = size.width;
                display.surf_h = size.height;
            } else {
                return;
            }
        }

        let mut buffer = display
            .surface
            .buffer_mut()
            .expect("Failed to acquire softbuffer buffer");
        blit_framebuffer(
            self.engine.framebuffer(),
            W,
            H,
            &mut buffer,
            display.surf_w as usize,
            display.surf_h as usize,
        );
        display.window.pre_present_notify();
        buffer.present().expect("Failed to present frame");
        let present_ms = t_pres.elapsed().as_secs_f32() * 1000.0;
        self.engine.record_present_ms(present_ms);

        self.fps_timer += dt;
        self.fps_frames += 1;
        if self.fps_timer >= 0.35 {
            let fps = self.fps_frames as f32 / self.fps_timer;
            let avg_render_ms = self.render_ms_acc / self.fps_frames as f32;
            let title = self
                .engine
                .format_title(fps, avg_render_ms, report.drawn_tris);
            display.window.set_title(&title);
            if self.scale_2x {
                println!("{title}");
            }
            self.fps_timer = 0.0;
            self.fps_frames = 0;
            self.render_ms_acc = 0.0;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.display.is_some() {
            return;
        }

        let init_w = if self.scale_2x { W * 2 } else { W } as u32;
        let init_h = if self.scale_2x { H * 2 } else { H } as u32;
        let mut attrs = Window::default_attributes()
            .with_title("sliver_engine")
            .with_inner_size(PhysicalSize::new(init_w, init_h))
            .with_decorations(!self.scale_2x)
            .with_resizable(!self.scale_2x);
        if self.scale_2x {
            attrs = attrs.with_position(PhysicalPosition::new(0i32, 0i32));
        }

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create window"),
        );
        let context =
            softbuffer::Context::new(window.clone()).expect("Failed to create softbuffer context");
        let mut surface = softbuffer::Surface::new(&context, window.clone())
            .expect("Failed to create softbuffer surface");

        let size = window.inner_size();
        let (mut surf_w, mut surf_h) = (0, 0);
        if let (Some(nw), Some(nh)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) {
            surface
                .resize(nw, nh)
                .expect("Failed to resize initial softbuffer surface");
            surf_w = size.width;
            surf_h = size.height;
        }

        self.display = Some(DisplayState {
            surface,
            _context: context,
            window,
            surf_w,
            surf_h,
        });
        self.last = Instant::now();
        self.next_frame = self.last;
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => {
                self.keys_down.clear();
                self.mouse_left = false;
                self.mouse_right = false;
                self.last_mouse = None;
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat,
                        ..
                    },
                ..
            } => match state {
                ElementState::Pressed => {
                    self.keys_down.insert(code);
                    self.handle_key_press(event_loop, code, repeat);
                }
                ElementState::Released => {
                    self.keys_down.remove(&code);
                }
            },
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.mouse_left = pressed,
                    MouseButton::Right => self.mouse_right = pressed,
                    _ => {}
                }
                if !self.mouse_left && !self.mouse_right {
                    self.last_mouse = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.mouse_left || self.mouse_right {
                    let (mx, my) = (position.x as f32, position.y as f32);
                    if let Some((lx, ly)) = self.last_mouse {
                        self.pending_yaw += (mx - lx) * MOUSE_SENS;
                        self.pending_pitch -= (my - ly) * MOUSE_SENS;
                    }
                    self.last_mouse = Some((mx, my));
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(display) = &self.display else {
            return;
        };
        if let Some(cap) = self.fps_cap {
            let frame_dur = Duration::from_secs_f64(1.0 / f64::from(cap));
            let now = Instant::now();
            if now >= self.next_frame {
                self.next_frame = (self.next_frame + frame_dur).max(now);
                display.window.request_redraw();
                event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Poll);
            display.window.request_redraw();
        }
    }
}

fn blit_framebuffer(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_w: usize,
    dst_h: usize,
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || dst.len() < dst_w * dst_h {
        return;
    }

    // 1:1 fast path: direct memcpy into SHM surface
    if dst_w == src_w && dst_h == src_h && dst.len() == src.len() {
        dst.copy_from_slice(src);
        return;
    }

    // 2x fast path: duplicates each pixel horizontally and copies the whole vertical row
    if dst_w == src_w * 2 && dst_h == src_h * 2 {
        for (sy, dst_pair) in dst[..dst_w * dst_h].chunks_exact_mut(dst_w * 2).enumerate() {
            let (row0, row1) = dst_pair.split_at_mut(dst_w);
            let src_row = &src[sy * src_w..(sy + 1) * src_w];
            for (&px, out2) in src_row.iter().zip(row0.as_chunks_mut::<2>().0) {
                out2[0] = px;
                out2[1] = px;
            }
            row1.copy_from_slice(row0);
        }
        return;
    }

    let scale = (dst_w as f32 / src_w as f32).min(dst_h as f32 / src_h as f32);
    let out_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let out_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);
    let off_x = (dst_w - out_w) / 2;
    let off_y = (dst_h - out_h) / 2;

    if out_w < dst_w || out_h < dst_h {
        dst.fill(0);
    }

    let step_x = ((src_w as u64) << 16) / out_w as u64;
    let step_y = ((src_h as u64) << 16) / out_h as u64;
    for dy in 0..out_h {
        let sy = (((dy as u64 * step_y) >> 16) as usize).min(src_h - 1);
        let src_row = &src[sy * src_w..(sy + 1) * src_w];
        let row_start = (off_y + dy) * dst_w + off_x;
        let dst_row = &mut dst[row_start..row_start + out_w];
        let mut fx = 0u64;
        for px in dst_row.iter_mut() {
            let sx = ((fx >> 16) as usize).min(src_w - 1);
            *px = src_row[sx];
            fx += step_x;
        }
    }
}

fn main() {
    let mut scale_2x = false;
    let mut start_sbs = false;
    let mut fps_cap: Option<u32> = Some(60);
    let mut pos_args = Vec::new();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--2x" {
            scale_2x = true;
        } else if arg == "--sbs" {
            start_sbs = true;
        } else if arg == "--uncapped" {
            fps_cap = None;
        } else if arg == "--fps" {
            if let Some(val) = args.next()
                && let Ok(n) = val.parse::<u32>()
            {
                fps_cap = if n == 0 { None } else { Some(n.clamp(15, 500)) };
            }
        } else {
            pos_args.push(arg);
        }
    }

    let t_start = Instant::now();
    let arg_path = pos_args.first().cloned();
    let arg_map = pos_args.get(1).cloned();
    let mut engine = match arg_path {
        Some(ref p) if p.to_ascii_lowercase().ends_with(".slvg") => {
            match Engine::from_slvg_file(W, H, Path::new(p)) {
                Ok(eng) => {
                    println!(
                        "Loaded {p} in {:.1} ms",
                        t_start.elapsed().as_secs_f32() * 1000.0
                    );
                    eng
                }
                Err(e) => {
                    eprintln!("{e}");
                    return;
                }
            }
        }
        Some(ref p) if p.to_ascii_lowercase().ends_with(".wad") => {
            match World::from_wad_file(Path::new(p), arg_map.as_deref()) {
                Ok(w) => {
                    let name = w.name.clone();
                    let raw_tris = w.tris.len();
                    let tex_count = w.textures.len();
                    let eng = Engine::new(W, H, w);
                    println!(
                        "Baked {p} ({name}): {raw_tris} raw tris, {tex_count} textures in {:.1} ms",
                        t_start.elapsed().as_secs_f32() * 1000.0
                    );
                    eng
                }
                Err(e) => {
                    eprintln!("{e}");
                    return;
                }
            }
        }
        Some(ref p) => match World::from_obj_file(Path::new(p)) {
            Ok(w) => {
                let raw_tris = w.tris.len();
                let tex_count = w.textures.len();
                let light_count = w.light_hints.len();
                let eng = Engine::new(W, H, w);
                println!(
                    "Baked {p}: {raw_tris} tris, {tex_count} textures, {light_count} lights in {:.1} ms",
                    t_start.elapsed().as_secs_f32() * 1000.0
                );
                eng
            }
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        },
        None => {
            let eng = Engine::new(W, H, World::demo_room());
            println!(
                "Baked demo_room in {:.1} ms",
                t_start.elapsed().as_secs_f32() * 1000.0
            );
            eng
        }
    };

    engine.stereo.enabled = start_sbs;
    engine.set_gameplay(Box::new(Game::new()));

    println!(
        "Controls: WASD move | Shift sprint | Space jump | Mouse drag or Arrows/Q/E look | Z fire | X weapon | B companion | Tab bot cam | R/Enter use door | F1 sliver | F2 thresh | F3 fog | F4 raycast | F5 playground | F6 slow-mo | F7 tex | F8 SBS | F10 warp | [/] IPD | F9 perf | F11 2x | F flashlight | G drop light | C clear lights | P PVS | V fps cap | I GI mode | Esc quit"
    );

    let event_loop = EventLoop::new().expect("Failed to create event loop");
    let mut app = App::new(engine, scale_2x, fps_cap);
    event_loop.run_app(&mut app).expect("Event loop error");
}
