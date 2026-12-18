//! Rendering without a window or a display (Linux): EGL device + surfaceless OpenGL context.
//!
//! Runs the same `App` as the window, frame by frame, into an offscreen framebuffer. Used by
//! `--snapshot` / `--record` (and so by `tractviewer mcp` and the Python package), so captures
//! work on servers, in CI and from background sessions. Mesa's software device (llvmpipe) is
//! enough when there is no GPU.
//!
//! `TRACTVIEWER_EGL_DEVICE=N` picks the N-th EGL device (default: the first one that works,
//! hardware devices first).

use crate::app::App;
use eframe::egui::{self, Pos2, Rect, Vec2};
use eframe::egui_glow;
use eframe::glow::{self, HasContext};
use glutin::api::egl::{device::Device, display::Display};
use glutin::config::{Api, ConfigSurfaceTypes, ConfigTemplateBuilder};
use glutin::context::{ContextApi, ContextAttributesBuilder, GlProfile, Version};
use glutin::prelude::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A current surfaceless OpenGL 3.3 core context, kept alive with the display.
struct Gl {
    gl: Arc<glow::Context>,
    _ctx: glutin::api::egl::context::PossiblyCurrentContext,
    _display: Display,
    device: String,
}

fn try_device(dev: &Device) -> Result<Gl, String> {
    let display = unsafe { Display::with_device(dev, None) }.map_err(|e| e.to_string())?;
    let template = ConfigTemplateBuilder::new().with_surface_type(ConfigSurfaceTypes::empty()).with_api(Api::OPENGL).build();
    let config = unsafe { display.find_configs(template) }.map_err(|e| e.to_string())?.next().ok_or("no OpenGL config")?;
    let attrs = ContextAttributesBuilder::new()
        .with_context_api(ContextApi::OpenGl(Some(Version::new(3, 3))))
        .with_profile(GlProfile::Core)
        .build(None);
    let ctx = unsafe { display.create_context(&config, &attrs) }.map_err(|e| e.to_string())?;
    let ctx = ctx.make_current_surfaceless().map_err(|e| e.to_string())?;
    let gl = unsafe { glow::Context::from_loader_function_cstr(|s| display.get_proc_address(s)) };
    let device = format!("{} ({})", dev.name().unwrap_or("EGL device"), dev.vendor().unwrap_or("?"));
    Ok(Gl { gl: Arc::new(gl), _ctx: ctx, _display: display, device })
}

fn open_gl() -> Result<Gl, String> {
    // Mesa warns about each device it cannot drive (e.g. a proprietary NVIDIA GPU) while probing
    if std::env::var_os("EGL_LOG_LEVEL").is_none() {
        // SAFETY: called before any other thread is started (command line handling)
        unsafe { std::env::set_var("EGL_LOG_LEVEL", "fatal") };
    }
    let mut devices: Vec<Device> = Device::query_devices().map_err(|e| format!("EGL: {e}"))?.collect();
    if devices.is_empty() {
        return Err("EGL: no device".into());
    }
    if let Some(i) = std::env::var("TRACTVIEWER_EGL_DEVICE").ok().and_then(|v| v.parse::<usize>().ok()) {
        let dev = devices.get(i).ok_or(format!("TRACTVIEWER_EGL_DEVICE={i}: only {} device(s)", devices.len()))?;
        return try_device(dev);
    }
    // hardware devices (with a DRM node) before software ones
    devices.sort_by_key(|d| d.drm_render_device_node_path().is_none() && d.drm_device_node_path().is_none());
    let mut errors = Vec::new();
    for d in &devices {
        match try_device(d) {
            Ok(gl) => return Ok(gl),
            Err(e) => errors.push(format!("{}: {e}", d.name().unwrap_or("device"))),
        }
    }
    Err(format!("EGL: no usable device ({})", errors.join("; ")))
}

/// Offscreen color + depth framebuffer of the window size.
struct Target {
    fbo: glow::Framebuffer,
    rbs: [glow::Renderbuffer; 2],
}

impl Target {
    fn new(gl: &glow::Context, [w, h]: [u32; 2]) -> Result<Self, String> {
        unsafe {
            let fbo = gl.create_framebuffer()?;
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            let color = gl.create_renderbuffer()?;
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(color));
            gl.renderbuffer_storage(glow::RENDERBUFFER, glow::RGBA8, w as i32, h as i32);
            gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::RENDERBUFFER, Some(color));
            let depth = gl.create_renderbuffer()?;
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(depth));
            gl.renderbuffer_storage(glow::RENDERBUFFER, glow::DEPTH24_STENCIL8, w as i32, h as i32);
            gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, glow::DEPTH_STENCIL_ATTACHMENT, glow::RENDERBUFFER, Some(depth));
            let st = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if st != glow::FRAMEBUFFER_COMPLETE {
                return Err(format!("offscreen framebuffer incomplete (0x{st:x})"));
            }
            Ok(Self { fbo, rbs: [color, depth] })
        }
    }

    /// The image, top row first.
    fn read(&self, gl: &glow::Context, [w, h]: [u32; 2]) -> egui::ColorImage {
        let (w, h) = (w as usize, h as usize);
        let mut px = vec![0u8; w * h * 4];
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            gl.read_pixels(0, 0, w as i32, h as i32, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut px)));
        }
        let mut flipped = Vec::with_capacity(px.len());
        for row in px.chunks_exact(w * 4).rev() {
            flipped.extend_from_slice(row);
        }
        egui::ColorImage::from_rgba_unmultiplied([w, h], &flipped)
    }

    fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_framebuffer(self.fbo);
            for rb in self.rbs {
                gl.delete_renderbuffer(rb);
            }
        }
    }
}

/// An offscreen OpenGL context, ready to run the app.
pub struct Headless(Gl);

impl Headless {
    pub fn open() -> Result<Self, String> {
        open_gl().map(Self)
    }

    /// Runs the app offscreen until it closes itself (end of a snapshot or a recording).
    /// `size` is in points, `ppp` the pixels per point of the captures.
    pub fn run(self, size: [f32; 2], ppp: f32, make_app: impl FnOnce(&egui::Context) -> App) -> Result<(), String> {
        run(self.0, size, ppp, make_app)
    }
}

fn run(g: Gl, size: [f32; 2], ppp: f32, make_app: impl FnOnce(&egui::Context) -> App) -> Result<(), String> {
    let gl = g.gl.clone();
    if std::env::var_os("TV_PROFILE").is_some() {
        eprintln!("headless: {} — {}", g.device, unsafe { gl.get_parameter_string(glow::RENDERER) });
    }
    let px = [(size[0] * ppp).round() as u32, (size[1] * ppp).round() as u32];
    let target = Target::new(&gl, px)?;
    let mut painter = egui_glow::Painter::new(gl.clone(), "", None, false).map_err(|e| e.to_string())?;
    let ctx = egui::Context::default();
    let mut app = make_app(&ctx);
    let start = Instant::now();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(size[0], size[1]));
    loop {
        let mut raw = egui::RawInput {
            screen_rect: Some(screen),
            time: Some(start.elapsed().as_secs_f64()),
            max_texture_side: Some(painter.max_texture_side()),
            focused: true,
            ..Default::default()
        };
        if let Some(vp) = raw.viewports.get_mut(&egui::ViewportId::ROOT) {
            vp.native_pixels_per_point = Some(ppp);
            vp.inner_rect = Some(screen);
            vp.focused = Some(true);
        }
        let mut out = ctx.run_ui(raw, |ui| app.run_frame(ui));
        let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
        unsafe { gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.fbo)) };
        let bg = ctx.global_style().visuals.panel_fill;
        painter.clear(px, egui::Rgba::from(bg).to_array());
        painter.paint_and_update_textures(px, out.pixels_per_point, &prims, &mut out.textures_delta);
        let mut close = false;
        let mut delay = Duration::ZERO;
        if let Some(vp) = out.viewport_output.remove(&egui::ViewportId::ROOT) {
            delay = vp.repaint_delay;
            for cmd in vp.commands {
                match cmd {
                    egui::ViewportCommand::Screenshot(callback) => {
                        unsafe { gl.finish() };
                        callback.complete(Arc::new(target.read(&gl, px)));
                        delay = Duration::ZERO;
                    }
                    egui::ViewportCommand::Close => close = true,
                    _ => {}
                }
            }
        }
        if close {
            break;
        }
        if !delay.is_zero() {
            // nothing to draw now: background work (loading, slab extraction) is running
            std::thread::sleep(delay.min(Duration::from_millis(15)));
        }
    }
    painter.destroy();
    target.destroy(&gl);
    Ok(())
}
