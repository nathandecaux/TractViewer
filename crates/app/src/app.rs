//! The application: layer panel, 3D and 2D views, interactions and exports.

use crate::camera::{Cam3, View2, letter};
use crate::data::{Data, Model};
use crate::filebrowser::{self, FileBrowser, Mode, Outcome};
use crate::glyphs::{self, GlyphRequest, SphereCache};
use crate::io;
use crate::math::{self, V3};
use crate::render::{Clip, Gpu, Item, Job, Slice, ViewFrame, VolData};
use crate::scene::{ColorBy, Layer};
use crate::ui::{self, Icon};
use crate::updater;
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

/// Per-file settings given on the command line (`file:key=val,...`).
/// Parameters of a file to load (see `tractviewer_core::params`).
pub type FileParams = crate::params::LayerParams;

/// How long after the last interaction the 3D view keeps its reduced level of detail.
const LOD_HOLD: std::time::Duration = std::time::Duration::from_millis(200);

/// Self-update of the packaged app (see updater.rs).
enum UpdateState {
    /// Not checked yet (the check starts with the first frame, except in batch modes).
    Idle,
    Checking(Receiver<Option<updater::Update>>),
    Available(updater::Update),
    Downloading(updater::Update, Receiver<Result<PathBuf, String>>),
    Ready(PathBuf),
    Failed(String),
    /// Nothing to do (no update, or this install cannot update itself).
    Done,
}

type SlabResult = ((u64, usize), String, Vec<u8>);

type LoadResult = (u64, PathBuf, FileParams, Result<Vec<Data>, String>);

#[derive(PartialEq, Clone, Copy)]
enum Layout {
    Quad,
    Only3D,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
enum Purpose {
    Open,
    Png,
    Gif,
}

struct GifJob {
    path: PathBuf,
    frames: usize,
    done: usize,
    images: Vec<(usize, usize, Vec<u8>)>,
    start_cam: Cam3,
    waiting: bool,
}

/// View settings given on the command line (scripted captures, MCP server), applied once
/// right after the automatic fit of the loaded data.
#[derive(Default, Clone, Debug)]
pub struct ViewSetup {
    /// Slice positions (world RAS mm).
    pub slices: Option<V3>,
    /// Centre of the 3D view and of the 2D views (default: the slices when given).
    pub focus: Option<V3>,
    /// 3D view from one side: L R A P S I.
    pub view: Option<char>,
    /// 3D zoom factor (> 1 closer).
    pub zoom: Option<f64>,
    /// 2D zoom factor (> 1 closer).
    pub zoom2d: Option<f32>,
    /// 2D slab thickness (mm).
    pub slab: Option<f32>,
    /// 3D view only.
    pub only3d: bool,
    /// Hide the layer and slice panels.
    pub hide_panels: bool,
    /// Background of the 3D view.
    pub background: Option<[f32; 3]>,
    /// Camera turns after `view`: around the vertical axis, then up/down (degrees).
    pub azimuth: Option<f64>,
    pub elevation: Option<f64>,
    /// Rotation (x, y, z degrees) of the objects in front of the camera, as pyvista's
    /// `mesh_rotation`: applied as the inverse rotation of the camera around its target.
    pub rotation: Option<[f64; 3]>,
    /// Orientation axes in the 3D view.
    pub axes: Option<bool>,
    /// Captures hold the views only (no toolbar, panels or status bar).
    pub views_only: bool,
}

pub struct App {
    layers: Vec<Layer>,
    next_id: u64,
    selected: Option<u64>,
    gpu: Arc<Mutex<Gpu>>,
    cam: Cam3,
    views: [View2; 3],
    cursor: V3,
    layout: Layout,
    bg: [f32; 3],
    show_slice_3d: [bool; 3],
    slab: f32,
    clip_mode: i32,
    clip_half: f32,
    clip_flip: bool,
    tx: Sender<LoadResult>,
    rx: Receiver<LoadResult>,
    /// Files are added in the order they were opened, whatever order their loading ends in:
    /// sequence number of the next file, of the next one to add, and the results waiting.
    load_seq: u64,
    next_add: u64,
    loaded: std::collections::BTreeMap<u64, LoadResult>,
    pending: usize,
    browser: Option<(FileBrowser, Purpose)>,
    messages: Vec<(String, bool)>,
    last_dir: PathBuf,
    /// folders of the last files opened or saved through the dialog (most recent first)
    recent_dirs: Vec<PathBuf>,
    queued: HashMap<u64, u64>,
    lut_keys: HashMap<u64, String>,
    glyph_keys: HashMap<(u64, usize), String>,
    /// Capture to save without a file dialog (browser: downloaded).
    direct_save: Option<(Purpose, PathBuf)>,
    /// *Project on tract* results per glyph layer: (key, projection).
    projections: HashMap<u64, (String, std::sync::Arc<glyphs::Projection>)>,
    slab_keys: HashMap<(u64, usize), String>,
    /// Slab extractions running in the background, and their results (key, slab key, pieces).
    slab_busy: std::collections::HashSet<(u64, usize)>,
    slab_tx: Sender<SlabResult>,
    slab_rx: Receiver<SlabResult>,
    spheres: SphereCache,
    need_fit: bool,
    opts: io::Options,
    views_rect: Rect,
    view_rects: [Rect; 4],
    shot: Arc<Mutex<Option<Arc<egui::ColorImage>>>>,
    shot_path: Option<PathBuf>,
    gif: Option<GifJob>,
    gif_frames: usize,
    gif_fps: u16,
    /// Width of recorded frames (0: the view's width).
    gif_width: usize,
    /// Camera elevation per frame while recording (degrees).
    pub gif_elevation: f64,
    show_axes: bool,
    /// Batch captures: crop to the views.
    views_only: bool,
    /// Isosurface requested from the panel: (layer id, value, smoothing).
    iso_request: Option<(u64, f32, usize)>,
    /// Isosurfaces asked at loading (`marching_cubes`, `iso`): volume, value, smoothing, parameters.
    iso_queue: Vec<(u64, f32, usize, FileParams)>,
    /// Automatic snapshot of the window then exit (testing, documentation images).
    pub snapshot: Option<(PathBuf, u32)>,
    /// View settings applied once after the first fit (--slices, --view, ...).
    pub setup: Option<ViewSetup>,
    /// Record a rotation GIF once loaded, then quit (--record).
    pub record: Option<PathBuf>,
    async_msgs: Arc<Mutex<Vec<(String, bool)>>>,
    encoding: Arc<std::sync::atomic::AtomicUsize>,
    snapshot_full: bool,
    /// Right-hand layer panel shown.
    panel_open: bool,
    /// Current tab of the layer panel.
    tab: usize,
    /// Layer being dragged in the list (reordering).
    drag_layer: Option<usize>,
    /// Last user interaction (pointer pressed or wheel): the 3D view draws a subset of the
    /// streamlines while it is recent, then everything.
    last_motion: Option<crate::platform::Instant>,
    update: UpdateState,
    update_kind: Option<updater::Kind>,
    /// Left panel (layers, slices) shown.
    side_open: bool,
    /// Touch device (Android): compact toolbar, panels closed on narrow screens.
    pub mobile: bool,
    /// Panels already adapted to the screen width (first frame).
    adapted: bool,
    /// Linux AppImage not installed yet: folder proposed in the install dialog, and error.
    integration: Option<(String, Option<String>)>,
    /// Android: the activity, for the area left free by the system bars.
    #[cfg(target_os = "android")]
    pub android: Option<crate::android::AndroidApp>,
}

impl App {
    pub fn new(files: Vec<(PathBuf, FileParams)>, opts: io::Options, ctx: &egui::Context) -> Self {
        let (tx, rx) = channel();
        let (slab_tx, slab_rx) = channel();
        let mut app = App {
            layers: Vec::new(),
            next_id: 1,
            selected: None,
            gpu: Arc::new(Mutex::new(Gpu::default())),
            cam: Cam3::default(),
            views: [View2::new(0), View2::new(1), View2::new(2)],
            cursor: [0.0; 3],
            layout: Layout::Quad,
            bg: [1.0, 1.0, 1.0],
            show_slice_3d: [true, true, true],
            slab: 4.0,
            clip_mode: 0,
            clip_half: 5.0,
            clip_flip: false,
            tx,
            rx,
            load_seq: 0,
            next_add: 0,
            loaded: Default::default(),
            pending: 0,
            browser: None,
            messages: Vec::new(),
            last_dir: std::env::current_dir().ok().or_else(filebrowser::home).unwrap_or_else(|| PathBuf::from(".")),
            recent_dirs: Vec::new(),
            queued: HashMap::new(),
            lut_keys: HashMap::new(),
            glyph_keys: HashMap::new(),
            direct_save: None,
            projections: HashMap::new(),
            slab_keys: HashMap::new(),
            slab_busy: Default::default(),
            slab_tx,
            slab_rx,
            spheres: SphereCache::new(),
            need_fit: true,
            opts,
            views_rect: Rect::NOTHING,
            view_rects: [Rect::NOTHING; 4],
            shot: Arc::new(Mutex::new(None)),
            shot_path: None,
            gif: None,
            gif_frames: 72,
            gif_fps: 20,
            gif_width: 480,
            gif_elevation: 0.0,
            show_axes: true,
            views_only: false,
            iso_request: None,
            iso_queue: Vec::new(),
            snapshot: None,
            setup: None,
            record: None,
            async_msgs: Arc::new(Mutex::new(Vec::new())),
            encoding: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            snapshot_full: false,
            panel_open: true,
            tab: 0,
            drag_layer: None,
            last_motion: None,
            update: UpdateState::Idle,
            update_kind: updater::install_kind(),
            side_open: true,
            mobile: false,
            adapted: false,
            integration: None,
            #[cfg(target_os = "android")]
            android: None,
        };
        crate::linux_integration::refresh();
        if crate::linux_integration::should_offer() {
            app.integration = Some((crate::linux_integration::default_dir().display().to_string(), None));
        }
        ui::setup(ctx);
        for (p, prm) in files {
            app.load(p, prm, Some(ctx));
        }
        app
    }

    /// Add the synthetic demo scene (see demo.rs).
    pub fn load_demo(&mut self) {
        for (name, data) in crate::demo::scene() {
            let mut prm = FileParams { name: Some(name), ..Default::default() };
            match &data {
                Data::Tracts(_) => {
                    prm.display_array = Some("fa".into());
                    prm.cmap = Some("plasma".into());
                }
                Data::Mesh(_) => prm.color = Some([0.95, 0.6, 0.25]),
                Data::Volume(_) => prm.cmap = Some("gray".into()),
            }
            self.pending += 1;
            let seq = self.load_seq;
            self.load_seq += 1;
            let _ = self.tx.send((seq, PathBuf::from("demo"), prm, Ok(vec![data])));
        }
    }

    /// Screen borders covered by the system bars (left, top, right, bottom), in points: the
    /// window covers the whole screen on Android.
    fn insets(&self, _ctx: &egui::Context) -> [f32; 4] {
        #[cfg(target_os = "android")]
        if let Some(a) = &self.android {
            let r = a.content_rect();
            let ppp = _ctx.pixels_per_point();
            let s = _ctx.content_rect();
            let (w, h) = (s.width() * ppp, s.height() * ppp);
            if r.right > r.left && r.bottom > r.top {
                return [r.left as f32 / ppp, r.top as f32 / ppp, (w - r.right as f32).max(0.0) / ppp, (h - r.bottom as f32).max(0.0) / ppp];
            }
        }
        [0.0; 4]
    }

    /// No release check (--no-update-check).
    pub fn disable_updates(&mut self) {
        self.update_kind = None;
    }

    /// First launch of the Linux AppImage: offer to install it with a menu entry.
    fn integration_dialog(&mut self, ctx: &egui::Context) {
        let batch = self.snapshot.is_some() || self.record.is_some() || self.snapshot_full;
        let Some((folder, error)) = &mut self.integration else { return };
        if batch && std::env::var_os("TV_SHOW_DIALOGS").is_none() {
            return;
        }
        let mut close = None;
        egui::Modal::new(egui::Id::unique("appimage_install")).show(ctx, |ui| {
            ui.set_width(420.0);
            ui.label(egui::RichText::new("Install TractViewer?").size(15.0).strong());
            ui.add_space(4.0);
            ui.label("Copy the AppImage to a folder and add TractViewer to the applications menu, to open files with it from the file manager.");
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label("Folder");
                ui.add(egui::TextEdit::singleline(folder).desired_width(f32::INFINITY));
            });
            if let Some(e) = error {
                ui.colored_label(egui::Color32::from_rgb(0xd0, 0x3a, 0x3a), e.as_str());
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui::button(ui, None, "Install", true).clicked() {
                    close = Some(true);
                }
                if ui::button(ui, None, "Not now", false).clicked() {
                    close = Some(false);
                }
            });
        });
        match close {
            Some(true) => {
                let f = folder.trim();
                let dir = match f.strip_prefix('~') {
                    Some(rest) => PathBuf::from(format!("{}{rest}", std::env::var("HOME").unwrap_or_default())),
                    None => PathBuf::from(f),
                };
                match crate::linux_integration::install(&dir) {
                    Ok(target) => {
                        // the updater now replaces the installed copy
                        if matches!(self.update_kind, Some(updater::Kind::AppImage(_))) {
                            self.update_kind = Some(updater::Kind::AppImage(target));
                        }
                        self.integration = None;
                    }
                    Err(e) => *error = Some(e),
                }
            }
            Some(false) => {
                crate::linux_integration::decline();
                self.integration = None;
            }
            None => {}
        }
    }

    /// Start folder of the file dialog.
    pub fn set_start_dir(&mut self, dir: PathBuf) {
        self.last_dir = dir;
    }

    fn load(&mut self, path: PathBuf, prm: FileParams, ctx: Option<&egui::Context>) {
        let tx = self.tx.clone();
        let mut opts = self.opts.clone();
        if prm.model.is_some() {
            opts.model = prm.model.clone();
        }
        if prm.max_points.is_some() {
            opts.max_points = prm.max_points;
        }
        if let Some(d) = path.parent() {
            if d.is_dir() {
                self.last_dir = d.to_path_buf();
            }
        }
        self.pending += 1;
        let seq = self.load_seq;
        self.load_seq += 1;
        let ctx = ctx.cloned();
        crate::platform::spawn(move || {
            // a panic in a reader must not leave the file "loading" forever
            let r = std::panic::catch_unwind(|| io::load(&path, &opts))
                .unwrap_or_else(|_| Err("internal error while reading the file".to_string()));
            let _ = tx.send((seq, path, prm, r));
            if let Some(c) = ctx {
                c.request_repaint();
            }
        });
    }

    /// Load a file from its bytes (browser: uploads, drops, files given by the page).
    pub fn load_bytes(&mut self, name: String, bytes: Vec<u8>, prm: FileParams, ctx: Option<&egui::Context>) {
        let tx = self.tx.clone();
        let mut opts = self.opts.clone();
        if prm.model.is_some() {
            opts.model = prm.model.clone();
        }
        if prm.max_points.is_some() {
            opts.max_points = prm.max_points;
        }
        self.pending += 1;
        let seq = self.load_seq;
        self.load_seq += 1;
        let ctx = ctx.cloned();
        crate::platform::spawn(move || {
            let r = std::panic::catch_unwind(|| io::load_bytes(&name, bytes, &opts))
                .unwrap_or_else(|_| Err("internal error while reading the file".to_string()));
            let _ = tx.send((seq, PathBuf::from(name), prm, r));
            if let Some(c) = ctx {
                c.request_repaint();
            }
        });
    }

    fn receive(&mut self, ctx: &egui::Context) {
        #[cfg(target_arch = "wasm32")]
        for (name, bytes, prm) in crate::web::take_files() {
            self.load_bytes(name, bytes, prm, Some(ctx));
        }
        self.messages.extend(self.async_msgs.lock().unwrap().drain(..));
        while let Ok(r) = self.rx.try_recv() {
            self.loaded.insert(r.0, r);
        }
        while let Some((_, path, prm, res)) = self.loaded.remove(&self.next_add) {
            self.next_add += 1;
            self.pending -= 1;
            match res {
                Err(e) => self.messages.push((format!("{}: {e}", path.display()), true)),
                Ok(ds) => {
                    let n = ds.len();
                    for (k, d) in ds.into_iter().enumerate() {
                        let nvol = self.layers.iter().filter(|l| l.volume().is_some()).count();
                        let mut name = prm.name.clone().unwrap_or_else(|| io::stem(&path));
                        if n > 1 {
                            name = format!("{name} ({})", d.kind());
                        }
                        let id = self.next_id;
                        self.next_id += 1;
                        let mut d = d;
                        if let Some((a, lo, hi)) = &prm.threshold {
                            if let Err(e) = crate::filters::threshold(&mut d, a, *lo, *hi) {
                                self.messages.push((format!("{}: {e}", path.display()), true));
                            }
                        }
                        if let Some(ty) = &prm.cast {
                            crate::filters::cast(&mut d, prm.display_array.as_deref(), ty);
                        }
                        if prm.style.as_deref() == Some("envelope") {
                            let (vs, sm) = (prm.envelope_voxel_size.unwrap_or(1.0), prm.envelope_smooth.unwrap_or(50));
                            match crate::envelope::envelope(&d, prm.display_array.as_deref(), vs, sm) {
                                Ok(Some(env)) => d = env,
                                Ok(None) => {}
                                Err(e) => self.messages.push((format!("{}: {e}", path.display()), true)),
                            }
                        }
                        let mut layer = Layer::new(id, name, Some(path.clone()), d, if self.layers.is_empty() { 0 } else { nvol });
                        apply_params(&mut layer, &prm);
                        let iso = layer.volume().is_some() && (prm.marching_cubes == Some(true) || (prm.iso.is_some() && prm.marching_cubes != Some(false)));
                        if iso {
                            let value = prm.iso.unwrap_or((layer.style.clim.0 + layer.style.clim.1) / 2.0);
                            layer.style.iso = value;
                            if let Some(s) = prm.smooth {
                                layer.style.iso_smooth = s;
                            }
                            self.iso_queue.push((id, value, layer.style.iso_smooth, prm.clone()));
                        }
                        if let Data::Tracts(t) = &layer.data {
                            if let Some((k, n)) = t.subsampled {
                                self.messages.push((format!("{}: subsampled at loading ({k} of {n} streamlines)", layer.name), false));
                            }
                        }
                        let first_volume = layer.volume().is_some() && nvol == 0;
                        self.layers.push(layer);
                        self.selected = Some(id);
                        if self.layers.len() == 1 || first_volume {
                            self.need_fit = true;
                        }
                        let _ = k;
                    }
                }
            }
            ctx.request_repaint();
        }
        self.run_iso_queue();
    }

    fn scene_bounds(&self) -> Option<(V3, V3)> {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut any = false;
        for l in self.layers.iter().filter(|l| l.visible) {
            if let Some((a, b)) = l.data.bounds() {
                any = true;
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
            }
        }
        any.then_some((lo, hi))
    }

    /// Reference volume: the first visible volume.
    fn reference(&self) -> Option<&Layer> {
        self.layers.iter().find(|l| l.visible && l.volume().is_some())
    }

    fn fit_all(&mut self) {
        let refb = self.reference().and_then(|l| l.data.bounds());
        if let Some((lo, hi)) = self.scene_bounds() {
            self.cam.fit(lo, hi);
            let (clo, chi) = refb.unwrap_or((lo, hi));
            self.cursor = [(clo[0] + chi[0]) / 2.0, (clo[1] + chi[1]) / 2.0, (clo[2] + chi[2]) / 2.0];
            for (i, v) in self.views.iter_mut().enumerate() {
                let r = self.view_rects[i + 1];
                let (w, h) = if r.is_positive() { (r.width(), r.height()) } else { (400.0, 400.0) };
                v.fit(lo, hi, w, h);
            }
        }
    }

    fn apply_setup(&mut self, s: ViewSetup) {
        if let Some(c) = s.slices {
            self.cursor = c;
        }
        let centre = s.focus.or(s.slices);
        if let Some(c) = centre {
            self.cam.target = [c[0] as f64, c[1] as f64, c[2] as f64];
            for v in self.views.iter_mut() {
                v.center = c;
            }
        }
        if let Some(side) = s.view {
            self.cam.preset(side);
        }
        if let Some(z) = s.zoom.filter(|z| *z > 0.0) {
            self.cam.zoom(1.0 / z);
        }
        if let Some(z) = s.zoom2d.filter(|z| *z > 0.0) {
            for v in self.views.iter_mut() {
                v.mm_per_px /= z;
            }
        }
        if let Some(t) = s.slab {
            self.slab = t.max(0.0);
        }
        if s.only3d {
            self.layout = Layout::Only3D;
        }
        if s.hide_panels {
            self.side_open = false;
            self.panel_open = false;
        }
        if let Some(bg) = s.background {
            self.bg = bg;
        }
        if let Some(r) = s.rotation {
            self.cam.rotate_objects(r);
        }
        if let Some(a) = s.azimuth {
            self.cam.spin(a.to_radians());
        }
        if let Some(e) = s.elevation {
            self.cam.tilt(e.to_radians());
        }
        if let Some(a) = s.axes {
            self.show_axes = a;
        }
        self.views_only = s.views_only;
    }

    fn slice_step(&self, axis: usize) -> f32 {
        self.reference().and_then(|l| l.volume()).map(|v| v.spacing()[axis].max(0.1)).unwrap_or(1.0)
    }

    /// Queue GPU uploads for layers whose data changed.
    fn sync_gpu(&mut self) {
        let mut jobs = Vec::new();
        let ids: Vec<u64> = self.layers.iter().map(|l| l.id).collect();
        for l in self.layers.iter_mut() {
            if self.queued.get(&l.id) != Some(&l.version) {
                self.queued.insert(l.id, l.version);
                match &l.data {
                    Data::Volume(v) => {
                        let data = match (&v.rgba, l.style.color_by) {
                            (Some(rgba), ColorBy::Rgb) => VolData::Rgba(rgba.clone()),
                            _ => VolData::Scalar(v.maps[l.style.map.min(v.maps.len() - 1)].data.clone()),
                        };
                        jobs.push(Job::Volume { id: l.id, version: l.version, dims: v.dims, data, nearest: l.style.nearest });
                        self.lut_keys.remove(&l.id);
                    }
                    _ => {
                        let data = l.vertices();
                        jobs.push(Job::Vertices { id: l.id, version: l.version, data });
                    }
                }
            }
            if l.volume().is_some() {
                let key = format!("{}{}{:?}{:?}", l.style.cmap, l.style.reverse, l.style.discrete(), l.data_range);
                if self.lut_keys.get(&l.id) != Some(&key) {
                    let lut = l.style.color_table(l.data_range).table;
                    jobs.push(Job::Lut { id: l.id, lut });
                    self.lut_keys.insert(l.id, key);
                }
            }
        }
        // removed layers
        let gone: Vec<u64> = self.queued.keys().filter(|k| !ids.contains(k)).copied().collect();
        for id in gone {
            self.queued.remove(&id);
            self.lut_keys.remove(&id);
            self.glyph_keys.retain(|k, _| k.0 != id);
            self.slab_keys.retain(|k, _| k.0 != id);
            jobs.push(Job::Delete(id));
        }
        if !jobs.is_empty() {
            self.gpu.lock().unwrap().jobs.extend(jobs);
        }
    }

    /// Rebuild the glyphs of the 2D views when the slice, zoom or settings change.
    fn sync_glyphs(&mut self) {
        let mut jobs = Vec::new();
        self.sync_projections();
        for l in &self.layers {
            let Some(v) = l.volume() else { continue };
            if v.model.is_none() {
                continue;
            }
            let proj = self.projections.get(&l.id).map(|(k, p)| (k.clone(), p.clone()));
            // with a projection, the 3D view shows all the projected glyphs (key axis 3)
            {
                let key = (l.id, 3);
                let gs = &l.style.glyphs;
                let want = l.visible && gs.show_3d && proj.is_some();
                if !want {
                    if self.glyph_keys.remove(&key).is_some() {
                        jobs.push(Job::Glyphs { key, data: None });
                    }
                } else {
                    let (pk, p) = proj.clone().unwrap();
                    let sp = v.spacing();
                    let key_s = format!("{pk}|{}|{:?}|{}|{}|{}", gs.scale, gs.resolution, gs.min_value, gs.size_by_value, l.version);
                    if self.glyph_keys.get(&key) != Some(&key_s) {
                        let req = GlyphRequest { only: Some(p), all: true, axis: 2, pos: 0.0, window: [(0.0, 0.0); 2], mm_per_px: (sp[0] + sp[1]) / 40.0, max_glyphs: usize::MAX };
                        jobs.push(Job::Glyphs { key, data: glyphs::build(v, l.style.map, gs, &req, &mut self.spheres) });
                        self.glyph_keys.insert(key, key_s);
                    }
                }
            }
            for axis in 0..3 {
                let r = self.view_rects[axis + 1];
                let in_2d = self.layout == Layout::Quad && r.is_positive();
                let visible = l.visible && l.style.glyphs.show && (in_2d || (l.style.glyphs.show_3d && proj.is_none() && self.show_slice_3d[axis]));
                let key = (l.id, axis);
                if !visible {
                    if self.glyph_keys.remove(&key).is_some() {
                        jobs.push(Job::Glyphs { key, data: None });
                    }
                    continue;
                }
                let (u, w) = match axis {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                let (window, mm_per_px) = if in_2d {
                    let view = &self.views[axis];
                    let half = [r.width() / 2.0, r.height() / 2.0];
                    let a = view.to_world([-half[0], -half[1]], self.cursor);
                    let b = view.to_world([half[0], half[1]], self.cursor);
                    ([(a[u].min(b[u]), a[u].max(b[u])), (a[w].min(b[w]), a[w].max(b[w]))], view.mm_per_px)
                } else {
                    // no 2D view: the whole slice, at a fixed resolution
                    let (lo, hi) = v.bounds();
                    let sp = v.spacing();
                    ([(lo[u], hi[u]), (lo[w], hi[w])], (sp[u] + sp[w]) / 40.0)
                };
                let gs = &l.style.glyphs;
                let key_s = format!(
                    "{:.3}|{:.1},{:.1},{:.1},{:.1}|{:.4}|{}|{:?}|{}|{}|{}",
                    self.cursor[axis], window[0].0, window[0].1, window[1].0, window[1].1, mm_per_px, gs.scale, gs.resolution,
                    gs.min_value, gs.size_by_value, l.version
                ) + proj.as_ref().map(|p| p.0.as_str()).unwrap_or("");
                if self.glyph_keys.get(&key) == Some(&key_s) {
                    continue;
                }
                let req = GlyphRequest { only: proj.as_ref().map(|p| p.1.clone()), all: false, axis, pos: self.cursor[axis], window, mm_per_px, max_glyphs: if in_2d { 12000 } else { 30000 } };
                let data = glyphs::build(v, l.style.map, gs, &req, &mut self.spheres);
                jobs.push(Job::Glyphs { key, data });
                self.glyph_keys.insert(key, key_s);
            }
        }
        if !jobs.is_empty() {
            self.gpu.lock().unwrap().jobs.extend(jobs);
        }
    }

    /// Recompute the *Project on tract* voxels when the tractogram or its filters change.
    fn sync_projections(&mut self) {
        let mut keep_ids = Vec::new();
        for l in &self.layers {
            let (Some(v), Some(name)) = (l.volume(), l.style.glyphs.project.as_ref()) else { continue };
            if v.model.is_none() {
                continue;
            }
            let Some(tl) = self.layers.iter().find(|t| &t.name == name && matches!(t.data, Data::Tracts(_))) else { continue };
            let Data::Tracts(t) = &tl.data else { continue };
            let s = &tl.style;
            let key = format!("{}|{}|{}|{:?}|{}|{}", tl.id, tl.visible, s.percent, s.len_range, l.id, l.version);
            keep_ids.push(l.id);
            if self.projections.get(&l.id).is_some_and(|(k, _)| *k == key) {
                continue;
            }
            let p = if tl.visible { glyphs::project(v, t, |i| crate::scene::streamline_shown(s, tl.lengths.as_deref(), i)) } else { glyphs::Projection::default() };
            self.projections.insert(l.id, (key, std::sync::Arc::new(p)));
        }
        self.projections.retain(|id, _| keep_ids.contains(id));
    }

    /// Extract the streamline pieces of each 2D view's slab when the slice or the data change.
    /// Streamline pieces near each slice, for the 2D views. They are extracted in background
    /// threads: the views keep the previous pieces until the new ones arrive, so moving the
    /// cursor never blocks the interface.
    fn sync_slabs(&mut self, ctx: &egui::Context) {
        let mut jobs = Vec::new();
        let quad = self.layout == Layout::Quad;
        let wanted = |l: &Layer| quad && l.visible && self.slab > 0.0;
        while let Ok((key, k, sub)) = self.slab_rx.try_recv() {
            self.slab_busy.remove(&key);
            if self.layers.iter().any(|l| l.id == key.0 && wanted(l)) {
                jobs.push(Job::Glyphs { key, data: Some(crate::scene::Vertices::Lines(sub)) });
                self.slab_keys.insert(key, k);
            }
        }
        for l in self.layers.iter_mut() {
            if !matches!(l.data, Data::Tracts(_)) {
                continue;
            }
            let on = quad && l.visible && self.slab > 0.0;
            for axis in 0..3 {
                let key = (l.id, 10 + axis);
                if !on {
                    if self.slab_keys.remove(&key).is_some() {
                        jobs.push(Job::Glyphs { key, data: None });
                    }
                    continue;
                }
                let (lo, hi) = (self.cursor[axis] - self.slab / 2.0, self.cursor[axis] + self.slab / 2.0);
                let k = format!("{lo}|{hi}|{}", l.version);
                if self.slab_keys.get(&key) == Some(&k) || self.slab_busy.contains(&key) {
                    continue;
                }
                let verts = l.vertices();
                if !matches!(verts.as_ref(), crate::scene::Vertices::Lines(_)) {
                    continue;
                }
                self.slab_busy.insert(key);
                let (tx, ctx) = (self.slab_tx.clone(), ctx.clone());
                crate::platform::spawn(move || {
                    let crate::scene::Vertices::Lines(buf) = verts.as_ref() else { return };
                    let t = crate::platform::Instant::now();
                    let sub = crate::scene::slab_lines(buf, axis, lo, hi);
                    if std::env::var_os("TV_PROFILE").is_some() {
                        eprintln!("slab axis {axis}: {:.1} ms, {} of {} bytes", t.elapsed().as_secs_f64() * 1e3, sub.len(), buf.len());
                    }
                    let _ = tx.send((key, k, sub));
                    ctx.request_repaint();
                });
            }
        }
        if !jobs.is_empty() {
            self.gpu.lock().unwrap().jobs.extend(jobs);
        }
    }

    fn slice_quad(v: &crate::data::Volume, axis: usize, pos: f32) -> [V3; 4] {
        let (mut lo, mut hi) = v.bounds();
        let sp = v.spacing();
        let pad = sp.iter().cloned().fold(0.0f32, f32::max);
        for k in 0..3 {
            lo[k] -= pad;
            hi[k] += pad;
        }
        let (u, w) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let mut q = [[0.0f32; 3]; 4];
        for (i, (a, b)) in [(lo[u], lo[w]), (hi[u], lo[w]), (hi[u], hi[w]), (lo[u], hi[w])].into_iter().enumerate() {
            q[i][axis] = pos;
            q[i][u] = a;
            q[i][w] = b;
        }
        q
    }

    fn slices_for(&self, axes: &[usize], in3d: bool) -> Vec<Slice> {
        let mut out = Vec::new();
        for l in self.layers.iter().filter(|l| l.visible) {
            let Some(v) = l.volume() else { continue };
            if in3d && !l.style.show_slices_3d {
                continue;
            }
            let window = l.style.color_window(l.data_range);
            for &a in axes {
                // a slice outside the volume is not drawn
                let (lo, hi) = v.bounds();
                if self.cursor[a] < lo[a] - 1.0 || self.cursor[a] > hi[a] + 1.0 {
                    continue;
                }
                out.push(Slice {
                    id: l.id,
                    inv: math::invert(&v.affine),
                    dims: v.dims,
                    window,
                    opacity: l.style.opacity,
                    hide: l.style.hide_below,
                    rgba: v.rgba.is_some() && l.style.color_by == ColorBy::Rgb,
                    quad: Self::slice_quad(v, a, self.cursor[a]),
                });
            }
        }
        out
    }

    /// Volumes rendered in the 3D view (`volume_render`).
    fn volume_renders(&self) -> Vec<crate::render::VolRender> {
        self.layers
            .iter()
            .filter(|l| l.visible)
            .filter_map(|l| {
                let mode = l.style.volume_render?;
                let v = l.volume().filter(|v| v.rgba.is_none())?;
                Some(crate::render::VolRender {
                    id: l.id,
                    affine: v.affine,
                    inv: math::invert(&v.affine),
                    dims: v.dims,
                    window: l.style.color_window(l.data_range),
                    opacity: l.style.opacity,
                    mode: if mode == crate::scene::VolumeRender::Mip { 0 } else { 1 },
                })
            })
            .collect()
    }

    fn object_items(&self) -> Vec<Item> {
        let mut items = Vec::new();
        for l in self.layers.iter().filter(|l| l.visible) {
            match &l.data {
                Data::Tracts(_) => items.push(Item::Lines { id: l.id, opacity: l.style.opacity, width: l.style.line_width, look: look(&l.style) }),
                Data::Mesh(_) => items.push(Item::Mesh { id: l.id, opacity: l.style.opacity, look: look(&l.style) }),
                Data::Volume(_) => {}
            }
        }
        items
    }

    /// Streamline segments the 3D view can draw within its time budget while the view moves.
    fn lod_budget(&self, capture: bool) -> Option<usize> {
        const MOVING_MS: f32 = 25.0;
        let moving = self.last_motion.is_some_and(|t| t.elapsed() < LOD_HOLD);
        if let Some(n) = std::env::var("TV_FORCE_LOD").ok().and_then(|v| v.parse().ok()) {
            return Some(n);
        }
        if capture || !moving || self.gif.is_some() {
            return None;
        }
        let (ns, gles) = {
            let g = self.gpu.lock().unwrap();
            (g.ns_per_segment, g.gles)
        };
        let total: usize = self.layers.iter().filter(|l| l.visible && matches!(l.data, Data::Tracts(_))).count().max(1);
        if ns <= 0.0 {
            // no GPU timer (OpenGL ES): a fixed budget for phones
            return gles.then_some(300_000 / total);
        }
        Some(((MOVING_MS as f64 * 1e6 / ns) as usize / total).max(100_000))
    }

    fn frame3d(&self, w: f32, h: f32, capture: bool) -> ViewFrame {
        let axes: Vec<usize> = (0..3).filter(|&a| self.show_slice_3d[a]).collect();
        let mut clip = Clip::default();
        if self.clip_mode > 0 {
            clip.mode = self.clip_mode;
            clip.half = self.clip_half;
            for &a in &axes {
                let mut n = [0.0f32; 3];
                let s = if self.clip_flip { -1.0 } else { 1.0 };
                n[a] = s;
                clip.planes[clip.n as usize] = [n[0], n[1], n[2], s * self.cursor[a]];
                clip.n += 1;
            }
        }
        let mut items = self.object_items();
        for l in self.layers.iter().filter(|l| l.visible && l.style.glyphs.show_3d) {
            if self.projections.contains_key(&l.id) {
                items.push(Item::Glyphs { key: (l.id, 3) });
                continue;
            }
            if !l.style.glyphs.show {
                continue;
            }
            if l.volume().map(|v| v.model.is_some()).unwrap_or(false) {
                for &a in &axes {
                    items.push(Item::Glyphs { key: (l.id, a) });
                }
            }
        }
        let view = self.cam.view();
        ViewFrame {
            view,
            proj: self.cam.proj((w / h.max(1.0)) as f64),
            bg: self.bg,
            clip,
            items,
            slices: self.slices_for(&axes, true),
            volumes: self.volume_renders(),
            slices_under: false,
            capture,
            ambient: 0.25,
            max_segments: self.lod_budget(capture),
        }
    }

    fn frame2d(&self, axis: usize, w: f32, h: f32) -> ViewFrame {
        let v = &self.views[axis];
        let mut clip = Clip { mode: 1, half: self.slab / 2.0, n: 1, ..Default::default() };
        let mut n = [0.0f32; 4];
        n[axis] = 1.0;
        n[3] = self.cursor[axis];
        clip.planes[0] = n;
        let mut items = Vec::new();
        if self.slab > 0.0 {
            for it in self.object_items() {
                match it {
                    // tracts: only the pieces crossing the slab, extracted on the CPU
                    Item::Lines { id, opacity, width, .. } => items.push(Item::SubLines { key: (id, 10 + axis), opacity, width }),
                    other => items.push(other),
                }
            }
        }
        for l in self.layers.iter().filter(|l| l.visible && l.style.glyphs.show) {
            if l.volume().map(|v| v.model.is_some()).unwrap_or(false) {
                items.push(Item::Glyphs { key: (l.id, axis) });
            }
        }
        ViewFrame {
            view: v.view(self.cursor),
            proj: v.proj(w, h),
            bg: [0.0, 0.0, 0.0],
            clip,
            items,
            slices: self.slices_for(&[axis], false),
            volumes: Vec::new(),
            slices_under: true,
            capture: false,
            ambient: 0.8,
            max_segments: None,
        }
    }

    fn paint_view(&self, ui: &mut egui::Ui, rect: Rect, frame: ViewFrame) {
        let gpu = self.gpu.clone();
        let cb = eframe::egui_glow::CallbackFn::new(move |info, painter| {
            let vp = info.viewport_in_pixels();
            // the clip rect given by egui covers the whole panel: restrict clears to this view
            unsafe {
                use eframe::glow::HasContext;
                painter.gl().scissor(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
            }
            let mut g = gpu.lock().unwrap();
            let t = crate::platform::Instant::now();
            g.paint(painter.gl(), &frame, [vp.width_px as f32, vp.height_px as f32]);
            if std::env::var_os("TV_PROFILE").is_some() {
                unsafe { eframe::glow::HasContext::finish(painter.gl().as_ref()) };
                eprintln!("paint {} {}x{}: {:.1} ms", if frame.slices_under { "2D" } else { "3D" }, vp.width_px, vp.height_px, t.elapsed().as_secs_f64() * 1e3);
            }
        });
        ui.painter().add(egui::PaintCallback { rect, callback: Arc::new(cb) });
    }

    fn view3d(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let shift = ui.input(|i| i.modifiers.shift);
        // two fingers: pinch zooms, moving pans
        let touch = ui.input(|i| i.multi_touch()).filter(|_| ui.rect_contains_pointer(rect));
        if let (Some(t), None) = (touch, &self.gif) {
            if t.zoom_delta > 0.0 {
                self.cam.zoom(1.0 / t.zoom_delta as f64);
            }
            self.cam.pan(t.translation_delta.x as f64, t.translation_delta.y as f64, rect.height() as f64);
        } else if self.gif.is_none() {
            if resp.dragged_by(egui::PointerButton::Primary) && !shift {
                let d = resp.drag_delta();
                self.cam.orbit(d.x as f64, d.y as f64);
            } else if resp.dragged_by(egui::PointerButton::Middle) || (resp.dragged_by(egui::PointerButton::Primary) && shift) {
                let d = resp.drag_delta();
                self.cam.pan(d.x as f64, d.y as f64, rect.height() as f64);
            } else if resp.dragged_by(egui::PointerButton::Secondary) {
                self.cam.zoom((resp.drag_delta().y as f64 * 0.01).exp());
            }
            if resp.hovered() {
                let s = wheel(ui) * 40.0;
                if s != 0.0 {
                    self.cam.zoom((-s as f64 * 0.002).exp());
                }
            }
            if resp.double_clicked() {
                if let Some((lo, hi)) = self.scene_bounds() {
                    self.cam.fit(lo, hi);
                }
            }
        }
        let capture = self.gif.as_ref().map(|g| !g.waiting).unwrap_or(false);
        if capture {
            if let Some(g) = self.gif.as_mut() {
                g.waiting = true;
            }
        }
        let f = self.frame3d(rect.width(), rect.height(), capture);
        self.paint_view(ui, rect, f);
        let p = ui.painter_at(rect);
        if self.show_axes {
            // orientation marker, oriented like the camera
            let o = Pos2::new(rect.left() + 45.0, rect.bottom() - 45.0);
            for (k, lab) in ["R", "A", "S"].iter().enumerate() {
                let col = ui::AXIS_COLORS[k];
                let d = Vec2::new(self.cam.right[k] as f32, -(self.cam.up[k] as f32)) * 30.0;
                p.line_segment([o, o + d], Stroke::new(2.5, col));
                p.text(o + d * 1.3, egui::Align2::CENTER_CENTER, *lab, egui::FontId::proportional(12.0), col);
            }
        }
        self.legend(ui, rect);
    }

    /// Colorbar of the selected layer, at the bottom right of the 3D view.
    fn legend(&self, ui: &egui::Ui, rect: Rect) {
        let shown = |l: &&Layer| l.visible && uses_cmap(l) && l.style.show_bar;
        // a layer given a legend title, else the selected layer, else the first one with colors
        let titled = self.layers.iter().filter(shown).find(|l| l.style.legend.is_some());
        let selected = self.selected.and_then(|id| self.layers.iter().find(|l| l.id == id)).filter(shown);
        let Some(l) = titled.or(selected).or_else(|| self.layers.iter().find(shown)) else { return };
        if rect.width() < 320.0 {
            return;
        }
        let pal = ui::palette(ui);
        let array = l.color_array().map(|a| a.name.clone()).unwrap_or_default();
        let w = 260.0;
        const MAX_ROWS: usize = 12;
        let classes = l.style.discrete().map(|d| &d.classes);
        let h = match classes {
            Some(c) => 34.0 + 17.0 * (c.len().min(MAX_ROWS) + (c.len() > MAX_ROWS) as usize).max(1) as f32,
            None => 64.0,
        };
        let r = Rect::from_min_size(Pos2::new(rect.right() - 16.0 - w, rect.bottom() - 16.0 - h), Vec2::new(w, h));
        let p = ui.painter_at(rect);
        p.rect(r, 8.0, pal.panel.gamma_multiply(0.95), Stroke::new(1.0, pal.border), egui::StrokeKind::Inside);
        let title = match &l.style.legend {
            Some(t) => t.clone(),
            None if array.is_empty() => l.name.clone(),
            None => format!("{} — {}", l.name, array),
        };
        let tr = Rect::from_min_size(r.min + Vec2::new(10.0, 8.0), Vec2::new(w - 20.0, 16.0));
        let mut job = egui::text::LayoutJob::simple_singleline(title, egui::FontId::proportional(12.5), pal.text);
        job.wrap = egui::text::TextWrapping::truncate_at_width(w - 20.0);
        p.galley(tr.min, p.layout_job(job), pal.text);
        if let Some(classes) = classes {
            let font = egui::FontId::proportional(11.5);
            for (i, c) in classes.iter().take(MAX_ROWS).enumerate() {
                let y = r.top() + 30.0 + 17.0 * i as f32;
                let sw = Rect::from_min_size(Pos2::new(r.left() + 10.0, y + 2.0), Vec2::new(14.0, 11.0));
                if c.hidden {
                    p.rect_stroke(sw, 2.0, Stroke::new(1.0, pal.muted), egui::StrokeKind::Inside);
                } else {
                    p.rect(sw, 2.0, rgb32(c.color), Stroke::new(1.0, pal.border), egui::StrokeKind::Inside);
                }
                let label = crate::discrete::Discrete::class_label(c) + if c.hidden { " (empty)" } else { "" };
                p.text(Pos2::new(r.left() + 32.0, y + 7.5), egui::Align2::LEFT_CENTER, label, font.clone(), if c.hidden { pal.muted } else { pal.text });
            }
            if classes.len() > MAX_ROWS {
                let y = r.top() + 30.0 + 17.0 * MAX_ROWS as f32;
                p.text(Pos2::new(r.left() + 32.0, y + 7.5), egui::Align2::LEFT_CENTER, format!("… {} more", classes.len() - MAX_ROWS), font, pal.muted);
            }
            return;
        }
        let bar = Rect::from_min_size(r.min + Vec2::new(10.0, 28.0), Vec2::new(w - 20.0, 10.0));
        ui::paint_cmap(&p, bar, &l.style.cmap, l.style.reverse);
        let small = egui::FontId::proportional(11.0);
        p.text(Pos2::new(bar.left(), bar.bottom() + 4.0), egui::Align2::LEFT_TOP, fmt_val(l.style.clim.0), small.clone(), pal.muted);
        p.text(Pos2::new(bar.right(), bar.bottom() + 4.0), egui::Align2::RIGHT_TOP, fmt_val(l.style.clim.1), small, pal.muted);
    }

    fn view2d(&mut self, ui: &mut egui::Ui, rect: Rect, axis: usize) {
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let (shift, ctrl) = ui.input(|i| (i.modifiers.shift, i.modifiers.command));
        let c = rect.center();
        let off = |p: Pos2| [p.x - c.x, p.y - c.y];
        let touch = ui.input(|i| i.multi_touch()).filter(|_| ui.rect_contains_pointer(rect));
        if let Some(t) = touch {
            // two fingers: pinch zooms, moving pans
            let v = &mut self.views[axis];
            if t.zoom_delta > 0.0 {
                v.mm_per_px /= t.zoom_delta;
            }
            let (r, u) = v.basis();
            let d = t.translation_delta;
            v.center = math::sub(v.center, math::add(math::scale(r, d.x * v.mm_per_px), math::scale(u, -d.y * v.mm_per_px)));
        } else if (resp.clicked() || resp.dragged_by(egui::PointerButton::Primary)) && !shift {
            if let Some(p) = resp.interact_pointer_pos() {
                let w = self.views[axis].to_world(off(p), self.cursor);
                for k in 0..3 {
                    if k != axis {
                        self.cursor[k] = w[k];
                    }
                }
            }
        } else if resp.dragged_by(egui::PointerButton::Middle) || (resp.dragged_by(egui::PointerButton::Primary) && shift) {
            let d = resp.drag_delta();
            let v = &mut self.views[axis];
            let (r, u) = v.basis();
            v.center = math::sub(v.center, math::add(math::scale(r, d.x * v.mm_per_px), math::scale(u, -d.y * v.mm_per_px)));
        } else if resp.dragged_by(egui::PointerButton::Secondary) {
            let v = &mut self.views[axis];
            v.mm_per_px *= (resp.drag_delta().y * 0.01).exp();
        }
        if resp.hovered() {
            let s = wheel(ui);
            if s != 0.0 {
                if ctrl {
                    // zoom around the pointer
                    let v = &mut self.views[axis];
                    if let Some(p) = resp.hover_pos() {
                        let before = v.to_world(off(p), self.cursor);
                        v.mm_per_px *= (-s * 0.004).exp();
                        let after = v.to_world(off(p), self.cursor);
                        v.center = math::add(v.center, math::sub(before, after));
                    }
                } else {
                    let step = self.slice_step(axis) * if shift { 5.0 } else { 1.0 };
                    self.cursor[axis] += step * s.signum();
                }
            }
        }
        if resp.double_clicked() {
            if let Some((lo, hi)) = self.scene_bounds() {
                self.views[axis].fit(lo, hi, rect.width(), rect.height());
            }
        }
        let f = self.frame2d(axis, rect.width(), rect.height());
        self.paint_view(ui, rect, f);

        // dashed cross in the colors of the other two axes, title and orientation letters
        let p = ui.painter_at(rect);
        let v = &self.views[axis];
        let s = v.to_screen(self.cursor);
        let sp = Pos2::new(c.x + s[0], c.y + s[1]);
        let (r, u) = v.basis();
        let horiz_axis = (0..3).find(|&k| u[k] != 0.0).unwrap();
        let vert_axis = (0..3).find(|&k| r[k] != 0.0).unwrap();
        p.extend(egui::Shape::dashed_line(&[Pos2::new(rect.left(), sp.y), Pos2::new(rect.right(), sp.y)], Stroke::new(1.0, ui::AXIS_COLORS[horiz_axis]), 6.0, 4.0));
        p.extend(egui::Shape::dashed_line(&[Pos2::new(sp.x, rect.top()), Pos2::new(sp.x, rect.bottom())], Stroke::new(1.0, ui::AXIS_COLORS[vert_axis]), 6.0, 4.0));
        let tc = Color32::from_rgb(0xe6, 0xe9, 0xef);
        let neg = |d: V3| [-d[0], -d[1], -d[2]];
        use egui::Align2 as A;
        ui::pill(&p, Pos2::new(rect.left() + 8.0, c.y), A::LEFT_CENTER, letter(neg(r)), tc, 12.5);
        ui::pill(&p, Pos2::new(rect.right() - 8.0, c.y), A::RIGHT_CENTER, letter(r), tc, 12.5);
        ui::pill(&p, Pos2::new(c.x, rect.top() + 8.0), A::CENTER_TOP, letter(u), tc, 12.5);
        ui::pill(&p, Pos2::new(c.x, rect.bottom() - 8.0), A::CENTER_BOTTOM, letter(neg(u)), tc, 12.5);
        let title = format!("{} · {} = {} mm", v.name(), ["x", "y", "z"][axis], fmt_mm(self.cursor[axis]));
        ui::pill(&p, rect.left_top() + Vec2::new(6.0, 6.0), A::LEFT_TOP, &title, ui::AXIS_COLORS[axis], 12.0);
    }

    fn status_text(&self) -> String {
        let (mut nt, mut nm, mut nv, mut pts, mut sl, mut sub) = (0, 0, 0, 0usize, 0usize, false);
        for l in &self.layers {
            match &l.data {
                Data::Tracts(t) => {
                    nt += 1;
                    pts += t.points.len();
                    sl += t.n_streamlines();
                    sub |= t.subsampled.is_some();
                }
                Data::Mesh(m) => {
                    nm += 1;
                    pts += m.points.len();
                }
                Data::Volume(_) => nv += 1,
            }
        }
        if self.layers.is_empty() {
            return "No data loaded".into();
        }
        let mut parts = Vec::new();
        if nm > 0 {
            parts.push(format!("{nm} mesh(es)"));
        }
        if nv > 0 {
            parts.push(format!("{nv} volume(s)"));
        }
        if nt > 0 {
            parts.push(format!("{nt} tractogram(s)"));
        }
        if pts > 0 {
            parts.push(format!("{} points", thousands(pts)));
        }
        if sl > 0 {
            parts.push(format!("{} streamlines{}", thousands(sl), if sub { " (subsampled at loading)" } else { "" }));
        }
        parts.push("RAS frame".into());
        let c = self.cursor;
        let mut s = parts.join(" · ");
        s += &format!("   |   cursor ({:.1}, {:.1}, {:.1}) mm", c[0], c[1], c[2]);
        for l in self.layers.iter().filter(|l| l.visible) {
            if let Some(v) = l.volume() {
                if let Some(val) = v.sample(l.style.map, c) {
                    let ijk = math::apply_f32(&math::invert(&v.affine), c);
                    s += &format!(" · {} = {} [{:.0} {:.0} {:.0}]", l.name, fmt_val(val), ijk[0], ijk[1], ijk[2]);
                }
            }
        }
        s
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        let pal = ui::palette(ui);
        let small = |t: &str| egui::RichText::new(t).size(11.0).color(pal.muted).extra_letter_spacing(0.6);
        let narrow = self.mobile || ui.available_width() < 1000.0;
        // narrow screens: the toolbar wraps onto several rows
        let bar = |ui: &mut egui::Ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
            if ui::button(ui, Some(Icon::Panel), "", self.side_open).on_hover_text("Layers and slices").clicked() {
                self.side_open = !self.side_open;
            }
            if !narrow {
                ui.label(egui::RichText::new("TractViewer").size(14.0).strong());
                ui.add_space(6.0);
            }
            if ui::button(ui, Some(Icon::Folder), "Open", false).on_hover_text("Add files (or drop them on the window)").clicked() {
                #[cfg(target_arch = "wasm32")]
                crate::web::open_dialog();
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.browser = Some((FileBrowser::new(Mode::Open, self.last_dir.clone()).with_recent(&self.recent_dirs), Purpose::Open));
                }
            }
            if !narrow {
                ui.separator();
                ui.label(small("VIEW"));
            }
            let letters = ["L", "A", "S", "R", "P", "I"];
            let tips = ["View from the left", "View from the front", "View from above", "View from the right", "View from behind", "View from below"];
            if let Some(i) = ui::segmented(ui, &letters, None, 26.0, &tips) {
                self.cam.preset(letters[i].chars().next().unwrap());
            }
            if ui::button(ui, Some(Icon::Refresh), "", false).on_hover_text("Reset the views (fit all)").clicked() {
                self.fit_all();
            }
            if !narrow {
                ui.separator();
                ui.label(small("LAYOUT"));
            }
            let cur = if self.layout == Layout::Quad { 1 } else { 0 };
            match ui::segmented(ui, &["3D", "2×2"], Some(cur), 32.0, &["3D view only", "3D view and the three slices"]) {
                Some(0) => self.layout = Layout::Only3D,
                Some(1) => self.layout = Layout::Quad,
                _ => {}
            }
            let r = ui::button(ui, Some(Icon::Sliders), "Display", false);
            egui::Popup::menu(&r).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
                ui.set_min_width(220.0);
                ui::field(ui, "Theme");
                egui::global_theme_preference_buttons(ui);
                ui.horizontal(|ui| {
                    ui.label("3D background");
                    color_button(ui, &mut self.bg);
                });
                ui.checkbox(&mut self.show_axes, "Orientation axes");
                if let Some(r) = self.gpu.lock().unwrap().renderer.clone() {
                    ui.separator();
                    ui.label(egui::RichText::new(format!("OpenGL: {r}")).size(11.0).color(pal.muted));
                }
            });
            self.update_ui(ui);
            if self.pending > 0 {
                ui.spinner();
                ui.label(egui::RichText::new(format!("Loading {} file(s)…", self.pending)).color(pal.muted));
            }
            let mut right = |ui: &mut egui::Ui| {
                let g = ui::button(ui, Some(Icon::Refresh), "GIF", self.gif.is_some()).on_hover_text("Record a rotation of the 3D view");
                egui::Popup::menu(&g).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
                    ui.set_min_width(240.0);
                    ui.add(egui::Slider::new(&mut self.gif_frames, 12..=360).text("frames"));
                    ui.add(egui::Slider::new(&mut self.gif_fps, 5..=50).text("fps"));
                    ui.add(egui::Slider::new(&mut self.gif_width, 160..=1280).text("width"));
                    if ui.button("Record rotation…").clicked() {
                        if crate::platform::SAVE_DIALOG {
                            self.browser = Some((
                                FileBrowser::new(Mode::Save { default_name: "rotation.gif".into(), ext: ".gif" }, self.last_dir.clone()).with_recent(&self.recent_dirs),
                                Purpose::Gif,
                            ));
                        } else {
                            self.direct_save = Some((Purpose::Gif, PathBuf::from("rotation.gif")));
                        }
                        ui.close();
                    }
                });
                if ui::button(ui, Some(Icon::Camera), "PNG", false).on_hover_text("Save a screenshot of the views").clicked() {
                    if crate::platform::SAVE_DIALOG {
                        self.browser = Some((
                            FileBrowser::new(Mode::Save { default_name: "tractviewer.png".into(), ext: ".png" }, self.last_dir.clone()).with_recent(&self.recent_dirs),
                            Purpose::Png,
                        ));
                    } else {
                        self.direct_save = Some((Purpose::Png, PathBuf::from("tractviewer.png")));
                    }
                }
                ui.separator();
                if ui::button(ui, Some(Icon::Panel), "Layer panel", self.panel_open).clicked() {
                    self.panel_open = !self.panel_open;
                }
            };
            if narrow {
                right(ui);
            } else {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right);
            }
        };
        if narrow {
            ui.horizontal_wrapped(bar);
        } else {
            ui.horizontal(bar);
        }
    }

    /// Update notice in the toolbar: check, download, install and restart.
    fn update_ui(&mut self, ui: &mut egui::Ui) {
        let pal = ui::palette(ui);
        let ctx = ui.ctx().clone();
        let batch = self.snapshot.is_some() || self.record.is_some() || self.snapshot_full;
        match &mut self.update {
            UpdateState::Idle => {
                self.update = match self.update_kind.clone() {
                    Some(kind) if !batch => {
                        let (tx, rx) = channel();
                        crate::platform::spawn(move || {
                            let _ = tx.send(updater::check(&kind));
                            ctx.request_repaint();
                        });
                        UpdateState::Checking(rx)
                    }
                    _ => UpdateState::Done,
                };
            }
            UpdateState::Checking(rx) => match rx.try_recv() {
                Ok(Some(u)) => self.update = UpdateState::Available(u),
                Ok(None) | Err(std::sync::mpsc::TryRecvError::Disconnected) => self.update = UpdateState::Done,
                Err(_) => {}
            },
            UpdateState::Available(u) => {
                let tip = format!("TractViewer {} is available (this is {}). Download it, then restart.\n{}", u.version, crate::VERSION, u.notes_url);
                if ui::button(ui, Some(Icon::Refresh), &format!("Update to {}", u.version), true).on_hover_text(tip).clicked() {
                    let u = u.clone();
                    let (tx, rx) = channel();
                    let c = ctx.clone();
                    let job = u.clone();
                    crate::platform::spawn(move || {
                        let _ = tx.send(updater::download(&job));
                        c.request_repaint();
                    });
                    self.update = UpdateState::Downloading(u, rx);
                }
            }
            UpdateState::Downloading(u, rx) => match rx.try_recv() {
                Ok(Ok(path)) => self.update = UpdateState::Ready(path),
                Ok(Err(e)) => self.update = UpdateState::Failed(e),
                Err(_) => {
                    let done = std::fs::metadata(updater::download_path(u)).map(|m| m.len()).unwrap_or(0);
                    let pct = if u.size > 0 { format!(" {:.0} %", 100.0 * done as f64 / u.size as f64) } else { String::new() };
                    ui.spinner();
                    ui.label(egui::RichText::new(format!("Downloading {}…{pct}", u.version)).color(pal.muted));
                    ctx.request_repaint_after(std::time::Duration::from_millis(250));
                }
            },
            UpdateState::Ready(path) => {
                if ui::button(ui, Some(Icon::Refresh), "Restart to update", true).on_hover_text("Install the update and restart TractViewer").clicked() {
                    match self.update_kind.as_ref().map(|k| updater::apply(path, k)) {
                        Some(Ok(())) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                        Some(Err(e)) => self.update = UpdateState::Failed(e),
                        None => {}
                    }
                }
            }
            UpdateState::Failed(e) => {
                ui.label(egui::RichText::new("Update failed").color(pal.danger)).on_hover_text(e.clone());
            }
            UpdateState::Done => {}
        }
    }

    fn layer_list(&mut self, ui: &mut egui::Ui) {
        let pal = ui::palette(ui);
        ui::section(ui, "Layers");
        if self.layers.is_empty() {
            ui.label(egui::RichText::new("Click Open or drop files on the window.").color(pal.muted));
            ui.label(egui::RichText::new(format!("Formats: {}", io::EXTENSIONS.join(" "))).size(11.0).color(pal.muted));
            return;
        }
        let vols: Vec<usize> = (0..self.layers.len()).filter(|&i| self.layers[i].volume().is_some()).collect();
        let others: Vec<usize> = (0..self.layers.len()).filter(|&i| self.layers[i].volume().is_none()).collect();
        let mut action: Option<Action> = None;
        let mut rows: Vec<(usize, Rect)> = Vec::new();
        for (title, idx) in [("Volumes", vols), ("Surfaces & tracts", others)] {
            if idx.is_empty() {
                continue;
            }
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new(format!("{}  ({})", title.to_uppercase(), idx.len()))
                    .size(11.0)
                    .color(pal.muted)
                    .strong()
                    .extra_letter_spacing(0.6),
            );
            for i in idx {
                let r = self.layer_row(ui, i, &mut action);
                rows.push((i, r));
            }
        }
        // drag a layer by its name to change the drawing order
        if let Some(from) = self.drag_layer {
            let pointer = ui.input(|i| i.pointer.hover_pos());
            let released = ui.input(|i| i.pointer.any_released());
            let target = pointer.and_then(|p| rows.iter().find(|(_, r)| p.y >= r.top() && p.y < r.bottom()).copied());
            if let Some((to, r)) = target {
                if to != from {
                    let y = if to > from { r.bottom() } else { r.top() };
                    ui.painter().line_segment([Pos2::new(r.left(), y), Pos2::new(r.right(), y)], Stroke::new(2.0, pal.accent));
                }
            }
            if released {
                if let Some((to, _)) = target {
                    if to != from {
                        action = Some(Action::Move(from, to));
                    }
                }
                self.drag_layer = None;
            }
        }
        match action {
            Some(Action::Remove(i)) => {
                let l = self.layers.remove(i);
                if self.selected == Some(l.id) {
                    self.selected = self.layers.last().map(|l| l.id);
                }
            }
            Some(Action::Move(from, to)) => {
                let l = self.layers.remove(from);
                self.layers.insert(to, l);
            }
            Some(Action::Edit(i)) => {
                self.selected = Some(self.layers[i].id);
                self.panel_open = true;
            }
            None => {}
        }
    }

    fn layer_row(&mut self, ui: &mut egui::Ui, i: usize, action: &mut Option<Action>) -> Rect {
        let pal = ui::palette(ui);
        let bg = ui.painter().add(egui::Shape::Noop);
        let sel = self.selected == Some(self.layers[i].id);
        let dragging = self.drag_layer == Some(i);
        let l = &mut self.layers[i];
        let row = ui.horizontal(|ui| {
            ui.set_min_height(26.0);
            ui.add_space(4.0);
            ui.checkbox(&mut l.visible, "").on_hover_text("Show / hide");
            let (sw, _) = ui.allocate_exact_size(Vec2::new(26.0, 10.0), Sense::hover());
            layer_swatch(ui.painter(), sw, l);
            let w = (ui.available_width() - 50.0).max(20.0);
            let name = ui
                .allocate_ui(Vec2::new(w, 24.0), |ui| ui.add(egui::Label::new(&l.name).truncate().sense(Sense::click_and_drag())))
                .inner;
            let name = name.on_hover_text(format!("{}\n{}\nDrag to reorder", l.data.summary(), l.path.as_ref().map(|p| p.display().to_string()).unwrap_or_default()));
            if name.clicked() {
                self.selected = Some(l.id);
            }
            if name.drag_started() {
                self.drag_layer = Some(i);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(4.0);
                if ui::icon_button(ui, Icon::Close, "Remove").clicked() {
                    *action = Some(Action::Remove(i));
                }
                if ui::icon_button(ui, Icon::Gear, "Settings").clicked() {
                    *action = Some(Action::Edit(i));
                }
            });
        });
        let rect = row.response.rect;
        let fill = if sel {
            pal.accent_soft
        } else if dragging || ui.rect_contains_pointer(rect) {
            pal.bg
        } else {
            Color32::TRANSPARENT
        };
        ui.painter().set(bg, egui::Shape::rect_filled(rect, 6.0, fill));
        rect
    }

    fn layer_panel(&mut self, ui: &mut egui::Ui) {
        let pal = ui::palette(ui);
        let mut close = false;
        let Some(idx) = self.selected.and_then(|id| self.layers.iter().position(|l| l.id == id)) else {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("No layer selected").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui::icon_button(ui, Icon::Collapse, "Hide the panel").clicked() {
                        close = true;
                    }
                });
            });
            ui.label(egui::RichText::new("Select a layer in the list to edit it.").color(pal.muted));
            if close {
                self.panel_open = false;
            }
            return;
        };
        let (kind, tabs): (&str, Vec<&str>) = {
            let l = &self.layers[idx];
            match &l.data {
                Data::Tracts(_) => ("TRACTS", vec!["Color", "Display", "Tracts", "Info"]),
                Data::Mesh(_) => ("SURFACE", vec!["Color", "Display", "Info"]),
                Data::Volume(v) => {
                    let mut t = vec!["Color", "Display"];
                    if v.model.is_some() {
                        t.push("Glyphs");
                    }
                    if v.rgba.is_none() {
                        t.push("Isosurface");
                    }
                    t.push("Info");
                    ("VOLUME", t)
                }
            }
        };
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 90.0).max(40.0);
            ui.allocate_ui(Vec2::new(w, 24.0), |ui| {
                ui.add(egui::Label::new(egui::RichText::new(&self.layers[idx].name).strong().size(13.5)).truncate())
                    .on_hover_text(&self.layers[idx].name);
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui::icon_button(ui, Icon::Collapse, "Hide the panel").clicked() {
                    close = true;
                }
                let g = ui.painter().layout_no_wrap(kind.into(), egui::FontId::proportional(10.0), pal.muted);
                let (r, _) = ui.allocate_exact_size(g.size() + Vec2::new(10.0, 4.0), Sense::hover());
                ui.painter().rect_stroke(r, 4.0, Stroke::new(1.0, pal.border), egui::StrokeKind::Inside);
                ui.painter().galley(r.min + Vec2::new(5.0, 2.0), g, pal.muted);
            });
        });
        self.tab = self.tab.min(tabs.len() - 1);
        ui::tabs(ui, &tabs, &mut self.tab);
        ui.add_space(4.0);
        let tab = tabs[self.tab];
        let mut iso = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let tracts: Vec<String> = self.layers.iter().filter(|t| matches!(t.data, Data::Tracts(_))).map(|t| t.name.clone()).collect();
            let l = &mut self.layers[idx];
            let (mut invalidate, mut reset) = (false, false);
            match tab {
                "Color" => tab_color(ui, l, &mut invalidate, &mut reset),
                "Display" => tab_display(ui, l, &mut invalidate),
                "Tracts" => tab_tracts(ui, l, &mut invalidate),
                "Glyphs" => tab_glyphs(ui, l, &tracts),
                "Isosurface" => iso = tab_iso(ui, l),
                _ => tab_info(ui, l),
            }
            if reset {
                l.refresh_range(true);
            }
            if invalidate {
                l.invalidate();
            }
        });
        if let Some(req) = iso {
            self.iso_request = Some(req);
        }
        self.run_iso();
        if close {
            self.panel_open = false;
        }
    }

    fn run_iso(&mut self) {
        let Some((id, value, smooth)) = self.iso_request.take() else { return };
        self.make_iso(id, value, smooth);
    }

    /// Isosurface of a volume layer, added as a mesh layer; returns its id.
    fn make_iso(&mut self, id: u64, value: f32, smooth: usize) -> Option<u64> {
        let src = self.layers.iter().find(|l| l.id == id)?;
        let v = src.volume()?;
        let t = crate::platform::Instant::now();
        let mesh = crate::iso::isosurface(v, src.style.map, value, smooth);
        if mesh.triangles.is_empty() {
            self.messages.push((format!("No surface at {} in {}", fmt_val(value), src.name), true));
            return None;
        }
        self.messages.push((format!("Isosurface: {} triangles in {:.2} s", mesh.triangles.len(), t.elapsed().as_secs_f32()), false));
        let name = format!("{} iso {}", src.name, fmt_val(value));
        let path = src.path.clone();
        let id = self.next_id;
        self.next_id += 1;
        let mut layer = Layer::new(id, name, path, Data::Mesh(mesh), 0);
        layer.style.solid = [0.95, 0.85, 0.75];
        self.layers.push(layer);
        self.selected = Some(id);
        Some(id)
    }

    /// Isosurfaces requested by the loading parameters, styled by them.
    fn run_iso_queue(&mut self) {
        for (id, value, smooth, prm) in std::mem::take(&mut self.iso_queue) {
            let Some(new) = self.make_iso(id, value, smooth) else { continue };
            let Some(l) = self.layers.iter_mut().find(|l| l.id == new) else { continue };
            let surface = FileParams {
                color: prm.color,
                opacity: prm.opacity,
                style: prm.style.clone(),
                point_size: prm.point_size,
                show_edges: prm.show_edges,
                edge_color: prm.edge_color,
                contour: prm.contour,
                ambient: prm.ambient,
                diffuse: prm.diffuse,
                specular: prm.specular,
                visible: prm.visible,
                ..Default::default()
            };
            apply_params(l, &surface);
        }
    }

    fn global_panel(&mut self, ui: &mut egui::Ui) {
        let pal = ui::palette(ui);
        ui::section(ui, "Slices");
        let bounds = self.reference().and_then(|l| l.data.bounds()).or_else(|| self.scene_bounds());
        for (a, name) in ["Sagittal (x)", "Coronal (y)", "Axial (z)"].iter().enumerate() {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.show_slice_3d[a], "").on_hover_text("Show this slice in the 3D view");
                let (d, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                ui.painter().circle_filled(d.center(), 4.0, ui::AXIS_COLORS[a]);
                ui.label(*name);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("{} mm", fmt_mm(self.cursor[a])));
                });
            });
            ui.spacing_mut().slider_width = ui.available_width();
            if let Some((lo, hi)) = bounds {
                ui.add(egui::Slider::new(&mut self.cursor[a], lo[a]..=hi[a]).show_value(false));
            }
        }
        ui.add_space(4.0);
        ui::field(ui, "2D slab (mm)");
        ui.spacing_mut().slider_width = (ui.available_width() - 60.0).max(40.0);
        ui.add(egui::Slider::new(&mut self.slab, 0.0..=40.0));
        ui::field(ui, "Clip objects");
        let names = ["none", "slab around the slices", "one side of the slices"];
        egui::ComboBox::from_id_salt("clip").width(ui.available_width() - 8.0).selected_text(names[self.clip_mode as usize]).show_ui(ui, |ui| {
            for (k, n) in names.iter().enumerate() {
                ui.selectable_value(&mut self.clip_mode, k as i32, *n);
            }
        });
        if self.clip_mode == 1 {
            ui.add(egui::Slider::new(&mut self.clip_half, 0.5..=50.0).text("half thickness (mm)"));
        } else if self.clip_mode == 2 {
            ui.checkbox(&mut self.clip_flip, "Keep the other side");
        }
        let _ = pal;
    }

    fn handle_browser(&mut self, ctx: &egui::Context) {
        if let Some((purpose, path)) = self.direct_save.take() {
            self.save_to(purpose, path, ctx);
        }
        let Some((b, _)) = self.browser.as_mut() else { return };
        let out = b.ui(ctx);
        let dir = b.dir.clone();
        match out {
            Outcome::None => {}
            Outcome::Cancel => self.browser = None,
            Outcome::Open(paths) => {
                self.browser = None;
                self.remember_dir(dir);
                for p in paths {
                    self.load(p, FileParams::default(), Some(ctx));
                }
            }
            Outcome::Save(path) => {
                let (_, purpose) = self.browser.take().unwrap();
                self.remember_dir(path.parent().map(|p| p.to_path_buf()).unwrap_or(dir));
                self.save_to(purpose, path, ctx);
            }
        }
    }

    fn remember_dir(&mut self, dir: PathBuf) {
        self.recent_dirs.retain(|d| *d != dir);
        self.recent_dirs.insert(0, dir.clone());
        self.recent_dirs.truncate(6);
        self.last_dir = dir;
    }

    fn save_to(&mut self, purpose: Purpose, path: PathBuf, ctx: &egui::Context) {
        {
            {
                match purpose {
                    Purpose::Png => {
                        self.shot_path = Some(path);
                        let slot = self.shot.clone();
                        let c = ctx.clone();
                        ctx.request_screenshot(move |img| {
                            *slot.lock().unwrap() = Some(img);
                            c.request_repaint();
                        });
                    }
                    Purpose::Gif => {
                        self.gif = Some(GifJob { path, frames: self.gif_frames, done: 0, images: Vec::new(), start_cam: self.cam.clone(), waiting: false });
                    }
                    Purpose::Open => {}
                }
            }
        }
    }

    fn handle_screenshot(&mut self, ctx: &egui::Context) {
        let Some(img) = self.shot.lock().unwrap().take() else { return };
        let Some(path) = self.shot_path.take() else { return };
        let ppp = ctx.pixels_per_point();
        let r = if self.snapshot_full && !self.views_only { Rect::from_min_size(Pos2::ZERO, ctx.content_rect().size()) } else { self.views_rect };
        let x0 = ((r.left() * ppp).round().max(0.0) as usize).min(img.resolution()[0]);
        let y0 = ((r.top() * ppp).round().max(0.0) as usize).min(img.resolution()[1]);
        let x1 = ((r.right() * ppp).round() as usize).min(img.resolution()[0]);
        let y1 = ((r.bottom() * ppp).round() as usize).min(img.resolution()[1]);
        let (w, h) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        let mut buf = Vec::with_capacity(w * h * 4);
        for y in y0..y1 {
            for x in x0..x1 {
                let c = img.pixels()[y * img.resolution()[0] + x];
                buf.extend_from_slice(&[c.r(), c.g(), c.b(), 255]);
            }
        }
        let is_npy = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy"));
        match if is_npy { save_npy(&path, w, h, &buf) } else { save_png(&path, w, h, &buf) } {
            Ok(()) => self.messages.push((format!("Saved {}", path.display()), false)),
            Err(e) => self.messages.push((format!("PNG: {e}"), true)),
        }
    }

    fn handle_gif(&mut self, ctx: &egui::Context) {
        let Some(g) = self.gif.as_mut() else { return };
        ctx.request_repaint();
        if !g.waiting {
            return;
        }
        let captured = self.gpu.lock().unwrap().captured.take();
        let Some((w, h, px)) = captured else { return };
        // flip rows (GL is bottom-up) and downscale to the requested width
        let scale = if self.gif_width == 0 { 1.0 } else { (self.gif_width as f32 / w as f32).min(1.0) };
        let (ow, oh) = (((w as f32 * scale) as usize).max(1), ((h as f32 * scale) as usize).max(1));
        let mut out = vec![0u8; ow * oh * 4];
        for y in 0..oh {
            for x in 0..ow {
                let sx = ((x as f32 / scale) as usize).min(w - 1);
                let sy = h - 1 - ((y as f32 / scale) as usize).min(h - 1);
                let s = (sy * w + sx) * 4;
                out[(y * ow + x) * 4..(y * ow + x) * 4 + 4].copy_from_slice(&[px[s], px[s + 1], px[s + 2], 255]);
            }
        }
        g.images.push((ow, oh, out));
        g.done += 1;
        g.waiting = false;
        self.cam.spin(2.0 * std::f64::consts::PI / g.frames as f64);
        if self.gif_elevation != 0.0 {
            // up during the first half, back down during the second
            let e = if g.done * 2 <= g.frames { self.gif_elevation } else { -self.gif_elevation };
            self.cam.tilt(e.to_radians());
        }
        if g.done >= g.frames {
            let g = self.gif.take().unwrap();
            self.cam = g.start_cam.clone();
            let fps = self.gif_fps;
            let path = g.path.clone();
            self.messages.push((format!("Encoding {}…", path.display()), false));
            let tx_ctx = ctx.clone();
            let msgs = self.async_msgs.clone();
            let enc = self.encoding.clone();
            enc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            crate::platform::spawn(move || {
                let m = match encode_frames(&path, &g.images, fps) {
                    Ok(()) => (format!("Saved {}", path.display()), false),
                    Err(e) => (format!("{}: {e}", path.display()), true),
                };
                msgs.lock().unwrap().push(m);
                enc.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                tx_ctx.request_repaint();
            });
        }
    }
}


enum Action {
    Remove(usize),
    Move(usize, usize),
    Edit(usize),
}

fn uses_cmap(l: &Layer) -> bool {
    matches!(l.style.color_by, ColorBy::Point(_) | ColorBy::Cell(_)) || (l.volume().is_some() && l.style.color_by != ColorBy::Rgb)
}

/// Small preview of how a layer is colored (colormap, solid color or directions).
fn layer_swatch(p: &egui::Painter, r: Rect, l: &Layer) {
    let classes: Vec<[f32; 3]> = l.style.discrete().map(|d| d.classes.iter().filter(|c| !c.hidden).map(|c| c.color).take(8).collect()).unwrap_or_default();
    if uses_cmap(l) && !classes.is_empty() {
        let w = r.width() / classes.len() as f32;
        for (k, c) in classes.iter().enumerate() {
            p.rect_filled(Rect::from_min_size(Pos2::new(r.left() + w * k as f32, r.top()), Vec2::new(w, r.height())), 0.0, rgb32(*c));
        }
    } else if uses_cmap(l) {
        ui::paint_cmap(p, r, &l.style.cmap, l.style.reverse);
    } else if l.style.color_by == ColorBy::Solid {
        p.rect_filled(r, 2.0, rgb32(l.style.solid));
    } else {
        let w = r.width() / 3.0;
        for (k, c) in ui::AXIS_COLORS.iter().enumerate() {
            p.rect_filled(Rect::from_min_size(Pos2::new(r.left() + w * k as f32, r.top()), Vec2::new(w, r.height())), 0.0, *c);
        }
    }
    p.rect_stroke(r, 2.0, Stroke::new(1.0, Color32::from_black_alpha(40)), egui::StrokeKind::Inside);
}

fn full_slider<N: egui::emath::Numeric>(ui: &mut egui::Ui, label: &str, v: &mut N, range: std::ops::RangeInclusive<N>) -> egui::Response {
    ui::field(ui, label);
    ui.spacing_mut().slider_width = (ui.available_width() - 70.0).max(40.0);
    ui.add(egui::Slider::new(v, range))
}

/// Value at a fraction of the histogram mass.
fn percentile(h: &[u32], (lo, hi): (f32, f32), q: f32) -> f32 {
    let total: u64 = h.iter().map(|&c| c as u64).sum();
    if total == 0 {
        return lo;
    }
    let target = q as f64 * total as f64;
    let mut acc = 0u64;
    for (i, &c) in h.iter().enumerate() {
        acc += c as u64;
        if acc as f64 >= target {
            return lo + (hi - lo) * (i as f32 + 0.5) / h.len() as f32;
        }
    }
    hi
}

fn tab_color(ui: &mut egui::Ui, l: &mut Layer, invalidate: &mut bool, reset: &mut bool) {
    let pal = ui::palette(ui);
    let wide = ui.available_width() - 8.0;
    let mut choices: Vec<(ColorBy, String)> = Vec::new();
    match &l.data {
        Data::Tracts(t) => {
            choices.push((ColorBy::Direction, "Direction (RGB = x y z)".into()));
            choices.push((ColorBy::Solid, "Solid color".into()));
            for (i, a) in t.point_arrays.iter().enumerate() {
                choices.push((ColorBy::Point(i), format!("{} · point", a.name)));
            }
            for (i, a) in t.streamline_arrays.iter().enumerate() {
                choices.push((ColorBy::Cell(i), format!("{} · cell", a.name)));
            }
        }
        Data::Mesh(m) => {
            choices.push((ColorBy::Solid, "Solid color".into()));
            if m.rgb.is_some() {
                choices.push((ColorBy::Rgb, "RGB from file".into()));
            }
            for (i, a) in m.point_arrays.iter().enumerate() {
                choices.push((ColorBy::Point(i), format!("{} · point", a.name)));
            }
            for (i, a) in m.cell_arrays.iter().enumerate() {
                choices.push((ColorBy::Cell(i), format!("{} · cell", a.name)));
            }
        }
        Data::Volume(v) => {
            if v.maps.len() > 1 {
                ui::field(ui, "Map");
                let mut map = l.style.map;
                egui::ComboBox::from_id_salt("map").width(wide).selected_text(v.maps[map].name.clone()).show_ui(ui, |ui| {
                    for (i, m) in v.maps.iter().enumerate() {
                        ui.selectable_value(&mut map, i, m.name.clone());
                    }
                });
                if map != l.style.map {
                    l.style.map = map;
                    *invalidate = true;
                    *reset = true;
                }
            }
            if v.rgba.is_some() {
                let mut rgb = l.style.color_by == ColorBy::Rgb;
                if ui.checkbox(&mut rgb, "RGB colors from the file").changed() {
                    l.style.color_by = if rgb { ColorBy::Rgb } else { ColorBy::Solid };
                    *invalidate = true;
                }
            }
        }
    }
    if !choices.is_empty() {
        ui::field(ui, "Color by");
        let cur = choices.iter().find(|c| c.0 == l.style.color_by).map(|c| c.1.clone()).unwrap_or_default();
        let mut cb = l.style.color_by;
        egui::ComboBox::from_id_salt("colorby").width(wide).selected_text(cur).show_ui(ui, |ui| {
            for (c, name) in &choices {
                ui.selectable_value(&mut cb, *c, name);
            }
        });
        if cb != l.style.color_by {
            l.style.color_by = cb;
            *invalidate = true;
            *reset = true;
        }
    }
    let is_vol = l.volume().is_some();
    if uses_cmap(l) {
        ui::field(ui, "Coloring");
        let discrete = l.style.discrete().is_some();
        let w = (ui.available_width() - 8.0) / 2.0;
        match ui::segmented(ui, &["Continuous", "Discrete (classes)"], Some(discrete as usize), w, &["Colormap over a range", "Colors per value or interval"]) {
            Some(0) if discrete => {
                l.style.discrete_mut().enabled = false;
                *invalidate |= !is_vol;
            }
            Some(1) if !discrete => {
                if let Err(e) = enable_discrete(l) {
                    ui.data_mut(|d| d.insert_temp(egui::Id::unique("class_status"), e));
                }
                *invalidate |= !is_vol;
            }
            _ => {}
        }
        if l.style.discrete().is_some() {
            *invalidate |= discrete_editor(ui, l) && !is_vol;
        } else {
            ui::field(ui, "Colormap");
            let mut changed = ui::cmap_combo(ui, "cmap", &mut l.style.cmap, false);
            ui.horizontal(|ui| {
                ui::field(ui, "Reverse colormap");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    changed |= ui.checkbox(&mut l.style.reverse, "").changed();
                });
            });
            *invalidate |= changed && !is_vol;
            let (lo, hi) = l.data_range;
            if let Some(h) = &l.histogram {
                if ui::histogram(ui, h, (lo, hi), &mut l.style.clim, &l.style.cmap, l.style.reverse) {
                    *invalidate |= !is_vol;
                }
            }
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(fmt_val(lo)).size(11.0).color(pal.muted));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(fmt_val(hi)).size(11.0).color(pal.muted));
                });
            });
            let speed = ((hi - lo).abs() / 300.0).max(1e-6);
            let mut changed = false;
            ui.columns(2, |c| {
                ui::field(&mut c[0], "Min");
                let w = c[0].available_width();
                changed |= c[0].add_sized([w, 24.0], egui::DragValue::new(&mut l.style.clim.0).speed(speed)).changed();
                ui::field(&mut c[1], "Max");
                let w = c[1].available_width();
                changed |= c[1].add_sized([w, 24.0], egui::DragValue::new(&mut l.style.clim.1).speed(speed)).changed();
            });
            let mut preset = None;
            ui.columns(4, |c| {
                for (k, (t, tip)) in [
                    ("Default", "Automatic range"),
                    ("Full", "Whole data range"),
                    ("1–99 %", "1st to 99th percentile"),
                    ("5–95 %", "5th to 95th percentile"),
                ]
                .iter()
                .enumerate()
                {
                    let w = c[k].available_width();
                    if c[k].add_sized([w, 24.0], egui::Button::new(*t)).on_hover_text(*tip).clicked() {
                        preset = Some(k);
                    }
                }
            });
            match (preset, &l.histogram) {
                (Some(0), _) => {
                    *reset = true;
                    changed = true;
                }
                (Some(1), _) => {
                    l.style.clim = (lo, hi);
                    changed = true;
                }
                (Some(k), Some(h)) => {
                    let q = if k == 2 { 0.01 } else { 0.05 };
                    l.style.clim = (percentile(h, (lo, hi), q), percentile(h, (lo, hi), 1.0 - q));
                    changed = true;
                }
                _ => {}
            }
            *invalidate |= changed && !is_vol;
        }
    }
    if l.style.color_by == ColorBy::Solid && !is_vol {
        ui.horizontal(|ui| {
            ui::field(ui, "Color");
            if color_button(ui, &mut l.style.solid).changed() {
                *invalidate = true;
            }
        });
    }
}

/// Switch the current array to discrete coloring; the first time, classes are generated:
/// one per label for label maps, otherwise from the values (see `Discrete::auto`).
pub fn enable_discrete(l: &mut Layer) -> Result<(), String> {
    let key = l.style.array_key();
    let mut d = l.style.discrete.get(&key).cloned().unwrap_or_default();
    if d.classes.is_empty() {
        let range = l.data_range;
        let arr = l.color_array().ok_or("No array to classify.")?;
        let label_map = matches!(&l.data, Data::Volume(v) if v.integral);
        match crate::discrete::Discrete::segmentation(arr).filter(|_| label_map) {
            Some(seg) => d = seg,
            None => d.auto(arr, range, &l.style.cmap)?,
        }
    }
    d.enabled = true;
    l.style.discrete.insert(key, d);
    Ok(())
}

/// Classes of the current array: palette, generation, editable list, other values.
/// Returns true when the colors changed.
fn discrete_editor(ui: &mut egui::Ui, l: &mut Layer) -> bool {
    use crate::discrete::{Class, Method};
    let pal = ui::palette(ui);
    let status_id = egui::Id::unique("class_status");
    let range = l.data_range;
    let speed = ((range.1 - range.0).abs() / 300.0).max(1e-6);
    let mut changed = false;
    let generate;
    {
        let d = l.style.discrete_mut();
        ui::field(ui, "Palette");
        if ui::cmap_combo(ui, "palette", &mut d.palette, true) {
            d.recolor();
            changed = true;
        }
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui::field(ui, "Method");
                egui::ComboBox::from_id_salt("class_method").width(170.0).selected_text(d.method.label()).show_ui(ui, |ui| {
                    for m in Method::ALL {
                        ui.selectable_value(&mut d.method, m, m.label());
                    }
                });
            });
            ui.vertical(|ui| {
                ui::field(ui, "Classes");
                ui.add_enabled(d.method != Method::Unique, egui::DragValue::new(&mut d.count).range(1..=64));
            });
        });
        let w = ui.available_width() - 8.0;
        generate = ui.add_sized([w, 24.0], egui::Button::new("Generate classes")).clicked();
        if let Some(msg) = ui.data(|m| m.get_temp::<String>(status_id)) {
            ui.label(egui::RichText::new(msg).size(12.0).color(pal.danger));
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            for (t, w) in [("Color", 34.0), ("Ø", 22.0), ("From", 76.0), ("To", 76.0)] {
                ui.add_sized([w, 14.0], egui::Label::new(egui::RichText::new(t).size(11.0).color(pal.muted)));
            }
        });
        let mut remove = None;
        egui::ScrollArea::vertical().id_salt("class_list").max_height(220.0).auto_shrink([false, true]).show(ui, |ui| {
            for (i, c) in d.classes.iter_mut().enumerate() {
                ui.push_id(i, |ui| {
                    ui.horizontal(|ui| {
                        if color_button(ui, &mut c.color).changed() {
                            c.hidden = false;
                            changed = true;
                        }
                        if ui.add_sized([22.0, 22.0], egui::Button::selectable(c.hidden, "Ø")).on_hover_text("Empty: hide the values of this class").clicked() {
                            c.hidden = !c.hidden;
                            changed = true;
                        }
                        changed |= ui.add_sized([76.0, 22.0], egui::DragValue::new(&mut c.lo).speed(speed)).changed();
                        changed |= ui.add_sized([76.0, 22.0], egui::DragValue::new(&mut c.hi).speed(speed)).changed();
                        if ui::icon_button(ui, Icon::Close, "Remove the class").clicked() {
                            remove = Some(i);
                        }
                    });
                });
            }
            if d.classes.is_empty() {
                ui.label(egui::RichText::new("No class: every value uses the \"other\" color.").size(12.0).color(pal.muted));
            }
        });
        if let Some(i) = remove {
            d.classes.remove(i);
            changed = true;
        }
        if ui.button("+ Add class").clicked() {
            let v = d.classes.last().map(|c| c.hi.max(c.lo)).unwrap_or(range.0);
            let color = crate::discrete::palette_colors(&d.palette, d.classes.len() + 1)[d.classes.len()];
            d.classes.push(Class { lo: v, hi: v, color, hidden: false });
            changed = true;
        }
        ui.horizontal(|ui| {
            ui::field(ui, "Other values");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add_sized([22.0, 22.0], egui::Button::selectable(d.other_hidden, "Ø")).on_hover_text("Empty: hide values outside every class").clicked() {
                    d.other_hidden = !d.other_hidden;
                    changed = true;
                }
                if color_button(ui, &mut d.other).changed() {
                    d.other_hidden = false;
                    changed = true;
                }
            });
        });
    }
    if generate {
        let mut d = l.style.discrete_mut().clone();
        let res = match l.color_array() {
            Some(a) => d.generate(a, range),
            None => Err("No array to classify.".into()),
        };
        match res {
            Ok(()) => {
                *l.style.discrete_mut() = d;
                ui.data_mut(|m| { m.remove::<String>(status_id); });
                changed = true;
            }
            Err(e) => {
                ui.data_mut(|m| m.insert_temp(status_id, e));
            }
        };
    }
    changed
}

fn tab_display(ui: &mut egui::Ui, l: &mut Layer, invalidate: &mut bool) {
    full_slider(ui, "Opacity", &mut l.style.opacity, 0.0..=1.0);
    let flip = |ui: &mut egui::Ui, l: &mut Layer| {
        ui.add_space(6.0);
        if ui.button("Flip LPS ↔ RAS").on_hover_text("Negate x and y: for files written in LPS coordinates").clicked() {
            l.flip_lps();
        }
    };
    match &l.data {
        Data::Tracts(_) => {
            full_slider(ui, "Line width (px)", &mut l.style.line_width, 1.0..=10.0);
            flip(ui, l);
        }
        Data::Mesh(_) => {
            ui.checkbox(&mut l.style.wireframe, "Wireframe");
            flip(ui, l);
        }
        Data::Volume(_) => {
            if ui.checkbox(&mut l.style.nearest, "Nearest-neighbour interpolation").changed() {
                *invalidate = true;
            }
            ui.checkbox(&mut l.style.hide_below, "Transparent below the range (≤ min)");
            ui.checkbox(&mut l.style.show_slices_3d, "Show the slices in the 3D view");
        }
    }
}

fn tab_tracts(ui: &mut egui::Ui, l: &mut Layer, invalidate: &mut bool) {
    let pal = ui::palette(ui);
    let max_len = l.lengths.as_ref().map(|v| v.iter().cloned().fold(0.0f32, f32::max).ceil()).unwrap_or(1.0).max(1.0);
    let r0 = full_slider(ui, "Minimum length (mm)", &mut l.style.len_range.0, 0.0..=max_len);
    let r1 = full_slider(ui, "Maximum length (mm)", &mut l.style.len_range.1, 0.0..=max_len);
    ui::field(ui, "Streamlines shown (%)");
    let r2 = ui.add(egui::Slider::new(&mut l.style.percent, 0.1..=100.0).logarithmic(true));
    let rs = [&r0, &r1, &r2];
    if rs.iter().any(|r| r.drag_stopped()) || (rs.iter().any(|r| r.changed()) && !rs.iter().any(|r| r.dragged())) {
        *invalidate = true;
    }
    if let Data::Tracts(t) = &l.data {
        ui.add_space(4.0);
        ui.label(egui::RichText::new(format!("{} of {} streamlines shown", thousands(l.shown), thousands(t.n_streamlines()))).color(pal.muted));
    }
}

fn tab_glyphs(ui: &mut egui::Ui, l: &mut Layer, tracts: &[String]) {
    let pal = ui::palette(ui);
    let kind = match l.volume().and_then(|v| v.model.as_ref()) {
        Some(Model::Tensor(_)) => "Tensor ellipsoids; the minimum applies to FA.",
        Some(Model::Sh { .. }) => "ODF glyphs; the minimum applies to the relative l=0 amplitude.",
        _ => "MCM compartments; the minimum applies to the compartment weight.",
    };
    ui.label(egui::RichText::new(kind).color(pal.muted).size(12.0));
    let g = &mut l.style.glyphs;
    ui.checkbox(&mut g.show, "Show glyphs in the 2D views");
    ui.checkbox(&mut g.show_3d, "Show glyphs in the 3D view");
    ui::field(ui, "Project on tract");
    let before = g.project.clone();
    egui::ComboBox::from_id_salt("project").selected_text(g.project.clone().unwrap_or_else(|| "None".into())).show_ui(ui, |ui| {
        ui.selectable_value(&mut g.project, None, "None");
        for t in tracts {
            ui.selectable_value(&mut g.project, Some(t.clone()), t);
        }
    });
    if g.project != before && g.project.is_some() {
        g.show_3d = true;
    }
    full_slider(ui, "Size", &mut g.scale, 0.2..=3.0);
    full_slider(ui, "Minimum", &mut g.min_value, 0.0..=1.0);
    ui.checkbox(&mut g.size_by_value, "Size follows the value");
    ui::field(ui, "Sphere resolution");
    let mut res = g.resolution.map(|r| r as i32).unwrap_or(-1);
    egui::ComboBox::from_id_salt("sphere").selected_text(if res < 0 { "Auto".to_string() } else { format!("level {res}") }).show_ui(ui, |ui| {
        ui.selectable_value(&mut res, -1, "Auto");
        for k in 0..=4 {
            ui.selectable_value(&mut res, k, format!("level {k}"));
        }
    });
    g.resolution = if res < 0 { None } else { Some(res as u32) };
}

fn tab_iso(ui: &mut egui::Ui, l: &mut Layer) -> Option<(u64, f32, usize)> {
    let pal = ui::palette(ui);
    ui.label(egui::RichText::new("Extract the surface where the volume crosses a value; it is added as a new layer.").color(pal.muted).size(12.0));
    if l.style.iso.is_nan() {
        l.style.iso = (l.style.clim.0 + l.style.clim.1) / 2.0;
    }
    let (lo, hi) = l.data_range;
    ui::field(ui, "Value");
    let w = ui.available_width() - 8.0;
    ui.add_sized([w, 24.0], egui::DragValue::new(&mut l.style.iso).speed(((hi - lo) / 300.0).max(1e-6)));
    full_slider(ui, "Smoothing iterations", &mut l.style.iso_smooth, 0..=100);
    ui.add_space(6.0);
    if ui.add_sized([w, 26.0], egui::Button::new("Compute isosurface")).clicked() {
        return Some((l.id, l.style.iso, l.style.iso_smooth));
    }
    None
}

fn tab_info(ui: &mut egui::Ui, l: &Layer) {
    let pal = ui::palette(ui);
    let row = |ui: &mut egui::Ui, k: &str, v: String| {
        ui::field(ui, k);
        ui.add(egui::Label::new(v).wrap());
    };
    row(ui, "Content", l.data.summary());
    if let Some(p) = &l.path {
        row(ui, "File", p.display().to_string());
    }
    if let Some((lo, hi)) = l.data.bounds() {
        row(ui, "Bounds (mm, RAS)", format!("x {:.1} … {:.1}\ny {:.1} … {:.1}\nz {:.1} … {:.1}", lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]));
    }
    let arrays: Vec<String> = match &l.data {
        Data::Tracts(t) => t.point_arrays.iter().map(|a| format!("{} (point)", a.name)).chain(t.streamline_arrays.iter().map(|a| format!("{} (streamline)", a.name))).collect(),
        Data::Mesh(m) => m.point_arrays.iter().map(|a| format!("{} (point)", a.name)).chain(m.cell_arrays.iter().map(|a| format!("{} (cell)", a.name))).collect(),
        Data::Volume(v) => v.maps.iter().map(|m| m.name.clone()).collect(),
    };
    if !arrays.is_empty() {
        row(ui, "Arrays", arrays.join("\n"));
    }
    if uses_cmap(l) {
        row(ui, "Data range", format!("{} … {}", fmt_val(l.data_range.0), fmt_val(l.data_range.1)));
    }
    let _ = pal;
}

fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn fmt_mm(v: f32) -> String {
    let s = format!("{v:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}
/// Sum of the vertical wheel deltas of this frame (one unit per notch for line-based wheels).
fn wheel(ui: &egui::Ui) -> f32 {
    ui.input(|i| {
        i.raw
            .events
            .iter()
            .map(|e| match e {
                egui::Event::MouseWheel { unit, delta, .. } => match unit {
                    egui::MouseWheelUnit::Point => delta.y / 40.0,
                    egui::MouseWheelUnit::Line => delta.y,
                    egui::MouseWheelUnit::Page => delta.y * 10.0,
                },
                _ => 0.0,
            })
            .sum()
    })
}

fn fmt_val(v: f32) -> String {
    if v == 0.0 || (v.abs() >= 0.01 && v.abs() < 1e5) { format!("{v:.3}").trim_end_matches('0').trim_end_matches('.').to_string() } else { format!("{v:.3e}") }
}

fn rgb32(c: [f32; 3]) -> Color32 {
    Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8)
}

/// RGB image as a NumPy array file (uint8, height × width × 3), for the Python package.
fn save_npy(path: &std::path::Path, w: usize, h: usize, rgba: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let mut header = format!("{{'descr': '|u1', 'fortran_order': False, 'shape': ({h}, {w}, 3), }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + w * h * 3);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for px in rgba.chunks_exact(4) {
        out.extend_from_slice(&px[..3]);
    }
    let mut f = crate::platform::create(path)?;
    f.write_all(&out).map_err(|e| e.to_string())?;
    f.flush().map_err(|e| e.to_string())
}

fn save_png(path: &std::path::Path, w: usize, h: usize, rgba: &[u8]) -> Result<(), String> {
    let f = crate::platform::create(path)?;
    let mut enc = png::Encoder::new(f, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(rgba).map_err(|e| e.to_string())
}

/// Video file (by extension) or GIF.
fn encode_frames(path: &std::path::Path, frames: &[(usize, usize, Vec<u8>)], fps: u16) -> Result<(), String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" => encode_video(path, frames, fps),
        _ => encode_gif(path, frames, fps),
    }
}

/// ffmpeg executable: TRACTVIEWER_FFMPEG, IMAGEIO_FFMPEG_EXE, or `ffmpeg` on the PATH.
pub fn ffmpeg() -> Option<std::path::PathBuf> {
    for var in ["TRACTVIEWER_FFMPEG", "IMAGEIO_FFMPEG_EXE"] {
        if let Some(p) = std::env::var_os(var).map(std::path::PathBuf::from).filter(|p| p.exists()) {
            return Some(p);
        }
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(exe)).find(|p| p.is_file())
}

/// Video through ffmpeg (raw RGBA frames on its stdin), H.264 when available.
fn encode_video(path: &std::path::Path, frames: &[(usize, usize, Vec<u8>)], fps: u16) -> Result<(), String> {
    use std::io::Write;
    let (w, h, _) = frames.first().ok_or("no frame")?;
    let ff = ffmpeg().ok_or("ffmpeg not found (install it, or set TRACTVIEWER_FFMPEG): use a .gif output instead")?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let codec: &[&str] = match ext.as_str() {
        "webm" => &["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "32"],
        _ => &["-c:v", "libx264", "-crf", "20", "-preset", "medium"],
    };
    let run = |codec: &[&str]| -> Result<(), String> {
        let mut child = std::process::Command::new(&ff)
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"])
            .args(codec)
            .args(["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
            .arg(path)
            .stdin(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("ffmpeg: {e}"))?;
        {
            let mut stdin = child.stdin.take().ok_or("ffmpeg: no stdin")?;
            for (fw, fh, px) in frames {
                if (fw, fh) != (w, h) {
                    return Err("frames of different sizes".into());
                }
                if stdin.write_all(px).is_err() {
                    break; // ffmpeg failed: its message comes below
                }
            }
        }
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if out.status.success() { Ok(()) } else { Err(format!("ffmpeg: {}", String::from_utf8_lossy(&out.stderr).trim())) }
    };
    // ffmpeg builds without libx264: the default encoder of the container
    run(codec).or_else(|e| if ext == "webm" { Err(e) } else { run(&["-c:v", "mpeg4", "-q:v", "3"]) })
}

fn encode_gif(path: &std::path::Path, frames: &[(usize, usize, Vec<u8>)], fps: u16) -> Result<(), String> {
    let (w, h, _) = frames.first().ok_or("no frame")?;
    let f = crate::platform::create(path)?;
    let mut enc = gif::Encoder::new(f, *w as u16, *h as u16, &[]).map_err(|e| e.to_string())?;
    enc.set_repeat(gif::Repeat::Infinite).map_err(|e| e.to_string())?;
    for (fw, fh, px) in frames {
        let mut px = px.clone();
        let mut fr = gif::Frame::from_rgba_speed(*fw as u16, *fh as u16, &mut px, 10);
        fr.delay = (100 / fps.max(1)).max(2);
        enc.write_frame(&fr).map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn apply_params(l: &mut Layer, p: &FileParams) {
    if p.coord.as_deref().map(|c| c.eq_ignore_ascii_case("lps")).unwrap_or(false) {
        l.flip_lps();
    }
    if let Some(c) = p.cmap.as_ref().filter(|c| *c != "labels") {
        l.style.cmap = c.clone();
    }
    if let Some(o) = p.opacity {
        l.style.opacity = o.clamp(0.0, 1.0);
    }
    if let Some(c) = p.color {
        l.style.solid = c;
        if l.volume().is_none() {
            l.style.color_by = ColorBy::Solid;
        }
    }
    if let Some(w) = p.line_width {
        l.style.line_width = w;
    }
    if let Some(name) = &p.display_array {
        let found = match &l.data {
            Data::Tracts(t) => t.point_arrays.iter().position(|a| &a.name == name).map(ColorBy::Point)
                .or_else(|| t.streamline_arrays.iter().position(|a| &a.name == name).map(ColorBy::Cell)),
            Data::Mesh(m) => m.point_arrays.iter().position(|a| &a.name == name).map(ColorBy::Point)
                .or_else(|| m.cell_arrays.iter().position(|a| &a.name == name).map(ColorBy::Cell)),
            Data::Volume(v) => {
                if let Some(i) = v.maps.iter().position(|a| &a.name == name) {
                    l.style.map = i;
                }
                None
            }
        };
        let found_map = matches!(&l.data, Data::Volume(v) if v.maps.iter().any(|a| &a.name == name));
        match found {
            Some(cb) => l.style.color_by = cb,
            None if !found_map => eprintln!("warning: {}: no array {name:?} (see `tractviewer info`)", l.name),
            None => {}
        }
        l.refresh_range(true);
    }
    if let Some(c) = p.clim {
        l.style.clim = c;
    }
    if p.cmap.as_deref() == Some("labels") {
        // discrete classes (after the array is chosen): one per label for label maps,
        // otherwise generated from the values
        if let Err(e) = enable_discrete(l) {
            eprintln!("{}: {e}", l.name);
        }
    }
    if let Some(v) = p.visible {
        l.visible = v;
    }
    match p.style.as_deref() {
        Some("wireframe") => l.style.wireframe = true,
        Some("points") => l.style.points = true,
        Some("surface") => {
            l.style.wireframe = false;
            l.style.points = false;
        }
        _ => {}
    }
    if let Some(s) = p.point_size {
        l.style.point_size = s.max(1.0);
    }
    if let Some(s) = p.points_as_spheres {
        l.style.spheres = s;
    }
    if p.show_edges == Some(true) {
        l.style.edges = Some(p.edge_color.unwrap_or([0.0, 0.0, 0.0]));
    }
    if let Some(c) = p.contour {
        match &l.data {
            Data::Tracts(_) => l.style.outline = Some((c, p.contour_width.unwrap_or(2.0))),
            _ => l.style.edges = Some(c),
        }
    }
    if p.ambient.is_some() || p.diffuse.is_some() || p.specular.is_some() {
        l.style.material = Some([p.ambient.unwrap_or(0.25), p.diffuse.unwrap_or(1.0), p.specular.unwrap_or(0.25)]);
    }
    if let Some(t) = &p.legend {
        l.style.legend = Some(t.clone());
    }
    if let Some(b) = p.scalar_bar {
        l.style.show_bar = b;
    }
    if let Some(m) = &p.volume_render {
        l.style.volume_render = Some(if m == "composite" { crate::scene::VolumeRender::Composite } else { crate::scene::VolumeRender::Mip });
        l.style.show_slices_3d = false;
    }
    if let Some(t) = &p.project_on {
        l.style.glyphs.project = Some(t.clone());
        l.style.glyphs.show_3d = true;
    }
    if let Some(b) = p.glyphs {
        l.style.glyphs.show = b;
    }
    if let Some(b) = p.glyphs_3d {
        l.style.glyphs.show_3d = b;
    }
    if let Some(s) = p.glyph_scale {
        l.style.glyphs.scale = s;
    }
    if let Some(seg) = p.segmentation {
        if seg {
            l.set_segmentation();
        } else {
            l.style.discrete.clear();
            l.style.nearest = false;
        }
    }
    categorical(l, p);
    l.invalidate();
}

/// Drawing options of a layer for the renderer.
fn look(s: &crate::scene::Style) -> crate::render::Look {
    crate::render::Look {
        wireframe: s.wireframe,
        points: s.points.then_some((s.point_size, s.spheres)),
        edges: s.edges,
        outline: s.outline,
        material: s.material,
    }
}

/// Categorical coloring (`unique_values`, `categorical_legend`): one class per value. With
/// `unique_values`, the i-th value gets the i-th color of the colormap, whatever the values present.
fn categorical(l: &mut Layer, p: &FileParams) {
    use crate::discrete::{Class, Discrete, Method, palette_colors, unique_values};
    if l.color_array().is_none() || p.categorical_legend == Some(false) {
        return;
    }
    let values = match &p.unique_values {
        Some(v) => v.clone(),
        None => {
            let max = p.categorical_max_values.unwrap_or(10);
            match (p.categorical_legend, l.color_array().and_then(|a| unique_values(a, max))) {
                (Some(true), _) => match l.color_array().and_then(|a| unique_values(a, 256)) {
                    Some(u) => u,
                    None => return,
                },
                // automatic (as the Python API): an array given explicitly with few values
                (None, Some(u)) if p.display_array.is_some() && p.clim.is_none() && p.discrete_ok() => u,
                _ => return,
            }
        }
    };
    let palette = p.cmap.clone().filter(|c| c != "labels").unwrap_or_else(|| if values.len() <= 10 { "tab10".into() } else { "tab20".into() });
    let colors = palette_colors(&palette, values.len());
    let classes = values.iter().zip(colors).map(|(&v, color)| Class { lo: v, hi: v, color, hidden: false }).collect();
    *l.style.discrete_mut() = Discrete { enabled: true, palette, method: Method::Unique, classes, ..Default::default() };
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.run_frame(ui);
    }
}

impl App {
    /// One frame of the whole interface: called by eframe (window) or by `headless.rs`.
    pub fn run_frame(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.receive(&ctx);
        self.integration_dialog(&ctx);
        if ctx.input(|i| i.pointer.any_down() || i.raw.events.iter().any(|e| matches!(e, egui::Event::MouseWheel { .. }))) {
            self.last_motion = Some(crate::platform::Instant::now());
        }
        if let Some(t) = self.last_motion {
            // draw everything once the view stops moving
            match LOD_HOLD.checked_sub(t.elapsed()) {
                Some(rest) => ctx.request_repaint_after(rest),
                None => {
                    self.last_motion = None;
                    ctx.request_repaint();
                }
            }
        }
        // drag and drop
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            #[cfg(not(target_arch = "wasm32"))]
            self.load(f.path().to_path_buf(), FileParams::default(), Some(&ctx));
            // browser: read asynchronously, then queued like the files of the page
            #[cfg(target_arch = "wasm32")]
            wasm_bindgen_futures::spawn_local(async move {
                let name = f.path().display().to_string();
                match f.bytes_async().await {
                    Ok(b) => {
                        let _ = crate::web::add_file(name, b, "");
                    }
                    Err(e) => web_sys::console::error_1(&format!("{name}: {e}").into()),
                }
            });
        }
        if self.need_fit && self.pending == 0 && !self.layers.is_empty() && self.view_rects[0].is_positive() {
            self.need_fit = false;
            self.fit_all();
            if let Some(setup) = self.setup.take() {
                self.apply_setup(setup);
            }
        }

        let pal = ui::palette(ui);
        let frame = |m: egui::Margin| egui::Frame::new().fill(pal.panel).inner_margin(m);
        // room left to the system bars (Android), in points
        let [il, it, ir, ib] = self.insets(&ctx).map(|v| v.round().clamp(0.0, 100.0) as i8);
        // views-only captures: the views fill the window (its size is the image size)
        let chrome = !self.views_only;
        if chrome {
        egui::Panel::top("toolbar").frame(frame(egui::Margin { left: 10 + il, right: 10 + ir, top: 6 + it, bottom: 6 })).show(ui, |ui| {
            self.toolbar(ui);
        });
        }
        if chrome {
        egui::Panel::bottom("status").frame(frame(egui::Margin { left: 10 + il, right: 10 + ir, top: 3, bottom: 3 + ib })).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::Label::new(egui::RichText::new(self.status_text()).size(11.0).color(pal.muted)).truncate());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(e) = self.gpu.lock().unwrap().error.clone() {
                        ui.label(egui::RichText::new(format!("GL: {e}")).size(11.0).color(pal.danger));
                    }
                    if let Some(g) = &self.gif {
                        ui.label(egui::RichText::new(format!("Recording GIF: {}/{}", g.done, g.frames)).size(11.0).color(pal.accent));
                    }
                    if let Some((m, err)) = self.messages.last().cloned() {
                        if ui::icon_button(ui, Icon::Close, "Dismiss the messages").clicked() {
                            self.messages.clear();
                        }
                        let all: Vec<String> = self.messages.iter().rev().take(12).map(|(m, _)| m.clone()).collect();
                        ui.add(egui::Label::new(egui::RichText::new(m).size(11.0).color(if err { pal.danger } else { pal.text })).truncate())
                            .on_hover_text(all.join("\n"));
                    }
                });
            });
        });
        }
        if !chrome {
            self.side_open = false;
            self.panel_open = false;
        }
        if !self.adapted {
            // narrow screens (phones): the views first, panels on demand
            self.adapted = true;
            if ctx.content_rect().width() < 1000.0 {
                self.side_open = false;
                self.panel_open = false;
            }
        }
        if self.side_open {
        egui::Panel::left("layers").resizable(true).default_size(if self.mobile { 250.0 } else { 290.0 }).frame(frame(egui::Margin::same(12))).show(ui, |ui| {
            egui::Panel::bottom("slices").frame(egui::Frame::new().inner_margin(egui::Margin { top: 10, ..Default::default() })).show(ui, |ui| {
                self.global_panel(ui);
            });
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                self.layer_list(ui);
            });
        });
        }
        if self.panel_open {
            egui::Panel::right("panel").resizable(true).default_size(330.0).frame(frame(egui::Margin::same(12))).show(ui, |ui| {
                self.layer_panel(ui);
            });
        }
        egui::CentralPanel::no_frame().show(ui, |ui| {
            let r = ui.available_rect_before_wrap();
            self.views_rect = r;
            let gap = 1.0;
            if self.layout == Layout::Quad {
                let (w, h) = ((r.width() - gap) / 2.0, (r.height() - gap) / 2.0);
                let cell = |i: f32, j: f32| Rect::from_min_size(Pos2::new(r.left() + i * (w + gap), r.top() + j * (h + gap)), Vec2::new(w, h));
                // axial    | sagittal
                // coronal  | 3D
                self.view_rects = [cell(1.0, 1.0), cell(1.0, 0.0), cell(0.0, 1.0), cell(0.0, 0.0)];
                ui.painter().rect_filled(r, 0.0, Color32::from_rgb(0x7f, 0x87, 0x96));
            } else {
                self.view_rects = [r, Rect::NOTHING, Rect::NOTHING, Rect::NOTHING];
            }
            self.sync_gpu();
            self.sync_glyphs();
            self.sync_slabs(&ctx);
            self.view3d(ui, self.view_rects[0]);
            if self.layout == Layout::Quad {
                for axis in 0..3 {
                    self.view2d(ui, self.view_rects[axis + 1], axis);
                }
            }
        });
        // files dragged over the window
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop")));
            let r = self.views_rect.shrink(12.0);
            p.rect_filled(r, 12.0, pal.panel.gamma_multiply(0.75));
            ui::dashed_rect(&p, r, Stroke::new(2.0, pal.accent));
            p.text(r.center(), egui::Align2::CENTER_CENTER, "Drop to add", egui::FontId::proportional(16.0), pal.accent);
            ctx.request_repaint();
        }
        self.handle_browser(&ctx);
        self.handle_screenshot(&ctx);
        self.handle_gif(&ctx);
        if self.record.is_some() && self.pending == 0 && !self.need_fit && self.gif.is_none() {
            let path = self.record.take().unwrap();
            self.gif = Some(GifJob { path, frames: self.gif_frames, done: 0, images: Vec::new(), start_cam: self.cam.clone(), waiting: false });
            self.snapshot_full = true; // quit when done
            ctx.request_repaint();
        }
        if self.gif.is_some() || self.encoding.load(std::sync::atomic::Ordering::SeqCst) > 0 {
            ctx.request_repaint();
        } else if let Some((path, frames)) = self.snapshot.as_mut() {
            if self.pending == 0 && !self.need_fit && self.slab_busy.is_empty() {
                *frames = frames.saturating_sub(1);
                ctx.request_repaint();
                if *frames == 0 && self.shot_path.is_none() {
                    let path = path.clone();
                    self.snapshot = None;
                    self.snapshot_full = true;
                    self.shot_path = Some(path);
                    let slot = self.shot.clone();
                    let c = ctx.clone();
                    ctx.request_screenshot(move |img| {
                        *slot.lock().unwrap() = Some(img);
                        c.request_repaint();
                    });
                }
            } else {
                ctx.request_repaint();
            }
        } else if self.snapshot_full && self.shot_path.is_none() {
            for (m, _) in &self.messages {
                eprintln!("{m}");
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl App {
    /// View settings of a scripted capture: the window layout (panels, views only) right away,
    /// the rest once the data is loaded.
    pub fn set_setup(&mut self, s: ViewSetup) {
        if s.hide_panels || s.views_only {
            self.side_open = false;
            self.panel_open = false;
            self.adapted = true;
        }
        self.views_only = s.views_only;
        if s.only3d {
            self.layout = Layout::Only3D;
        }
        self.setup = Some(s);
    }

    pub fn set_gif(&mut self, frames: usize, fps: u16, width: usize) {
        self.gif_frames = frames.max(2);
        self.gif_fps = fps.max(1);
        self.gif_width = if width == 0 { 0 } else { width.max(16) };
    }
}

/// Color picker for sRGB colors stored as 0..1 floats (egui's `_rgb` variant expects linear RGB).
fn color_button(ui: &mut egui::Ui, c: &mut [f32; 3]) -> egui::Response {
    let mut s = c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
    let r = ui.color_edit_button_srgb(&mut s);
    if r.changed() {
        *c = s.map(|v| v as f32 / 255.0);
    }
    r
}
