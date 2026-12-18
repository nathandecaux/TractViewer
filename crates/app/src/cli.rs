//! Command line and desktop window.

use crate::app::{self, FileParams};
use crate::{data, io, params};
use std::path::PathBuf;

const HELP: &str = "TractViewer

Usage:
  tractviewer [OPTIONS] [FILES...]        open the viewer
  tractviewer info [--json] FILES...      print what the files contain
  tractviewer screenshot|record FILES -o OUT    captures of the 3D view (former Python CLI)
  tractviewer mcp                         MCP server (stdio) for AI agents: captures, info
  tractviewer web [--port N] [FILES...]   the viewer in a web browser (see web --help)
  tractviewer html FILES -o OUT.html      standalone web page with the viewer and the files

Files accept parameters: path:key=val,key=val
  name=..., cmap=viridis, clim=(min,max) or clim=min:max, opacity=0.5,
  color=red|#ff8800|(1,0.5,0), display_array=<array>, line_width=2,
  model=dti|odf|scalar, max_points=N, coord=lps (file in LPS coordinates),
  threshold=(array,min,max), style=surface|wireframe|points|envelope, contour,
  volume_render=mip|composite, project_on=<tract layer>, ... (all keys: docs/python-api.md)

Options:
  --max-points N|auto   point budget of tractograms (0: no limit; default: from available RAM)
  --title TITLE         window title
  --demo                open a synthetic demo scene
  --no-update-check     do not look for a new release (also TRACTVIEWER_NO_UPDATE=1)
  --scene FILE.json     options and layers from a JSON scene (- : stdin), see docs/cli.md
  --uninstall           Linux AppImage: remove the menu entry and the installed copy
  --snapshot OUT.png    save a capture of the window once loaded, then quit
  --snapshot OUT.npy    the same as a NumPy array (height × width × 3, uint8)
  --record OUT.gif|mp4  record a rotation of the 3D view once loaded, then quit
                        (.mp4 .mov .mkv .webm .avi need ffmpeg)
  --frames N --fps N --gif-width PX    rotation settings (default 72, 20, 480 for a GIF,
                        the view's width for a video; 0: the view's width)
  --record-elevation DEG   camera elevation per frame (up, then back down)
  View settings, applied once the data is loaded (scripted captures):
  --slices X,Y,Z        slice positions (world RAS mm); also centres the views
  --focus X,Y,Z         centre of the 3D and 2D views (default: the slices)
  --view L|R|A|P|S|I    3D view from one side
  --zoom F              3D zoom factor (> 1 closer)
  --zoom2d F            2D zoom factor (> 1 closer)
  --slab MM             2D slab thickness (default 4)
  --layout 3d|quad      3D view only, or 3D + the three slices (default)
  --size WxH            window size in pixels (default 1400x900)
  --no-panels           hide the layer and slice panels
  --views-only          captures hold the views only (no toolbar, panels, status bar)
  --background COLOR    background of the 3D view (white, black, #202020, (r,g,b))
  --azimuth DEG         turn the 3D camera around the vertical axis (after --view)
  --elevation DEG       then up (positive) or down
  --rotation X,Y,Z      objects rotated by X, Y, Z degrees (pyvista mesh_rotation)
  --no-axes             hide the orientation axes
  --window              snapshots and recordings in a visible window (default on Linux:
                        offscreen through EGL, no display needed; TRACTVIEWER_HEADLESS=0)
  --scale F             pixels per point of offscreen captures (default 1; 2 = hi-dpi)
  -h, --help            this help
  -V, --version         version

Formats: .tck .trk .vtk .vtp .nii .nii.gz .nrrd .nhdr .mcm .mcmx .png .stl .ply .obj .off .gii
";

/// Split "path:key=val,key=val" (see `params::parse_spec`); unknown keys are reported.
pub(crate) fn parse_file_arg(arg: &str) -> Result<(PathBuf, FileParams), String> {
    let (path, obj) = params::parse_spec(arg);
    let (p, warnings) = FileParams::from_json(&obj)?;
    for w in warnings {
        eprintln!("warning: {}: {w}", path.display());
    }
    Ok((path, p))
}

/// A JSON scene as command line options plus layers:
///
/// ```json
/// {"layers": [{"path": "anat.nii.gz", "cmap": "gray"}, "bundle.tck"],
///  "size": [1200, 800], "layout": "3d", "view": "L", "azimuth": 30, "background": "black",
///  "snapshot": "out.png"}
/// ```
/// Keys: the options of the command line without their dashes (`zoom2d`, `views_only`, ...;
/// `-` or `_`), with `true` for flags; `layers`: paths or objects with `path` and the layer
/// parameters.
pub fn scene_args(src: &str) -> Result<(Vec<String>, Vec<(PathBuf, FileParams)>), String> {
    use crate::json::Json;
    let text = if src == "-" {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(|e| e.to_string())?;
        s
    } else {
        std::fs::read_to_string(src).map_err(|e| e.to_string())?
    };
    let scene = Json::parse(&text)?;
    let Json::Obj(m) = &scene else { return Err("expected a JSON object".into()) };
    let mut args = Vec::new();
    let mut layers = Vec::new();
    for (k, v) in m {
        let key = k.replace('_', "-");
        match (key.as_str(), v) {
            (_, Json::Null) => {}
            ("layers", Json::Arr(a)) => {
                for l in a {
                    match l {
                        Json::Str(s) => layers.push(parse_file_arg(s)?),
                        Json::Obj(_) => {
                            let path = l.str("path").ok_or("layer without \"path\"")?;
                            let (prm, warnings) = FileParams::from_json(l)?;
                            for w in warnings {
                                eprintln!("warning: {path}: {w}");
                            }
                            layers.push((PathBuf::from(path), prm));
                        }
                        _ => return Err("layers: expected paths or objects".into()),
                    }
                }
            }
            ("layers", _) => return Err("layers: expected a list".into()),
            ("panels", Json::Bool(false)) => args.push("--no-panels".into()),
            ("axes", Json::Bool(false)) => args.push("--no-axes".into()),
            ("panels" | "axes", _) => {}
            ("update-check", Json::Bool(false)) => args.push("--no-update-check".into()),
            (_, Json::Bool(true)) => args.push(format!("--{key}")),
            (_, Json::Bool(false)) => {}
            (_, Json::Arr(a)) => {
                let sep = if key == "size" { "x" } else { "," };
                let parts: Vec<String> = a.iter().map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string())).collect();
                args.push(format!("--{key}"));
                args.push(if key == "background" { format!("({})", parts.join(",")) } else { parts.join(sep) });
            }
            (_, v) => {
                args.push(format!("--{key}"));
                args.push(v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()));
            }
        }
    }
    Ok((args, layers))
}

/// What the files contain (`tractviewer info`, MCP `info` tool).
pub fn info(files: &[String]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for f in files {
        let (path, prm) = match parse_file_arg(f) {
            Ok(x) => x,
            Err(e) => {
                let _ = writeln!(out, "{f}: {e}");
                continue;
            }
        };
        let opts = io::Options { max_points: Some(0), model: prm.model.clone() };
        let t = std::time::Instant::now();
        match io::load(&path, &opts) {
            Err(e) => {
                let _ = writeln!(out, "{}: error: {e}", path.display());
            }
            Ok(ds) => {
                for d in ds {
                    let _ = writeln!(out, "{}: {} — {} ({:.2} s)", path.display(), d.kind(), d.summary(), t.elapsed().as_secs_f32());
                    let mut show = |kind: &str, arrays: &[data::Array]| {
                        for a in arrays {
                            let (lo, hi) = a.range();
                            let _ = writeln!(out, "  {kind} array {:?}: {} component(s), range {lo} … {hi}", a.name, a.ncomp);
                        }
                    };
                    match &d {
                        data::Data::Tracts(t) => {
                            show("point", &t.point_arrays);
                            show("streamline", &t.streamline_arrays);
                        }
                        data::Data::Mesh(m) => {
                            show("point", &m.point_arrays);
                            show("cell", &m.cell_arrays);
                        }
                        data::Data::Volume(v) => show("map", &v.maps),
                    }
                    if let Some((lo, hi)) = d.bounds() {
                        let _ = writeln!(out, "  bounds (RAS mm): {lo:?} … {hi:?}");
                    }
                }
            }
        }
    }
    out
}

/// What the files contain, as JSON (`tractviewer info --json`, Python `list_arrays`).
pub fn info_json(files: &[String]) -> crate::json::Json {
    use crate::json::Json;
    let arrays = |a: &[data::Array]| {
        Json::Arr(a.iter().map(|a| {
            let (lo, hi) = a.range();
            Json::obj([("name", a.name.clone().into()), ("components", a.ncomp.into()), ("range", Json::from(vec![lo, hi]))])
        }).collect())
    };
    let mut out = Vec::new();
    for f in files {
        let (path, prm) = match parse_file_arg(f) {
            Ok(x) => x,
            Err(e) => {
                out.push(Json::obj([("path", f.as_str().into()), ("error", e.into())]));
                continue;
            }
        };
        let opts = io::Options { max_points: Some(0), model: prm.model.clone() };
        match io::load(&path, &opts) {
            Err(e) => out.push(Json::obj([("path", path.display().to_string().into()), ("error", e.into())])),
            Ok(ds) => {
                for d in ds {
                    let mut o = vec![
                        ("path", Json::from(path.display().to_string())),
                        ("kind", d.kind().into()),
                        ("summary", d.summary().into()),
                    ];
                    match &d {
                        data::Data::Tracts(t) => {
                            o.push(("streamlines", t.n_streamlines().into()));
                            o.push(("points", t.points.len().into()));
                            o.push(("point_arrays", arrays(&t.point_arrays)));
                            o.push(("cell_arrays", arrays(&t.streamline_arrays)));
                        }
                        data::Data::Mesh(m) => {
                            o.push(("points", m.points.len().into()));
                            o.push(("triangles", m.triangles.len().into()));
                            o.push(("point_arrays", arrays(&m.point_arrays)));
                            o.push(("cell_arrays", arrays(&m.cell_arrays)));
                        }
                        data::Data::Volume(v) => {
                            o.push(("dims", Json::from(v.dims.to_vec())));
                            o.push(("spacing", Json::from(v.spacing().to_vec())));
                            o.push(("point_arrays", arrays(&v.maps)));
                        }
                    }
                    if let Some((lo, hi)) = d.bounds() {
                        o.push(("bounds", Json::Arr(vec![Json::from(lo.to_vec()), Json::from(hi.to_vec())])));
                    }
                    out.push(Json::obj(o));
                }
            }
        }
    }
    Json::Arr(out)
}

/// The subcommands of the former Python command line (`tractviewer screenshot FILES -o OUT`, ...),
/// as options of this one.
static SELF_COMMAND: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// How this application runs itself (MCP captures): the executable, or what the Python
/// extension sets (`python -m tractviewer`), since its executable is the interpreter.
pub fn self_command() -> Result<std::process::Command, String> {
    match SELF_COMMAND.get() {
        Some(v) if !v.is_empty() => {
            let mut c = std::process::Command::new(&v[0]);
            c.args(&v[1..]);
            Ok(c)
        }
        _ => Ok(std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?)),
    }
}

/// Set once by the Python extension, before `main_with`.
pub fn set_self_command(cmd: Vec<String>) {
    let _ = SELF_COMMAND.set(cmd);
}

fn python_cli_compat(args: Vec<String>) -> Vec<String> {
    let Some(cmd) = args.first().cloned() else { return args };
    if !["screenshot", "record", "show", "desktop"].contains(&cmd.as_str()) {
        return args;
    }
    let mut out = Vec::new();
    if cmd == "screenshot" || cmd == "record" {
        out.extend(["--layout", "3d", "--views-only", "--no-update-check"].map(String::from));
    }
    let mut it = args.into_iter().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" | "--output" => {
                out.push(if cmd == "record" { "--record" } else { "--snapshot" }.into());
                out.extend(it.next());
            }
            "--window-size" => {
                out.push("--size".into());
                out.extend(it.next());
            }
            "--mesh-rotation" => {
                let r: Vec<String> = it.by_ref().take(3).collect();
                out.push("--rotation".into());
                out.push(r.join(","));
            }
            "--elevation" => {
                out.push("--record-elevation".into());
                out.extend(it.next());
            }
            "--ras-axes" | "--debug" | "--transparent" | "--no-marching-cubes" => {
                if a == "--transparent" {
                    eprintln!("warning: --transparent is not supported (ignored)");
                }
            }
            "--smooth" | "--iso" | "--coord" | "--color" | "--step" | "--max-streamlines" | "--max-voxels" => {
                let v = it.next().unwrap_or_default();
                eprintln!("warning: {a} {v} is a per-file parameter now (file:{}={v}); ignored", a.trim_start_matches('-'));
            }
            _ => out.push(a),
        }
    }
    out
}

/// Desktop entry point: command line, then the window.
pub fn main() {
    attach_console();
    main_with(std::env::args().skip(1).collect());
}

/// The command line given as arguments (without the program name): also the entry point of
/// the Python extension.
pub fn main_with(raw: Vec<String>) {
    if let Some(cmd @ ("web" | "html")) = raw.first().map(String::as_str) {
        if !crate::webserver::AVAILABLE {
            eprintln!("tractviewer {cmd}: this build has no browser version (run crates/web/build.sh, then rebuild)");
            std::process::exit(2);
        }
        let r = if cmd == "web" { crate::webserver::serve(&raw[1..]) } else { crate::webserver::html(&raw[1..]) };
        if let Err(e) = r {
            eprintln!("tractviewer {cmd}: {e}");
            std::process::exit(2);
        }
        return;
    }
    let args: Vec<String> = python_cli_compat(raw);
    match args.first().map(String::as_str) {
        Some("info") => {
            if args.get(1).is_some_and(|a| a == "--json") {
                println!("{}", info_json(&args[2..]));
            } else {
                print!("{}", info(&args[1..]));
            }
            return;
        }
        Some("mcp") => {
            crate::mcp::serve();
            return;
        }
        _ => {}
    }
    let mut files = Vec::new();
    let mut opts = io::Options::default();
    let mut title = "TractViewer".to_string();
    let mut snapshot: Option<PathBuf> = None;
    let mut record: Option<PathBuf> = None;
    let mut demo = false;
    let mut no_update = false;
    let (mut frames, mut fps, mut width) = (72usize, 20u16, None::<usize>);
    let mut record_elevation = 0.0f64;
    let mut setup = app::ViewSetup::default();
    let mut any_setup = false;
    let mut size = [1400.0f32, 900.0];
    let mut force_window = std::env::var("TRACTVIEWER_HEADLESS").is_ok_and(|v| v == "0");
    let mut scale = 1.0f32;
    let v3 = |v: Option<String>| -> Option<[f32; 3]> {
        let p: Vec<f32> = v?.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (p.len() == 3).then(|| [p[0], p[1], p[2]])
    };
    // --scene FILE.json (or - for stdin): options and layers from a JSON scene, before the
    // other arguments (which can override them)
    let mut args = args;
    while let Some(i) = args.iter().position(|a| a == "--scene") {
        let Some(src) = args.get(i + 1).cloned() else {
            eprintln!("--scene expects a JSON file (or - for stdin)");
            std::process::exit(2);
        };
        args.drain(i..i + 2);
        match scene_args(&src) {
            Ok((opts_args, layers)) => {
                files.extend(layers);
                args.splice(0..0, opts_args);
            }
            Err(e) => {
                eprintln!("--scene {src}: {e}");
                std::process::exit(2);
            }
        }
    }
    // --option=value is the same as --option value (--azimuth=-30, --slices=-20,10,5);
    // numbers given with leading spaces (" -30", from scripts) are trimmed
    let args: Vec<String> = args
        .into_iter()
        .flat_map(|a| match a.split_once('=') {
            Some((k, v)) if k.starts_with("--") && !k.contains(':') => vec![k.to_string(), v.to_string()],
            _ => vec![a],
        })
        .map(|a| match a.trim() {
            n if a.starts_with(char::is_whitespace) && n.starts_with(|c: char| c == '-' || c.is_ascii_digit()) => n.to_string(),
            _ => a,
        })
        .collect();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return;
            }
            "-V" | "--version" => {
                println!("TractViewer {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--max-points" => {
                let v = it.next().unwrap_or_default();
                opts.max_points = if v == "auto" { None } else { v.parse().ok() };
            }
            "--title" => title = it.next().unwrap_or(title),
            "--demo" => demo = true,
            "--no-update-check" => no_update = true,
            "--uninstall" => {
                // Linux AppImage: menu entry action (see linux_integration.rs)
                println!("{}", crate::linux_integration::uninstall());
                return;
            }
            "--snapshot" => snapshot = it.next().map(PathBuf::from),
            "--record" => record = it.next().map(PathBuf::from),
            "--frames" => frames = it.next().and_then(|v| v.parse().ok()).unwrap_or(frames),
            "--fps" => fps = it.next().and_then(|v| v.parse().ok()).unwrap_or(fps),
            "--gif-width" => width = it.next().and_then(|v| v.parse().ok()).or(width),
            "--record-elevation" => record_elevation = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            "--slices" | "--focus" => {
                let Some(p) = v3(it.next()) else {
                    eprintln!("{a} expects X,Y,Z");
                    std::process::exit(2);
                };
                if a == "--slices" { setup.slices = Some(p) } else { setup.focus = Some(p) }
                any_setup = true;
            }
            "--view" => {
                let v = it.next().unwrap_or_default().to_ascii_uppercase();
                match v.chars().next().filter(|c| "LRAPSI".contains(*c)) {
                    Some(c) if v.len() == 1 => setup.view = Some(c),
                    _ => {
                        eprintln!("--view expects one of L R A P S I");
                        std::process::exit(2);
                    }
                }
                any_setup = true;
            }
            "--zoom" => {
                setup.zoom = it.next().and_then(|v| v.parse().ok());
                any_setup = true;
            }
            "--zoom2d" => {
                setup.zoom2d = it.next().and_then(|v| v.parse().ok());
                any_setup = true;
            }
            "--slab" => {
                setup.slab = it.next().and_then(|v| v.parse().ok());
                any_setup = true;
            }
            "--layout" => {
                match it.next().unwrap_or_default().as_str() {
                    "3d" | "3D" => setup.only3d = true,
                    "quad" | "2x2" => setup.only3d = false,
                    v => {
                        eprintln!("--layout expects 3d or quad, not {v}");
                        std::process::exit(2);
                    }
                }
                any_setup = true;
            }
            "--window" => force_window = true,
            "--scale" => scale = it.next().and_then(|v| v.parse().ok()).filter(|s: &f32| *s > 0.0).unwrap_or(scale),
            "--views-only" => {
                setup.views_only = true;
                any_setup = true;
            }
            "--background" => {
                let v = it.next().unwrap_or_default();
                let Some(c) = params::parse_color(&params::cli_value(&v)) else {
                    eprintln!("--background: bad color {v:?}");
                    std::process::exit(2);
                };
                setup.background = Some(c);
                any_setup = true;
            }
            "--azimuth" | "--elevation" => {
                let v = it.next().and_then(|v| v.parse::<f64>().ok());
                if a == "--azimuth" { setup.azimuth = v } else { setup.elevation = v }
                any_setup = true;
            }
            "--rotation" => {
                let Some(r) = v3(it.next()) else {
                    eprintln!("--rotation expects X,Y,Z");
                    std::process::exit(2);
                };
                setup.rotation = Some(r.map(|x| x as f64));
                any_setup = true;
            }
            "--no-axes" => {
                setup.axes = Some(false);
                any_setup = true;
            }
            "--no-panels" => {
                setup.hide_panels = true;
                any_setup = true;
            }
            "--size" => {
                let v = it.next().unwrap_or_default();
                let p: Vec<f32> = v.split(['x', 'X']).filter_map(|x| x.trim().parse().ok()).collect();
                if p.len() != 2 {
                    eprintln!("--size expects WxH");
                    std::process::exit(2);
                }
                size = [p[0], p[1]];
            }
            _ if a.starts_with("--") => {
                eprintln!("unknown option {a} (see --help)");
                std::process::exit(2);
            }
            _ => match parse_file_arg(&a) {
                Ok(f) => files.push(f),
                Err(e) => {
                    eprintln!("{a}: {e}");
                    std::process::exit(2);
                }
            },
        }
    }
    let batch = snapshot.is_some() || record.is_some();
    let make_app = move |ctx: &eframe::egui::Context| {
        let mut a = app::App::new(files, opts, ctx);
        a.snapshot = snapshot.map(|p| (p, 20));
        if any_setup {
            a.set_setup(setup);
        }
        let video = record.as_ref().and_then(|p| p.extension()).is_some_and(|e| !e.eq_ignore_ascii_case("gif"));
        a.record = record;
        a.set_gif(frames, fps, width.unwrap_or(if video { 0 } else { 480 }));
        a.gif_elevation = record_elevation;
        if demo {
            a.load_demo();
        }
        if no_update {
            a.disable_updates();
        }
        a
    };
    // captures: offscreen when possible (no window, no display needed)
    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    if batch && !force_window {
        match crate::headless::Headless::open() {
            Ok(h) => {
                if let Err(e) = h.run(size, scale, make_app) {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
                return;
            }
            Err(e) => eprintln!("offscreen rendering unavailable ({e}): using a window"),
        }
    }
    let _ = (batch, force_window, scale);
    run_window(&title, size, make_app);
}

/// The application in a desktop window.
fn run_window(title: &str, size: [f32; 2], make_app: impl FnOnce(&eframe::egui::Context) -> app::App + 'static) {
    let native = eframe::NativeOptions {
        viewport: {
            let v = eframe::egui::ViewportBuilder::default().with_title(title).with_inner_size(size).with_drag_and_drop(true);
            match window_icon() {
                Some(icon) => v.with_icon(icon),
                None => v,
            }
        },
        depth_buffer: 24,
        multisampling: 4,
        event_loop_builder: x11_for_file_drops(),
        ..Default::default()
    };
    let r = eframe::run_native("tractviewer", native, Box::new(move |cc| Ok(Box::new(make_app(&cc.egui_ctx)))));
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn icon_decodes() {
        let i = window_icon().unwrap();
        assert_eq!(i.rgba.len(), 128 * 128 * 4);
    }

    #[test]
    fn file_args() {
        let (p, f) = parse_file_arg("a.tck:cmap=plasma,clim=(1,2),color=#ff0000,opacity=0.5").unwrap();
        assert_eq!(p, PathBuf::from("a.tck"));
        assert_eq!(f.cmap.as_deref(), Some("plasma"));
        assert_eq!(f.clim, Some((1.0, 2.0)));
        assert_eq!(f.color, Some([1.0, 0.0, 0.0]));
        let (p, f) = parse_file_arg("C:\\data\\x.nii.gz").unwrap();
        assert_eq!(p, PathBuf::from("C:\\data\\x.nii.gz"));
        assert!(f.cmap.is_none());
    }
}

/// winit has no file drag and drop under Wayland: on Linux, use X11 (XWayland) when it is
/// available, unless TRACTVIEWER_WAYLAND=1.
fn x11_for_file_drops() -> Option<eframe::EventLoopBuilderHook> {
    #[cfg(target_os = "linux")]
    {
        let wayland_wanted = std::env::var_os("TRACTVIEWER_WAYLAND").is_some_and(|v| v != "0");
        if !wayland_wanted && std::env::var_os("DISPLAY").is_some() {
            return Some(Box::new(|b| {
                use winit::platform::x11::EventLoopBuilderExtX11;
                b.with_x11();
            }));
        }
    }
    None
}

/// The Windows build has no console of its own (GUI subsystem): when started from a terminal,
/// print there (help, version, `info`).
fn attach_console() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn AttachConsole(process_id: u32) -> i32;
        }
        const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
        unsafe {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

/// Application icon (packaging/icon.png) at 128 px, for the window and the task bar.
fn window_icon() -> Option<eframe::egui::IconData> {
    const PNG: &[u8] = include_bytes!("../../../packaging/icon.png");
    const SIZE: usize = 128;
    let mut dec = png::Decoder::new(std::io::Cursor::new(PNG));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16 | png::Transformations::ALPHA);
    let mut r = dec.read_info().ok()?;
    let mut buf = vec![0u8; r.output_buffer_size()?];
    let info = r.next_frame(&mut buf).ok()?;
    let (w, h) = (info.width as usize, info.height as usize);
    let nc = match info.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::GrayscaleAlpha => 2,
        _ => return None,
    };
    // box filter down to SIZE x SIZE
    let mut rgba = vec![0u8; SIZE * SIZE * 4];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (x0, x1, y0, y1) = (x * w / SIZE, ((x + 1) * w / SIZE).max(x * w / SIZE + 1), y * h / SIZE, ((y + 1) * h / SIZE).max(y * h / SIZE + 1));
            let mut acc = [0u32; 4];
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let p = &buf[(yy * w + xx) * nc..];
                    let c = if nc == 4 { [p[0], p[1], p[2], p[3]] } else { [p[0], p[0], p[0], p[1]] };
                    for k in 0..4 {
                        acc[k] += c[k] as u32;
                    }
                }
            }
            let n = ((x1 - x0) * (y1 - y0)) as u32;
            for k in 0..4 {
                rgba[(y * SIZE + x) * 4 + k] = (acc[k] / n) as u8;
            }
        }
    }
    Some(eframe::egui::IconData { rgba, width: SIZE as u32, height: SIZE as u32 })
}
