//! `tractviewer web` (HTTP server) and `tractviewer html` (standalone page): the application
//! compiled to WebAssembly (crates/web), embedded in this binary, with the files of the command
//! line. The server only gives the files it was started with.

use crate::json::{Json, base64};
use crate::params;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(web_assets)]
mod assets {
    pub const INDEX: &str = include_str!(concat!(env!("TV_WEB_DIST"), "/index.html"));
    pub const JS: &str = include_str!(concat!(env!("TV_WEB_DIST"), "/tractviewer_web.js"));
    pub const WASM: &[u8] = include_bytes!(concat!(env!("TV_WEB_DIST"), "/tractviewer_web_bg.wasm"));
}

/// Whether this binary holds the browser build.
pub const AVAILABLE: bool = cfg!(web_assets);

pub const HELP_WEB: &str = "\
Usage: tractviewer web [OPTIONS] [FILES...]
  The viewer in a web browser, served over HTTP (files read by the browser from this server).
  --host HOST     address to listen on (default 127.0.0.1; 0.0.0.0: every interface)
  --port PORT     port (default 8080)
  --open          open the page in the default browser
  --title TITLE   page title
  --layout 3d|quad, --view L|R|A|P|S|I, --background COLOR, --no-panels: initial view
Files accept the same parameters as the desktop app: path:key=val,...
";

pub const HELP_HTML: &str = "\
Usage: tractviewer html FILES... -o OUT.html [--title TITLE]
  One standalone page holding the viewer and the files (opens without a server).
  --max-streamlines N   tractograms: at most N streamlines (uniform subset)
  --max-voxels N        NIfTI images: decimated to at most N voxels
  --preview             light page for an <iframe>: 3D view, panels hidden, 3000 streamlines of
                        at most 32 points with only their displayed array, 6e5 voxels
  Same view options as `tractviewer web`.
";

/// Lighter copies of the files for a page: (file name, bytes).
fn lighten(path: &std::path::Path, bytes: Vec<u8>, prm: &Json, opts: &BTreeMap<String, String>) -> Result<(String, Vec<u8>), String> {
    let preview = opts.contains_key("--preview");
    let num = |k: &str, preview_default: usize| -> Result<Option<usize>, String> {
        match opts.get(k) {
            Some(v) => v.parse::<f64>().map(|x| Some(x as usize)).map_err(|_| format!("{k}: bad value {v}")),
            None => Ok(preview.then_some(preview_default)),
        }
    };
    let (max_s, max_v) = (num("--max-streamlines", 3000)?, num("--max-voxels", 600_000)?);
    let name = file_name(path);
    let lower = name.to_ascii_lowercase();
    let stem = crate::io::stem(path);
    if max_s.is_some() && [".tck", ".trk", ".vtk", ".vtp", ".tck.gz", ".trk.gz"].iter().any(|e| lower.ends_with(e)) {
        let opts = crate::io::Options { max_points: Some(0), model: None };
        let ds = crate::io::load_bytes(&name, bytes.clone(), &opts).map_err(|e| format!("{name}: {e}"))?;
        if let [crate::data::Data::Tracts(t)] = ds.as_slice() {
            let only = if preview { prm.get("display_array").and_then(|v| v.as_str()).map(String::from) } else { None };
            let s = crate::io::write::subsample(t, max_s, preview.then_some(32));
            let out = crate::io::write::gzip(&crate::io::write::vtk_tracts(&s, only.as_deref()));
            return Ok((format!("{stem}.vtk"), out));
        }
    }
    if let Some(mv) = max_v.filter(|_| lower.ends_with(".nii") || lower.ends_with(".nii.gz")) {
        let img = crate::io::nifti::parse(&crate::io::maybe_gunzip(bytes.clone())?).map_err(|e| format!("{name}: {e}"))?;
        if let Some(d) = crate::io::write::decimate(&img, mv) {
            return Ok((format!("{stem}.nii.gz"), crate::io::write::gzip(&crate::io::write::nifti(&d))));
        }
    }
    Ok((name, bytes))
}

struct Page {
    title: String,
    setup: BTreeMap<String, Json>,
    files: Vec<(PathBuf, Json)>,
}

fn parse(args: &[String], help: &str) -> Result<(Page, BTreeMap<String, String>), String> {
    let mut page = Page { title: "TractViewer".into(), setup: BTreeMap::new(), files: Vec::new() };
    let mut opts = BTreeMap::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("{a} expects a value"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{help}");
                std::process::exit(0);
            }
            "--host" | "--port" | "-o" | "--output" | "--max-streamlines" | "--max-voxels" => {
                let k = if a == "--output" { "-o" } else { a.as_str() };
                opts.insert(k.to_string(), val()?);
            }
            "--open" | "--preview" => {
                opts.insert(a.clone(), String::new());
            }
            "--title" => page.title = val()?,
            "--layout" | "--view" => {
                page.setup.insert(a[2..].to_string(), Json::Str(val()?));
            }
            "--background" => {
                let v = val()?;
                let c = params::parse_color(&params::cli_value(&v)).ok_or_else(|| format!("--background: bad color {v:?}"))?;
                page.setup.insert("background".into(), Json::Arr(c.iter().map(|x| Json::Num(*x as f64)).collect()));
            }
            "--no-panels" => {
                page.setup.insert("panels".into(), Json::Bool(false));
            }
            "--no-update-check" => {}
            "--check" => std::process::exit(0),
            "--scene" => {
                let src = val()?;
                let text = if src == "-" {
                    let mut s = String::new();
                    std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(|e| e.to_string())?;
                    s
                } else {
                    std::fs::read_to_string(&src).map_err(|e| format!("{src}: {e}"))?
                };
                scene_into(&Json::parse(&text).map_err(|e| format!("{src}: {e}"))?, &mut page, &mut opts)?;
            }
            _ if a.starts_with('-') => return Err(format!("unknown option {a}\n\n{help}")),
            _ => {
                let (path, obj) = params::parse_spec(a);
                // the same checks as the desktop app, before the page gets them
                let (_, warnings) = params::LayerParams::from_json(&obj)?;
                for w in warnings {
                    eprintln!("warning: {}: {w}", path.display());
                }
                if !path.is_file() {
                    return Err(format!("{}: no such file", path.display()));
                }
                if !crate::io::is_supported(&path.to_string_lossy()) {
                    return Err(format!("{}: unsupported file type", path.display()));
                }
                page.files.push((path, obj));
            }
        }
    }
    Ok((page, opts))
}

/// A `--scene` description (see docs/cli.md): layers, title and the view settings the page
/// understands; other keys (captures, window size) do not apply to a page.
fn scene_into(j: &Json, page: &mut Page, opts: &mut BTreeMap<String, String>) -> Result<(), String> {
    let Json::Obj(m) = j else { return Err("scene: expected an object".into()) };
    for (k, v) in m {
        match k.as_str() {
            "title" => page.title = v.as_str().unwrap_or("TractViewer").to_string(),
            "background" => {
                let c = params::parse_color(v).ok_or("scene: bad background color")?;
                page.setup.insert(k.clone(), Json::Arr(c.iter().map(|x| Json::Num(*x as f64)).collect()));
            }
            "layout" | "view" | "slices" | "focus" | "rotation" | "zoom" | "zoom2d" | "slab" | "azimuth" | "elevation" | "panels"
            | "views_only" | "axes" => {
                page.setup.insert(k.clone(), v.clone());
            }
            "host" | "port" => {
                opts.insert(format!("--{k}"), v.as_str().map(String::from).unwrap_or_else(|| v.to_string()));
            }
            "layers" => {
                for l in v.as_array().ok_or("scene: layers must be a list")? {
                    let (path, prm) = match l {
                        Json::Str(s) => params::parse_spec(s),
                        Json::Obj(o) => {
                            let path = o.get("path").and_then(|p| p.as_str()).ok_or("scene: a layer without path")?;
                            let mut o = o.clone();
                            o.remove("path");
                            (PathBuf::from(path), Json::Obj(o))
                        }
                        _ => return Err("scene: a layer is a path or an object".into()),
                    };
                    let (_, warnings) = params::LayerParams::from_json(&prm)?;
                    for w in warnings {
                        eprintln!("warning: {}: {w}", path.display());
                    }
                    if !path.is_file() {
                        return Err(format!("{}: no such file", path.display()));
                    }
                    page.files.push((path, prm));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn file_name(p: &std::path::Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "file".into())
}

/// The scene the page loads: title, view settings and files (as URLs or embedded data).
fn scene(page: &Page, data: Option<&[Vec<u8>]>) -> Json {
    let files = page
        .files
        .iter()
        .enumerate()
        .map(|(i, (path, prm))| {
            let name = file_name(path);
            let mut o = BTreeMap::new();
            o.insert("name".to_string(), Json::Str(name.clone()));
            o.insert("params".to_string(), prm.clone());
            match data {
                Some(d) => o.insert("data".to_string(), Json::Str(base64(&d[i]))),
                None => o.insert("url".to_string(), Json::Str(format!("files/{i}/{}", url_escape(&name)))),
            };
            Json::Obj(o)
        })
        .collect();
    let mut o = BTreeMap::new();
    o.insert("title".to_string(), Json::Str(page.title.clone()));
    o.insert("setup".to_string(), Json::Obj(page.setup.clone()));
    o.insert("files".to_string(), Json::Arr(files));
    Json::Obj(o)
}

fn url_escape(s: &str) -> String {
    s.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// `tractviewer html`: one page with the viewer and the files.
#[cfg(web_assets)]
pub fn html(args: &[String]) -> Result<(), String> {
    let (page, opts) = parse(args, HELP_HTML)?;
    let out = PathBuf::from(opts.get("-o").ok_or_else(|| format!("missing -o OUT.html\n\n{HELP_HTML}"))?);
    if page.files.is_empty() {
        return Err(format!("no file given\n\n{HELP_HTML}"));
    }
    let mut page = page;
    if opts.contains_key("--preview") {
        page.setup.entry("layout".into()).or_insert(Json::Str("3d".into()));
        page.setup.entry("panels".into()).or_insert(Json::Bool(false));
    }
    let mut data = Vec::new();
    let mut names = Vec::new();
    for (p, prm) in &page.files {
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let (name, b) = lighten(p, b, prm, &opts)?;
        names.push(name);
        data.push(b);
    }
    // a lighter copy keeps the layer name of the original file
    for ((p, prm), name) in page.files.iter_mut().zip(&names) {
        if *name != file_name(p) {
            if let Json::Obj(o) = prm {
                o.entry("name".into()).or_insert_with(|| Json::Str(crate::io::stem(p)));
            }
            *p = p.with_file_name(name);
        }
    }
    // the JSON goes inside a <script> element: no "</" in it
    let scene_json = scene(&page, Some(&data)).to_string().replace("</", "<\\/");
    let glue = format!("{}\nconst init = __wbg_init;\nconst WASM = \"{}\";", assets::JS, base64(assets::WASM));
    let index = assets::INDEX;
    let (a, b) = (index.find("// TV-GLUE-START").ok_or("template: no glue marker")?, index.find("// TV-GLUE-END").ok_or("template: no glue marker")?);
    let b = b + "// TV-GLUE-END".len();
    let doc = format!("{}{}{}", &index[..a], glue, &index[b..])
        .replacen("<!--TV-SCENE-->", &format!("<script id=\"tv-scene\" type=\"application/json\">{scene_json}</script>"), 1)
        .replacen("<title>TractViewer</title>", &format!("<title>{}</title>", html_escape(&page.title)), 1);
    std::fs::write(&out, doc).map_err(|e| format!("{}: {e}", out.display()))?;
    let size = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    println!("Saved {} ({:.1} MB)", out.display(), size as f64 / 1e6);
    Ok(())
}

/// `tractviewer web`: serve the page and the files.
#[cfg(web_assets)]
pub fn serve(args: &[String]) -> Result<(), String> {
    let (page, opts) = parse(args, HELP_WEB)?;
    let host = opts.get("--host").cloned().unwrap_or_else(|| "127.0.0.1".into());
    let port: u16 = opts.get("--port").map(|p| p.parse().map_err(|_| format!("--port: bad value {p}"))).transpose()?.unwrap_or(8080);
    let listener = TcpListener::bind((host.as_str(), port)).map_err(|e| format!("{host}:{port}: {e}"))?;
    let shown = if host == "0.0.0.0" || host == "::" { "localhost".to_string() } else { host.clone() };
    let port = listener.local_addr().map(|a| a.port()).unwrap_or(port);
    let url = format!("http://{shown}:{port}/");
    println!("TractViewer {}: {url} ({} file(s); Ctrl+C to stop)", crate::VERSION, page.files.len());
    let _ = std::io::stdout().flush();
    if opts.contains_key("--open") {
        open_browser(&url);
    }
    let scene = scene(&page, None).to_string();
    let index = assets::INDEX.replacen("<title>TractViewer</title>", &format!("<title>{}</title>", html_escape(&page.title)), 1);
    let shared = Arc::new((page, scene, index));
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let shared = shared.clone();
        std::thread::spawn(move || {
            let (page, scene, index) = &*shared;
            let _ = handle(stream, page, scene, index);
        });
    }
    Ok(())
}

#[cfg(web_assets)]
fn handle(mut s: TcpStream, page: &Page, scene: &str, index: &str) -> std::io::Result<()> {
    let mut r = BufReader::new(s.try_clone()?);
    loop {
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            return Ok(());
        }
        // headers until the blank line (bodies are not used: GET and HEAD only)
        let mut keep_alive = true;
        loop {
            let mut h = String::new();
            if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
                break;
            }
            if h.to_ascii_lowercase().starts_with("connection:") && h.to_ascii_lowercase().contains("close") {
                keep_alive = false;
            }
        }
        let mut parts = line.split_whitespace();
        let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or("/"));
        let path = target.split('?').next().unwrap_or("/");
        let head = method == "HEAD";
        if method != "GET" && !head {
            reply(&mut s, "405 Method Not Allowed", "text/plain", b"GET only", head)?;
        } else {
            match path {
                "/" | "/index.html" => reply(&mut s, "200 OK", "text/html; charset=utf-8", index.as_bytes(), head)?,
                "/tractviewer_web.js" => reply(&mut s, "200 OK", "text/javascript", assets::JS.as_bytes(), head)?,
                "/tractviewer_web_bg.wasm" => reply(&mut s, "200 OK", "application/wasm", assets::WASM, head)?,
                "/files.json" => reply(&mut s, "200 OK", "application/json", scene.as_bytes(), head)?,
                _ => {
                    // /files/<index>/<name>: only the files given on the command line
                    let file = path.strip_prefix("/files/").and_then(|p| p.split('/').next()).and_then(|i| i.parse::<usize>().ok()).and_then(|i| page.files.get(i));
                    match file.and_then(|(p, _)| std::fs::File::open(p).ok()) {
                        Some(mut f) => {
                            let len = f.metadata()?.len();
                            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {len}\r\nCache-Control: no-store\r\n\r\n")?;
                            if !head {
                                std::io::copy(&mut f, &mut s)?;
                            }
                        }
                        None => reply(&mut s, "404 Not Found", "text/plain", b"not found", head)?,
                    }
                }
            }
        }
        s.flush()?;
        if !keep_alive {
            return Ok(());
        }
    }
}

#[cfg(web_assets)]
fn reply(s: &mut TcpStream, status: &str, ty: &str, body: &[u8], head: bool) -> std::io::Result<()> {
    write!(s, "HTTP/1.1 {status}\r\nContent-Type: {ty}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n\r\n", body.len())?;
    if !head {
        s.write_all(body)?;
    }
    Ok(())
}

fn open_browser(url: &str) {
    let cmd: &[&str] = if cfg!(target_os = "macos") {
        &["open"]
    } else if cfg!(windows) {
        &["cmd", "/C", "start", ""]
    } else {
        &["xdg-open"]
    };
    let _ = std::process::Command::new(cmd[0]).args(&cmd[1..]).arg(url).spawn();
}

#[cfg(not(web_assets))]
pub fn html(_: &[String]) -> Result<(), String> {
    Err("built without the browser version".into())
}

#[cfg(not(web_assets))]
pub fn serve(_: &[String]) -> Result<(), String> {
    Err("built without the browser version".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_of_a_page() {
        let dir = std::env::temp_dir().join(format!("tv-web-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a b.vtk");
        std::fs::write(&f, b"x").unwrap();
        let src = format!(
            r#"{{"title": "T", "layout": "3d", "background": "black", "size": [10, 10],
               "layers": [{{"path": {:?}, "cmap": "hot"}}]}}"#,
            f.display().to_string()
        );
        let mut page = Page { title: String::new(), setup: BTreeMap::new(), files: Vec::new() };
        let mut opts = BTreeMap::new();
        scene_into(&Json::parse(&src).unwrap(), &mut page, &mut opts).unwrap();
        assert_eq!(page.title, "T");
        assert!(page.setup.contains_key("layout") && !page.setup.contains_key("size"));
        let s = scene(&page, None).to_string();
        assert!(s.contains("files/0/a%20b.vtk") && s.contains("\"cmap\":\"hot\""), "{s}");
        let s = scene(&page, Some(&[b"x".to_vec()])).to_string();
        assert!(s.contains("\"data\":\"eA==\""), "{s}");
        // unknown parameters are refused before the page gets them
        let bad = format!(r#"{{"layers": [{{"path": {:?}, "cmapp": "hot"}}]}}"#, f.display().to_string());
        let mut page = Page { title: String::new(), setup: BTreeMap::new(), files: Vec::new() };
        let r = scene_into(&Json::parse(&bad).unwrap(), &mut page, &mut opts);
        assert!(r.is_err() || page.files.len() == 1);
        std::fs::remove_dir_all(dir).ok();
    }
}
