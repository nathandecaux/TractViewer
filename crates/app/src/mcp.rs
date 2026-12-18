//! MCP server (Model Context Protocol, JSON-RPC 2.0 over stdio): `tractviewer mcp`.
//!
//! Lets an AI agent look at data the way a user would in TractViewer:
//! - `capture`: open files, place the slices and the 3D camera, return a PNG of the window;
//! - `record`: rotation GIF of the 3D view;
//! - `info`: what the files contain (arrays, ranges, sizes);
//! - `centre`: median point and bounds of a file, to place the slices on a bundle.
//!
//! Captures run this same binary with `--snapshot` / `--record` in a child process (offscreen
//! through EGL on Linux, so no display is needed; a crash or a hang cannot take the server
//! down). Register it with, e.g., `claude mcp add tractviewer -- tractviewer mcp`.

use crate::data::Data;
use crate::io;
use crate::json::{Json, base64};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

const PROTOCOL: &str = "2025-06-18";

pub fn serve() {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(msg) = Json::parse(line) else {
            let e = rpc_error(Json::Null, -32700, "parse error");
            let _ = writeln!(stdout, "{e}");
            let _ = stdout.flush();
            continue;
        };
        if let Some(reply) = handle(&msg) {
            let _ = writeln!(stdout, "{reply}");
            let _ = stdout.flush();
        }
    }
}

fn rpc_error(id: Json, code: i64, message: &str) -> Json {
    Json::obj([("jsonrpc", "2.0".into()), ("id", id), ("error", Json::obj([("code", code.into()), ("message", message.into())]))])
}

/// The reply to one message (None for notifications).
pub fn handle(msg: &Json) -> Option<Json> {
    let id = msg.get("id").cloned();
    let method = msg.str("method").unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_default();
    let result = match method {
        "initialize" => Ok(Json::obj([
            ("protocolVersion", params.str("protocolVersion").unwrap_or(PROTOCOL).into()),
            ("capabilities", Json::obj([("tools", Json::obj::<&str>([]))])),
            ("serverInfo", Json::obj([("name", "tractviewer".into()), ("version", crate::VERSION.into())])),
            (
                "instructions",
                "TractViewer renders neuroimaging data: tractograms (.tck .trk), meshes (.vtk .vtp .stl .ply .obj .off .gii), \
                 volumes (.nii .nii.gz .nrrd), diffusion models (DTI, ODF, MCM). Coordinates are world RAS mm. \
                 Use `info` to see the arrays of a file, `centre` to find where a bundle is, then `capture`."
                    .into(),
            ),
        ])),
        "ping" => Ok(Json::obj::<&str>([])),
        "tools/list" => Ok(Json::obj([("tools", tools())])),
        "tools/call" => {
            let name = params.str("name").unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_default();
            let content = match name {
                "capture" => tool_capture(&args, false),
                "record" => tool_capture(&args, true),
                "info" => tool_info(&args),
                "centre" | "center" => tool_centre(&args),
                _ => Err(format!("unknown tool {name:?}")),
            };
            // tool errors are results, not protocol errors
            Ok(match content {
                Ok(c) => Json::obj([("content", Json::Arr(c))]),
                Err(e) => Json::obj([("content", Json::Arr(vec![text(format!("error: {e}"))])), ("isError", true.into())]),
            })
        }
        _ => Err((-32601, format!("method not found: {method}"))),
    };
    let id = id?; // notification: no reply
    Some(match result {
        Ok(r) => Json::obj([("jsonrpc", "2.0".into()), ("id", id), ("result", r)]),
        Err((code, m)) => rpc_error(id, code, &m),
    })
}

fn text(s: impl Into<String>) -> Json {
    Json::obj([("type", "text".into()), ("text", Json::Str(s.into()))])
}

fn schema(props: Vec<(&str, Json)>, required: &[&str]) -> Json {
    Json::obj([
        ("type", "object".into()),
        ("properties", Json::obj(props)),
        ("required", Json::Arr(required.iter().map(|s| (*s).into()).collect())),
    ])
}

fn prop(ty: &str, desc: &str) -> Json {
    Json::obj([("type", ty.into()), ("description", desc.into())])
}

fn num_array(desc: &str) -> Json {
    Json::obj([("type", "array".into()), ("items", Json::obj([("type", Json::from("number"))])), ("description", desc.into())])
}

fn enum_prop(values: &[&str], desc: &str) -> Json {
    Json::obj([("type", "string".into()), ("enum", Json::Arr(values.iter().map(|s| (*s).into()).collect())), ("description", desc.into())])
}

fn file_schema() -> Json {
    let obj = schema(
        vec![
            ("path", prop("string", "file path")),
            ("name", prop("string", "layer name")),
            ("color", prop("string", "solid color: red, #ff8800, (1,0.5,0)")),
            ("cmap", prop("string", "colormap (viridis, plasma, gray, hot, jet, labels, ...)")),
            ("clim", num_array("display range [min, max]")),
            ("opacity", prop("number", "0..1")),
            ("display_array", prop("string", "array used for colors (see `info`)")),
            ("line_width", prop("number", "streamline width")),
            ("model", enum_prop(&["dti", "odf", "scalar"], "interpretation of a 4D/5D NIfTI")),
            ("coord", enum_prop(&["lps", "ras"], "frame of a tractogram / mesh file (default RAS)")),
            ("max_points", prop("integer", "point budget of a tractogram (0: all)")),
        ],
        &["path"],
    );
    Json::obj([("oneOf", Json::Arr(vec![prop("string", "file path"), obj]))])
}

fn view_props() -> Vec<(&'static str, Json)> {
    vec![
        ("files", Json::obj([("type", "array".into()), ("items", file_schema()), ("description", "files to open, in layer order".into())])),
        ("slices", num_array("slice positions [x, y, z] (world RAS mm); also centres the views")),
        ("centre_on", prop("string", "file whose median point gives the slices (e.g. a bundle)")),
        ("focus", num_array("centre of the views [x, y, z] (default: the slices)")),
        ("view", enum_prop(&["L", "R", "A", "P", "S", "I"], "3D view from one side")),
        ("zoom", prop("number", "3D zoom (> 1 closer)")),
        ("zoom2d", prop("number", "2D zoom (> 1 closer)")),
        ("slab", prop("number", "2D slab thickness in mm (default 4)")),
        ("layout", enum_prop(&["quad", "3d"], "quad: 3D + axial, coronal, sagittal (default); 3d: the 3D view only")),
        ("size", prop("string", "window size WxH (default 1400x900)")),
        ("scale", prop("number", "pixels per point (2 for a sharper, larger image)")),
        ("panels", prop("boolean", "show the side panels (default false)")),
        ("out", prop("string", "output path to keep (default: temporary file)")),
        ("timeout", prop("integer", "seconds (default 180)")),
    ]
}

fn tools() -> Json {
    let mut record = view_props();
    record.extend([
        ("frames", prop("integer", "number of frames (default 72)")),
        ("fps", prop("integer", "frames per second (default 20)")),
        ("width", prop("integer", "GIF width in pixels (default 480)")),
    ]);
    let tool = |name: &str, desc: &str, input: Json| {
        Json::obj([("name", name.into()), ("description", desc.into()), ("inputSchema", input)])
    };
    Json::Arr(vec![
        tool(
            "capture",
            "Open files in TractViewer (volumes, tractograms, meshes, diffusion models), place the slices and the \
             3D camera, and return a PNG of the window. Quad layout: axial (bottom right of the 2D views), \
             sagittal, coronal slices with the streamlines crossing a slab around each slice, plus the 3D view.",
            schema(view_props(), &["files"]),
        ),
        tool("record", "Rotation GIF of the 3D view (same options as capture). Returns the GIF path.", schema(record, &["files"])),
        tool(
            "info",
            "Describe files: kind, dimensions, spacing, number of streamlines, arrays with their ranges, bounds.",
            schema(vec![("files", Json::obj([("type", "array".into()), ("items", prop("string", "path"))]))], &["files"]),
        ),
        tool(
            "centre",
            "Median point, bounds and point count (world RAS mm) of a tractogram or mesh (centre and bounds of a \
             volume), to place the slices on a structure.",
            schema(vec![("path", prop("string", "file path"))], &["path"]),
        ),
    ])
}

/// A file argument ("path" or {"path":..., key: value}) as the command line spells it.
fn file_arg(f: &Json) -> Result<String, String> {
    let (path, opts) = match f {
        Json::Str(s) => (s.clone(), None),
        Json::Obj(_) => (f.str("path").ok_or("file without \"path\"")?.to_string(), Some(f)),
        _ => return Err("files: expected paths or objects".into()),
    };
    if !PathBuf::from(&path).exists() {
        return Err(format!("no such file: {path}"));
    }
    let mut params = Vec::new();
    if let Some(o) = opts {
        for k in ["name", "color", "cmap", "clim", "opacity", "display_array", "line_width", "model", "coord", "max_points"] {
            let Some(v) = o.get(k) else { continue };
            let v = match (k, v) {
                ("clim", Json::Arr(a)) => a.iter().filter_map(Json::as_f64).map(|x| x.to_string()).collect::<Vec<_>>().join(":"),
                ("color", Json::Arr(a)) => format!("({})", a.iter().filter_map(Json::as_f64).map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
                (_, Json::Str(s)) => s.clone(),
                (_, other) => other.to_string(),
            };
            if v.contains(',') && !(v.starts_with('(') && v.ends_with(')')) {
                return Err(format!("{k}: commas are not allowed in a value"));
            }
            params.push(format!("{k}={v}"));
        }
    }
    Ok(if params.is_empty() { path } else { format!("{path}:{}", params.join(",")) })
}

fn v3(v: &Json) -> Result<String, String> {
    let n: Vec<f64> = match v {
        Json::Arr(a) => a.iter().filter_map(Json::as_f64).collect(),
        Json::Str(s) => s.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        _ => vec![],
    };
    if n.len() != 3 {
        return Err("expected 3 coordinates".into());
    }
    Ok(format!("{:.2},{:.2},{:.2}", n[0], n[1], n[2]))
}

fn temp_path(ext: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    std::env::temp_dir().join(format!("tractviewer_{}_{nanos}.{ext}", std::process::id()))
}

fn tool_capture(a: &Json, gif: bool) -> Result<Vec<Json>, String> {
    let files = a.get("files").and_then(Json::as_array).ok_or("files: at least one file")?;
    if files.is_empty() {
        return Err("files: at least one file".into());
    }
    let out = a.str("out").map(PathBuf::from).unwrap_or_else(|| temp_path(if gif { "gif" } else { "png" }));
    let mut cmd = crate::cli::self_command()?;
    cmd.env("TRACTVIEWER_NO_UPDATE", "1").arg("--no-update-check").arg(if gif { "--record" } else { "--snapshot" }).arg(&out);
    let mut note = format!("saved {}", out.display());
    if let Some(p) = a.str("centre_on") {
        let c = centre_of(p)?;
        let m = c.get("median").ok_or("centre_on: no points")?;
        let s = v3(m)?;
        note += &format!("; slices {s}");
        cmd.args(["--slices", &s]);
    } else if let Some(s) = a.get("slices") {
        cmd.args(["--slices", &v3(s)?]);
    }
    if let Some(f) = a.get("focus") {
        cmd.args(["--focus", &v3(f)?]);
    }
    for k in ["view", "zoom", "zoom2d", "slab", "layout", "size", "scale", "frames", "fps"] {
        if let Some(v) = a.get(k) {
            let v = v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
            cmd.args([format!("--{k}"), v]);
        }
    }
    if let Some(w) = a.get("width") {
        cmd.args(["--gif-width".to_string(), w.to_string()]);
    }
    if !a.bool("panels").unwrap_or(false) {
        cmd.arg("--no-panels");
    }
    for f in files {
        cmd.arg(file_arg(f)?);
    }
    let timeout = Duration::from_secs(a.f64("timeout").unwrap_or(180.0).max(1.0) as u64);
    let _ = std::fs::remove_file(&out);
    let (ok, log) = run_with_timeout(cmd, timeout)?;
    if !ok || !out.exists() {
        let tail: String = log.chars().rev().take(1500).collect::<Vec<_>>().into_iter().rev().collect();
        return Err(format!("tractviewer failed: {tail}"));
    }
    if gif {
        return Ok(vec![text(note)]);
    }
    let png = std::fs::read(&out).map_err(|e| e.to_string())?;
    Ok(vec![Json::obj([("type", "image".into()), ("data", base64(&png).into()), ("mimeType", "image/png".into())]), text(note)])
}

/// Runs a capture; returns (success, stderr + stdout).
fn run_with_timeout(mut cmd: Command, timeout: Duration) -> Result<(bool, String), String> {
    use std::process::Stdio;
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    let read = |r: Option<Box<dyn std::io::Read + Send>>| {
        std::thread::spawn(move || {
            let mut s = String::new();
            if let Some(mut r) = r {
                let _ = r.read_to_string(&mut s);
            }
            s
        })
    };
    let err = read(child.stderr.take().map(|r| Box::new(r) as _));
    let out = read(child.stdout.take().map(|r| Box::new(r) as _));
    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            break Some(st);
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let log = format!("{}{}", err.join().unwrap_or_default(), out.join().unwrap_or_default());
    match status {
        Some(st) => Ok((st.success(), log)),
        None => Err(format!("timed out after {} s", timeout.as_secs())),
    }
}

fn tool_info(a: &Json) -> Result<Vec<Json>, String> {
    let files: Vec<String> = match a.get("files") {
        Some(Json::Arr(v)) => v.iter().filter_map(|f| f.as_str().map(str::to_string)).collect(),
        Some(Json::Str(s)) => vec![s.clone()],
        _ => return Err("files: expected a list of paths".into()),
    };
    Ok(vec![text(crate::cli::info(&files).trim_end())])
}

fn tool_centre(a: &Json) -> Result<Vec<Json>, String> {
    let p = a.str("path").ok_or("path: missing")?;
    Ok(vec![text(centre_of(p)?.to_string())])
}

fn round2(v: [f32; 3]) -> Json {
    Json::Arr(v.iter().map(|x| Json::Num((*x as f64 * 100.0).round() / 100.0)).collect())
}

/// Median point and bounds of the first dataset of a file.
pub fn centre_of(path: &str) -> Result<Json, String> {
    let ds = io::load(std::path::Path::new(path), &io::Options { max_points: Some(2_000_000), model: None })?;
    let d = ds.first().ok_or("empty file")?;
    let (lo, hi) = d.bounds().ok_or("no points")?;
    let pts = match d {
        Data::Tracts(t) => &t.points,
        Data::Mesh(m) => &m.points,
        Data::Volume(_) => {
            let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
            return Ok(Json::obj([("median", round2(c)), ("min", round2(lo)), ("max", round2(hi)), ("kind", "volume".into())]));
        }
    };
    let mut med = [0f32; 3];
    for (k, m) in med.iter_mut().enumerate() {
        let mut v: Vec<f32> = pts.iter().map(|p| p[k]).collect();
        let mid = v.len() / 2;
        *m = *v.select_nth_unstable_by(mid, f32::total_cmp).1;
    }
    Ok(Json::obj([
        ("median", round2(med)),
        ("min", round2(lo)),
        ("max", round2(hi)),
        ("points", pts.len().into()),
        ("kind", d.kind().into()),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn protocol() {
        let r = handle(&Json::parse(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#).unwrap()).unwrap();
        let tools = r.get("result").unwrap().get("tools").unwrap().as_array().unwrap();
        assert!(tools.iter().any(|t| t.str("name") == Some("capture")));
        assert!(handle(&Json::parse(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).unwrap()).is_none());
        let r = handle(&Json::parse(r#"{"jsonrpc":"2.0","id":"x","method":"nope"}"#).unwrap()).unwrap();
        assert!(r.get("error").is_some());
    }
    #[test]
    fn file_args() {
        let f = Json::parse(r#"{"path":"Cargo.toml","cmap":"hot","clim":[0,1.5],"color":[1,0.5,0]}"#).unwrap();
        assert_eq!(file_arg(&f).unwrap(), "Cargo.toml:color=(1,0.5,0),cmap=hot,clim=0:1.5");
    }
}
