//! The application in a web page (WebAssembly + WebGL2): files arrive as bytes (from the page,
//! the file picker or drops) and captures are downloaded. The JavaScript entry points are in
//! `crates/web`.

use crate::app::{App, FileParams, ViewSetup};
use crate::json::Json;
use std::sync::Mutex;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use eframe::egui;

type Incoming = (String, Vec<u8>, FileParams);

static FILES: Mutex<Vec<Incoming>> = Mutex::new(Vec::new());
static CTX: Mutex<Option<egui::Context>> = Mutex::new(None);

/// Files given to the page since the last frame.
pub fn take_files() -> Vec<Incoming> {
    std::mem::take(&mut *FILES.lock().unwrap())
}

/// Queue a file for the application; `params` is a JSON object of layer parameters (or empty).
pub fn add_file(name: String, bytes: Vec<u8>, params: &str) -> Result<(), String> {
    let prm = if params.trim().is_empty() {
        FileParams::default()
    } else {
        let (p, warnings) = FileParams::from_json(&Json::parse(params)?)?;
        for w in warnings {
            web_sys::console::warn_1(&format!("{name}: {w}").into());
        }
        p
    };
    FILES.lock().unwrap().push((name, bytes, prm));
    if let Some(c) = CTX.lock().unwrap().as_ref() {
        c.request_repaint();
    }
    Ok(())
}

/// View settings from the page: the `--scene` keys (layout, view, background, slices, ...).
pub fn setup_from_json(src: &str) -> Result<Option<ViewSetup>, String> {
    if src.trim().is_empty() {
        return Ok(None);
    }
    let j = Json::parse(src)?;
    let mut s = ViewSetup::default();
    let v3 = |k: &str| -> Option<[f32; 3]> {
        let a = j.get(k)?.as_array()?;
        (a.len() == 3).then(|| [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32))
    };
    s.slices = v3("slices");
    s.focus = v3("focus");
    s.rotation = v3("rotation").map(|r| r.map(|x| x as f64));
    s.view = j.get("view").and_then(|v| v.as_str()).and_then(|v| v.chars().next()).map(|c| c.to_ascii_uppercase());
    s.zoom = j.get("zoom").and_then(|v| v.as_f64());
    s.zoom2d = j.get("zoom2d").and_then(|v| v.as_f64()).map(|v| v as f32);
    s.slab = j.get("slab").and_then(|v| v.as_f64()).map(|v| v as f32);
    s.azimuth = j.get("azimuth").and_then(|v| v.as_f64());
    s.elevation = j.get("elevation").and_then(|v| v.as_f64());
    s.only3d = j.get("layout").and_then(|v| v.as_str()).is_some_and(|v| v.eq_ignore_ascii_case("3d"));
    s.hide_panels = j.get("panels").and_then(|v| v.as_bool()) == Some(false);
    s.views_only = j.get("views_only").and_then(|v| v.as_bool()) == Some(true);
    if j.get("axes").and_then(|v| v.as_bool()) == Some(false) {
        s.axes = Some(false);
    }
    if let Some(b) = j.get("background") {
        s.background = Some(crate::params::parse_color(b).ok_or("background: bad color")?);
    }
    Ok(Some(s))
}

/// Start the application on a canvas.
pub async fn start(canvas: web_sys::HtmlCanvasElement, setup: Option<ViewSetup>) -> Result<(), JsValue> {
    let runner = eframe::WebRunner::new();
    let options = eframe::WebOptions::default();
    runner
        .start(
            canvas,
            options,
            Box::new(move |cc| {
                *CTX.lock().unwrap() = Some(cc.egui_ctx.clone());
                let mut a = App::new(Vec::new(), crate::io::Options::default(), &cc.egui_ctx);
                a.disable_updates();
                if let Some(s) = setup {
                    a.set_setup(s);
                }
                Ok(Box::new(a))
            }),
        )
        .await
}

/// The browser's file picker; the chosen files are read and queued.
pub fn open_dialog() {
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else { return };
    let Ok(input) = doc.create_element("input") else { return };
    let input: web_sys::HtmlInputElement = input.unchecked_into();
    input.set_type("file");
    input.set_multiple(true);
    let accept: Vec<String> = crate::io::EXTENSIONS.iter().filter(|e| !matches!(**e, ".mcm" | ".nhdr")).map(|e| e.to_string()).collect();
    input.set_accept(&format!("{},.gz", accept.join(",")));
    let inp = input.clone();
    let on_change = Closure::once_into_js(move || {
        let Some(list) = inp.files() else { return };
        for i in 0..list.length() {
            let Some(file) = list.get(i) else { continue };
            wasm_bindgen_futures::spawn_local(async move {
                let name = file.name();
                match wasm_bindgen_futures::JsFuture::from(file.array_buffer()).await {
                    Ok(buf) => {
                        let bytes = js_sys::Uint8Array::new(&buf).to_vec();
                        let _ = add_file(name, bytes, "");
                    }
                    Err(e) => web_sys::console::error_2(&format!("{name}: could not read the file").into(), &e),
                }
            });
        }
    });
    input.set_onchange(Some(on_change.unchecked_ref()));
    input.click();
}

/// A file being written; downloaded by the browser once complete (dropped).
pub struct Download {
    pub name: String,
    pub data: Vec<u8>,
}

impl std::io::Write for Download {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.data.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Download {
    fn drop(&mut self) {
        if !self.data.is_empty() {
            download(&self.name, &std::mem::take(&mut self.data));
        }
    }
}

pub fn download(name: &str, data: &[u8]) {
    let run = || -> Option<()> {
        let doc = web_sys::window()?.document()?;
        let arr = js_sys::Array::of1(&js_sys::Uint8Array::from(data));
        let blob = web_sys::Blob::new_with_u8_array_sequence(&arr).ok()?;
        let url = web_sys::Url::create_object_url_with_blob(&blob).ok()?;
        let a: web_sys::HtmlAnchorElement = doc.create_element("a").ok()?.unchecked_into();
        a.set_href(&url);
        a.set_download(name);
        a.click();
        web_sys::Url::revoke_object_url(&url).ok()
    };
    if run().is_none() {
        web_sys::console::error_1(&format!("could not download {name}").into());
    }
}
