//! JavaScript entry points of the web build (see `index.html`):
//!
//! ```js
//! import init, { start, add_file } from "./tractviewer_web.js";
//! await init();
//! await start("canvas-id", JSON.stringify({ layout: "3d" }));
//! add_file("bundle.tck", new Uint8Array(await (await fetch(url)).arrayBuffer()), "{\"cmap\": \"hot\"}");
//! ```
#![cfg(target_arch = "wasm32")]

use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

/// Start the viewer on the canvas `canvas_id`; `setup` is a JSON object of view settings
/// (the `--scene` keys: layout, view, background, slices, panels, ...) or an empty string.
#[wasm_bindgen]
pub async fn start(canvas_id: String, setup: String) -> Result<(), JsValue> {
    let doc = web_sys::window().and_then(|w| w.document()).ok_or("no document")?;
    let canvas = doc
        .get_element_by_id(&canvas_id)
        .ok_or_else(|| format!("no element #{canvas_id}"))?
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .map_err(|_| format!("#{canvas_id} is not a canvas"))?;
    let setup = tractviewer::web::setup_from_json(&setup).map_err(|e| JsValue::from_str(&e))?;
    tractviewer::web::start(canvas, setup).await
}

/// Add a file (its name gives the format); `params` is a JSON object of layer parameters
/// (`{"cmap": "hot", "clim": [0, 1]}`) or an empty string.
#[wasm_bindgen]
pub fn add_file(name: String, bytes: Vec<u8>, params: String) -> Result<(), JsValue> {
    tractviewer::web::add_file(name, bytes, &params).map_err(|e| JsValue::from_str(&e))
}

/// Version of the viewer.
#[wasm_bindgen]
pub fn version() -> String {
    tractviewer::VERSION.to_string()
}
