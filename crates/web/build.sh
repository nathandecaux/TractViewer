#!/usr/bin/env bash
# Build the browser version: crates/web/dist/{index.html, tractviewer_web.js, tractviewer_web_bg.wasm}
# Needs the wasm32-unknown-unknown target and wasm-bindgen-cli of the same version as the
# wasm-bindgen crate (Cargo.lock). wasm-opt (binaryen), when found, makes the file smaller.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(realpath "$HERE/../..")
OUT=${1:-$HERE/dist}
cd "$ROOT"
# keep the target_features section wasm-bindgen reads (strip = true removes it)
CARGO_PROFILE_RELEASE_STRIP=debuginfo cargo build --release --locked --target wasm32-unknown-unknown -p tractviewer-web
mkdir -p "$OUT"
wasm-bindgen --target web --no-typescript --out-dir "$OUT" target/wasm32-unknown-unknown/release/tractviewer_web.wasm
if command -v wasm-opt >/dev/null; then
    wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
        -o "$OUT/tractviewer_web_bg.wasm" "$OUT/tractviewer_web_bg.wasm"
fi
cp "$HERE/static/index.html" "$OUT/index.html"
ls -la "$OUT"
