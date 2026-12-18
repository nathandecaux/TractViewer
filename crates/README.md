# TractViewer (Rust)

The packaged TractViewer application (installers, AppImage, APK on the GitHub releases): a
clean-room Rust implementation of the TractViewer desktop app: tractograms, meshes, NIfTI
volumes and diffusion models in one native window. It is a single ~10 MB binary with no
Python, no browser and no webview. The UI is [egui](https://github.com/emilk/egui) over
OpenGL 3.3, and every file reader is written in Rust in this crate.

![TractViewer (Rust)](../docs/desktop-screenshot.png)

## Build

From the repository root (Cargo workspace):

```bash
cargo build --release          # → target/release/tractviewer
```

| Crate | Path | Contents |
|---|---|---|
| `tractviewer-core` | `crates/core` | readers (`io/`), scene data, colormaps, glyphs, isosurfaces, camera, demo scene: no GUI |
| `tractviewer` | `crates/app` | egui/OpenGL application, CLI, updater (binary `tractviewer`) |
| `tractviewer-android` | `crates/android` | Android NativeActivity library |
| `tractviewer-web` | `crates/web` | the application in the browser: WebAssembly entry points, `index.html`, `build.sh` |
| `tractviewer-py` | `crates/python` | Python extension `tractviewer._core` (PyO3, built by maturin from `pyproject.toml`) |

Dependencies: `eframe` (egui + glow/OpenGL, no accesskit), `flate2` (gzip/zlib), `png` and `gif`
(captures). There are no GTK or system dialog dependencies: the file dialog is built in, and
files can also be dropped on the window.

## Usage

```bash
tractviewer anat.nii.gz bundle.trk surface.vtk
tractviewer fa.nii.gz:cmap=gray,clim=0:0.8 bundle.tck:display_array=fa,cmap=plasma,line_width=3
tractviewer info bundle.vtk                   # arrays, ranges and sizes, no window
tractviewer --record rot.gif --frames 72 bundle.tck
tractviewer --snapshot view.png anat.nii.gz   # capture of the window once loaded, then quit
tractviewer --demo                               # synthetic brain, bundles and nuclei
tractviewer mcp                                  # MCP server for AI agents (docs/mcp.md)
```

`--snapshot` and `--record` render offscreen on Linux (EGL device, surfaceless context, see
`headless.rs`): no window and no display needed. `--window` (or `TRACTVIEWER_HEADLESS=0`) uses a
visible window instead; `--scale 2` doubles the resolution of offscreen captures.

Per-file parameters (`path:key=val,key=val`): `name`, `cmap`, `clim=(a,b)` or `clim=a:b`,
`opacity`, `color` (`red`, `#ff8800`, `(1,0.5,0)`), `display_array`, `line_width`,
`model=dti|odf|scalar`, `max_points=N`, `coord=lps` (the file's coordinates are LPS).
`cmap=labels` turns on discrete coloring: one class per label for label maps, otherwise
classes generated from the values.

Options: `--max-points N|auto` (also `TRACTVIEWER_MAX_POINTS`), `--title`, `--demo`,
`--snapshot`, `--record`, `--frames`, `--fps`, `--gif-width`, `--version`.

## Releases and updates

The CI (`.github/workflows/desktop.yml`) builds the releases from this crate. The version is
`tractviewer/_version.py`. `packaging/bump_version.py` copies it into the workspace `Cargo.toml`
and `Cargo.lock`, and `packaging/release.sh patch|minor|major` bumps,
tags and pushes.

| Platform | Asset | Made by |
|---|---|---|
| Windows | `TractViewer-<v>-windows-x64-setup.exe` | `packaging/windows/installer.iss` (Inno Setup) |
| macOS | `TractViewer-<v>-macos-<arm64\|x86_64>.dmg` / `.zip` | `packaging/macos/make_app.sh` + `build_dmg.sh` |
| Linux | `TractViewer-<v>-linux-x86_64.AppImage` | `packaging/linux/build_appimage.sh` |
| Android | `TractViewer-<v>-android-arm64.apk` | `crates/android/build_apk.sh` |

The asset names and the Windows AppId are those of the former Python builds. Installed Python
versions therefore update themselves to this application, and the installer removes their
`_internal` folder.

The toolbar shows an update button when a newer release exists (`updater.rs`, GitHub API via
`curl`). It downloads the asset, then installs it on restart: silent installer on Windows,
`.app` swap on macOS, AppImage replacement on Linux. `TRACTVIEWER_NO_UPDATE=1` turns it off, and
`TRACTVIEWER_UPDATE_REPO=owner/repo` points it at another repository.

## Android

`crates/android/` is a `cdylib` crate (`NativeActivity`, no Java code). It starts the same app with the
demo scene, OpenGL ES 3.0 shaders, a two-finger pinch and pan, and collapsed panels on narrow
screens. Files open from the app folder (`Android/data/io.github.nathandecaux.tractviewer/files`),
which needs no storage permission.

```bash
rustup target add aarch64-linux-android
ANDROID_HOME=… ANDROID_NDK_HOME=… crates/android/build_apk.sh TractViewer.apk
adb install TractViewer.apk
```

The script calls `aapt2`, `zipalign` and `apksigner` directly, without Gradle. It signs with
`ANDROID_KEYSTORE` (+ `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS`) when set, otherwise
with a throwaway key.

## Formats

| Format | Reader | Notes |
|---|---|---|
| `.tck` | `io/tck.rs` | Float32/64, LE/BE; streamed, subsampled to the point budget |
| `.trk` | `io/trk.rs` | v1/v2, LE/BE, scalars and properties (multi-component names), voxmm → RAS via `vox_to_ras` |
| `.vtk` | `io/vtk.rs` | legacy ASCII/BINARY, POLYDATA / UNSTRUCTURED_GRID / STRUCTURED_POINTS, old and 5.x (OFFSETS/CONNECTIVITY) cells, SCALARS/VECTORS/NORMALS/TENSORS/FIELD/COLOR_SCALARS |
| `.vtp` | `io/vtp.rs` | XML PolyData: ascii, inline base64, appended raw/base64, zlib, UInt32/UInt64 headers |
| `.nii`, `.nii.gz` | `io/nifti.rs` | NIfTI-1 and -2, all integer/float types, RGB24/RGBA32, scaling, sform → qform → pixdim |
| `.nrrd`, `.nhdr` | `io/nrrd.rs` | raw/gzip/ascii, detached data, vector axes, LPS → RAS |
| `.mcm`, `.mcmx` | `io/mcm.rs` + `io/zip.rs` | Anima multi-compartment models (zip archive or folder) |
| `.png` | `io/png_img.rs` | as a single-slice RGB volume |

Diffusion models (`io/diffusion.rs`) are detected as in the Python version:
- Anima DTI: 5D `(X,Y,Z,1,6)` tensors in the voxel frame, rotated by the image orientation.
- MRtrix DTI: 4D with 6 volumes and diffusivities below 0.1, in the world frame.
- MRtrix ODF/FOD: 4D with 15, 28, 45… volumes and signed coefficients, MRtrix3 SH basis.
- Anima MCM: one tensor per compartment, plus a weight map for each compartment.

Each model is drawn as a scalar map (FA, l=0, or anisotropic fraction/weights) plus glyphs in
the 2D views (and optionally in 3D), colored by direction.

Everything is converted to world RAS+ millimetres. Tractograms and meshes are drawn as stored;
use `coord=lps` or the *Flip LPS ↔ RAS* button for files written in LPS.

## Interface

The look follows the original desktop app: top toolbar, layer list and slice controls on the
left, a tabbed layer panel on the right (*Layer panel* toggles it), status bar at the bottom.
The light or dark palette follows the system; *Display* switches it, or set
`TRACTVIEWER_THEME=light|dark`. *Display* also shows the OpenGL renderer in use.
The UI and all views are drawn with OpenGL on the default GPU (the integrated GPU on hybrid
laptops). Nothing is rendered on the CPU.

- **Drag and drop**: drop files on the window to add them. winit has no file drops under
  Wayland, so on Linux the window uses X11 (XWayland) when `DISPLAY` is set. Set
  `TRACTVIEWER_WAYLAND=1` to keep native Wayland, which loses file drops.
- **Layout**: *2×2* shows the 3D view plus axial, coronal and sagittal views (radiological:
  patient right on the left; sagittal with anterior on the left). *3D* shows the 3D view alone.
- **3D view**: left drag rotates (turntable), right drag or wheel zooms, middle or Shift-drag
  pans, double click resets. *L R A P S I* are view presets, and an orientation marker shows the
  RAS axes.
- **2D views**: click or drag moves the cross, the wheel moves the slice (Shift: 5 steps;
  Ctrl: zoom at the pointer), right drag zooms, middle or Shift-drag pans, double click resets.
  Objects within the *2D slab* are drawn over the slice. For tractograms, only the pieces
  crossing the slab are extracted (CPU, a few ms), so the 2D views cost little even with
  millions of points.
- **Layers**: grouped into volumes and surfaces/tracts, each with visibility, a color
  preview, settings and removal. Drag a layer by its name to reorder it: slices are composited in
  list order. The right panel has *Color*, *Display*, *Tracts* / *Glyphs* / *Isosurface* and
  *Info* tabs. In *Color*, drag the histogram handles to set the range, or use *Default*, *Full*,
  *1–99 %* or *5–95 %*. A colorbar of the selected layer shows in the 3D view.
- **Discrete coloring** (*Color* tab, *Discrete (classes)*), for tracts, meshes and volumes. It
  works like this:
  - Each class is a value or an interval, with its color. The first class that matches wins.
  - *Generate classes* uses a palette and one of three methods: unique values (at most 256),
    equal intervals, or quantiles.
  - Classes are editable: color, bounds, Ø (hide the values), remove, *+ Add class*.
  - Values outside every class get the *Other values* color, which can be hidden too.
  - The legend lists the classes.
  - Classes are kept per array.
  - The first switch gives one class per value for label-like arrays, and otherwise five
    intervals.
  - Integer volumes loaded after the first one (atlases, segmentations) start as label maps:
    one class per label, with 0 hidden.
  - tracts: color by direction, solid color, or a point or streamline array with a colormap
    and range; opacity; line width; length filter and % shown.
  - meshes: solid color, RGB from the file, or a point or cell array; opacity; wireframe.
  - volumes: map, colormap or classes, window with histogram, opacity,
    nearest-neighbour interpolation, transparency below the window, slices in 3D,
    isosurface (surface nets + Taubin smoothing), and glyph settings (size, minimum value,
    size by value, sphere resolution, 3D).
- **Clipping**: cut the 3D objects by the active slice planes, as a slab or one side.
- **Exports**: PNG capture of the views, rotation GIF (frames, fps, width).
- **Status bar**: cursor position and, for each volume, its value and voxel indices.

## Code layout

`crates/app/src/`:
- `main.rs` → `cli.rs`: CLI and window setup. `lib.rs`: the crate as a library (used by
  `crates/android`), re-exports the core modules. `android.rs`: Android entry point.
- `updater.rs`: release check, download and install.
- `headless.rs`: offscreen rendering (EGL) of the same app for captures. `mcp.rs`: MCP server.
- `app.rs`: UI, interactions, GPU sync, exports.
- `ui.rs`: theme (palettes, system font), custom widgets (segmented buttons, icons, tabs,
  histogram, pills).
- `render.rs`: OpenGL renderer.
  - Streamlines are screen-space quads with tube shading, read from a texture buffer that holds
    all points (a 2D texture on GLES); a zero alpha marks streamline ends.
  - Meshes use two-sided lighting.
  - Slices sample a 3D texture through the inverse affine, so oblique volumes need no
    resampling.
  - Clip planes are applied in the fragment shader.
- `filebrowser.rs`, `linux_integration.rs`.

`crates/core/src/`:
- `scene.rs`: layers, styles, CPU vertex buffers, slab extraction.
- `discrete.rs`: discrete classes (generation, step segments, lookup table).
- `camera.rs`, `colormap.rs`, `glyphs.rs` (tensor ellipsoids, MRtrix3 SH, icospheres),
  `iso.rs`, `math.rs`, `demo.rs` (synthetic demo scene).
- `io/`: readers (above), plus `xml.rs` and `zip.rs` (minimal, no external crates).

## Tests

```bash
cargo test --release --workspace --exclude tractviewer-android --exclude tractviewer-py
# cross-check against nibabel / pyvista outputs (TRK with oblique affine and arrays, TCK, VTK, VTP):
TV_REF_DIR=/path/to/reference/files cargo test --release -- --ignored
```

The SH basis is checked against dipy's `real_sh_tournier(legacy=False)` (the MRtrix3 basis).
`TV_PROFILE=1` prints the time of each view, the GPU time of the 3D view (timer query) and the
slab extraction times. `TV_FORCE_LOD=N` always draws at most N segments per tractogram in the 3D
view, to check what the reduced level of detail looks like.

### Large tractograms

Example: 242 k streamlines and 6.6 M points on an Intel Alder Lake iGPU.

- Segments are drawn as two triangles each, without instancing: one draw call, and the vertex
  shader reads the points from a texture buffer.
- Streamlines are stored in a pseudo-random order, so any prefix of the buffer is a uniform
  subset. While the view moves (button held or wheel), the 3D view draws only the prefix that
  fits in about 25 ms. The budget comes from the measured GPU time, and a 15 % subset looks
  almost the same. The full image (~80 ms here) is drawn 200 ms after the last movement.
- The pieces shown in the 2D views are extracted in background threads, split across all cores
  (~12 ms per axis here). The views keep the previous pieces until the new ones arrive, so
  moving the cursor never blocks.

## Browser version

`crates/web` compiles the application to WebAssembly (`crates/web/build.sh`); `crates/app`
embeds the result (`build.rs`) for `tractviewer web` (`webserver.rs`, a small HTTP server) and
`tractviewer html`. In the browser, files arrive as bytes (`io::load_bytes`), work that runs in
threads on the desktop runs in place (`platform.rs`), and written files are downloads
(`web.rs`).

Not ported from the former Python web interface: uploads to the server (files opened in the
page stay in the browser) and the *Export* button of the page.
