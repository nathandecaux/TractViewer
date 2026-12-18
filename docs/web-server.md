# Web server and HTML export

The browser version is the application itself, compiled to WebAssembly (WebGL2): the same
interface as the [desktop app](desktop.md), drawn by the same renderer. It is embedded in the
`tractviewer` binary (desktop app and Python package).

## Web server

`tractviewer web` serves the viewer over HTTP. Typical use: data on a compute server or a
workstation, viewed from a laptop browser. Files are read and drawn by the browser, so the
server needs no GPU and no display, and does no computation.

```bash
tractviewer web anat.nii.gz bundle.trk            # http://127.0.0.1:8080
tractviewer web --port 9000 --title "Subject 01" bundle.trk:cmap=hot
tractviewer web anat.nii.gz bundle.trk --open     # local use: also opens the browser
tractviewer web --layout 3d --view L --background black bundle.trk
```

Files accept the [per-file parameters](cli.md#per-file-parameters). Files can also be added in
the page (*Open* button or drag and drop): they are read by the browser and never sent to the
server. Captures and GIFs are downloaded by the browser (MP4 needs the desktop app).

From Python:

```python
vis = TractViewer()
vis.add("bundle.tck", display_array="length_mm")
vis.serve(port=8080)                 # host="0.0.0.0" for other machines
```

Options: `--host` (default `127.0.0.1`), `--port` (default 8080, 0 = any free port), `--open`,
`--title`, `--scene FILE.json`, and the initial view: `--layout 3d|quad`, `--view L|R|A|P|S|I`,
`--background COLOR`, `--no-panels`.

### Security: prefer an SSH tunnel

The server has **no authentication**: anyone who reaches the port can view the files given on
the command line (and only those). By default it listens on localhost only; `--host 0.0.0.0`
makes it reachable from the whole network: only do this on a trusted network.

On a shared or exposed server, keep the default and use an SSH tunnel:

```bash
# on the server
tractviewer web data/*.trk --port 8080

# on your computer
ssh -N -L 8080:127.0.0.1:8080 user@server
# then open http://localhost:8080
```

### Notes

- No internet access is needed: the page and the viewer come from the server.
- A browser with WebGL2 is needed (any current browser).
- The browser's memory is limited (4 GB for a WebAssembly page): large tractograms are
  subsampled to 8 M points, see [Large tractograms](interface.md#large-tractograms)
  (`max_points=` per file).
- The files are those of the command line: a tractogram given as `.mcm` + folder or `.nhdr` +
  data must be converted (`.mcmx`, `.nrrd`) for the browser.

## Standalone HTML pages

`tractviewer html` writes the viewer and the files into a single HTML file: open it locally or
share it (email, website, report), no server and no internet needed.

```bash
tractviewer html anat.nii.gz bundle.vtk -o scene.html
tractviewer html bundle.trk:display_array=length_mm --max-streamlines 20000 -o bundle.html
```

From Python: `vis.export_html("scene.html", max_streamlines=..., max_voxels=..., preview=...)`.

The page holds the whole interface. The viewer itself takes about 7.5 MB; the files are
embedded as they are, so keep them reasonably small: `--max-streamlines N` keeps a uniform
subset of each tractogram (all its arrays), `--max-voxels N` decimates NIfTI images.

### Preview mode (embedding in another page)

`--preview` writes a page meant for an `<iframe>` of a report or a website: the 3D view with
the panels hidden (the toolbar brings them back), and lighter data by default: 3000 streamlines
per tractogram, 32 points per streamline, only the displayed array of each tractogram, 6e5
voxels per volume.

```bash
tractviewer html --preview fa.nii.gz:cmap=gray bundle.trk:color=#1f77b4 -o preview.html
```

```html
<iframe src="preview.html" style="width:100%;height:560px;border:0" loading="lazy"></iframe>
```

From Python: `vis.export_html("preview.html", preview=True)`.

## Building the browser version

`crates/web/build.sh` (needs the `wasm32-unknown-unknown` Rust target and `wasm-bindgen-cli`
of the version in `Cargo.lock`) writes `crates/web/dist/`; the next `cargo build` embeds it.
Without it, `tractviewer web` and `html` are unavailable. `crates/web/dist/` can also be served by any static web
server: `index.html?file=URL` opens files given by URL.
