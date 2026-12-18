# Command line

`tractviewer` is the Rust application ([crates/README.md](../crates/README.md)). It comes with the
pre-compiled desktop app and with the Python package (`pip install`).

```text
tractviewer [OPTIONS] [FILES...]            the viewer window (see desktop.md)
tractviewer FILES --snapshot x.png          capture, then quit (also .npy)
tractviewer FILES --record x.mp4            rotation video / GIF (format from the extension)
tractviewer --scene scene.json              options and layers from a JSON description
tractviewer info [--json] FILES...          arrays and sizes of the datasets
tractviewer mcp                             MCP server for AI agents (see mcp.md)
tractviewer web        [FILES...]           interface served over HTTP (see web-server.md)
tractviewer html       FILES... -o x.html   standalone web page
tractviewer --version
```

`tractviewer --help` lists every option; `tractviewer web --help` and `html --help` those of
the [browser version](web-server.md).
Options take their value as the next argument or after `=`: `--azimuth -30` and
`--azimuth=-30` are the same.

## Headless rendering

`--snapshot` and `--record` render offscreen on Linux (EGL: no display, no window); elsewhere, or
with `--window`, in a window that closes once done.

![Headless rotation rendering](rotation.gif)

```bash
tractviewer info bundle.vtk                                    # which arrays can be displayed
tractviewer bundle.tck --layout 3d --views-only --background black --snapshot out.png
tractviewer bundle.tck --layout 3d --views-only --frames 180 --record rot.mp4
tractviewer bundle.tck --layout 3d --views-only --frames 120 --fps 15 --record rot.gif
tractviewer anat.nii.gz:cmap=gray,opacity=0.3 bundle.trk       # interactive window
```

View settings for scripted captures: `--view L|R|A|P|S|I`, `--azimuth`, `--elevation`,
`--rotation X,Y,Z` (objects, as pyvista's `mesh_rotation`), `--zoom`, `--slices X,Y,Z`,
`--focus`, `--size WxH`, `--scale` (hi-dpi), `--no-axes`, `--no-panels`, `--views-only`
(captures without toolbar and panels), `--record-elevation`, `--gif-width`.
`ffmpeg` is needed for videos (`TRACTVIEWER_FFMPEG` to choose it; H.264 when available, MPEG-4
otherwise).

The former Python subcommands still work: `tractviewer screenshot FILES -o x.png`,
`tractviewer record FILES -o x.mp4 --frames N --elevation E --mesh-rotation X Y Z`,
`tractviewer show|desktop FILES`.

## Per-file parameters

Each file accepts parameters: `path:key=val,key=val`

```bash
tractviewer \
  anat.nii.gz:display_array=intensity,cmap=gray,clim=(200,800),opacity=0.25 \
  bundle.tck:display_array=length_mm,cmap=plasma,line_width=2,threshold=(length_mm,50,200)
```

- bool: `true/false`, `yes/no`, `on/off`; a bare key means `true` (e.g. `contour`)
- `None`/`null`, `int`, `float`, tuples `(a,b,c)`
- `clim=(min,max)` or `clim=min:max`
- `threshold=(array,min,max)` or `threshold=array;min;max`
- cast of the displayed array: `type=int` or `type=float`

The keys are the [`add(...)` parameters](python-api.md#add-parameters) of the Python API. An
unknown key triggers a warning suggesting the closest valid key.

## JSON scene

`--scene FILE.json` (or `-` for stdin) takes the options without their dashes and the layers;
this is what the Python API sends to the binary.

```json
{
  "layout": "3d", "views_only": true, "size": [800, 600], "background": "black",
  "view": "R", "rotation": [-90, 0, 0], "snapshot": "out.png",
  "layers": [
    "anat.nii.gz",
    {"path": "bundle.tck", "display_array": "length_mm", "cmap": "plasma", "clim": [50, 200]}
  ]
}
```

## Environment variables

- `TRACTVIEWER_MAX_POINTS=N|auto`: default point budget of tractograms (`max_points=` takes precedence)
- `TRACTVIEWER_HEADLESS=0`: captures in a window instead of offscreen
- `TRACTVIEWER_EGL_DEVICE=N`: GPU used for offscreen rendering
- `TRACTVIEWER_FFMPEG`: ffmpeg used for videos
- `TRACTVIEWER_BIN`: Python package, binary to run (default: the installed one)
- `TRACTVIEWER_PYTHON`: interpreter for `web` and `html` when the binary was built without the
  browser version
- `TRACTVIEWER_NO_UPDATE=1`: no update check
- `TRACTVIEWER_NO_INTEGRATION=1`: Linux AppImage, never offer to install it
