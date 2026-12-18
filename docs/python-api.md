# Python API

```bash
pip install git+https://github.com/nathandecaux/TractViewer.git
```

```python
from tractviewer import TractViewer

vis = TractViewer(background="black", off_screen=True, window_size=(1280, 720))
vis.add("anat.nii.gz", name="anat", display_array="intensity", cmap="gray",
        clim=(200, 800), opacity=0.2, iso=0.5)  # marching_cubes=False: slices only
vis.add("bundle.tck", name="bundle", display_array="length_mm", cmap="viridis",
        line_width=2, threshold=("length_mm", (50, 200)))

vis.desktop()                                      # interface in a native window
vis.serve(open_browser=True)                       # interface served over HTTP
vis.export_html("bundle.html")                     # standalone web page

print(vis.list_arrays())
vis.edit("bundle", cmap="plasma")
vis.screenshot("capture.png")                      # mesh_rotation=(-90, 0, 0) by default
vis.record("rotation.mp4", n_frames=180, fps=30)   # .gif => GIF
vis.remove("anat")
```

Parameters can be passed as kwargs or as a dict (`vis.add(path, {"cmap": "gray"})`). Datasets can
also be pyvista objects, nibabel images or lists of streamlines (N×3 arrays) instead of paths.

The package holds the Rust application (extension module `tractviewer._core`). `screenshot`,
`record` and `desktop` run it on the scene described as JSON (`vis.scene()`, see
[JSON scene](cli.md#json-scene)); `screenshot` returns the image as a NumPy array; `serve` and
`export_html` give the same application in a browser ([web-server.md](web-server.md)).
Python objects as input and `get_dataset()` as pyvista need `pip install "tractviewer[pyvista]"`.

## Reading files as NumPy arrays

`tractviewer.data` gives what the application reads (same formats and coordinates: world RAS mm):

```python
from tractviewer.data import load
bundle, = load("bundle.trk")              # a VTK file can hold several datasets
bundle.points, bundle.offsets             # (n, 3) float32, (streamlines + 1,) int64
bundle.streamlines                        # list of (k, 3) views
bundle.point_arrays, bundle.streamline_arrays
fa, = load("fa.nii.gz")
fa.data, fa.affine                        # (x, y, z) float32 as nibabel orders it, (4, 4)
dti, = load("dti.nii.gz")                 # dti.model == "dti": dti.coefficients (x, y, z, 6)
mesh, = load("lh.pial.gii")               # mesh.points, mesh.triangles
bundle.to_pyvista()                       # pyvista objects, with the arrays
```

## Constructor

```python
TractViewer(background="white", off_screen=False, window_size=None, show_ras_axes=False,
            coord_system=None, iso_value=None)
```

## Methods

- `add(...)`, `edit(name, ...)`, `remove(name)`
- `desktop(title, check_updates, layout)` (alias `show()`): the application window, blocking
- `screenshot(path=None, mesh_rotation=(-90, 0, 0), window_size=...)`: offscreen capture, returns
  an `H×W×3` uint8 array (and writes `path` if given)
- `record(path, n_frames, fps, elevation, mesh_rotation)`: rotation as `.gif` or video
- `serve(host="127.0.0.1", port=8080, open_browser=False, title)`: web server, blocking (see
  [web-server.md](web-server.md))
- `export_html(path, title, max_streamlines, max_voxels, preview)`: standalone page
- `names()`, `get_params(name)`, `get_dataset(name, as_pyvista=True)`, `info()`,
  `list_arrays()`, `scene(**options)`
- `TractViewer.from_paths(...)`

## `add(...)` parameters

- `display_array`, `cmap`, `clim`, `color`, `opacity`, `visible`, `name`
- `threshold=(array, (min, max))`
- `style`: `surface`, `wireframe`, `points`, `envelope` (tractogram: voxelized surface, one per
  value of `display_array`; mesh: convex hull)
- `points_as_spheres`, `point_size`, `line_width` (down to 0.1: below 1, 1-pixel lines made fainter in proportion)
- `ambient`, `diffuse`, `specular`
- `contour` (`True` or a color) and `contour_width`
- `categorical_legend`, `categorical_max_values`, `unique_values`
- `scalar_bar` (alias `show_scalar_bar`), `scalar_bar_args`, `legend`
- `envelope_voxel_size` (mm, default 1), `envelope_smooth` (iterations, default 50)
- volumes: `volume_render` (`mip` or `composite`: ray marching in the 3D view, with `cmap`,
  `clim` and `opacity`), `segmentation` (label map)
- diffusion glyphs: `project_on="<tractogram name>"` (*Project on tract*), `glyphs`,
  `glyphs_3d`, `glyph_scale`
- colormaps: the viewer's ones, matplotlib's usual sequential / diverging / qualitative maps
  (`Blues`, `RdYlBu`, `Set1`, `tab10`, ...), `_r` for the reversed map
- NIfTI loading: `marching_cubes`, `smooth`, `iso`, `model` (`dti`, `odf` or `scalar`: forces
  the interpretation of a 4D/5D image, see [Diffusion models](interface.md#diffusion-models))
- Tractogram loading: `max_points` (`"auto"` by default, `0` = everything, see
  [Large tractograms](interface.md#large-tractograms))
- `coord_system`: `RAS` or `LPS`, frame of a mesh/tractogram (e.g. a `.vtk` written by
  ANIMA/ITK is in LPS); its points are converted to the frame of the viewer

The same keys are accepted on the command line: `file:key=val,...` (see
[per-file parameters](cli.md#per-file-parameters)).

## Deprecations

Still working, with a `TractViewerDeprecationWarning`:

| Old | New |
| --- | --- |
| `rm(name)` | `remove(name)` |
| `capture_screenshot(path, rotation_x=..)` | `screenshot(path, mesh_rotation=(x, y, z))` |
| `record_rotation(path, gif=.., rotation_x=..)` | `record(path, mesh_rotation=(x, y, z))` |
| `style="enveloppe"`, `enveloppe_voxel_size`, `enveloppe_smooth` | `style="envelope"`, `envelope_voxel_size`, `envelope_smooth` |
| `tractviewer.cli._parse_input_spec` | `tractviewer.params.parse_spec` |
| `tractviewer screenshot / record / show / desktop` | `tractviewer FILES --snapshot / --record`, `tractviewer FILES` |

Removed in 2.0 with the former pyvista implementation: the root module `TractViewer.py`,
`tractviewer.enveloppe` / `tractviewer.envelope` (use `style="envelope"`), `tractviewer.loaders`,
`tractviewer.backend` and the other internal modules (use `tractviewer.data` to read files).

To silence these warnings:

```python
import warnings
from tractviewer import TractViewerDeprecationWarning
warnings.filterwarnings("ignore", category=TractViewerDeprecationWarning)
```
