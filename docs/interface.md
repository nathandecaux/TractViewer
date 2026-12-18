# Interface

The same interface is used by the [desktop app](desktop.md), the [web server](web-server.md)
and [standalone HTML pages](web-server.md#standalone-html-pages).

It is one program (Rust, OpenGL / WebGL2) on the desktop and in the browser: in a page, the files
and **all their arrays** are read by the page itself, so exploring a bundle needs no round trip
to the server. Details of each panel: [crates/README.md](../crates/README.md#interface).

![TractViewer interface](web-interface.png)

## Features

- **Objects**: pick the array to color by, the colormap, the range, a solid color, opacity, line
  width, representation; toggle visibility or remove an object. Vector arrays are colored by
  magnitude. Colormaps follow matplotlib's (`viridis`, `RdYlBu`, `Set1`, `tab10`, …, `_r` reversed).
- **Colormaps**: the picker shows a preview of each colormap. Common ones come first, more are
  in the *Extras* (sequential, diverging, cyclic), *Categorical* (tab10, Set1, Paired…) and
  *Custom* (per-file `cmap`) sub-menus. *Reverse colormap* flips it.
- **Discrete coloring** (meshes and volumes): switch *Coloring* to *Discrete* to color by classes.
  Each class has a color and a value range (*From* = *To* for a single value). Classes can be
  generated as one per distinct value (labels, up to 256), equal intervals over Min–Max, or
  quantiles, with colors from a categorical palette or any discretized colormap; then edit, add
  or remove them. Values outside every class use the *Other values* color. The *∅* (empty)
  toggle of a class, or of *Other values*, hides those values: mesh parts and voxels become
  invisible (e.g. hide the background label 0 of an atlas to see the objects behind the slices).
  The legend lists the classes; volume slices use nearest-neighbor interpolation so labels do not
  blend.
- **Add files** (desktop app and web server): use the button or drop files on the view; a loading
  indicator shows while the file is processed. Uploaded files go through the same loading as the
  CLI, including the projection of tractograms onto the affine of the first NIfTI.
- **Slices**: every NIfTI is also sent as a volume, resampled on the axes of the LPS/RAS frame.
  When a NIfTI is loaded it becomes the reference: sagittal, coronal and axial slices with
  colormap and windowing. Without a NIfTI, choose the reference (an object or the whole scene) and
  translucent cutting planes are drawn instead.
- **Isosurface**: NIfTI files are loaded as slices. Select a volume to generate its isosurface with
  marching cubes, choosing the iso value and the number of smoothing iterations (windowed sinc).
  It is computed in the page, so it also works in exported pages. To compute it in Python
  instead, pass `marching_cubes=true` (and `smooth`, `iso`) in the
  [file parameters](cli.md#per-file-parameters).
- **Diffusion glyphs**: DTI, ODF and MCM files are loaded as a volume (FA, l=0 coefficient or
  anisotropic fraction) whose 2D views also draw one glyph per voxel of the slice: ellipsoids for
  DTI and each MCM tensor compartment, spherical-harmonic surfaces for ODFs, colored by direction
  (red = left-right, green = antero-posterior, blue = superior-inferior). The *Volume* tab sets
  their size, the minimum FA / weight / amplitude, whether the size follows it, and the sphere
  resolution (*Auto*: finer spheres as the glyphs get larger on screen). Only the glyphs in the
  visible part of each 2D view are built, so zooming in costs no more than the whole slice.
  Glyphs are rebuilt in the page when a slice moves, so they also work in exported pages. For an
  MCM, the *Map* list of the *Color* tab switches between the anisotropic fraction and the weight
  of each compartment (FreeWater, IRWater, StationaryWater..., each tensor); `display_array=weight_FreeWater`
  picks the first one shown. *Project on tract* restricts the glyphs to the voxels crossed by
  the streamlines shown of a tractogram and, for an MCM, keeps in each voxel the tensor
  compartment best aligned with the streamlines (largest |principal direction · tangent|, voted
  every half voxel along the streamlines); it follows the tract filters (length, % shown).
  *Show in 3D view* also draws the glyphs in the 3D view: all the glyphs kept by the projection,
  or those of the slices shown without projection. It is on by default only with a projection
  (the automatic sphere resolution keeps the 3D glyphs under ~3 million vertices).
  See [Diffusion models](#diffusion-models).
- **2D views** (default layout, *2×2* in the toolbar; *3D* for the 3D view alone): axial, sagittal
  and coronal views (radiological convention: patient right on the left) next to the 3D view. They
  show the slices of the reference volume and, optionally, the objects within a slab around each
  slice. For tractograms, only the streamline pieces crossing the slab are extracted (spatial index
  built on first use), so the 2D views cost little even for millions of points.
  - mouse wheel: move the slice of the view (Shift: 5 steps, Ctrl: zoom)
  - click / drag: move the cross (the two other slices)
  - right drag: zoom; Shift / middle drag: pan; double click: reset the view

  The cross and labels are drawn into PNG captures and GIFs.
- **Clipping**: cut the objects with the active planes, either as a slab of adjustable thickness
  or by keeping one side of each plane.
- **Rotation GIF**: full turn around the vertical axis of the current view, with frame count, FPS
  and width settings. Encoded in the page, so it also works in exported HTML pages.
- **Standalone HTML**: `tractviewer html` / `vis.export_html()` save files and settings as a single
  HTML file (see [web-server.md](web-server.md#standalone-html-pages)).
- **View**: anatomical presets (left, right, anterior, posterior, superior, inferior), PNG capture,
  background color, **RAS axes**: an orientation marker that follows the camera, drag it anywhere
  in the view; it is drawn into PNG captures and GIFs (on by default with `--ras-axes`).

## Large tractograms

Large tractograms are **subsampled at loading by default** (like MI-Brain). The number of points
of a `.trk`/`.tck` is estimated from its header and size (without reading it) and compared with
what the available RAM affords: half of the available memory, ~250 bytes per point for Python +
page, at most 30 M points. Above it, streamlines are drawn at random (fixed seed) while the file
is read lazily, so the full tractogram is never in memory. The Tracts tab and the status bar say
when a tractogram was subsampled.

Override with `--max-points N` (`0` = no limit), per file `bundle.tck:max_points=N`, or the
`TRACTVIEWER_MAX_POINTS` environment variable.

In the desktop app and the web server, arrays are downloaded as raw binary (not base64 in the
page), so the browser's string length limit (~536 M characters, about 19 M points as base64) does
not apply. It still applies to standalone HTML pages (`html`, *Export*), which embed the scene: a
warning is shown above it.

Measured on synthetic tractograms (headless Chrome with software WebGL, so GPU buffers count in
RAM; 1 mm steps, ~60 points per streamline):

| Points | Load (page ready) | Browser peak | Python peak |
|---|---|---|---|
| 1 M | 1.0 s | 1.4 GB | 0.4 GB |
| 10 M | 3.0 s | 2.5 GB | 1.0 GB |
| 20 M | 6.9 s | 4.0 GB | 1.6 GB |
| 40 M | 10.7 s | 6.7 GB | 3.0 GB |

Other limits: `--max-streamlines N` subsamples tractograms when the page is built and
`--max-voxels N` decimates volumes (default 16e6). A 3.6M-voxel volume adds about 20 MB to the page.

## Diffusion models

| File | Detection | Glyphs | Map shown |
|---|---|---|---|
| Anima DTI: 5D NIfTI `(X, Y, Z, 1, 6)` | automatic | ellipsoids | FA |
| MRtrix DTI (`dwi2tensor`): 4D NIfTI, 6 volumes | automatic (diffusivities < 0.1) or `model=dti` | ellipsoids | FA |
| MRtrix ODF / FOD (`dwi2fod`): 4D NIfTI, 15, 28, 45, 66... volumes | automatic (signed coefficients) or `model=odf` | SH surfaces | l=0 coefficient |
| Anima MCM: `.mcmx` (zip) or `.mcm` (next to its folder) | always | one ellipsoid per tensor compartment | anisotropic fraction, or a compartment weight |

`model=scalar` loads such a NIfTI as a plain volume (first volume). MRtrix `.mif` files are not
read: convert them with `mrconvert in.mif out.nii.gz`.

Conventions: MRtrix tensors (xx, yy, zz, xy, xz, yz) and SH coefficients (MRtrix3 basis) are in
the world (scanner) frame; Anima tensors (xx, xy, yy, xz, yz, zz) are in the voxel frame and are
rotated by the image orientation. Glyphs are placed on the slice grid (aligned with the world
axes, nearest neighbour for oblique images). Isotropic MCM compartments (free water...) have no
glyph: their weights are maps (`weight_<Type>` arrays of the dataset, `weight_<k>` for the tensors).
