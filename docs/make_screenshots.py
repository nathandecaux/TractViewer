"""Regenerate the images of the README and docs with the TractViewer application.

    python docs/make_screenshots.py

Uses the test subject of data_test/ (DTI and MCM of sub-01001). The tractogram is tracked
from its DTI by a small deterministic algorithm (`track` below, numpy only), so that the
streamlines match the anatomy; it is written as a VTK file with a `length_mm` streamline array
and an `FA` point array.

Outputs (overwritten):
    docs/interface.png   the interface: FA, streamlines colored by length (light theme)
    docs/rotation.gif    rotation of the 3D view, streamlines colored by direction
    docs/glyphs.png      glyphs of the DTI (ellipsoids) and of the MCM, axial views

Needs the application with its Python extension (`pip install -e .`), or the binary of
target/release (or TRACTVIEWER_BIN) for the captures; reading the DTI needs the extension.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))  # the checkout, even if another version is installed

from tractviewer import _binary  # noqa: E402
from tractviewer.data import load  # noqa: E402

DATA = ROOT / "data_test"
DTI = DATA / "sub-01001_model-DTI_dwi.nii.gz"
MCM = DATA / "sub-01001_desc-preproc_model-MCM_dwi.mcmx"
DOCS = ROOT / "docs"


def track(path: Path, step: float = 0.8, fa_seed: float = 0.3, fa_stop: float = 0.15,
          max_angle: float = 45.0, min_length: float = 40.0, seed: int = 0):
    """Deterministic tensor tracking from every voxel with FA > fa_seed (one jittered seed per
    voxel, both directions). Returns streamlines (k×3, world RAS mm) and their FA values."""
    vol, = load(path)
    t = vol.coefficients                       # (x, y, z, 6): xx yy zz xy xz yz, world frame
    fa = np.nan_to_num(vol.maps["FA"])
    affine, inv = vol.affine, np.linalg.inv(vol.affine)
    D = np.zeros(t.shape[:3] + (3, 3), np.float32)
    for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        D[..., i, j] = D[..., j, i] = t[..., k]
    D[~np.isfinite(D).all(axis=(-1, -2))] = 0
    e1 = np.linalg.eigh(D)[1][..., :, 2]        # principal eigenvector
    dims = np.array(fa.shape)

    def at(p):
        q = np.rint(p @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        inside = ((q >= 0) & (q < dims)).all(1)
        q = np.clip(q, 0, dims - 1)
        return e1[q[:, 0], q[:, 1], q[:, 2]], fa[q[:, 0], q[:, 1], q[:, 2]], inside

    ijk = np.argwhere(fa > fa_seed)
    rng = np.random.default_rng(seed)
    seeds = (ijk + rng.uniform(-0.5, 0.5, ijk.shape)) @ affine[:3, :3].T + affine[:3, 3]
    cos_max = np.cos(np.radians(max_angle))
    halves = []
    for sign in (1.0, -1.0):
        p = seeds.copy()
        d = sign * at(p)[0]
        alive = np.ones(len(p), bool)
        steps = [p.copy()]
        for _ in range(400):
            idx = np.flatnonzero(alive)
            if not len(idx):
                break
            nd, f, inside = at(p[idx])
            c = np.einsum("ij,ij->i", nd, d[idx])
            nd *= np.sign(c)[:, None]
            stop = ~inside | (f < fa_stop) | (np.abs(c) < cos_max)
            alive[idx[stop]] = False
            go = idx[~stop]
            d[go] = nd[~stop]
            p[go] += step * d[go]
            steps.append(np.where(alive[:, None], p, np.nan))
        halves.append(np.stack(steps, 1))
    lines = []
    for a, b in zip(*halves):
        a, b = a[np.isfinite(a[:, 0])], b[np.isfinite(b[:, 0])]
        s = np.concatenate([b[::-1], a[1:]])
        if (len(s) - 1) * step >= min_length:
            lines.append(s.astype(np.float32))
    values = [at(s)[1].astype(np.float32) for s in lines]
    return lines, values


def write_vtk(path: Path, lines, point_fa) -> None:
    """Binary legacy VTK polydata: LINES, streamline array length_mm, point array FA."""
    pts = np.concatenate(lines).astype(">f4")
    n = np.array([len(s) for s in lines])
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    cells = np.concatenate([np.concatenate([[k], np.arange(o, o + k)]) for k, o in zip(n, start)])
    length = np.array([np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in lines], ">f4")
    with open(path, "wb") as f:
        f.write(f"# vtk DataFile Version 3.0\ntractogram\nBINARY\nDATASET POLYDATA\n"
                f"POINTS {len(pts)} float\n".encode())
        f.write(pts.tobytes())
        f.write(f"\nLINES {len(lines)} {len(cells)}\n".encode())
        f.write(cells.astype(">i4").tobytes())
        f.write(f"\nCELL_DATA {len(lines)}\nSCALARS length_mm float 1\nLOOKUP_TABLE default\n".encode())
        f.write(length.tobytes())
        f.write(f"\nPOINT_DATA {len(pts)}\nSCALARS FA float 1\nLOOKUP_TABLE default\n".encode())
        f.write(np.concatenate(point_fa).astype(">f4").tobytes())
        f.write(b"\n")


def main() -> None:
    os.environ["TRACTVIEWER_THEME"] = "light"
    with tempfile.TemporaryDirectory() as tmp:
        tracts = Path(tmp) / "tractogram.vtk"
        lines, fa = track(DTI)
        write_vtk(tracts, lines, fa)
        print(f"{len(lines)} streamlines tracked from {DTI.name}")
        dti = f"{DTI}:name=DTI,cmap=gray,clim=0:0.8"
        common = ["--no-update-check", "--slices=2,-12,12"]
        _binary.run([dti, f"{tracts}:name=tractogram,display_array=length_mm,cmap=plasma,clim=30:180",
                     *common, "--size", "1400x860", "--zoom", "1.35",
                     "--snapshot", DOCS / "interface.png"])
        _binary.run([f"{tracts}:name=tractogram", "--no-update-check",
                     "--layout", "3d", "--views-only", "--background", "black", "--no-axes",
                     "--view", "L", "--elevation", "10", "--zoom", "1.3", "--size", "640x480",
                     "--frames", "60", "--fps", "15", "--gif-width", "420",
                     "--record", DOCS / "rotation.gif"])
        # glyphs: axial views of the DTI and of the MCM, side by side (2×2 views, the axial one
        # is top left)
        halves = []
        for layer in (dti, f"{MCM}:name=MCM"):
            npy = Path(tmp) / "quad.npy"
            _binary.run([layer, "--no-update-check", "--slices=0,0,20", "--slab", "2", "--zoom2d", "2.2",
                         "--views-only", "--no-axes", "--size", "1200x1000", "--snapshot", npy])
            quad = np.load(npy)
            halves.append(quad[:quad.shape[0] // 2, :quad.shape[1] // 2])
    from PIL import Image
    Image.fromarray(np.concatenate(halves, axis=1)).save(DOCS / "glyphs.png", optimize=True)
    print("written:", *(DOCS / n for n in ("interface.png", "rotation.gif", "glyphs.png")))


if __name__ == "__main__":
    main()
