"""Python API over the TractViewer application (needs the binary: cargo build --release)."""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from tractviewer import TractViewer, TractViewerDeprecationWarning, _binary, params
from tractviewer.core import _write_tck

try:
    _binary.find()
    HAVE_BIN = True
except FileNotFoundError:
    HAVE_BIN = False
needs_bin = pytest.mark.skipif(not HAVE_BIN, reason="TractViewer binary not built")


def _streamlines(n=30, pts=20):
    rng = np.random.default_rng(0)
    return [np.c_[np.linspace(-40, 40, pts), np.full(pts, i - n / 2.0), rng.normal(0, 1, pts)] for i in range(n)]


def test_params():
    with pytest.warns(UserWarning, match="Did you mean 'color'"):
        p = params.normalize({"colr": "red", "show_scalar_bar": False})
    assert p == {"scalar_bar": False}
    with pytest.warns(TractViewerDeprecationWarning):
        assert params.normalize({"style": "enveloppe"}) == {"style": "envelope"}
    path, p = params.parse_spec("a.vtk:clim=0:3,cmap=hot,threshold=(fa,0.2,0.8),show_edges")
    assert path == "a.vtk"
    assert p == {"clim": (0.0, 3.0), "cmap": "hot", "threshold": ("fa", (0.2, 0.8)), "show_edges": True}
    assert params.parse_spec("C:\\x.nii.gz") == ("C:\\x.nii.gz", {})


def test_scene_description(tmp_path):
    vis = TractViewer(background="black", window_size=(320, 200))
    vis.add(_streamlines(), name="bundle", color="red", line_width=3)
    vis.edit("bundle", opacity=0.5)
    assert vis.names() == ["bundle"]
    assert vis.get_params("bundle") == {"name": "bundle", "color": "red", "line_width": 3, "opacity": 0.5}
    s = vis.scene(view="L", mesh_rotation=(-90, 0, 0))
    assert s["size"] == [320, 200] and s["background"] == "black" and s["rotation"] == [-90.0, 0.0, 0.0]
    assert s["layers"][0]["path"].endswith(".tck")
    vis.remove("bundle")
    assert vis.names() == []
    with pytest.raises(ValueError):
        vis.edit("bundle", color="blue")


@needs_bin
def test_info_and_arrays(tmp_path):
    vis = TractViewer()
    vis.add(_streamlines(12, 8), name="b")
    info = vis.info()["b"][0]
    assert info["kind"] == "tractogram" and info["streamlines"] == 12 and info["points"] == 96


@needs_bin
def test_captures(tmp_path):
    vis = TractViewer(window_size=(240, 160))
    vis.add(_streamlines(), name="bundle", color="red", line_width=4, contour=True)
    img = vis.screenshot(tmp_path / "shot.png", view="S")
    assert img.shape == (160, 240, 3) and img.dtype == np.uint8
    assert (tmp_path / "shot.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    red = (img[..., 0] > 150) & (img[..., 1] < 80)
    assert red.sum() > 100  # the bundle is drawn
    out = vis.record(tmp_path / "rot.gif", n_frames=4, fps=4)
    assert open(out, "rb").read(6) == b"GIF89a"
    with warnings.catch_warnings():
        warnings.simplefilter("error", TractViewerDeprecationWarning)
        with pytest.raises(TractViewerDeprecationWarning):
            vis.capture_screenshot(tmp_path / "old.png")


def _needs_web():
    if not HAVE_BIN or not _binary.has_web():
        pytest.skip("binary built without the browser version (crates/web/build.sh)")
    return _binary


def test_web_server(tmp_path):
    import subprocess
    import urllib.request
    _needs_web()
    bundle = tmp_path / "b.tck"
    _write_tck(bundle, _streamlines())
    p = subprocess.Popen([*_binary.command(), "web", "--port", "0", f"{bundle}:cmap=hot"],
                         stdout=subprocess.PIPE, text=True)
    try:
        line = p.stdout.readline()
        url = line.split(": ", 1)[1].split()[0]
        scene = json.loads(urllib.request.urlopen(url + "files.json", timeout=10).read())
        assert scene["files"][0]["params"] == {"cmap": "hot"}
        data = urllib.request.urlopen(url + scene["files"][0]["url"], timeout=10).read()
        assert data == bundle.read_bytes()
        assert urllib.request.urlopen(url, timeout=10).read().startswith(b"<!DOCTYPE html>")
        wasm = urllib.request.urlopen(url + "tractviewer_web_bg.wasm", timeout=10)
        assert wasm.headers["Content-Type"] == "application/wasm"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url + "files/1/x", timeout=10)
    finally:
        p.terminate()
        p.wait(10)


def test_export_html(tmp_path):
    _needs_web()
    bundle = tmp_path / "b.tck"
    _write_tck(bundle, _streamlines())
    vis = TractViewer()
    vis.add(bundle, cmap="hot")
    out = vis.export_html(tmp_path / "page", title="T <1>")
    html = Path(out).read_text()
    assert out.endswith(".html") and "<title>T &lt;1&gt;</title>" in html
    assert 'id="tv-scene"' in html and "const WASM" in html
    small = Path(vis.export_html(tmp_path / "small.html", max_streamlines=3, preview=True)).read_text()
    assert '"layout":"3d"' in small and '"name":"b.vtk"' in small and len(small) < len(html)


def test_data_arrays(tmp_path):
    data = pytest.importorskip("tractviewer.data")
    if _binary._core is None:
        pytest.skip("compiled extension not built (maturin develop)")
    sl = _streamlines(n=4, pts=5)
    path = tmp_path / "b.tck"
    _write_tck(path, sl)
    b, = data.load(path)
    assert b.kind == "tractogram" and b.points.shape == (20, 3) and b.offsets.tolist() == [0, 5, 10, 15, 20]
    np.testing.assert_allclose(b.streamlines[2], sl[2], atol=1e-5)
    b2, = data.load_bytes("b.tck", path.read_bytes())
    np.testing.assert_array_equal(b.points, b2.points)
    with pytest.raises(ValueError):
        data.load(tmp_path / "missing.tck")
