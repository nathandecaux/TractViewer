"""Regenerate the images of the README and docs with the TractViewer application.

    python docs/make_screenshots.py                       # synthetic demo scene (--demo)
    python docs/make_screenshots.py anat.nii.gz:cmap=gray bundle.tck:display_array=length_mm,cmap=plasma

Outputs (overwritten):
    docs/web-interface.png   the interface (light theme)
    docs/rotation.gif        rotation of the 3D view

Files use the command line syntax (path:key=val,...). Needs the application: the `tractviewer`
command of the Python package, `target/release/tractviewer`, or TRACTVIEWER_BIN.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))  # the checkout, even if another version is installed

from tractviewer import _binary  # noqa: E402


def main(files: list[str]) -> None:
    os.environ["TRACTVIEWER_THEME"] = "light"
    inputs = files or ["--demo"]
    docs = ROOT / "docs"
    _binary.run([*inputs, "--size", "1400x860", "--snapshot", docs / "web-interface.png"])
    _binary.run([*inputs, "--layout", "3d", "--views-only", "--size", "640x480", "--frames", "72",
                 "--fps", "20", "--gif-width", "480", "--record", docs / "rotation.gif"])
    print(f"written: {docs / 'web-interface.png'}, {docs / 'rotation.gif'}")


if __name__ == "__main__":
    main(sys.argv[1:])
