"""How this package runs the TractViewer application.

The application is the extension module ``tractviewer._core`` (built by maturin): the
``tractviewer`` command runs it in-process, and the API runs it as
``python -m tractviewer ...`` in a subprocess (captures, windows, servers). Without the
extension (sources not built), a native binary is used instead:

  1. ``TRACTVIEWER_BIN`` (always first when set);
  2. a development build next to the sources (``target/release/tractviewer``);
  3. ``tractviewer`` on the PATH when it is a native executable (e.g. the desktop app).
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

try:
    from tractviewer import _core
except ImportError:  # sources without the compiled extension
    _core = None

EXE = "tractviewer.exe" if os.name == "nt" else "tractviewer"
_MAGICS = (b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
# The application as a command: this interpreter running the package's __main__.py. A file
# path rather than `-m tractviewer`, so that it also works when the package was found
# through sys.path (a checkout) and not installed.
SELF = [sys.executable, str(Path(__file__).with_name("__main__.py"))]


def _is_native(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4).startswith(_MAGICS)
    except OSError:
        return False


def command() -> List[str]:
    """The command that runs the application."""
    env = os.environ.get("TRACTVIEWER_BIN")
    if env:
        return [env]
    if _core is not None:
        return list(SELF)
    root = Path(__file__).resolve().parents[2]
    found = [root / "target" / "release" / EXE, root / "target" / "debug" / EXE]
    which = shutil.which("tractviewer")
    if which:
        found.append(Path(which))
    for c in found:
        if c.is_file() and _is_native(c):
            return [str(c)]
    raise FileNotFoundError(
        "TractViewer application not found: install the package (pip install tractviewer), "
        "build it (maturin develop, or cargo build --release), or set TRACTVIEWER_BIN."
    )


def find() -> str:
    """The program of `command()` (kept for scripts that used it)."""
    return command()[0]


def run(args: Sequence[str], *, capture: bool = True, timeout: Optional[float] = None,
        batch: bool = True) -> subprocess.CompletedProcess:
    """Run the application; raise RuntimeError with its messages when it fails.

    Lines starting with ``warning:`` on its error output become Python warnings.
    """
    env = dict(os.environ)
    if batch:
        env.setdefault("TRACTVIEWER_NO_UPDATE", "1")
    cmd = [*command(), *map(str, args)]
    r = subprocess.run(cmd, env=env, capture_output=capture, text=True, timeout=timeout)
    if capture:
        for line in (r.stderr or "").splitlines():
            if line.startswith("warning:"):
                warnings.warn(line[len("warning:"):].strip(), stacklevel=3)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip() if capture else ""
        raise RuntimeError(f"tractviewer failed ({r.returncode}): {msg[-2000:]}")
    return r


_HAS_WEB: Optional[bool] = None


def has_web() -> bool:
    """Whether the application holds the browser version (`tractviewer web` / `html`)."""
    global _HAS_WEB
    if _HAS_WEB is None:
        if _core is not None and not os.environ.get("TRACTVIEWER_BIN"):
            _HAS_WEB = bool(_core.has_web())
        else:
            try:
                r = subprocess.run([*command(), "web", "--check"], capture_output=True, timeout=60)
                _HAS_WEB = r.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                _HAS_WEB = False
    return _HAS_WEB


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The `tractviewer` command (and `python -m tractviewer`)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if _core is not None and not os.environ.get("TRACTVIEWER_BIN"):
        # Ctrl+C stops the application (Python's handler would wait for it to return)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        _core.main(argv, SELF)
        return 0
    cmd = command()
    if os.name != "nt" and len(cmd) == 1:
        os.execv(cmd[0], [cmd[0], *argv])
    return subprocess.call([*cmd, *argv])
