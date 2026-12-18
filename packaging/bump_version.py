"""Print or change the version (python/tractviewer/_version.py, single source).

The Rust workspace (Cargo.toml [workspace.package] and Cargo.lock) follows.

    python packaging/bump_version.py              -> print the current version
    python packaging/bump_version.py patch        -> 0.1.0 -> 0.1.1
    python packaging/bump_version.py minor|major
    python packaging/bump_version.py 1.4.0        -> explicit version
Prints the new version on stdout.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "python" / "tractviewer" / "_version.py"
RUST = ROOT
RUST_PACKAGES = ("tractviewer", "tractviewer-core", "tractviewer-android", "tractviewer-web", "tractviewer-py")


def set_rust_version(new: str) -> None:
    """Version of the Rust packages in their manifests and in the lock file."""
    for manifest in (RUST / "Cargo.toml",):
        if manifest.exists():
            text = manifest.read_text()
            # the first `version = ` is the one of [workspace.package]
            text = re.sub(r'(?m)^version = "[^"]*"', f'version = "{new}"', text, count=1)
            manifest.write_text(text)
    lock = RUST / "Cargo.lock"
    if lock.exists():
        text = lock.read_text()
        for name in RUST_PACKAGES:
            text = re.sub(rf'(name = "{re.escape(name)}"\nversion = )"[^"]*"', rf'\1"{new}"', text)
        lock.write_text(text)
PATTERN = re.compile(r'__version__ = "(\d+)\.(\d+)\.(\d+)"')


def main(argv):
    text = FILE.read_text()
    m = PATTERN.search(text)
    if not m:
        raise SystemExit(f"no __version__ = \"X.Y.Z\" in {FILE}")
    major, minor, patch = map(int, m.groups())
    if not argv:
        print(f"{major}.{minor}.{patch}")
        return
    arg = argv[0].lstrip("v")
    if arg == "major":
        new = f"{major + 1}.0.0"
    elif arg == "minor":
        new = f"{major}.{minor + 1}.0"
    elif arg == "patch":
        new = f"{major}.{minor}.{patch + 1}"
    elif re.fullmatch(r"\d+\.\d+\.\d+", arg):
        new = arg
    else:
        raise SystemExit(f"expected patch, minor, major or X.Y.Z, got {argv[0]!r}")
    FILE.write_text(PATTERN.sub(f'__version__ = "{new}"', text, count=1))
    set_rust_version(new)
    print(new)


if __name__ == "__main__":
    main(sys.argv[1:])
