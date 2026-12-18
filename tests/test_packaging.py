def test_bump_version(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "bump", Path(__file__).resolve().parents[1] / "packaging" / "bump_version.py")
    bump = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bump)
    f = tmp_path / "_version.py"
    f.write_text('__version__ = "1.2.3"\n')
    monkeypatch.setattr(bump, "FILE", f)
    rust = tmp_path / "rust"
    rust.mkdir()
    (rust / "Cargo.toml").write_text('[workspace.package]\nversion = "1.2.3"\n')
    (rust / "Cargo.lock").write_text('[[package]]\nname = "tractviewer"\nversion = "1.2.3"\n')
    monkeypatch.setattr(bump, "RUST", rust)
    for arg, expected in (("patch", "1.2.4"), ("minor", "1.3.0"), ("major", "2.0.0"), ("v5.0.1", "5.0.1")):
        bump.main([arg])
        assert f.read_text() == f'__version__ = "{expected}"\n'
    assert 'version = "5.0.1"' in (rust / "Cargo.toml").read_text()
    assert 'version = "5.0.1"' in (rust / "Cargo.lock").read_text()
