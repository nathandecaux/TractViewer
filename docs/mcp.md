# MCP server (AI agents)

`tractviewer mcp` runs a [Model Context Protocol](https://modelcontextprotocol.io) server on
stdio. An agent (Claude Code, Claude Desktop, ...) can then open your files in TractViewer and
look at them the way you would.

```bash
claude mcp add tractviewer -- tractviewer mcp
# or with the AppImage / a local build:
claude mcp add tractviewer -- /path/to/target/release/tractviewer mcp
```

| Tool | What it does |
|---|---|
| `capture` | opens files, places the slices (`slices`, or `centre_on` a bundle) and the 3D camera (`view`, `zoom`, `focus`), returns a PNG of the window |
| `record` | rotation GIF of the 3D view (`frames`, `fps`, `width`), returns its path |
| `info` | kind, size, arrays and ranges, bounds of each file |
| `centre` | median point and bounds (world RAS mm) of a tractogram, mesh or volume |

Files are paths, or objects with the [per-file parameters](cli.md#per-file-parameters):
`{"path": "bundle.tck", "display_array": "fa", "cmap": "plasma", "clim": [0, 0.8]}`.

Captures run the same binary with `--snapshot` / `--record` in a child process. On Linux they
are rendered offscreen through EGL: no display, window or GPU is needed (Mesa's software
renderer is enough), so the server also works over SSH and on servers. `TRACTVIEWER_EGL_DEVICE=N`
picks another EGL device. On macOS and Windows captures open a short-lived window.
