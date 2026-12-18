//! `tractviewer._core`: the application and its readers inside Python.
//!
//! - `main(argv, self_command)`: the `tractviewer` command line (window, captures, web server,
//!   MCP server), run in this process;
//! - `load(path)` / `load_bytes(name, data)`: the datasets of a file, with their arrays as
//!   `(bytes, dtype, shape)` triples that `tractviewer.data` turns into NumPy arrays;
//! - `info_json(paths)`: what `tractviewer info --json` prints.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use tractviewer::data::{Array, Data, Model};
use tractviewer::io;

/// A NumPy-ready array: (raw little-endian bytes, dtype, shape).
fn array<'py, T: Copy>(py: Python<'py>, data: &[T], dtype: &str, shape: &[usize]) -> PyResult<Bound<'py, PyTuple>> {
    // SAFETY: plain numbers (f32 / u32 / i64), read as bytes
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) };
    let le = if cfg!(target_endian = "little") { "<" } else { ">" };
    PyTuple::new(py, [PyBytes::new(py, bytes).into_any(), format!("{le}{dtype}").into_pyobject(py)?.into_any(), PyTuple::new(py, shape)?.into_any()])
}

fn arrays<'py>(py: Python<'py>, list: &[Array], n: usize) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for a in list {
        let shape: Vec<usize> = if a.ncomp == 1 { vec![n] } else { vec![n, a.ncomp] };
        d.set_item(&a.name, array(py, &a.data, "f4", &shape)?)?;
    }
    Ok(d)
}

fn dataset<'py>(py: Python<'py>, d: &Data) -> PyResult<Bound<'py, PyDict>> {
    let o = PyDict::new(py);
    o.set_item("kind", d.kind())?;
    o.set_item("summary", d.summary())?;
    match d {
        Data::Tracts(t) => {
            o.set_item("points", array(py, &t.points, "f4", &[t.points.len(), 3])?)?;
            let offsets: Vec<i64> = t.offsets.iter().map(|&x| x as i64).collect();
            o.set_item("offsets", array(py, &offsets, "i8", &[offsets.len()])?)?;
            o.set_item("point_arrays", arrays(py, &t.point_arrays, t.points.len())?)?;
            o.set_item("streamline_arrays", arrays(py, &t.streamline_arrays, t.n_streamlines())?)?;
            if let Some((kept, total)) = t.subsampled {
                o.set_item("subsampled", (kept, total))?;
            }
        }
        Data::Mesh(m) => {
            o.set_item("points", array(py, &m.points, "f4", &[m.points.len(), 3])?)?;
            o.set_item("triangles", array(py, &m.triangles, "u4", &[m.triangles.len(), 3])?)?;
            o.set_item("point_arrays", arrays(py, &m.point_arrays, m.points.len())?)?;
            let ncells = m.tri_cell.iter().map(|&c| c as usize + 1).max().unwrap_or(0);
            o.set_item("cell_arrays", arrays(py, &m.cell_arrays, ncells)?)?;
            o.set_item("triangle_cell", array(py, &m.tri_cell, "u4", &[m.tri_cell.len()])?)?;
            if let Some(rgb) = &m.rgb {
                o.set_item("rgb", array(py, rgb, "f4", &[rgb.len(), 3])?)?;
            }
        }
        Data::Volume(v) => {
            // x fastest in memory: shape (z, y, x), transposed to (x, y, z) in Python
            let [nx, ny, nz] = v.dims;
            o.set_item("dims", (nx, ny, nz))?;
            let aff: Vec<f64> = v.affine.iter().flatten().copied().collect();
            o.set_item("affine", array(py, &aff, "f8", &[4, 4])?)?;
            let maps = PyDict::new(py);
            for m in &v.maps {
                let shape: Vec<usize> = if m.ncomp == 1 { vec![nz, ny, nx] } else { vec![nz, ny, nx, m.ncomp] };
                maps.set_item(&m.name, array(py, &m.data, "f4", &shape)?)?;
            }
            o.set_item("maps", maps)?;
            if let Some(rgba) = &v.rgba {
                o.set_item("rgba", array(py, rgba, "u1", &[nz, ny, nx, 4])?)?;
            }
            match &v.model {
                Some(Model::Tensor(t)) => {
                    o.set_item("model", "dti")?;
                    o.set_item("tensors", array(py, t, "f4", &[nz, ny, nx, 6])?)?;
                }
                Some(Model::Sh { ncoef, coefs }) => {
                    o.set_item("model", "sh")?;
                    o.set_item("sh", array(py, coefs, "f4", &[nz, ny, nx, *ncoef])?)?;
                }
                Some(Model::Mcm { tensors, weights }) => {
                    o.set_item("model", "mcm")?;
                    let t = PyList::empty(py);
                    let w = PyList::empty(py);
                    for (tc, wc) in tensors.iter().zip(weights) {
                        t.append(array(py, tc, "f4", &[nz, ny, nx, 6])?)?;
                        w.append(array(py, wc, "f4", &[nz, ny, nx])?)?;
                    }
                    o.set_item("tensors", t)?;
                    o.set_item("weights", w)?;
                }
                None => {}
            }
        }
    }
    Ok(o)
}

fn options(max_points: Option<usize>, model: Option<String>) -> io::Options {
    io::Options { max_points, model }
}

/// Read a file: a list of datasets (dicts; a VTK file can hold surfaces and lines).
#[pyfunction]
#[pyo3(signature = (path, max_points=None, model=None))]
fn load<'py>(py: Python<'py>, path: std::path::PathBuf, max_points: Option<usize>, model: Option<String>) -> PyResult<Bound<'py, PyList>> {
    let opts = options(max_points, model);
    let ds = py.detach(|| io::load(&path, &opts)).map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))?;
    PyList::new(py, ds.iter().map(|d| dataset(py, d)).collect::<PyResult<Vec<_>>>()?)
}

/// Read a file from its name (which gives the format) and bytes.
#[pyfunction]
#[pyo3(signature = (name, data, max_points=None, model=None))]
fn load_bytes<'py>(py: Python<'py>, name: String, data: Vec<u8>, max_points: Option<usize>, model: Option<String>) -> PyResult<Bound<'py, PyList>> {
    let opts = options(max_points, model);
    let ds = py.detach(|| io::load_bytes(&name, data, &opts)).map_err(|e| PyValueError::new_err(format!("{name}: {e}")))?;
    PyList::new(py, ds.iter().map(|d| dataset(py, d)).collect::<PyResult<Vec<_>>>()?)
}

/// `tractviewer info --json` for these files.
#[pyfunction]
fn info_json(py: Python<'_>, paths: Vec<String>) -> String {
    py.detach(|| tractviewer::cli::info_json(&paths).to_string())
}

/// Run the command line (without the program name). `self_command`: how the application runs
/// itself (e.g. `[sys.executable, "-m", "tractviewer"]`). Exits the process on errors, like the
/// command.
#[pyfunction]
#[pyo3(signature = (argv, self_command=None))]
fn main(py: Python<'_>, argv: Vec<String>, self_command: Option<Vec<String>>) -> PyResult<()> {
    if let Some(c) = self_command {
        tractviewer::cli::set_self_command(c);
    }
    py.detach(|| std::panic::catch_unwind(|| tractviewer::cli::main_with(argv)))
        .map_err(|_| PyRuntimeError::new_err("tractviewer: internal error"))
}

/// Whether `tractviewer web` / `html` are available (browser version embedded).
#[pyfunction]
fn has_web() -> bool {
    tractviewer::webserver::AVAILABLE
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", tractviewer::VERSION)?;
    m.add("EXTENSIONS", io::EXTENSIONS.to_vec())?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(load_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(info_json, m)?)?;
    m.add_function(wrap_pyfunction!(main, m)?)?;
    m.add_function(wrap_pyfunction!(has_web, m)?)?;
    Ok(())
}
