//! PyO3 bindings for AstrBot Rust acceleration.
//!
//! Exposed module: `astrbot_rs`
//!   - VectorIndex(dim, path=None): add(vectors, ids) / search(vector, k) /
//!     delete(ids) / save() / len() / memory_bytes()
//!   - Bm25Index(path): add_documents(docs) / search(query, limit) / doc_count()
//!   - image_thumbnail(data, max_w, max_h, fmt) -> bytes
//!   - image_convert(data, mode, fmt) -> bytes

use astrbot_core::image as core_image;
use astrbot_core::sparse::{Bm25Index as CoreBm25, SparseError};
use astrbot_core::vector::{VectorError, VectorIndex as CoreVector};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::path::PathBuf;

fn map_vec_err(e: VectorError) -> PyErr {
    match e {
        VectorError::DimensionMismatch { .. } | VectorError::IdCountMismatch { .. } => {
            PyValueError::new_err(e.to_string())
        }
        VectorError::Io(_) => PyIOError::new_err(e.to_string()),
        VectorError::Codec(_) => PyRuntimeError::new_err(e.to_string()),
    }
}

fn map_sparse_err(e: SparseError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pyclass]
struct VectorIndex {
    inner: CoreVector,
    path: Option<PathBuf>,
}

#[pymethods]
impl VectorIndex {
    #[new]
    #[pyo3(signature = (dimension, path = None))]
    fn new(dimension: usize, path: Option<String>) -> PyResult<Self> {
        let inner = match &path {
            Some(p) => CoreVector::load(&PathBuf::from(p)).map_err(map_vec_err)?,
            None => CoreVector::new(dimension).map_err(map_vec_err)?,
        };
        Ok(Self {
            inner,
            path: path.map(PathBuf::from),
        })
    }

    /// Add flat float vectors. `vectors` is a flat list of n*dim floats.
    fn add(&mut self, vectors: Vec<f32>, ids: Vec<i64>) -> PyResult<()> {
        // Release the GIL during the compute-heavy quantization loop.
        pyo3::Python::with_gil(|py| {
            py.allow_threads(|| self.inner.add(&vectors, &ids))
        })
        .map_err(map_vec_err)
    }

    /// Query k nearest neighbours. Returns list of (distance, id) tuples,
    /// matching FAISS `index.search()` conventions (distance first).
    fn search(&self, py: Python<'_>, vector: Vec<f32>, k: usize) -> PyResult<Vec<(f32, i64)>> {
        let results = py.allow_threads(|| self.inner.search(&vector, k)).map_err(map_vec_err)?;
        Ok(results.into_iter().map(|r| (r.distance, r.id)).collect())
    }

    fn delete(&mut self, ids: Vec<i64>) -> PyResult<()> {
        self.inner.delete(&ids).map_err(map_vec_err)
    }

    fn save(&self, path: Option<String>) -> PyResult<()> {
        let target = path
            .map(PathBuf::from)
            .or_else(|| self.path.clone())
            .ok_or_else(|| PyValueError::new_err("no path provided for save()"))?;
        self.inner.save(&target).map_err(map_vec_err)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }
}

#[pyclass]
struct Bm25Index {
    inner: CoreBm25,
}

#[pymethods]
impl Bm25Index {
    #[new]
    fn new(path: String) -> PyResult<Self> {
        let inner = CoreBm25::open(&PathBuf::from(path)).map_err(map_sparse_err)?;
        Ok(Self { inner })
    }

    /// docs: list of (chunk_id, pre_tokenized_text) tuples.
    fn add_documents(&mut self, py: Python<'_>, docs: Vec<(String, String)>) -> PyResult<()> {
        py.allow_threads(|| self.inner.add_documents(docs))
            .map_err(map_sparse_err)
    }

    /// query: pre-tokenized terms joined by spaces.
    fn search(&self, py: Python<'_>, query: String, limit: usize) -> PyResult<Vec<(String, f32)>> {
        let hits = py
            .allow_threads(|| self.inner.search(&query, limit))
            .map_err(map_sparse_err)?;
        Ok(hits.into_iter().map(|h| (h.chunk_id, h.score)).collect())
    }

    fn doc_count(&self) -> PyResult<usize> {
        self.inner.doc_count().map_err(map_sparse_err)
    }
}

#[pyfunction]
fn image_thumbnail<'py>(
    py: Python<'py>,
    data: &[u8],
    max_w: u32,
    max_h: u32,
    fmt: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = py
        .allow_threads(|| core_image::thumbnail(data, max_w, max_h, fmt))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn image_convert<'py>(
    py: Python<'py>,
    data: &[u8],
    mode: &str,
    fmt: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = py
        .allow_threads(|| core_image::convert(data, mode, fmt))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
fn astrbot_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VectorIndex>()?;
    m.add_class::<Bm25Index>()?;
    m.add_function(wrap_pyfunction!(image_thumbnail, m)?)?;
    m.add_function(wrap_pyfunction!(image_convert, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
