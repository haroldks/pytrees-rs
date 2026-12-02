use std::sync::{Arc, Mutex};

use dtrees_rs::algorithms::common::errors::{ErrorWrapper, NodeData};
use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;

/// Where a `PythonError` leaves the first exception the caller's function
/// raised. The search cannot stop mid-way, so the owner checks this once it
/// returns and re-raises what it finds.
pub type ErrorSlot = Arc<Mutex<Option<PyErr>>>;

/// A caller's Python error function, seen by the search as an `ErrorWrapper`.
pub struct PythonError {
    function: Py<PyAny>,
    failure: ErrorSlot,
}

impl PythonError {
    pub fn new(function: Py<PyAny>, failure: ErrorSlot) -> PythonError {
        PythonError { function, failure }
    }
}

/// Returned in place of a real error once the function has failed: it makes
/// every node look useless, so the search winds down quickly.
const FAILED: (f64, f64) = (f64::INFINITY, 0.0);

impl PythonError {
    /// Calls the function with the argument `argument` builds, or returns
    /// `FAILED` and keeps the exception if anything raises.
    fn call(&self, argument: impl FnOnce(Python<'_>) -> PyResult<Py<PyAny>>) -> (f64, f64) {
        if lock(&self.failure).is_some() {
            return FAILED;
        }
        let result = Python::attach(|py| {
            self.function
                .call1(py, (argument(py)?,))
                .and_then(|value| value.extract::<(f64, f64)>(py))
        });
        result.unwrap_or_else(|err| {
            *lock(&self.failure) = Some(err);
            FAILED
        })
    }
}

impl ErrorWrapper for PythonError {
    fn compute(&self, data: &[usize]) -> (f64, f64) {
        self.call(|py| Ok(data.to_vec().into_pyobject(py)?.into_any().unbind()))
    }

    fn compute_node(&self, node: &NodeData) -> (f64, f64) {
        self.call(|py| Ok(Py::new(py, PyNodeData::from(node))?.into_any()))
    }
}

/// What a Python error function receives for a leaf when
/// `error_function_input` names several fields: the fields asked for, as
/// lists. Reading one that was not asked for raises an `AttributeError`.
#[pyclass(frozen, name = "NodeData", module = "pytrees._native.dtrees")]
pub struct PyNodeData {
    class_counts: Option<Vec<usize>>,
    indices: Option<Vec<usize>>,
    path: Option<Vec<(usize, usize)>>,
}

impl From<&NodeData> for PyNodeData {
    fn from(node: &NodeData) -> Self {
        let fields = node.fields;
        Self {
            class_counts: fields.class_counts.then(|| node.class_counts.clone()),
            indices: fields.tids.then(|| node.tids.clone()),
            path: fields.path.then(|| node.path.clone()),
        }
    }
}

fn requested<T: Clone>(field: &Option<T>, name: &str) -> PyResult<T> {
    field.clone().ok_or_else(|| {
        PyAttributeError::new_err(format!(
            "{name} was not requested: add \"{name}\" to error_function_input"
        ))
    })
}

#[pymethods]
impl PyNodeData {
    /// The number of rows of each class in the leaf.
    #[getter]
    fn class_counts(&self) -> PyResult<Vec<usize>> {
        requested(&self.class_counts, "class_counts")
    }

    /// The indices of the rows in the leaf, in increasing order.
    #[getter]
    fn indices(&self) -> PyResult<Vec<usize>> {
        requested(&self.indices, "indices")
    }

    /// The tests from the root to the leaf, as `(feature, value)` pairs sorted
    /// by feature: the leaf's rows have `value` (0 or 1) on `feature`.
    #[getter]
    fn path(&self) -> PyResult<Vec<(usize, usize)>> {
        requested(&self.path, "path")
    }
}

/// Raises the exception the caller's error function left in `failure`, if any.
pub fn raise_stored(failure: &ErrorSlot) -> pyo3::PyResult<()> {
    match lock(failure).take() {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// The slot only ever holds an `Option`, so a panic elsewhere cannot leave
/// it half-written; a poisoned lock is safe to use.
pub(crate) fn lock(slot: &ErrorSlot) -> std::sync::MutexGuard<'_, Option<PyErr>> {
    slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}
