//! The string options the Python estimators take, parsed into dtrees types.
//!
//! Options are plain strings so that scikit-learn can clone, pickle and
//! compare them. Each parser lists the accepted values when it rejects one.

use dtrees_rs::algorithms::common::heuristics::{
    GiniIndex, Heuristic, InformationGain, NoHeuristic, WeightedEntropy,
};
use dtrees_rs::algorithms::common::types::{NodeDataType, NodeFields};
use dtrees_rs::algorithms::optimal::rules::{Exponential, Luby, Monotonic, StepStrategy};
use dtrees_rs::caching::{Caching, CoverMap, Trie};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn unknown(option: &str, value: &str, accepted: &str) -> pyo3::PyErr {
    PyValueError::new_err(format!(
        "unknown {option} {value:?}; expected one of {accepted}"
    ))
}

/// `heuristic`: the order in which DL8.5 tries the features.
pub(crate) fn heuristic(value: &str) -> PyResult<Box<dyn Heuristic>> {
    Ok(match value {
        "none" => Box::new(NoHeuristic),
        "gini" => Box::new(GiniIndex),
        "information_gain" => Box::<InformationGain>::default(),
        "weighted_entropy" => Box::new(WeightedEntropy),
        _ => {
            return Err(unknown(
                "heuristic",
                value,
                "none, gini, information_gain, weighted_entropy",
            ))
        }
    })
}

/// `cache`: how DL8.5 stores the subproblems it has solved, by the path of
/// tests that reaches them or by their depth and rows.
pub(crate) fn cache(value: &str) -> PyResult<Box<dyn Caching + Send + Sync>> {
    Ok(match value {
        "trie" => Box::<Trie>::default(),
        "cover" => Box::<CoverMap>::default(),
        _ => return Err(unknown("cache", value, "trie, cover")),
    })
}

/// `error_function_input`: what a custom error function receives at each
/// node. A name gives that one list: the class counts or the indices of the
/// rows. A collection of names gives a `NodeData` with those fields, among
/// class_counts, indices and path.
pub(crate) fn error_function_input(value: &Bound<'_, PyAny>) -> PyResult<NodeDataType> {
    if let Ok(name) = value.extract::<String>() {
        return match name.as_str() {
            "class_counts" => Ok(NodeDataType::ClassesSupport),
            "indices" => Ok(NodeDataType::Tids),
            _ => Err(unknown(
                "error_function_input",
                &name,
                "class_counts, indices, or a collection of class_counts, indices, path",
            )),
        };
    }
    let names = value.try_iter().map_err(|_| {
        PyValueError::new_err(
            "error_function_input must be a name or a collection of names \
             (class_counts, indices, path)",
        )
    })?;
    let mut fields = NodeFields::default();
    for name in names {
        let name: String = name?.extract()?;
        match name.as_str() {
            "class_counts" => fields.class_counts = true,
            "indices" => fields.tids = true,
            "path" => fields.path = true,
            _ => {
                return Err(unknown(
                    "error_function_input field",
                    &name,
                    "class_counts, indices, path",
                ))
            }
        }
    }
    if fields == NodeFields::default() {
        return Err(PyValueError::new_err(
            "error_function_input names no field; give at least one of class_counts, indices, path",
        ));
    }
    Ok(NodeDataType::Fields(fields))
}

/// `step_strategy`: how a rule's budget grows between restarts.
pub(crate) fn step_strategy(value: &str, base: usize) -> PyResult<Box<dyn StepStrategy>> {
    Ok(match value {
        "monotonic" => Box::new(Monotonic::new(base)),
        "exponential" => Box::new(Exponential::new(base)),
        "luby" => Box::new(Luby::new(base)),
        _ => {
            return Err(unknown(
                "step_strategy",
                value,
                "monotonic, exponential, luby",
            ))
        }
    })
}

/// `criterion` of LGDT: what its depth-2 lookahead optimises.
#[derive(Clone, Copy)]
pub(crate) enum LgdtCriterion {
    Error,
    InformationGain,
}

pub(crate) fn lgdt_criterion(value: &str) -> PyResult<LgdtCriterion> {
    match value {
        "error" => Ok(LgdtCriterion::Error),
        "information_gain" => Ok(LgdtCriterion::InformationGain),
        _ => Err(unknown("criterion", value, "error, information_gain")),
    }
}
