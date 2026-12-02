//! Error functions: the cost of a leaf and what it predicts.

use crate::algorithms::common::types::NodeFields;
use crate::cover::Cover;
use crate::globals::{attribute, item_type};

/// The error of a leaf.
pub trait ErrorWrapper: Send + Sync {
    /// `(error, prediction)` of a leaf, given its class counts or its instance
    /// ids, depending on the search's configuration.
    fn compute(&self, data: &[usize]) -> (f64, f64);

    /// `(error, prediction)` of a leaf under
    /// [`NodeDataType::Fields`](crate::algorithms::common::types::NodeDataType::Fields).
    /// By default, the error of its class counts.
    fn compute_node(&self, node: &NodeData) -> (f64, f64) {
        self.compute(&node.class_counts)
    }
}

/// What a custom error function receives for a leaf under
/// [`NodeDataType::Fields`](crate::algorithms::common::types::NodeDataType::Fields).
///
/// The class counts are always filled; the ids and the path only when
/// `fields` asks for them, and are empty otherwise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeData {
    /// The fields the error function asked for.
    pub fields: NodeFields,
    /// The number of instances of each class.
    pub class_counts: Vec<usize>,
    /// The ids of the instances, in increasing order.
    pub tids: Vec<usize>,
    /// The tests from the root to the leaf as `(feature, value)`: the leaf's
    /// instances have `value` (0 or 1) on `feature`. Sorted, so it names the
    /// set of tests, not the order they were made in, as the trie cache does.
    pub path: Vec<(usize, usize)>,
}

impl NodeData {
    /// The data of the node `cover` is at.
    pub fn of(cover: &Cover, fields: NodeFields) -> Self {
        let path = if fields.path {
            let mut items = cover.path().to_vec();
            items.sort_unstable();
            items
                .into_iter()
                .map(|item| (attribute(item), item_type(item)))
                .collect()
        } else {
            Vec::new()
        };
        let tids = if fields.tids {
            let mut tids = cover.to_vec();
            tids.sort_unstable();
            tids
        } else {
            Vec::new()
        };
        Self {
            fields,
            class_counts: cover.labels_count(),
            tids,
            path,
        }
    }
}

/// An error function backed by a plain Rust function.
#[derive(Debug, Clone)]
pub struct NativeError {
    function: fn(&[usize]) -> (f64, f64),
}

impl NativeError {
    /// Wraps `function`.
    pub fn new(function: fn(&[usize]) -> (f64, f64)) -> Self {
        NativeError { function }
    }
}

impl Default for NativeError {
    fn default() -> Self {
        Self::new(classification_error)
    }
}

impl ErrorWrapper for NativeError {
    fn compute(&self, data: &[usize]) -> (f64, f64) {
        (self.function)(data)
    }
}

/// Misclassification error of a leaf predicting its majority class, and that
/// class. Ties go to the highest class index. The default error function.
pub fn classification_error(classes_support: &[usize]) -> (f64, f64) {
    let mut max_idx = 0;
    let mut max_value = 0;
    let mut total = 0;
    for (idx, value) in classes_support.iter().enumerate() {
        total += value;
        if *value >= max_value {
            max_value = *value;
            max_idx = idx;
        }
    }
    let error = total - max_value;
    (error as f64, max_idx as f64)
}
