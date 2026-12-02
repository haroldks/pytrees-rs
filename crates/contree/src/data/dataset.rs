use crate::data::{DataPoint, Feature};
use std::ops::{Index, IndexMut};

/// A labelled dataset stored column by column.
///
/// Before a search, every column must be sorted and its values indexed; see
/// [`Dataset::is_prepared`]. [`Dataset::from_rows`] and the file reader do both.
#[derive(Debug, Default)]
pub struct Dataset {
    features: Vec<Feature>,
    num_labels: usize,
    // Whether `sort_features` and `compute_unique_feature_values` have run.
    // `fit` refuses a dataset that is not prepared.
    sorted: bool,
    indexed: bool,
    /// The weight of each instance, by instance id; `None` when unweighted.
    weights: Option<Vec<f64>>,
}

impl Dataset {
    /// An empty dataset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether both preparation steps have run. See [`SearchError::UnpreparedDataset`].
    ///
    /// [`SearchError::UnpreparedDataset`]: crate::common::SearchError::UnpreparedDataset
    pub fn is_prepared(&self) -> bool {
        self.sorted && self.indexed
    }

    /// Number of instances. Zero for an empty dataset.
    pub fn count(&self) -> usize {
        self.features.first().map_or(0, Feature::len)
    }

    /// Whether the dataset has no instances.
    pub fn is_empty(&self) -> bool {
        self.count() == 0
    }

    /// Number of feature columns.
    pub fn num_features(&self) -> usize {
        self.features.len()
    }

    /// Number of classes; labels are `0..num_labels`.
    pub fn num_labels(&self) -> usize {
        self.num_labels
    }

    /// Appends an observation to column `feature_index`. The observation of
    /// instance 0 opens a new column.
    pub fn insert(&mut self, data_point: DataPoint, feature_index: usize) {
        if data_point.tid() == 0 {
            self.features.push(Feature::new())
        }
        self.features[feature_index].insert(data_point)
    }

    /// Sets the number of classes.
    pub fn set_num_label(&mut self, value: usize) {
        self.num_labels = value;
    }

    /// Gives each instance a weight: `weights[i]` is the weight of instance
    /// `i`. Weights must be finite and non-negative, one per instance.
    ///
    /// The search does not use them: they are carried for code that reads
    /// them, through [`Self::weight`] or a view's
    /// [`DataView::weight`](crate::data::view::DataView::weight).
    pub fn set_weights(&mut self, weights: Vec<f64>) -> Result<(), DatasetError> {
        let rows = self.count();
        if weights.len() != rows {
            return Err(DatasetError::WeightCount {
                weights: weights.len(),
                rows,
            });
        }
        if let Some(row) = weights.iter().position(|w| !w.is_finite() || *w < 0.0) {
            return Err(DatasetError::InvalidWeight { row });
        }
        self.weights = Some(weights);
        Ok(())
    }

    /// The weight of every instance, by instance id; `None` when unweighted.
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// The weight of instance `tid`: 1 when the dataset is unweighted.
    pub fn weight(&self, tid: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |weights| weights[tid])
    }

    /// Sorts every column by value.
    pub fn sort_features(&mut self) {
        for column in self.features.iter_mut() {
            column.sort();
        }
        self.sorted = true;
    }

    /// Assigns each observation the index of its value among the column's
    /// distinct values. It may run before or after `sort_features`, and must
    /// run before any fit.
    pub fn compute_unique_feature_values(&mut self) {
        let size = self.count();
        let mut idx = vec![0; size];
        for column in &mut self.features {
            (0..size).for_each(|i| idx[i] = i);
            idx.sort_unstable_by(|&idx1, &idx2| column[idx1].cmp(&column[idx2]));

            let mut cur_unique = 0;
            let mut prev: Option<f64> = None;
            for &index in &idx {
                let el = &mut column[index];
                if let Some(prev_val) = prev {
                    if (el.value - prev_val).abs() >= f64::EPSILON {
                        cur_unique += 1;
                    }
                }

                el.unique_value_idx = cur_unique;
                prev = Some(el.value);
            }
        }
        self.indexed = true;
    }
}

/// Why a dataset could not be built from memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DatasetError {
    /// No rows or no features.
    Empty,
    /// `values.len()` is not `labels.len() * n_features`.
    ShapeMismatch {
        values: usize,
        rows: usize,
        n_features: usize,
    },
    /// A feature value that is NaN or infinite.
    NonFiniteValue { row: usize, feature: usize },
    /// A label outside what can be a dense `0..k` encoding.
    InvalidLabel {
        row: usize,
        label: usize,
        rows: usize,
    },
    /// Not one weight per instance.
    WeightCount { weights: usize, rows: usize },
    /// A weight that is negative, NaN or infinite.
    InvalidWeight { row: usize },
}

impl std::fmt::Display for DatasetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DatasetError::Empty => write!(f, "the dataset has no rows"),
            DatasetError::ShapeMismatch {
                values,
                rows,
                n_features,
            } => write!(
                f,
                "{values} values do not form {rows} rows of {n_features} features"
            ),
            DatasetError::NonFiniteValue { row, feature } => {
                write!(f, "row {row}, feature {feature}: values must be finite")
            }
            DatasetError::InvalidLabel { row, label, rows } => write!(
                f,
                "row {row}: label {label} in a dataset of {rows} rows; labels must be a dense \
                 encoding starting at 0"
            ),
            DatasetError::WeightCount { weights, rows } => {
                write!(
                    f,
                    "{weights} weights for {rows} rows; give one weight per row"
                )
            }
            DatasetError::InvalidWeight { row } => {
                write!(f, "row {row}: weights must be finite and non-negative")
            }
        }
    }
}

impl std::error::Error for DatasetError {}

impl Dataset {
    /// Builds a dataset from a row-major value buffer and its labels.
    ///
    /// This is the in-memory counterpart of
    /// [`DataReader::read_file`](crate::reader::data_reader::DataReader::read_file),
    /// and takes numpy's C-order `(n_rows, n_features)` layout directly.
    ///
    /// The returned dataset is prepared: its columns are sorted and indexed.
    pub fn from_rows(
        values: &[f64],
        labels: &[usize],
        n_features: usize,
    ) -> Result<Self, DatasetError> {
        let rows = labels.len();
        if rows == 0 || n_features == 0 {
            return Err(DatasetError::Empty);
        }
        if values.len() != rows * n_features {
            return Err(DatasetError::ShapeMismatch {
                values: values.len(),
                rows,
                n_features,
            });
        }

        let mut max_label = 0;
        for (row, &label) in labels.iter().enumerate() {
            if label >= rows {
                return Err(DatasetError::InvalidLabel { row, label, rows });
            }
            max_label = max_label.max(label);
        }

        let mut dataset = Dataset::new();
        for (row, (chunk, &label)) in values.chunks_exact(n_features).zip(labels).enumerate() {
            for (feature, &value) in chunk.iter().enumerate() {
                if !value.is_finite() {
                    return Err(DatasetError::NonFiniteValue { row, feature });
                }
                dataset.insert(DataPoint::new(row, value, label as f64), feature);
            }
        }

        dataset.set_num_label(max_label + 1);
        dataset.sort_features();
        dataset.compute_unique_feature_values();
        Ok(dataset)
    }
}

impl Index<usize> for Dataset {
    type Output = Feature;

    fn index(&self, index: usize) -> &Self::Output {
        &self.features[index]
    }
}

impl IndexMut<usize> for Dataset {
    fn index_mut(&mut self, index: usize) -> &mut Feature {
        &mut self.features[index]
    }
}

impl<'a> IntoIterator for &'a Dataset {
    type Item = &'a Feature;
    type IntoIter = std::slice::Iter<'a, Feature>;

    fn into_iter(self) -> Self::IntoIter {
        self.features.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::{Dataset, DatasetError};
    use crate::data::view::DataView;

    /// Four rows, one feature with values 0..4 and labels 0, 0, 1, 1.
    fn dataset() -> Dataset {
        Dataset::from_rows(&[0.0, 1.0, 2.0, 3.0], &[0, 0, 1, 1], 1).unwrap()
    }

    #[test]
    fn an_unweighted_dataset_weighs_every_row_one() {
        let data = dataset();
        assert_eq!(data.weights(), None);
        assert!((0..4).all(|tid| data.weight(tid) == 1.0));
    }

    #[test]
    fn weights_are_kept_by_instance_id() {
        let mut data = dataset();
        data.set_weights(vec![0.5, 2.0, 0.0, 3.25]).unwrap();
        assert_eq!(data.weights(), Some(&[0.5, 2.0, 0.0, 3.25][..]));
        assert_eq!(data.weight(3), 3.25);
    }

    #[test]
    fn weights_must_be_one_per_row() {
        let mut data = dataset();
        assert_eq!(
            data.set_weights(vec![1.0; 3]),
            Err(DatasetError::WeightCount {
                weights: 3,
                rows: 4
            })
        );
        assert_eq!(data.weights(), None);
    }

    #[test]
    fn weights_must_be_finite_and_non_negative() {
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let mut data = dataset();
            assert_eq!(
                data.set_weights(vec![1.0, bad, 1.0, 1.0]),
                Err(DatasetError::InvalidWeight { row: 1 })
            );
        }
    }

    #[test]
    fn every_view_reads_the_weights_of_its_instances() {
        let weights = vec![0.5, 2.0, 0.0, 3.25];
        let mut data = dataset();
        data.set_weights(weights.clone()).unwrap();
        let root = DataView::root(&data, false);
        let (left, right) = root.split(0, 2);
        for view in [&root, &left, &right] {
            for tid in view.instance_ids() {
                assert_eq!(view.weight(tid), weights[tid]);
            }
        }
        assert_eq!(left.instance_ids().len() + right.instance_ids().len(), 4);
    }
}
