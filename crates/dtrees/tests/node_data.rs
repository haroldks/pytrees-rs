//! What a custom error function receives under `NodeDataType::Fields`: every
//! node it is given is checked against the data file.

use std::path::Path;
use std::sync::{Arc, Mutex};

use dtrees_rs::algorithms::common::errors::{
    classification_error, ErrorWrapper, NativeError, NodeData,
};
use dtrees_rs::algorithms::common::heuristics::NoHeuristic;
use dtrees_rs::algorithms::common::types::{NodeDataType, NodeFields, OptimalDepth2Policy};
use dtrees_rs::algorithms::optimal::depth2::ErrorMinimizer;
use dtrees_rs::algorithms::optimal::dl85::DL85Builder;
use dtrees_rs::algorithms::TreeSearchAlgorithm;
use dtrees_rs::caching::Trie;
use dtrees_rs::reader::data_reader::DataReader;

const DATA: &str = "test_data/anneal.txt";

/// Misclassification, recording every node it is asked about.
#[derive(Clone, Default)]
struct Recorder {
    nodes: Arc<Mutex<Vec<NodeData>>>,
}

impl ErrorWrapper for Recorder {
    fn compute(&self, _: &[usize]) -> (f64, f64) {
        unreachable!("under NodeDataType::Fields the search calls compute_node")
    }

    fn compute_node(&self, node: &NodeData) -> (f64, f64) {
        self.nodes
            .lock()
            .expect("the recorder lock")
            .push(node.clone());
        classification_error(&node.class_counts)
    }
}

/// `(labels, binary features)` of each row of the data file.
fn rows() -> Vec<(usize, Vec<usize>)> {
    std::fs::read_to_string(DATA)
        .expect("the data file")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let values: Vec<usize> = line
                .split_whitespace()
                .map(|v| v.parse::<f64>().expect("a number") as usize)
                .collect();
            (values[0], values[1..].to_vec())
        })
        .collect()
}

/// The tree error of DL8.5 at `depth` with `data_type`, and the error
/// function `error`.
fn solve(
    depth: usize,
    data_type: NodeDataType,
    error: Box<dyn ErrorWrapper>,
) -> Result<f64, Box<dyn std::error::Error>> {
    let mut cover = DataReader::default().read_file(Path::new(DATA))?;
    let native: Box<dyn ErrorWrapper> = Box::<NativeError>::default();
    let mut algo = DL85Builder::default()
        .max_depth(depth)
        .min_support(1)
        .max_time(100.0)
        .specialization(OptimalDepth2Policy::Enabled)
        .cache(Box::<Trie>::default())
        .heuristic(Box::<NoHeuristic>::default())
        .depth2_search(Box::new(ErrorMinimizer::new(native)))
        .error_function(error)
        .node_exposed_data(data_type)
        .build()?;
    algo.fit(&mut cover)?;
    Ok(algo.statistics().tree_error)
}

#[test]
fn every_node_carries_its_ids_its_counts_and_its_path() -> Result<(), Box<dyn std::error::Error>> {
    let rows = rows();
    let recorder = Recorder::default();
    let fields = NodeFields {
        class_counts: true,
        tids: true,
        path: true,
    };
    let error = solve(3, NodeDataType::Fields(fields), Box::new(recorder.clone()))?;
    // The same optimum as the built-in error (the depth-2 solver is off here,
    // which does not change the optimum).
    let expected = solve(
        3,
        NodeDataType::ClassesSupport,
        Box::<NativeError>::default(),
    )?;
    assert_eq!(error, expected);

    let nodes = recorder.nodes.lock().expect("the recorder lock");
    assert!(!nodes.is_empty());
    for node in nodes.iter() {
        assert_eq!(node.fields, fields);
        // The path is a sorted set of tests on distinct features, at most
        // one per level.
        assert!(node.path.len() <= 3);
        assert!(node.path.windows(2).all(|pair| pair[0].0 < pair[1].0));
        // The ids are exactly the rows that pass every test of the path.
        let passing: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter(|(_, (_, features))| node.path.iter().all(|&(f, v)| features[f] == v))
            .map(|(tid, _)| tid)
            .collect();
        assert_eq!(node.tids, passing);
        // The class counts are those of these rows.
        let mut counts = vec![0; node.class_counts.len()];
        for &tid in &node.tids {
            counts[rows[tid].0] += 1;
        }
        assert_eq!(node.class_counts, counts);
    }
    // Leaves at several depths were evaluated, the root included.
    assert!(nodes.iter().any(|node| node.path.is_empty()));
    assert!(nodes.iter().any(|node| node.path.len() == 3));
    Ok(())
}

#[test]
fn fields_not_asked_for_stay_empty() -> Result<(), Box<dyn std::error::Error>> {
    let recorder = Recorder::default();
    let fields = NodeFields {
        class_counts: true,
        ..NodeFields::default()
    };
    solve(2, NodeDataType::Fields(fields), Box::new(recorder.clone()))?;
    let nodes = recorder.nodes.lock().expect("the recorder lock");
    assert!(!nodes.is_empty());
    assert!(nodes
        .iter()
        .all(|node| node.tids.is_empty() && node.path.is_empty() && !node.class_counts.is_empty()));
    Ok(())
}

#[test]
fn an_error_function_without_compute_node_scores_the_class_counts(
) -> Result<(), Box<dyn std::error::Error>> {
    // NativeError keeps the default `compute_node`: the error of the counts.
    let fields = NodeFields {
        tids: true,
        path: true,
        ..NodeFields::default()
    };
    let error = solve(
        3,
        NodeDataType::Fields(fields),
        Box::<NativeError>::default(),
    )?;
    let expected = solve(
        3,
        NodeDataType::ClassesSupport,
        Box::<NativeError>::default(),
    )?;
    assert_eq!(error, expected);
    Ok(())
}
