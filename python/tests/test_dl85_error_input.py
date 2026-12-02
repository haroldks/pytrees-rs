"""DL8.5's ``error_function_input`` as a collection of fields.

Every node the error function receives is checked against the data: its
indices are exactly the rows that pass its path, and its class counts are
those of these rows.
"""

import warnings

import numpy as np
import pytest

from pytrees import DL85Classifier, PathCacheWarning


def misclassification(counts):
    counts = np.asarray(counts)
    label = int(np.argmax(counts))
    return float(counts.sum() - counts[label]), label


@pytest.fixture(scope="module")
def data(anneal):
    X, y = anneal
    return X.astype(np.int64), y.astype(np.int64)


def test_each_node_carries_its_indices_counts_and_path(data):
    X, y = data
    seen = []

    def error(node):
        seen.append((node.indices, node.class_counts, node.path))
        return misclassification(node.class_counts)

    clf = DL85Classifier(
        max_depth=2,
        error_function=error,
        error_function_input=("class_counts", "indices", "path"),
    ).fit(X, y)
    builtin = DL85Classifier(max_depth=2).fit(X, y)
    assert clf.train_error_ == builtin.train_error_

    assert seen
    for indices, counts, path in seen:
        features = [feature for feature, _ in path]
        assert features == sorted(set(features))
        passing = np.flatnonzero(
            np.all([X[:, f] == v for f, v in path], axis=0)
            if path
            else np.ones(len(y), dtype=bool)
        )
        np.testing.assert_array_equal(indices, passing)
        np.testing.assert_array_equal(counts, np.bincount(y[indices], minlength=2))
    assert any(len(path) == 2 for _, _, path in seen)


def test_the_error_can_depend_on_the_path(data):
    X, y = data
    banned = int(DL85Classifier(max_depth=2).fit(X, y).tree_.feature[0])

    def error(node):
        cost, label = misclassification(node.class_counts)
        if any(feature == banned for feature, _ in node.path):
            cost += len(y)
        return cost, label

    clf = DL85Classifier(
        max_depth=2, error_function=error, error_function_input=["class_counts", "path"]
    ).fit(X, y)
    assert banned not in clf.tree_.feature


def test_a_field_not_asked_for_cannot_be_read(data):
    X, y = data

    def error(node):
        node.path
        return 0.0, 0

    with pytest.raises(AttributeError, match="path was not requested"):
        DL85Classifier(
            max_depth=1, error_function=error, error_function_input=("indices",)
        ).fit(X, y)


@pytest.mark.parametrize("fields", [("path",), {"indices", "path"}])
def test_path_with_the_cover_cache_warns(data, fields):
    X, y = data
    clf = DL85Classifier(
        max_depth=1,
        cache="cover",
        error_function=lambda node: (0.0, 0),
        error_function_input=fields,
    )
    with pytest.warns(PathCacheWarning, match="cache='cover'"):
        clf.fit(X, y)


@pytest.mark.parametrize(
    "cache, fields", [("trie", ("path",)), ("cover", ("indices", "class_counts"))]
)
def test_no_warning_otherwise(data, cache, fields):
    X, y = data
    clf = DL85Classifier(
        max_depth=1,
        cache=cache,
        error_function=lambda node: (0.0, 0),
        error_function_input=fields,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", PathCacheWarning)
        clf.fit(X, y)


@pytest.mark.parametrize(
    "fields, message",
    [
        (("indices", "depth"), "unknown error_function_input field"),
        ((), "names no field"),
        (3, "a name or a collection of names"),
        ("path", "unknown error_function_input"),
    ],
)
def test_bad_field_lists_are_refused(data, fields, message):
    X, y = data
    with pytest.raises(ValueError, match=message):
        DL85Classifier(
            max_depth=1,
            error_function=lambda node: (0.0, 0),
            error_function_input=fields,
        ).fit(X, y)


def test_fields_need_an_error_function(data):
    X, y = data
    with pytest.raises(ValueError, match="needs an error_function"):
        DL85Classifier(max_depth=1, error_function_input=("indices",)).fit(X, y)
