"""ConTree's ``sample_weight``: passed to the native search, not used by it.

The Rust tests check that the dataset keeps the weights by row and that every
view reads them; these check the Python side: the weights reach the native
search, bad weights are refused, and the tree does not change.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris

from pytrees import ConTreeClassifier
from pytrees._native.contree import RawConTree


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True)


def weights_for(y, seed=0):
    return np.random.default_rng(seed).uniform(0.0, 5.0, size=len(y))


def same_tree(a, b):
    for name in ("children_left", "children_right", "feature", "value"):
        np.testing.assert_array_equal(getattr(a.tree_, name), getattr(b.tree_, name))
    np.testing.assert_array_equal(a.tree_.threshold, b.tree_.threshold)
    assert a.train_error_ == b.train_error_


@pytest.mark.parametrize("use_lds", [False, True])
def test_weights_do_not_change_the_tree(iris, use_lds):
    X, y = iris
    plain = ConTreeClassifier(max_depth=3, use_lds=use_lds).fit(X, y)
    weighted = ConTreeClassifier(max_depth=3, use_lds=use_lds).fit(
        X, y, sample_weight=weights_for(y)
    )
    same_tree(plain, weighted)


def test_fit_anytime_takes_weights(iris):
    X, y = iris
    plain = ConTreeClassifier(max_depth=3).fit_anytime(X, y)
    weighted = ConTreeClassifier(max_depth=3).fit_anytime(
        X, y, sample_weight=weights_for(y)
    )
    same_tree(plain, weighted)


def test_a_scalar_weight_is_one_per_row(iris):
    X, y = iris
    plain = ConTreeClassifier(max_depth=2).fit(X, y)
    same_tree(plain, ConTreeClassifier(max_depth=2).fit(X, y, sample_weight=2.0))


@pytest.mark.parametrize(
    "weights, message",
    [
        (lambda n: np.ones(n - 1), "sample_weight"),
        (lambda n: -np.ones(n), "(?i)negative"),
        (lambda n: np.full(n, np.nan), "NaN"),
    ],
)
def test_the_estimator_refuses_bad_weights(iris, weights, message):
    X, y = iris
    with pytest.raises(ValueError, match=message):
        ConTreeClassifier(max_depth=2).fit(X, y, sample_weight=weights(len(y)))


@pytest.mark.parametrize(
    "weights, message",
    [
        (lambda n: np.ones(n - 1), "weights for"),
        (lambda n: np.r_[1.0, -1.0, np.ones(n - 2)], "row 1: weights must be finite"),
        (lambda n: np.r_[np.inf, np.ones(n - 1)], "row 0: weights must be finite"),
    ],
)
@pytest.mark.parametrize("anytime", [False, True])
def test_the_native_search_checks_the_weights_it_receives(
    iris, weights, message, anytime
):
    # Past the estimator's checks, the native search validates the weights
    # itself: an error naming them proves they reached the Rust dataset.
    X, y = iris
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.int64)
    native = RawConTree(max_depth=2)
    w = np.ascontiguousarray(weights(len(y)), dtype=np.float64)
    with pytest.raises(ValueError, match=message):
        if anytime:
            native.fit_anytime(X, y, None, w)
        else:
            native.fit(X, y, w)
