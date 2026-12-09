"""Every split selection reaches the same optimum, with or without the Gini
ordering. The Rust tests check this against a brute force; this checks the
estimator's options reach the search."""

import numpy as np
import pytest
from sklearn.datasets import load_iris

from pytrees import ConTreeClassifier


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True)


@pytest.mark.parametrize("depth, fast_d2", [(3, True), (2, False)])
@pytest.mark.parametrize("sort_by_heuristic", [False, True])
@pytest.mark.parametrize("split_selection", ["mid", "first", "random"])
def test_every_selection_finds_the_optimum(
    iris, depth, fast_d2, sort_by_heuristic, split_selection
):
    X, y = iris
    clf = ConTreeClassifier(
        max_depth=depth,
        fast_d2=fast_d2,
        split_selection=split_selection,
        sort_by_heuristic=sort_by_heuristic,
        random_state=0,
    ).fit(X, y)
    optimum = ConTreeClassifier(max_depth=depth).fit(X, y).train_error_
    assert clf.status_ == "optimal"
    assert clf.train_error_ == optimum
    assert clf.train_error_ == float((clf.predict(X) != y).sum())
