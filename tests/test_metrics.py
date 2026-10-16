import numpy as np
import pytest
from ann_benchmark.ground_truth import Truth
from ann_benchmark.metrics import recall_per_query


def score(base, retrieved, ref):
    base = np.asarray(base, dtype="float32").reshape(-1, 1)
    ids = np.asarray([ref])
    truth = Truth(ids, base[ids, 0].astype("float64") ** 2)
    return recall_per_query(base, np.zeros((1, 1), dtype="float32"), np.asarray([retrieved]), truth, len(ref))[0]


def test_perfect_disjoint_partial():
    assert score(range(1, 9), [0, 1, 2], [0, 1, 2]) == 1
    assert score(range(1, 9), [4, 5, 6], [0, 1, 2]) == 0
    assert score(range(1, 9), [0, 4, 5], [0, 1, 2]) == pytest.approx(1 / 3)


def test_alternative_boundary_ties_and_missing_strict():
    assert score([1, 2, 2, 2, 2], [0, 3, 4], [0, 1, 2]) == 1
    assert score([1, 2, 2, 2, 2], [1, 3, 4], [0, 1, 2]) == pytest.approx(2 / 3)


def test_duplicates_sentinels_out_of_range():
    assert score([1, 2, 3, 4], [0, 0, -1], [0, 1, 2]) == pytest.approx(1 / 3)
    assert score([1, 2, 3, 4], [0, 9, -1], [0, 1, 2]) == pytest.approx(1 / 3)


def test_near_boundary_is_not_a_tie():
    assert score([1, 2, 2.0001], [0, 2], [0, 1]) == 0.5


def test_numerical_boundary_tolerance():
    assert score([1, 2, 2.0000002], [0, 2], [0, 1]) == 1


def test_recall_at_ten_with_boundary_slots():
    # Eight strict neighbours and two available tie slots.
    base = list(range(1, 9)) + [9, 9, 9, 9, 20]
    assert score(base, list(range(8)) + [10, 11], list(range(10))) == 1
    assert score(base, list(range(7)) + [9, 10, 11], list(range(10))) == 0.9
