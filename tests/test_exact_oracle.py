"""Independent exhaustive NumPy oracle for exact references and tie-aware scores."""
import numpy as np
import pytest
from ann_benchmark.data import normalize
from ann_benchmark.ground_truth import exact_truth
from ann_benchmark.indexes import Index
from ann_benchmark.metrics import recall_per_query


@pytest.mark.parametrize('unit_vectors', [False, True])
def test_faiss_truth_and_recall_against_exhaustive_numpy(unit_vectors):
    rng = np.random.default_rng(55)
    base = rng.integers(1, 6, size=(257, 8)).astype('float32')
    base[:45] = base[0]  # More equivalent neighbours than the FAISS candidate window.
    queries = np.concatenate([base[:1], rng.integers(1, 6, size=(7, 8)).astype('float32')])
    if unit_vectors:
        base, queries = normalize(base), normalize(queries)
    index = Index('exact', 8, {}).build(base)
    truth = exact_truth(index, base, queries)
    # No FAISS distances or project distance helper used in the oracle.
    distances = ((queries.astype('float64')[:, None, :] - base.astype('float64')[None, :, :]) ** 2).sum(axis=2)
    oracle_distances = np.sort(distances, axis=1)[:, :10]
    np.testing.assert_allclose(truth.distances, oracle_distances, rtol=1e-10, atol=1e-12)
    retrieved = rng.integers(-1, len(base), size=(len(queries), 10))
    retrieved[0] = np.arange(35, 45)  # Alternative IDs all tied at zero distance.
    expected = []
    for ds, ids in zip(distances, retrieved):
        boundary = np.partition(ds, 9)[9]
        tolerance = 1e-8 + 1e-6 * abs(boundary)
        strict = set(np.flatnonzero(ds < boundary - tolerance))
        tied = set(np.flatnonzero(abs(ds - boundary) <= tolerance))
        found = set(ids) - {-1}
        expected.append((len(found & strict) + min(len(found & tied), 10 - len(strict))) / 10)
    np.testing.assert_allclose(recall_per_query(base, queries, retrieved, truth), expected)
    index.close()
