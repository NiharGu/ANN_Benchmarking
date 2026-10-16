import json
import faiss
import numpy as np
import pytest
from ann_benchmark.analysis import pareto, select
from ann_benchmark.data import normalize
from ann_benchmark.experiments import difficulty_bins, generate_clusters, relative_contrast
from ann_benchmark.ground_truth import Truth, exact_truth
from ann_benchmark.indexes import Index
from ann_benchmark.metrics import recall_per_query
from ann_benchmark.timing import measure_search


def test_normalization_and_invalid_vectors():
    x = np.asarray([[3, 4], [1, 0]], dtype="float32")
    np.testing.assert_allclose(np.linalg.norm(normalize(x), axis=1), 1)
    with pytest.raises(ValueError):
        normalize(np.zeros((1, 2), dtype="float32"))


@pytest.mark.parametrize("kind,cfg", [("exact", {}), ("hnsw", {"M": 8}),
                                     ("ivf_flat", {"nlist": 4}), ("ivf_pq", {"nlist": 4, "m": 2})])
def test_index_roundtrip_and_search(kind, cfg):
    base = np.random.default_rng(9).normal(size=(1024, 8)).astype("float32")
    q = base[:12].copy()
    index = Index(kind, 8, cfg).build(base)
    if kind != "exact":
        index.set_search(32 if kind == "hnsw" else 4)
    distances, ids = index.search(q, 10)
    assert np.all((ids >= 0) & (ids < len(base)))
    assert np.isfinite(distances).all()
    restored = faiss.deserialize_index(faiss.serialize_index(index.raw))
    np.testing.assert_array_equal(restored.search(q, 10)[1], ids)
    assert index.size() > 0 and index.build_s > 0
    if kind == "exact":
        truth = exact_truth(index, base, q)
        np.testing.assert_array_equal(recall_per_query(base, q, ids, truth), 1)


def test_controlled_timing():
    class Fake:
        def search(self, q, k):
            return np.zeros((len(q), k)), np.zeros((len(q), k), dtype=int)
    for batch in (False, True):
        clock = iter([10, 12, 20, 24])
        rows, ids = measure_search(Fake(), np.zeros((10, 2)), repeats=2, batch=batch, clock=lambda: next(clock))
        assert [r["qps"] for r in rows] == [5, 2.5]
        assert ids.shape == (10, 10)


def test_selection_and_frontier():
    rows = [dict(kind="hnsw", config="{}", effort=i, key=str(i), recall=r, qps=q)
            for i, (r, q) in enumerate([(0.8, 100), (0.95, 50), (0.96, 20), (0.7, 30)])]
    chosen = select(rows)
    assert chosen["targets"]["0.95"]["effort"] == 1
    assert len(pareto(rows)) == 3
    assert select(rows[:1])["targets"]["0.95"] is None


def test_synthetic_control_and_determinism():
    a = generate_clusters(3200, 100, 1)
    b = generate_clusters(3200, 100, 1)
    c = generate_clusters(3200, 100, 64)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a[1], c[1])
    np.testing.assert_array_equal(a[2], c[2])
    assert a[3].sum() == c[3].sum() == 3200
    assert a[3][0] == 100 and c[3][0] > a[3][0]
    assert c[0].shape == (3200, 32)
    assert not np.array_equal(a[1], a[2])


def test_contrast_bins_and_degenerate_distance():
    base = np.asarray([[1.0], [3.0], [5.0]], dtype="float32")
    q = np.asarray([[0.0]], dtype="float32")
    truth = Truth(np.asarray([[0]]), np.asarray([[1.0]]))
    assert relative_contrast(base, q, truth)[0] == pytest.approx(2)
    two_queries = np.asarray([[0.0], [10.0]], dtype="float32")
    two_truth = Truth(np.asarray([[0], [2]]), np.asarray([[1.0], [25.0]]))
    contrast = relative_contrast(base, two_queries, two_truth)
    assert contrast[0] > contrast[1]
    np.testing.assert_array_equal(relative_contrast(base, q, truth, sample_size=2),
                                  relative_contrast(base, q, truth, sample_size=2))
    edges, bins = difficulty_bins(np.arange(8), np.asarray([-1, 2, 4, 7]))
    np.testing.assert_array_equal(bins, [0, 1, 2, 3])
    with pytest.raises(ValueError):
        relative_contrast(base, q, Truth(np.asarray([[0]]), np.asarray([[0.0]])))
