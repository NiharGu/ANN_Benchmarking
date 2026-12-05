"""Verify exploratory labels against the unchanged seeded generator contract."""
import json
import numpy as np
import pytest
from ann_benchmark.experiments import generate_clusters
from ann_benchmark.plotting import imbalance_groups


def test_group_labels_match_generated_final_queries():
    seed, count = 2026, 1000
    labels = np.arange(count) % 32
    rng = np.random.default_rng(seed + 3)
    rng.shuffle(labels)
    centers = np.random.default_rng(seed).normal(0, 1, (32, 32)).astype('float32')
    expected = centers[labels] + rng.normal(0, .5, (count, 32)).astype('float32')
    _, _, final, _ = generate_clusters(n=1000, queries=count, seed=seed)
    np.testing.assert_array_equal(final, expected)
    scores = np.where(labels == 0, .4, 1.)
    rows = [dict(dataset=f'clusters-{r}', kind=k, split='final', scores_json=json.dumps(scores.tolist()))
            for r in (1,4,16,64) for k in ('hnsw','ivf_flat') for _ in range(2)]
    summary = {'profile': {'seed': seed, 'synthetic_queries': count}}
    groups, counts = imbalance_groups(rows, summary)
    assert counts == {'dominant': 32, 'other': 968}
    assert groups['ivf_flat'][64]['dominant'] == pytest.approx(.4)
    assert groups['hnsw'][1]['other'] == 1.
    rows[0]['scores_json'] = '[1]'
    with pytest.raises(ValueError, match='Incomplete'):
        imbalance_groups(rows, summary)
