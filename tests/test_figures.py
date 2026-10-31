"""Render deliberately overlapping curves without moving their measured values."""
import json
import numpy as np
from matplotlib.figure import Figure
from ann_benchmark.plotting import figures


def test_overlapping_series_keep_values_and_distinct_visual_encodings(tmp_path, monkeypatch):
    rows = []
    def row(dataset, kind, recall, qps, effort=1, experiment='standard'):
        return dict(dataset=dataset, kind=kind, recall=recall, qps=qps, effort=effort,
                    config='{}', key=f'{kind}-{effort}', split='final', batch=False,
                    experiment=experiment, scores_json=json.dumps([recall]*32))
    for name in ('sift','glove'):
        for kind in ('hnsw','ivf_flat','ivf_pq'):
            # Identical coordinates intentionally reproduce the visibility problem.
            rows += [row(name,kind,.9,1000),row(name,kind,.99,500,2)]
        rows.append(row(name,'exact',1.,20))
    for ratio in (1,4,16,64):
        for kind in ('hnsw','ivf_flat'):
            for qps in (900,1000,1100):
                rows.append(row(f'clusters-{ratio}',kind,.98,qps,experiment='imbalance'))
    summary={'profile':{'mode':'quick','seed':2026,'synthetic_queries':32},
             'difficulty':{'recalls':{k:[.9,.95,.98,.99] for k in ('hnsw','ivf_flat','ivf_pq')}}}
    captured={}
    original=Figure.savefig
    def save(fig,path,**kwargs):
        captured[path.name]=fig
        return original(fig,path,**kwargs)
    monkeypatch.setattr(Figure,'savefig',save)
    figures(rows,summary,tmp_path)
    for name in ('sift','glove'):
        ax=captured[f'{name}_tradeoff.png'].axes[0]
        lines={line.get_label():line for line in ax.lines}
        expected={'HNSW','IVF-Flat','IVF-PQ','Exact reference'}
        assert expected <= lines.keys()
        encodings=set()
        for kind in ('HNSW','IVF-Flat','IVF-PQ'):
            line=lines[kind]
            np.testing.assert_allclose(line.get_xdata(),[.9,.99])
            np.testing.assert_allclose(line.get_ydata(),[1000,500])
            assert line.get_markerfacecolor()=='none'
            encodings.add((line.get_linestyle(),line.get_marker()))
        assert len(encodings)==3
        np.testing.assert_allclose(lines['Exact reference'].get_ydata(),[20,20])
        assert ax.get_ylim()[0] < 20 < ax.get_ylim()[1]
        assert ax.get_legend().get_bbox_to_anchor().y0 < ax.bbox.y0
    difficulty=captured['query_difficulty.png']
    assert len(difficulty.axes)==2
    assert difficulty.axes[0].get_ylim()[0]==0
    assert difficulty.axes[1].get_ylim()[0]>.8
    assert len(captured['cluster_imbalance.png'].axes)==3
