import h5py
import numpy as np
import pytest
from ann_benchmark.data import load_dataset


def fixture(path, dimension=128):
    with h5py.File(path, "w") as f:
        f.create_dataset("train", data=np.ones((20, dimension), dtype="float32"))
        queries = np.ones((10000, dimension), dtype="float32")
        queries[5000] *= 2
        f.create_dataset("test", data=queries)
        f.create_dataset("neighbors", data=np.tile(np.arange(10), (10000, 1)))
        f.create_dataset("distances", data=np.ones((10000, 10)))


def test_query_split_and_subset(tmp_path):
    path = tmp_path / "data.hdf5"
    fixture(path)
    data = load_dataset(path, "sift", limit=12, queries=2)
    assert data.base.shape == (12, 128)
    assert data.tune[0, 0] == 1 and data.final[0, 0] == 2
    assert not data.metadata["stored_truth_applicable"]


def test_reject_invalid_ground_truth(tmp_path):
    path = tmp_path / "data.hdf5"
    fixture(path)
    with h5py.File(path, "r+") as f:
        f["neighbors"][4, 0] = 900
    with pytest.raises(ValueError, match="Invalid stored"):
        load_dataset(path, "sift", queries=2)
