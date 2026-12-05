"""Small adapter for the four FAISS index types; one index lives at a time."""
from time import perf_counter
import faiss
import numpy as np


def set_threads():
    faiss.omp_set_num_threads(1)


class Index:
    def __init__(self, kind, dimension, config, seed=2026):
        set_threads()
        self.kind, self.config = kind, dict(config)
        self.seed = seed
        if kind == "exact":
            self.raw = faiss.IndexFlatL2(dimension)
        elif kind == "hnsw":
            self.raw = faiss.IndexHNSWFlat(dimension, config["M"])
            self.raw.hnsw.efConstruction = config.get("efConstruction", 200)
            self.raw.hnsw.rng = faiss.RandomGenerator(seed)
        elif kind in ("ivf_flat", "ivf_pq"):
            quantizer = faiss.IndexFlatL2(dimension)
            if kind == "ivf_flat":
                self.raw = faiss.IndexIVFFlat(quantizer, dimension, config["nlist"])
            else:
                if dimension % config["m"]:
                    raise ValueError("PQ sub-vector count must divide dimension")
                self.raw = faiss.IndexIVFPQ(quantizer, dimension, config["nlist"], config["m"], 8)
                self.raw.pq.cp.seed = seed
            self.raw.cp.seed = seed
        else:
            raise ValueError(f"Unknown index kind: {kind}")

    def build(self, base, training_limit=200000):
        start = perf_counter()
        if not self.raw.is_trained:
            ids = np.random.default_rng(self.seed).choice(len(base), min(training_limit, len(base)), replace=False)
            self.raw.train(np.ascontiguousarray(base[ids]))
        for i in range(0, len(base), 16384):
            self.raw.add(base[i:i + 16384])
        self.build_s = perf_counter() - start
        return self

    def set_search(self, value):
        if value < 1:
            raise ValueError("Search effort must be positive")
        if self.kind == "hnsw":
            self.raw.hnsw.efSearch = value
        elif self.kind.startswith("ivf"):
            if value > self.config["nlist"]:
                raise ValueError("nprobe exceeds nlist")
            self.raw.nprobe = value

    def search(self, queries, k):
        return self.raw.search(queries, k)

    def size(self):
        return int(faiss.serialize_index(self.raw).nbytes)

    def close(self):
        self.raw = None
