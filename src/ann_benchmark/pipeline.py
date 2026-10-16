"""Sequential, resumable orchestration. Final queries never choose settings."""
import gc
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from .analysis import select
from .data import FILES, load_dataset
from .experiments import difficulty_bins, generate_clusters, relative_contrast
from .ground_truth import exact_truth
from .indexes import Index
from .metrics import recall_per_query
from .provenance import environment, fingerprint, check_memory
from .results import atomic_json, write_csv
from .timing import measure_search


def config_key(kind, config, effort):
    return f"{kind}:{json.dumps(config, sort_keys=True)}:{effort}"


def build_configs(profile, name):
    for m in profile["hnsw_m"]:
        yield "hnsw", {"M": m, "efConstruction": 200}
    for kind in ("ivf_flat", "ivf_pq"):
        for nlist in profile["nlist"]:
            cfg = {"nlist": nlist}
            if kind == "ivf_pq":
                cfg["m"] = 16 if name == "sift" else 20
            yield kind, cfg


def efforts(profile, kind, config):
    if kind == "hnsw":
        return profile["ef"]
    return sorted(set(min(p, config["nlist"]) for p in profile["nprobe"] + [config["nlist"]]))


class Runner:
    def __init__(self, root, data_dir, output, profile, force=False):
        self.root, self.output, self.profile = root, output, profile
        self.data_dir = data_dir
        self.env = environment(root)
        self.fingerprint = fingerprint(root, profile, [data_dir / n for n in FILES.values()], self.env)
        self.cache = root / ".cache" / profile["mode"] / self.fingerprint
        self.cache.mkdir(parents=True, exist_ok=True)
        self.force = force
        self.rows = []
        self.summary = {"environment": self.env, "fingerprint": self.fingerprint,
                        "profile": profile, "datasets": {}, "difficulty": {}, "imbalance": {}}

    def stage(self, name, callback):
        path = self.cache / f"{name}.json"
        if path.exists() and not self.force:
            print(f"Resume {name}", flush=True)
            return json.loads(path.read_text())
        print(f"Run {name}", flush=True)
        result = callback()
        atomic_json(path, result)
        return result

    def measure(self, index, base, queries, truth, dataset, experiment, split, effort=0, batch=False):
        index.set_search(effort) if effort else None
        timings, ids = measure_search(index, queries, self.profile["repeats"], batch=batch)
        scores = recall_per_query(base, queries, ids, truth)
        size = index.size()
        cfg = json.dumps(index.config, sort_keys=True)
        key = config_key(index.kind, index.config, effort)
        rows = [dict(experiment=experiment, dataset=dataset, split=split, kind=index.kind,
                     config=cfg, effort=effort, key=key, batch=batch, **timing,
                     recall=float(scores.mean()), build_s=index.build_s, index_bytes=size,
                     bytes_per_vector=size / len(base), vector_count=len(base), dimension=base.shape[1],
                     mode=self.profile["mode"], seed=self.profile["seed"], threads=1,
                     scores_json=json.dumps(scores.tolist()), bins_json="", boundaries_json="",
                     hypothesis_commit=self.env["hypothesis_commit"], source_commit=self.env["source_commit"],
                     fingerprint=self.fingerprint) for timing in timings]
        return {"rows": rows, "scores": scores.tolist()}

    def standard(self, name):
        p = self.profile
        import h5py
        with h5py.File(self.data_dir / FILES[name], "r") as f:
            n, d = f["train"].shape
            check_memory(min(n, p["limit"] or n) * d * 4 * 4 + 256 * 2**20)
        data = load_dataset(self.data_dir / FILES[name], name, p["limit"], p["queries"])
        exact = Index("exact", data.base.shape[1], {}, p["seed"]).build(data.base)
        # Ground truth is cheap relative to a full sweep and never serialized as an index.
        print(f"Exact references: {name}", flush=True)
        truth_path = self.cache / f"{name}-truth.npz"
        from .ground_truth import Truth
        if truth_path.exists() and not self.force:
            with np.load(truth_path) as saved:
                tune_truth = Truth(saved["tune_ids"], saved["tune_ds"])
                final_truth = Truth(saved["final_ids"], saved["final_ds"])
        else:
            tune_truth = exact_truth(exact, data.base, data.tune)
            final_truth = exact_truth(exact, data.base, data.final)
            tmp = truth_path.with_suffix(".tmp.npz")
            np.savez(tmp, tune_ids=tune_truth.ids, tune_ds=tune_truth.distances,
                     final_ids=final_truth.ids, final_ds=final_truth.distances)
            tmp.replace(truth_path)
        ds_summary = {"metadata": data.metadata}
        if data.metadata["stored_truth_applicable"]:
            from .ground_truth import Truth
            refs = Truth(np.concatenate((tune_truth.ids, final_truth.ids)),
                         np.concatenate((tune_truth.distances, final_truth.distances)))
            agreement = recall_per_query(data.base, np.concatenate((data.tune, data.final)), data.stored, refs)
            ds_summary["stored_agreement"] = float(agreement.mean())
            ds_summary["stored_agreement_min"] = float(agreement.min())
            if not np.allclose(agreement, 1.0):
                raise RuntimeError(f"Stored ground truth disagrees for {name}: {agreement.mean()}")
        else:
            ds_summary["stored_agreement"] = None
        for batch in (False, True):
            result = self.stage(f"{name}-exact-{batch}", lambda batch=batch: self.measure(
                exact, data.base, data.final, final_truth, name, "standard", "final", batch=batch))
            if result["rows"][0]["recall"] != 1:
                raise RuntimeError("Exact search did not reach tie-aware recall 1")
            self.rows.extend(result["rows"])
        exact.close()
        del exact
        gc.collect()
        configs = list(build_configs(p, name))
        tuning = []
        # Freeze every selection before any ANN final query is searched.
        for pos, (kind, config) in enumerate(configs):
            def tune(kind=kind, config=config):
                index = Index(kind, data.base.shape[1], config, p["seed"]).build(data.base, p["training_limit"])
                rows = []
                for effort in efforts(p, kind, config):
                    rows.extend(self.measure(index, data.base, data.tune, tune_truth, name,
                                             "standard", "tune", effort)["rows"])
                index.close()
                return rows
            tuning.extend(self.stage(f"{name}-tune-{pos}", tune))
            gc.collect()
        self.rows.extend(tuning)
        selections = {kind: select([r for r in tuning if r["kind"] == kind])
                      for kind in ("hnsw", "ivf_flat", "ivf_pq")}
        atomic_json(self.cache / f"{name}-frozen.json", selections)
        ds_summary["selections"] = selections
        difficulty_scores = {}
        for pos, (kind, config) in enumerate(configs):
            chosen = [r for r in selections[kind]["curve"] if json.loads(r["config"]) == config]
            if not chosen:
                continue
            def final(kind=kind, config=config, chosen=chosen):
                index = Index(kind, data.base.shape[1], config, p["seed"]).build(data.base, p["training_limit"])
                output = {r["key"]: self.measure(index, data.base, data.final, final_truth, name,
                                                "standard", "final", r["effort"]) for r in chosen}
                index.close()
                return output
            results = self.stage(f"{name}-final-{pos}", final)
            for result in results.values():
                self.rows.extend(result["rows"])
            selected = selections[kind]["targets"]["0.95"] or selections[kind]["fallback"]
            if name == "glove" and selected["key"] in results:
                difficulty_scores[kind] = results[selected["key"]]["scores"]
            gc.collect()
        self.summary["datasets"][name] = ds_summary
        if name == "glove":
            tune_contrast = relative_contrast(data.base, data.tune, tune_truth, p["seed"])
            final_contrast = relative_contrast(data.base, data.final, final_truth, p["seed"])
            boundaries, bins = difficulty_bins(tune_contrast, final_contrast)
            for row in self.rows:
                if row["dataset"] == "glove" and row["split"] == "final":
                    row["bins_json"] = json.dumps(bins.tolist())
                    row["boundaries_json"] = json.dumps(boundaries.tolist())
            self.summary["difficulty"] = {
                "boundaries": boundaries.tolist(), "counts": [int(np.sum(bins == i)) for i in range(4)],
                "recalls": {kind: [float(np.mean(np.asarray(scores)[bins == i])) if np.any(bins == i) else None
                                   for i in range(4)] for kind, scores in difficulty_scores.items()},
                "fallback": {k: selections[k]["targets"]["0.95"] is None for k in selections}}
            atomic_json(self.cache / "difficulty-details.json", {
                "tune_contrast": tune_contrast.tolist(), "final_contrast": final_contrast.tolist(),
                "bins": bins.tolist(), "scores": difficulty_scores})
        del data
        gc.collect()

    def synthetic(self):
        p = self.profile
        frozen = {}
        for ratio in (1, 4, 16, 64):
            def run_condition(ratio=ratio):
                base, tune, final, counts = generate_clusters(p["synthetic_n"], p["synthetic_queries"], ratio, p["seed"])
                exact = Index("exact", 32, {}, p["seed"]).build(base)
                tune_truth = exact_truth(exact, base, tune) if ratio == 1 else None
                final_truth = exact_truth(exact, base, final)
                exact.close()
                rows, chosen = [], dict(frozen)
                for kind, config in (("hnsw", {"M": 16, "efConstruction": 200}), ("ivf_flat", {"nlist": 256})):
                    index = Index(kind, 32, config, p["seed"]).build(base, p["training_limit"])
                    if ratio == 1:
                        tuning = []
                        for effort in efforts(p, kind, config):
                            tuning.extend(self.measure(index, base, tune, tune_truth, f"clusters-{ratio}",
                                                       "imbalance", "tune", effort)["rows"])
                        selection = select(tuning)
                        target = selection["targets"]["0.95"]
                        selected = target or selection["fallback"]
                        chosen[kind] = {"effort": selected["effort"], "target_reached": target is not None}
                        rows.extend(tuning)
                    rows.extend(self.measure(index, base, final, final_truth, f"clusters-{ratio}",
                                             "imbalance", "final", chosen[kind]["effort"])["rows"])
                    index.close()
                    gc.collect()
                return {"rows": rows, "frozen": chosen, "counts": counts.tolist()}
            result = self.stage(f"synthetic-{ratio}", run_condition)
            if ratio == 1:
                frozen = result["frozen"]
            self.rows.extend(result["rows"])
            self.summary["imbalance"][str(ratio)] = {"counts": result["counts"], "frozen": result["frozen"]}

    def run(self):
        started = perf_counter()
        for name in FILES:
            self.standard(name)
        self.synthetic()
        self.summary["execution_seconds"] = perf_counter() - started
        self.output.mkdir(parents=True, exist_ok=True)
        write_csv(self.output / "results" / "results.csv", self.rows)
        atomic_json(self.cache / "summary.json", self.summary)
        atomic_json(self.root / "docs" / "records" / f"{self.profile['mode']}.json", self.summary)
        from .plotting import figures
        from .reporting import report
        figures(self.rows, self.summary, self.output / "results" / "figures")
        report(self.rows, self.summary, self.output / "report.pdf", self.root)
        print(f"Complete: {self.output}; {self.summary['execution_seconds']:.1f}s before rendering", flush=True)
