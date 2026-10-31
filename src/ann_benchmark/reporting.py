"""Five-page PDF assembled from measured records and reviewable prose sources."""
import json
from xml.sax.saxutils import escape
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from .analysis import aggregate
from .plotting import LABELS, imbalance_groups


def final_point(rows, name, selected):
    if selected is None:
        return None
    points = aggregate([r for r in rows if r["dataset"] == name and r["split"] == "final"
                        and not r["batch"] and r["key"] == selected["key"]])
    return points[0] if points else None


def report(rows, summary, destination, root):
    content = json.loads((root / "docs" / "report_content.json").read_text())
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12
    styles["Heading1"].fontSize = 16
    story = []
    mode = summary["profile"]["mode"]
    def para(text, style="BodyText"):
        story.append(Paragraph(escape(str(text)), styles[style]))
        story.append(Spacer(1, 5))
    def heading(text):
        para(text, "Heading1")
    def picture(name, height):
        story.append(Image(str(destination.parent / "results" / "figures" / name), width=7 * inch, height=height * inch))
    def table(data, widths=None):
        cells = [[Paragraph(escape(str(cell)), styles["BodyText"]) for cell in row] for row in data]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                              ("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        story.append(t)
        story.append(Spacer(1, 8))
    def page():
        story.append(PageBreak())
    heading(f"ANN Benchmarking — {mode.upper()}")
    if mode != "full":
        para("QUICK VALIDATION REPORT: subset measurements demonstrate reproduction. These are not the assignment's full-data final results.")
    env = summary["environment"]
    para(f"Machine: {env['cpu']}; {env['logical_cpus']} logical CPUs; "
         f"{env['memory'].splitlines()[0]}. Python {env['python']}. One FAISS/BLAS/OpenMP thread.")
    para("Versions: " + ", ".join(f"{k} {v}" for k, v in env["versions"].items()))
    para(f"Seed: {summary['profile']['seed']}. Hypotheses committed at {env['hypothesis_commit'][:12]}; "
         f"source {env['source_commit'][:12]}; fingerprint {summary['fingerprint'][:16]}.")
    para(content["method"])
    p = summary["profile"]
    para(f"Each search condition has {p['repeats']} repetitions. HNSW: M={p['hnsw_m']}, efConstruction=200, "
         f"efSearch={p['ef']}. IVF: nlist={p['nlist']}; nprobe={p['nprobe']} plus nlist, capped/deduplicated. "
         f"IVF training uses a seeded sample of at most {p['training_limit']:,} vectors. PQ: 8 bits, "
         "16 sub-vectors on SIFT and 20 on GloVe.")
    para("Tuning uses query positions 0-4999; final reporting uses positions 5000-9999. Quick mode takes the first 100 of each split and the first 100,000 database vectors, recomputing exact references. ANN settings are frozen using tuning recall and QPS before final searches.")
    data = [["Dataset", "Vectors", "Exact QPS single", "Exact QPS batch", "Stored agreement"]]
    for name in ("sift", "glove"):
        exact = [r for r in rows if r["dataset"] == name and r["kind"] == "exact"]
        single = np.median([r["qps"] for r in exact if not r["batch"]])
        batch = np.median([r["qps"] for r in exact if r["batch"]])
        metadata = summary["datasets"][name]
        agreement = metadata["stored_agreement"]
        data.append([name.upper(), metadata["metadata"]["indexed"], f"{single:.1f}", f"{batch:.1f}",
                     "N/A: subset" if agreement is None else f"{agreement:.6f}"])
    table(data, [65, 65, 100, 100, 150])
    para(content["timing"])
    para("Exact search is also checked for tie-aware recall 1.0. Supplied neighbour agreement is checked only when the full original database is indexed; supplied rankings are invalid for subsets.")
    page()
    heading("Measured recall / speed trade-offs")
    picture("sift_tradeoff.png", 2.8)
    picture("glove_tradeoff.png", 2.8)
    para("Faint points are evaluated configurations; lines show the nondominated measured final points among the configurations frozen on tuning data. Search speed uses single-query medians only. Dataset-dependent geometry and vector dimension can change traversal and scan efficiency.")
    winners = []
    winner_kinds = []
    winner_points = {}
    for name in ("sift", "glove"):
        candidates = [final_point(rows, name, s["targets"]["0.95"])
                      for s in summary["datasets"][name]["selections"].values()]
        candidates = [r for r in candidates if r and r["recall"] >= 0.95]
        if candidates:
            winner = max(candidates, key=lambda r: r["qps"])
            winner_points[name] = winner
            winner_kinds.append(winner["kind"])
            winners.append(f"{name.upper()}: {LABELS[winner['kind']]} at {winner['qps']:.1f} QPS")
        else:
            winners.append(f"{name.upper()}: no selected setting achieved final recall 0.95")
    para("Fastest at final recall 0.95 among tuning-selected target settings: " + "; ".join(winners) + ".")
    if len(winner_kinds) == 2:
        para("The fastest index " + ("is the same on both datasets." if winner_kinds[0] == winner_kinds[1]
                                     else "changes between datasets."))
    if len(winner_points) == 2 and all(point["kind"] == "hnsw" for point in winner_points.values()):
        para("HNSW navigates graph neighbours and can avoid scanning most vectors, whereas IVF-Flat scans its selected lists. "
             f"The selected HNSW efSearch is {winner_points['sift']['effort']} on SIFT and {winner_points['glove']['effort']} on GloVe; "
             "the greater exploration effort helps explain GloVe's lower throughput. Geometry and memory-access costs also matter, "
             "but their individual contributions were not instrumented.")
    page()
    heading("Target recall, build cost and memory")
    data = [["Dataset / index", "Target", "Final recall", "QPS", "Status"]]
    costs = [["Dataset / index", "M or nlist / effort", "Build s", "Index MiB", "Bytes / vector"]]
    for name in ("sift", "glove"):
        for kind, selection in summary["datasets"][name]["selections"].items():
            for target in ("0.9", "0.95"):
                point = final_point(rows, name, selection["targets"][target])
                data.append([f"{name} / {LABELS[kind]}", target, f"{point['recall']:.4f}" if point else "--",
                             f"{point['qps']:.1f}" if point else "--",
                             ("met" if point["recall"] >= float(target) else "unmet on final") if point else "unmet on tuning"])
            point = final_point(rows, name, selection["targets"]["0.95"])
            config = json.loads(point["config"]) if point else {}
            setting = f"{config.get('M', config.get('nlist'))} / {point['effort']}" if point else "--"
            costs.append([f"{name} / {LABELS[kind]}", setting, f"{point['build_s']:.2f}" if point else "--",
                          f"{point['index_bytes'] / 2**20:.2f}" if point else "--",
                          f"{point['bytes_per_vector']:.2f}" if point else "--"])
    table(data, [145, 45, 75, 70, 145])
    table(costs, [135, 105, 70, 80, 90])
    para(content["cost"])
    for name in ("sift", "glove"):
        selections = summary["datasets"][name]["selections"]
        pq = final_point(rows, name, selections["ivf_pq"]["fallback"])
        flat = final_point(rows, name, selections["ivf_flat"]["targets"]["0.95"] or selections["ivf_flat"]["fallback"])
        if pq and flat:
            para(f"{name.upper()}: at its highest tuning-recall setting, PQ builds in {pq['build_s']:.1f} s, stores {pq['bytes_per_vector']:.1f} bytes/vector "
                 f"and achieves final recall {pq['recall']:.4f}; the selected IVF-Flat comparison stores "
                 f"{flat['bytes_per_vector']:.1f} bytes/vector at recall {flat['recall']:.4f}. "
                 f"Storage reduction is {100 * (1 - pq['index_bytes'] / flat['index_bytes']):.1f}%; "
                 "the achieved recalls are shown to qualify this comparison.")
    para("Target rows use the fastest tuning setting reaching the target, then report that same setting's final numbers. Unmet targets are neither interpolated nor retuned. Cost rows describe the selected 0.95 setting; final recall status remains visible above. Exact baseline build and bytes are also recorded in results.csv.")
    page()
    heading("Part 3: Query difficulty and deployment choices")
    picture("query_difficulty.png", 2.5)
    diff = summary["difficulty"]
    para(content["difficulty"])
    para("Relative contrast = mean Euclidean distance / nearest-neighbour distance - 1. Tuning quartile boundaries: "
         + ", ".join(f"{x:.4f}" for x in diff["boundaries"]) + ".")
    para("Final bin counts (hardest to easiest): " + ", ".join(map(str, diff["counts"])) + ".")
    outcomes = []
    for kind, values in diff["recalls"].items():
        valid = [(i, x) for i, x in enumerate(values) if x is not None]
        relation = "consistent with" if len(valid) >= 2 and valid[0][1] < valid[-1][1] else "does not support"
        outcomes.append(f"{LABELS[kind]} {relation} the predicted hardest/easiest contrast"
                        + (" (highest-recall tuning fallback used)" if diff["fallback"][kind] else ""))
    para("; ".join(outcomes) + ". This directional comparison is descriptive, without a significance claim.")
    para("Hardest/easiest bin recall: " + "; ".join(
        f"{LABELS[k]} {v[0]:.4f}/{v[-1]:.4f}" for k, v in diff["recalls"].items()
        if v[0] is not None and v[-1] is not None) + ". Difficulty changes with the query mix; a high global recall can hide harder-query misses.")
    para("Deployment estimates below assume linear exact scan cost and serialized bytes/vector, a 100 ms/query budget and 16 GB RAM (16 billion bytes). They are extrapolations, particularly at 10M, and exclude service overhead, peak training RAM and concurrent queries.")
    for name in ("sift", "glove"):
        exact = aggregate([r for r in rows if r["dataset"] == name and r["kind"] == "exact" and not r["batch"]])[0]
        recommendations = []
        for size in (150000, 10000000):
            ms = 1000 / exact["qps"] * size / exact["vector_count"]
            ram = exact["bytes_per_vector"] * size / 1e9
            if ms <= 100 and ram < 16:
                choice = "exact is a candidate within these estimates"
            else:
                candidates = [final_point(rows, name, s["targets"]["0.95"])
                              for s in summary["datasets"][name]["selections"].values()]
                candidates = [r for r in candidates if r and r["recall"] >= 0.95
                              and r["bytes_per_vector"] * size < 16e9]
                if candidates:
                    chosen = max(candidates, key=lambda r: r["qps"])
                    choice = (f"trial {LABELS[chosen['kind']]} {chosen['config']}, search effort {chosen['effort']}; "
                              "retune and measure at this scale before deployment")
                else:
                    choice = "no measured ANN setting establishes a recall-0.95 solution; broaden/retune before choosing"
            recommendations.append(f"{size:,}: exact about {ms:.1f} ms and {ram:.2f} GB; {choice}")
        para(name.upper() + " — " + "; ".join(recommendations) + ".")
    page()
    heading("Part 4: Controlled cluster imbalance")
    picture("cluster_imbalance.png", 2.6)
    para(content["imbalance"])
    para("HNSW M=16, efConstruction=200; IVF-Flat nlist=256. Recall axis is zoomed; QPS bars show the "
         "observed minimum-to-maximum across timing repetitions, not confidence intervals. Dominant cluster counts at ratios 1/4/16/64: "
         + "/".join(str(summary["imbalance"][str(r)]["counts"][0]) for r in (1, 4, 16, 64)) + ".")
    para(f"Database count: {summary['profile']['synthetic_n']:,}; final queries: {summary['profile']['synthetic_queries']}. "
         "Dominant weights 1, 4, 16, 64 are compared against equal weights for every other cluster.")
    changes = {}
    for kind in ("hnsw", "ivf_flat"):
        points = {ratio: aggregate([r for r in rows if r["dataset"] == f"clusters-{ratio}" and r["kind"] == kind
                                    and r["split"] == "final"])[0] for ratio in (1, 64)}
        changes[kind] = points[1]["recall"] - points[64]["recall"]
        frozen = summary["imbalance"]["1"]["frozen"][kind]
        para(f"{LABELS[kind]}: frozen search effort {frozen['effort']}; control tuning target "
             f"{'met' if frozen['target_reached'] else 'unmet, best-recall fallback used'}. "
             f"Recall change control to ratio 64: {-changes[kind]:+.4f}; "
             f"QPS ratio: {points[64]['qps'] / points[1]['qps']:.3f}.")
    groups, group_counts = imbalance_groups(rows, summary)
    para("The preregistered aggregate comparison " +
         ("supports" if changes["ivf_flat"] > changes["hnsw"] else "does not support") +
         " greater IVF-Flat degradation. "
         f"Exploratory subgroup analysis added during review uses the same recorded queries: {group_counts['dominant']} "
         f"from the dominant cluster and {group_counts['other']} from other clusters. Dominant-cluster recall, control to ratio 64: "
         + "; ".join(f"{LABELS[k]} {groups[k][1]['dominant']:.4f} to {groups[k][64]['dominant']:.4f}" for k in ("hnsw", "ivf_flat"))
         + ". Dashed curves show this subgroup; solid curves show overall recall.")
    para("A much denser cluster can require more graph exploration or list probing at fixed effort. " +
         ("IVF-Flat's larger dominant-cluster loss is consistent with the proposed failure mechanism, but is exploratory: "
          if groups["ivf_flat"][1]["dominant"] - groups["ivf_flat"][64]["dominant"] >
             groups["hnsw"][1]["dominant"] - groups["hnsw"][64]["dominant"] else
          "Dominant-cluster results do not establish greater IVF-Flat degradation; this analysis is exploratory: ") +
         "centroid occupancy and graph trajectories were not instrumented. Balanced queries heavily weight the other 31 clusters, "
         f"masking the dominant-cluster failure in overall recall. Only {group_counts['dominant']} final queries represent that cluster; larger query samples, "
         "multiple seeds and larger imbalances were not tested.")
    para(content["limitations"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(40, 25, f"ANN Assignment 3 | {mode.upper()} | page {doc.page}")
    SimpleDocTemplate(str(destination), pagesize=(612, 792), leftMargin=40, rightMargin=40,
                      topMargin=35, bottomMargin=40).build(story, onFirstPage=footer, onLaterPages=footer)
    from pypdf import PdfReader
    pages = len(PdfReader(destination).pages)
    if pages > 5:
        raise RuntimeError(f"Report is {pages} pages; tighten prose/layout before submission")
