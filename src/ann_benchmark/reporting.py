"""Five-page assignment report with numbered sections and measurement-derived tables."""
import json
from xml.sax.saxutils import escape
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from .analysis import aggregate
from .plotting import LABELS, imbalance_groups


def final_point(rows, name, selected):
    if selected is None:
        return None
    points = aggregate([r for r in rows if r['dataset'] == name and r['split'] == 'final'
                        and not r['batch'] and r['key'] == selected['key']])
    return points[0] if points else None


def report(rows, summary, destination, root):
    prose = json.loads((root / 'docs' / 'report_content.json').read_text())
    mode, profile, env = summary['profile']['mode'], summary['profile'], summary['environment']
    ink, accent, muted = '#172b40', '#176d7a', '#526170'
    width = A4[0] - 84
    styles = {
        'title': ParagraphStyle('Title', fontName='Helvetica-Bold', fontSize=17, leading=21, textColor=colors.HexColor(ink), spaceAfter=9),
        'subtitle': ParagraphStyle('Subtitle', fontName='Helvetica', fontSize=10, leading=14, textColor=colors.HexColor(muted), spaceAfter=12),
        'section': ParagraphStyle('Section', fontName='Helvetica-Bold', fontSize=15, leading=19, textColor=colors.HexColor(ink), spaceAfter=9, keepWithNext=True),
        'sub': ParagraphStyle('Subsection', fontName='Helvetica-Bold', fontSize=10.5, leading=14, textColor=colors.HexColor(accent), spaceBefore=8, spaceAfter=5, keepWithNext=True),
        'body': ParagraphStyle('Body', fontName='Helvetica', fontSize=9.3, leading=12.6, spaceAfter=7, textColor=colors.HexColor(ink)),
        'note': ParagraphStyle('Note', fontName='Helvetica', fontSize=8, leading=10.5, textColor=colors.HexColor(muted), spaceAfter=7),
        'caption': ParagraphStyle('Caption', fontName='Helvetica', fontSize=8.2, leading=11, textColor=colors.HexColor(muted), spaceBefore=4, spaceAfter=9),
        'cell': ParagraphStyle('Cell', fontName='Helvetica', fontSize=8.3, leading=10.5, textColor=colors.HexColor(ink)),
        'header': ParagraphStyle('Header', fontName='Helvetica-Bold', fontSize=8, leading=10.3, textColor=colors.white),
    }
    story = []
    def text(value, style='body'):
        story.append(Paragraph(escape(str(value)), styles[style]))
    def section(value):
        text(value, 'section')
    def sub(value):
        text(value, 'sub')
    def table(data, fractions, caption):
        text(caption, 'caption')
        cells = [[Paragraph(escape(str(c)), styles['header' if i == 0 else 'cell']) for c in row]
                 for i, row in enumerate(data)]
        t = Table(cells, colWidths=[width * f / sum(fractions) for f in fractions], hAlign='LEFT', repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(ink)),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f1f5f7')]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 7), ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LINEBELOW', (0, -1), (-1, -1), .5, colors.HexColor('#bdc9d2'))]))
        story.extend([t, Spacer(1, 7)])
    def picture(name, caption):
        image = Image(str(destination.parent / 'results' / 'figures' / name))
        image_width = width * (0.90 if name.endswith('_tradeoff.png') else 1)
        image.drawHeight *= image_width / image.drawWidth
        image.drawWidth = image_width
        story.extend([image, Paragraph(escape(caption), styles['caption'])])
    def page():
        story.append(PageBreak())
    selections = {name: summary['datasets'][name]['selections'] for name in ('sift', 'glove')}
    points95 = {name: {kind: final_point(rows, name, s['targets']['0.95']) for kind, s in sels.items()}
                for name, sels in selections.items()}
    winners = {}
    exacts = {}
    for name in selections:
        candidates = [r for r in points95[name].values() if r and r['recall'] >= .95]
        winners[name] = max(candidates, key=lambda r: r['qps']) if candidates else None
        exacts[name] = aggregate([r for r in rows if r['dataset'] == name and r['kind'] == 'exact' and not r['batch']])[0]

    text('Benchmarking approximate\nnearest-neighbour search'.replace('\n', ' '), 'title')
    text(f'CS4.406 · Information Retrieval & Extraction\nAssignment 3 · Roll number 2024115002 · {mode.upper()} results'.replace('\n', ' | '), 'subtitle')
    if mode != 'full':
        text('QUICK VALIDATION: subset results verify reproduction; they are not full-data assignment measurements.', 'sub')
    text(f"Measurement fingerprint: {summary['fingerprint'][:16]}. Protocol and machine details: page 5.", 'note')
    section('Q1 · Which index is fastest at recall 0.95?')
    for name in selections:
        w = winners[name]
        text(f"{name.upper()}: {LABELS[w['kind']]} reaches recall {w['recall']:.4f} at {w['qps']:,.1f} QPS among tuning-selected target settings."
             if w else f'{name.upper()}: no tuning-selected setting reaches final recall 0.95.')
    if all(winners.values()) and all(w['kind'] == 'hnsw' for w in winners.values()):
        text(f"HNSW wins on both datasets. Graph navigation avoids most vector scans, whereas IVF-Flat scans the selected lists. "
             f"HNSW requires efSearch {winners['sift']['effort']} on SIFT and {winners['glove']['effort']} on GloVe; the larger exploration budget helps explain the latter's lower QPS. "
             'Geometry and memory-access effects were not separately instrumented.')

    text('Parameters are selected on tuning queries before any held-out ANN evaluation. Figures show the measured final frontiers of those frozen configurations; faint points are other evaluated settings. Lines connect measurements and do not imply interpolation.', 'note')
    picture('sift_tradeoff.png', 'Figure 1. SIFT recall–throughput trade-off. The dotted horizontal line is exact single-query throughput; the star locates exact recall 1.0. The vertical guide marks recall 0.95.')
    picture('glove_tradeoff.png', 'Figure 2. GloVe recall–throughput trade-off, with identical series styles. Throughput is logarithmic. Hollow, differently shaped markers and distinct line patterns keep close curves identifiable.')
    page()
    section('Q2 · Build time, memory and the PQ trade-off')
    targets = [['Dataset / index', 'Recall at ≥0.90', 'QPS', 'Recall at ≥0.95', 'QPS']]
    costs = [['Dataset / index', 'M or nlist / effort', 'Build (s)', 'Size (MiB)', 'Bytes/vector']]
    for name, sels in selections.items():
        for kind, selected in sels.items():
            targetrow = [f'{name.upper()} / {LABELS[kind]}']
            for target in ('0.9', '0.95'):
                r = final_point(rows, name, selected['targets'][target])
                targetrow.extend([f"{r['recall']:.4f}" + (' *' if r['recall'] < float(target) else '') if r else 'Unreached', f"{r['qps']:,.1f}" if r else '—'])
            targets.append(targetrow)
            r = points95[name][kind]
            cfg = json.loads(r['config']) if r else {}
            costs.append([f'{name.upper()} / {LABELS[kind]}', f"{cfg.get('M', cfg.get('nlist'))} / {r['effort']}" if r else '—',
                          f"{r['build_s']:.2f}" if r else '—', f"{r['index_bytes']/2**20:.2f}" if r else '—', f"{r['bytes_per_vector']:.2f}" if r else '—'])
    table(targets, [1.65, 1.2, .85, 1.2, .85], 'Table 1. Fastest tuning-selected settings meeting each target; recall and QPS are held-out measurements. Unreached means no tuning setting met the target; * marks a final target miss.')
    table(costs, [1.65, 1.2, .85, 1, 1], 'Table 2. Cost of the selected recall-0.95 setting. Effort is efSearch for HNSW or nprobe for IVF. Missing entries indicate an unreachable target.')
    sub('What PQ saves and gives up')
    text(prose['cost'])
    for name, sels in selections.items():
        pq = final_point(rows, name, sels['ivf_pq']['fallback'])
        flat = final_point(rows, name, sels['ivf_flat']['targets']['0.95'] or sels['ivf_flat']['fallback'])
        text(f"{name.upper()}: highest-tuning-recall PQ builds in {pq['build_s']:.1f} s, uses {pq['bytes_per_vector']:.1f} bytes/vector and reaches final recall {pq['recall']:.4f}. "
             f"That is {100*(1-pq['index_bytes']/flat['index_bytes']):.1f}% smaller than the selected IVF-Flat index, whose recall is {flat['recall']:.4f}. "
             'The storage comparison is therefore not at equal recall.')
    sub('Exact baseline and batching')
    baseline = [['Dataset', 'Single QPS', 'Batch QPS', 'Batch gain', 'Stored agreement']]
    for name in selections:
        single = exacts[name]['qps']
        batch = np.median([r['qps'] for r in rows if r['dataset'] == name and r['kind'] == 'exact' and r['batch']])
        agreement = summary['datasets'][name]['stored_agreement']
        baseline.append([name.upper(), f'{single:.1f}', f'{batch:.1f}', f'{batch/single:.2f}×', f'{agreement:.6f}' if agreement is not None else 'N/A: subset'])
    table(baseline, [1, 1, 1, 1, 1.4], 'Table 3. Exact FAISS L2 baseline; batch search sends the entire evaluation split in one call.')
    text(prose['batch'])
    page()
    section('Q3 · What the experiments show')
    sub('Part 3: GloVe query difficulty')
    sub('Registered hypothesis and experimental design')
    text(prose['difficulty_hypothesis'])
    diff = summary['difficulty']
    text('Relative contrast = mean Euclidean distance / nearest-neighbour distance − 1. The mean uses a fixed seeded sample of 4,096 database vectors; the nearest distance is exact. Tuning quartiles define four bins, then remain fixed for final queries. A zero nearest distance raises an error.')
    text('Tuning boundaries: ' + ', '.join(f'{b:.4f}' for b in diff['boundaries']) + '. Each index uses its frozen tuning recall-0.95 setting; if unavailable, its highest-recall tuning setting is used.', 'note')
    picture('query_difficulty.png', 'Figure 3. Held-out recall by difficulty. Panel (a) preserves the full recall scale; panel (b) expands the HNSW/IVF-Flat range so both lines and their differences remain visible. No data or x positions are displaced.')
    bintable = [['Final bin', 'Queries', 'HNSW recall', 'IVF-Flat recall', 'IVF-PQ recall']]
    for i in range(4):
        bintable.append([f'{i+1}'+(' · hardest' if i==0 else ' · easiest' if i==3 else ''), diff['counts'][i],
                         *['—' if diff['recalls'][k][i] is None else f"{diff['recalls'][k][i]:.4f}" for k in ('hnsw','ivf_flat','ivf_pq')]])
    table(bintable, [1.1,.7,1.1,1.2,1.1], 'Table 4. Final bin counts and recalls. Unequal counts follow from applying tuning boundaries to held-out queries.')
    sub('Outcome and implications for headline recall')
    directional = [LABELS[k] for k,v in diff['recalls'].items() if v[0] is not None and v[-1] is not None and v[0]<v[-1]]
    support = ('The results support the registered direction for all three indexes. ' if len(directional) == len(diff['recalls']) else 'The registered direction is not supported by every index. ')
    text(support + 'Lower recall in the hardest than the easiest bin is observed for ' + (', '.join(directional) if directional else 'none of the indexes') + '. ' + prose['difficulty_interpretation'])
    fallback = [LABELS[k] for k,v in diff['fallback'].items() if v]
    if fallback:
        text('Highest-recall tuning fallback used for ' + ', '.join(fallback) + '; this is not a recall-0.95 configuration.', 'note')
    page()
    section('Q3 · Experiments and implications (continued)')
    sub('Part 4: Controlled cluster imbalance')
    sub('Registered hypothesis and one-factor design')
    text(prose['imbalance_hypothesis'])
    text(f"Generate {profile['synthetic_n']:,} vectors in 32 dimensions from 32 Gaussian clusters (centroid standard deviation 1, within-cluster standard deviation 0.5). "
         f"Only the dominant cluster's occupancy weight changes: 1 is the control; 4, 16 and 64 are interventions. Centroids, spread and balanced query distribution stay fixed. "
         f"There are separate {profile['synthetic_queries']:,}-query tuning and final sets. Seed 2026 and coupled per-cluster streams make the data reproducible.")
    effort = summary['imbalance']['1']['frozen']
    text(f"Rebuild HNSW (M=16, efConstruction=200) and IVF-Flat (nlist=256) for every condition; recompute exact truth. "
         f"Control tuning selects efSearch={effort['hnsw']['effort']} and nprobe={effort['ivf_flat']['effort']}, frozen thereafter. "
         'Control target status: ' + '; '.join(f"{LABELS[k]} {'met 0.95' if v['target_reached'] else 'unmet; best-recall fallback'}" for k,v in effort.items()) + '.', 'note')
    picture('cluster_imbalance.png', 'Figure 4. One experiment, three complementary views: (a) balanced-query overall recall with expanded y scale; (b) exploratory dominant-cluster recall on the full scale; (c) median QPS with observed timing min–max bars, not confidence intervals. Occupancy ratios are categorical conditions.')
    group, counts = imbalance_groups(rows, summary)
    synthtable = [['Ratio', 'Dominant vectors', 'HNSW overall / dominant', 'IVF-Flat overall / dominant']]
    endpoints = {}
    for ratio in (1,4,16,64):
        values=[]
        for kind in ('hnsw','ivf_flat'):
            r=aggregate([r for r in rows if r['dataset']==f'clusters-{ratio}' and r['split']=='final' and r['kind']==kind])[0]
            endpoints[kind,ratio]=r
            values.append(f"{r['recall']:.4f} / {group[kind][ratio]['dominant']:.4f}")
        synthtable.append([ratio, f"{summary['imbalance'][str(ratio)]['counts'][0]:,}", *values])
    table(synthtable, [.5,1.05,1.65,1.75], 'Table 5. Occupancy and subgroup recall; subgroup scores reuse the original recorded per-query results.')
    sub('Outcome, mechanism and limits')
    changes={k:endpoints[k,1]['recall']-endpoints[k,64]['recall'] for k in ('hnsw','ivf_flat')}
    text('The preregistered aggregate comparison ' + ('supports' if changes['ivf_flat']>changes['hnsw'] else 'does not support') + ' greater IVF-Flat degradation. ' +
         '; '.join(f"{LABELS[k]} overall recall changes by {-changes[k]:+.4f}; QPS is {endpoints[k,64]['qps']/endpoints[k,1]['qps']:.3f}× control" for k in changes) + '.')
    text(f"Exploratory subgroup analysis during review uses {counts['dominant']} dominant-cluster and {counts['other']} other-cluster queries. "
         + prose['imbalance_interpretation'])
    text(prose['imbalance_limits'], 'note')

    page()
    section('Q4 · 150K or 10M vectors: which index?')
    text('Decision constraints: 100 ms per query and 16 GB RAM. Estimates below apply the measured single-query exact timings and serialized bytes per vector to the requested scales; they are not additional benchmark runs.', 'note')
    deployment = [['Dataset', '150K exact ms / GB', '10M exact ms / GB', '10M ANN candidate']]
    for name, exact in exacts.items():
        vals = [f"{1000/exact['qps']*n/exact['vector_count']:.1f} / {exact['bytes_per_vector']*n/1e9:.2f}" for n in (150000, 10000000)]
        w = winners[name]
        if w:
            cfg = json.loads(w['config'])
            setting = f"M={cfg['M']}, ef={w['effort']}" if w['kind']=='hnsw' else f"nlist={cfg['nlist']}, nprobe={w['effort']}"
            choice = f"{LABELS[w['kind']]}: {setting}; ~{w['bytes_per_vector']*1e7/1e9:.2f} GB"
        else:
            choice = 'No measured recall-0.95 candidate'
        deployment.append([name.upper(), *vals, choice])
    table(deployment, [.75, 1.2, 1.2, 2.05], 'Table 6. Extrapolations from measured single-query exact cost and serialized bytes/vector; GB means one billion bytes.')
    text(prose['deployment'])

    section('Q5 · Two ways this benchmark could mislead')
    text(prose['workload_limit'])
    text(prose['machine_limit'])

    sub('Measurement protocol supporting Q1–Q5')
    sub('Data, splits and correctness')
    text(f"SIFT contains {summary['datasets']['sift']['metadata']['indexed']:,} indexed 128D vectors; GloVe contains "
         f"{summary['datasets']['glove']['metadata']['indexed']:,} indexed 100D vectors. Both use Euclidean distance; GloVe database and query vectors are normalized. "
         f"The first {profile['queries']:,} queries from positions 0–4999 tune parameters; {profile['queries']:,} queries from positions 5000–9999 provide held-out results. "
         'Quick mode restricts database and query counts and recomputes exact neighbours.')
    text(prose['method'])
    sub('Single-thread timing and search settings')
    text(f"FAISS and BLAS/OpenMP use one thread. Every search condition has {profile['repeats']} measured repetitions after warm-up; tables report median QPS. "
         + prose['timing'])
    table([
        ['Index', 'Build settings', 'Search sweep'],
        ['HNSW', f"M = {', '.join(map(str, profile['hnsw_m']))}; efConstruction = 200", ', '.join(map(str, profile['ef']))],
        ['IVF-Flat / IVF-PQ', f"nlist = {', '.join(map(str, profile['nlist']))}", ', '.join(map(str, profile['nprobe'])) + '; plus nlist, capped and deduplicated'],
    ], [1.15, 1.6, 2.5], 'Protocol. Seed 2026; IVF uses a seeded training sample of at most 200,000 vectors. PQ uses 8-bit codes: 16 sub-vectors (SIFT), 20 (GloVe).')
    memory_gib = int(env['memory'].splitlines()[0].split()[1]) / 1024**2
    text(f"Machine: {env['cpu']}; {env['logical_cpus']} logical CPUs, {memory_gib:.2f} GiB RAM. Python {env['python']}. "
         + '; '.join(f'{k} {v}' for k,v in env['versions'].items()) + '.', 'note')
    text(f"Provenance: hypotheses {env['hypothesis_commit'][:12]}; measured source {env['source_commit'][:12]}; fingerprint {summary['fingerprint'][:16]}. "
         'Complete grids, environment and raw repetitions are supplied in code/ and results/results.csv.', 'note')

    destination.parent.mkdir(parents=True, exist_ok=True)
    def furniture(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#c7d2dc'))
        canvas.setLineWidth(.5)
        canvas.line(42, A4[1]-27, A4[0]-42, A4[1]-27)
        canvas.setFont('Helvetica',7.2)
        canvas.setFillColor(colors.HexColor(muted))
        canvas.drawString(42, A4[1]-20, 'INFORMATION RETRIEVAL & EXTRACTION  /  ASSIGNMENT 3')
        canvas.drawRightString(A4[0]-42, A4[1]-20, mode.upper())
        canvas.line(42, 35, A4[0]-42,35)
        canvas.drawString(42,23,'2024115002  ·  ANN benchmarking')
        canvas.drawRightString(A4[0]-42,23,f'{doc.page} / 5')
        canvas.restoreState()
    SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=42, rightMargin=42,
                      topMargin=42, bottomMargin=46, title='Assignment 3 — Benchmarking Approximate Nearest Neighbour Search',
                      author='2024115002').build(story,onFirstPage=furniture,onLaterPages=furniture)
    from pypdf import PdfReader
    if len(PdfReader(destination).pages)>5:
        raise RuntimeError('Report exceeds five pages; revise layout before submission')
