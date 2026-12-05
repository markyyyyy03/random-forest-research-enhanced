"""Attach auditable research evidence and export paper-ready charts and tables."""
from pathlib import Path
import base64
import csv
import html
import json
import re


def _embedded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')


def _prefix_ids(content, prefix):
    ids = re.findall(r'\bid="([^"]+)"', content)
    for value in sorted(set(ids), key=len, reverse=True):
        content = content.replace('id="' + value + '"', 'id="' + prefix + value + '"')
        content = content.replace('href="#' + value + '"', 'href="#' + prefix + value + '"')
        content = content.replace('aria-labelledby="' + value + '"', 'aria-labelledby="' + prefix + value + '"')
    return content


def attach_research_sections(document, results, metadata):
    from research_visuals import render_research_visuals
    from research_context import render_context
    from research_benchmark import render_benchmark_section
    benchmark = metadata.get('research_benchmarks')
    sections = [
        ('evidence', 'Research visuals', render_research_visuals(results)),
        ('benchmarks', 'Ablation and scalability', render_benchmark_section(benchmark) if benchmark else
         '<section><h2>Ablation and scalability</h2><p>Not run for this report. Run the separate research launcher to collect fresh paired measurements. Historical snapshots do not establish a controlled runtime comparison.</p></section>'),
        ('environment', 'Environment and limitations', render_context(metadata.get('research_environment') or {}, results, benchmark)),
    ]
    nav, panels, academic = [], [], []
    for key, label, content in sections:
        nav.append('<button type="button" data-panel="' + key + '"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 16h14M5 12V7M10 12V3M15 12V9"/></svg>' + label + '</button>\n ')
        panels.append('<section id="rf-panel-' + key + '" class="rf-panel rf-research" aria-label="' + label + '" hidden>' + _prefix_ids(content, 'dash-') + '</section>')
        academic.append('<div class="rf-research">' + _prefix_ids(content, 'paper-') + '</div>')
    replacements = [
        ('<button type="button" data-panel="method">', ''.join(nav) + '<button type="button" data-panel="method">'),
        ("method:'Method and interpretation'", "evidence:'Research visuals',benchmarks:'Ablation and scalability',environment:'Environment and limitations',method:'Method and interpretation'"),
        ('<section id="rf-panel-method"', ''.join(panels) + '<section id="rf-panel-method"'),
        ('</head>', '<style>.rf-research section{margin:0 0 22px;padding:22px;background:var(--rf-surface,#fff);color:var(--rf-ink,#183044);border:1px solid var(--rf-line,#dce4eb);border-radius:10px}.rf-research svg{max-width:100%;height:auto;background:white;color:#183044}.rf-research table{font-size:12px}.rf-research h2,.rf-research h3{line-height:1.35}.rf-research td,.rf-research th{overflow-wrap:anywhere}.rf-research pre{max-height:350px;overflow:auto}.rf-research details{margin:14px 0}@media print{.rf-research{font-family:"Times New Roman",serif}.rf-research section{break-before:auto}.rf-research svg{break-inside:avoid}.rf-research tr{break-inside:avoid}}</style></head>'),
    ]
    for old, new in replacements:
        if document.count(old) != 1:
            raise ValueError('Research report attachment marker missing or ambiguous: ' + old)
        document = document.replace(old, new, 1)
    marker = re.search(r'<section id="rf-optimization-academic">|<section id="rf-model-academic">|<section id="dataset-1">', document)
    if marker is None:
        raise ValueError('Research evidence requires the academic report')
    document = document[:marker.start()] + ''.join(academic) + document[marker.start():]
    return document


def _csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            clean = {}
            for key, value in row.items():
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, ensure_ascii=False, allow_nan=False)
                if isinstance(value, str) and re.match(r'^[\s]*[=+\-@]', value):
                    value = "'" + value
                clean[key] = value
            writer.writerow(clean)


def export_research_results(results, metadata, output_path, all_graphs=None):
    from research_visuals import render_research_visuals
    output_path = Path(output_path)
    folder = output_path.parent / (output_path.stem + '_evidence')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'research_results.json').write_text(json.dumps({'run_metadata': metadata, 'datasets': results}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (folder / 'run_environment.json').write_text(json.dumps(metadata.get('research_environment'), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    classes, counts, balance, preprocessing, roc, shap_rows = [], [], [], [], [], []
    diagnostics, categories, numeric_values, roc_classes, roc_points = [], [], [], [], []
    figures = folder / 'paper_figures'
    figures.mkdir(exist_ok=True)
    gallery = ['<!doctype html><meta charset="utf-8"><title>Paper figures</title><style>body{font:16px "Times New Roman";max-width:1100px;margin:24px auto}img{width:100%;height:auto}figure{break-inside:avoid}a{color:#204c91}</style><h1>Figures for the thesis</h1><p>Separate models and targets remain separate. Use the captions and simulation labels from the complete report. These exports contain the newly measured results.</p>']
    for i, result in enumerate(results, 1):
        identity = {'analysis': i, 'dataset': result['dataset'], 'target': result['target'], 'simulated_incident': result.get('incident_labels_simulated', False)}
        gallery.append('<h2>Analysis ' + str(i) + ': ' + html.escape(result['dataset'] + ' — ' + result['target']) + '</h2>')
        if result.get('incident_labels_simulated'):
            gallery.append('<p><strong>SIMULATED labels, software-testing evidence only.</strong></p>')
        for label, row in result.get('classification_report', {}).items():
            if isinstance(row, dict):
                classes.append(dict(identity, class_or_average=label, **row))
        for a, line in enumerate(result.get('confusion_matrix', [])):
            for p, value in enumerate(line):
                counts.append(dict(identity, actual=result['classes'][a], predicted=result['classes'][p], count=value))
        settings = result.get('smote_settings') or {}
        for label in result.get('classes', []):
            balance.append(dict(identity, class_label=label, usable_dataset=result.get('dataset_class_counts', {}).get(label, 0), original_training=settings.get('training_class_counts_before', {}).get(label, 0), resampled_training=settings.get('training_class_counts_after', {}).get(label, 0), unchanged_test=result.get('heldout_class_counts', {}).get(label, 0), sampler=settings.get('resampling_method')))
        audit = settings.get('preprocessing_visual_audit') or {}
        for feature in audit.get('feature_rows', []):
            preprocessing.append(dict(identity, **{k:v for k,v in feature.items()
                                                   if not isinstance(v, (dict,list))}))
            for code, label in feature.get('mapping', {}).items():
                categories.append(dict(identity, feature=feature['feature'], category=label,
                                       learned_code=code, training_count=feature.get('training_encoded_counts', {}).get(code, 0),
                                       test_count=feature.get('test_encoded_counts', {}).get(code, 0)))
            for population in ('training', 'test'):
                for stage in ('before', 'after'):
                    values = feature.get(population + '_' + stage)
                    if isinstance(values, dict):
                        numeric_values.append(dict(identity, feature=feature['feature'], population=population,
                                                   stage=stage, **values))
        visual = result.get('research_visuals') or {}
        for row in visual.get('classification_rows', []):
            diagnostics.append(dict(identity, **row))
        roc_data = visual.get('roc') or {}
        roc.append(dict(identity, **{k:v for k,v in roc_data.items() if k != 'curves'}))
        for curve in roc_data.get('curves', []):
            roc_classes.append(dict(identity, class_label=curve['class'], auc=curve.get('auc'),
                                    reason=curve.get('reason', '')))
            for fpr, tpr in zip(curve.get('fpr', []), curve.get('tpr', [])):
                roc_points.append(dict(identity, class_label=curve['class'], false_positive_rate=fpr,
                                       true_positive_rate=tpr))
        for row in result.get('shap_feature_importance', []):
            shap_rows.append(dict(identity, **row))
        rendered = render_research_visuals([result])
        for n, svg in enumerate(re.findall(r'<svg\b.*?</svg>', rendered, re.S), 1):
            if 'xmlns=' not in svg.split('>', 1)[0]:
                svg = svg.replace('<svg', '<svg xmlns="http://www.w3.org/2000/svg"', 1)
            name = f'analysis_{i:02d}_research_{n:02d}.svg'
            (figures / name).write_text(svg, encoding='utf-8')
            caption_match = re.search(r'aria-label="([^"]+)"', svg)
            caption = caption_match.group(1) if caption_match else 'Research figure ' + str(n)
            gallery.append('<figure><img src="' + name + '" alt="' + caption + '"><figcaption>Analysis ' + str(i) + ': ' + caption + '. See the complete report for interpretation.</figcaption></figure>')
        for n, graph in enumerate((all_graphs or [[] for _ in results])[i-1], 1):
            match = re.search(r'data:image/png;base64,([^"\s]+)', graph)
            if match:
                name = f'analysis_{i:02d}_shap_{n:02d}.png'
                (figures / name).write_bytes(base64.b64decode(match.group(1)))
                caption = re.search(r'<figcaption>(.*?)</figcaption>', graph, re.S)
                text = caption.group(1) if caption else 'SHAP explanation for this model'
                gallery.append('<figure><img src="' + name + '" alt="SHAP model explanation"><figcaption>' + text + '</figcaption></figure>')
    for name, rows in [('classification_reports.csv', classes), ('class_diagnostics.csv', diagnostics),
                       ('confusion_matrices.csv', counts), ('class_distributions.csv', balance),
                       ('preprocessing_audit.csv', preprocessing), ('category_encoding.csv', categories),
                       ('numeric_before_after.csv', numeric_values), ('roc_auc.csv', roc),
                       ('roc_auc_per_class.csv', roc_classes), ('roc_curve_points.csv', roc_points),
                       ('shap_importance.csv', shap_rows)]:
        _csv(folder / name, rows)
    (figures / 'INDEX.html').write_text('\n'.join(gallery), encoding='utf-8')
    return folder
