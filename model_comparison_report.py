"""Offline presentation of validated Random Forest model comparisons."""
import html
import json


def _escape(value):
    return html.escape(str(value if value is not None else ''), quote=True)


def _number(value, suffix='', scale=1, digits=1):
    import math
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 'N/A'
    return f'{value * scale:.{digits}f}{suffix}'


def _percent(value):
    return _number(value, '%', 100)


def _delta(value):
    text = _number(value, ' pp', digits=2)
    return '+' + text if text != 'N/A' and value > 0 else text


def _table(headers, rows, extra=''):
    return '<div class="rf-table-wrap"><table ' + extra + '><thead><tr>' + ''.join(
        '<th scope="col">' + _escape(label) + '</th>' for label in headers
    ) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(('<th scope="row">' if index == 0 else '<td>') + _escape(value)
                        + ('</th>' if index == 0 else '</td>')
                        for index, value in enumerate(row)) + '</tr>' for row in rows
    ) + '</tbody></table></div>'


def _friendly(row):
    name = row['dataset']
    if name == 'Data Privacy form.xlsx':
        name = 'Data Privacy'
    elif name == 'responses_english (1).xlsx':
        name = 'English survey'
    else:
        name = name.removesuffix('.xlsx').replace('synthetic_dataset_', 'Synthetic ')
    return name + (' · Incident classification' if row['task_kind'] == 'incident_detection'
                   else ' · Original outcome')


def _valid_score(value):
    import math
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and 0 <= value <= 1)


def _bar_graph(groups, title, chart_id, note):
    """Draw paired, labeled bars on the same complete 0–100% scale, offline."""
    sections, description = [], []
    for label, baseline, enhanced in groups:
        bars = []
        for model, value, series in [('RF + SHAP', baseline, 'baseline'),
                                     ('Main system', enhanced, 'enhanced')]:
            valid = _valid_score(value)
            score = _percent(value) if valid else 'N/A'
            fill = ('<span class="rf-model-bar-fill rf-model-bar-' + series
                    + '" data-score="' + _escape(value) + '" style="width:'
                    + f'{value * 100:.6f}%' + '"></span>') if valid else ''
            bars.append('<div class="rf-model-bar-row"><span class="rf-model-bar-series">'
                        + model + '</span><div class="rf-model-bar-track">' + fill
                        + '</div><strong class="rf-model-bar-value">' + score + '</strong></div>')
            description.append(label + ', ' + model + ': ' + score)
        sections.append('<div class="rf-model-bar-group"><div class="rf-model-bar-label">'
                        + _escape(label) + '</div>' + ''.join(bars) + '</div>')
    return ('<figure class="rf-model-bar-figure" role="img" aria-labelledby="'
            + chart_id + '-title ' + chart_id + '-description"><figcaption id="'
            + chart_id + '-title">' + _escape(title) + '</figcaption>'
            + '<span id="' + chart_id + '-description" class="rf-model-chart-sr">'
            + _escape('Scale: 0 to 100 percent. ' + '; '.join(description)) + '</span>'
            + '<div class="rf-model-bar-legend" aria-hidden="true"><span><i class="rf-model-bar-baseline"></i>RF + SHAP baseline</span>'
            + '<span><i class="rf-model-bar-enhanced"></i>Main system</span></div>'
            + '<div class="rf-model-bar-axis" aria-hidden="true"><span></span><div>'
            + ''.join('<span>' + str(value) + '%</span>' for value in (0, 25, 50, 75, 100))
            + '</div><span></span></div><div aria-hidden="true">' + ''.join(sections)
            + '</div><p class="rf-note">' + _escape(note) + '</p></figure>')


def _task_bar_graph(row, index):
    if row['status'] != 'matched':
        return ('<div class="rf-card rf-model-chart-unavailable"><h2>Performance bar graph</h2>'
                '<p>Comparable baseline scores are unavailable for this task.</p><p class="rf-note">'
                + _escape(row.get('reason')) + '</p></div>')
    before, after = row.get('baseline') or {}, row.get('enhanced') or {}
    fields = [('Accuracy', 'accuracy'), ('Macro precision', 'macro_precision'),
              ('Macro recall', 'macro_recall'), ('Macro F1', 'macro_f1')]
    return '<div class="rf-card">' + _bar_graph(
        [(label, before.get(key), after.get(key)) for label, key in fields],
        'Model performance comparison', f'rf-model-bars-{index}',
        'Main split · seed 42. Each pair uses the same test records and metric definition. '
        'Both models use the same 0–100% scale; missing values are marked N/A.') + '</div>'


def _score_table(row, repeated=False, resources=False):
    before, after = row.get('baseline') or {}, row.get('enhanced') or {}
    if resources:
        fields = [('Training time', 'fit_seconds', lambda v: _number(v, ' s', digits=3)),
                  ('Prediction batch time', 'prediction_batch_seconds', lambda v: _number(v, ' s', digits=6)),
                  ('Sampled training RSS', 'fit_sampled_peak_rss_mib', lambda v: _number(v, ' MiB', digits=2)),
                  ('Forest array storage', 'forest_arrays_mib', lambda v: _number(v, ' MiB', digits=3))]
    elif repeated:
        fields = [('Mean accuracy', 'five_split_accuracy_mean', _percent),
                  ('Accuracy standard deviation', 'five_split_accuracy_std', lambda v: _number(v, ' pp', 100, 2)),
                  ('Mean macro F1', 'five_split_macro_f1_mean', _percent),
                  ('Macro F1 standard deviation', 'five_split_macro_f1_std', lambda v: _number(v, ' pp', 100, 2))]
    else:
        fields = [('Accuracy', 'accuracy', _percent),
                  ('Macro precision', 'macro_precision', _percent),
                  ('Macro recall', 'macro_recall', _percent),
                  ('Macro F1', 'macro_f1', _percent),
                  ('Weighted precision', 'weighted_precision', _percent),
                  ('Weighted recall', 'weighted_recall', _percent),
                  ('Weighted F1', 'weighted_f1', _percent)]
        if row['task_kind'] == 'incident_detection':
            fields += [('Incident recall', 'detection_recall', _percent),
                       ('Incident precision', 'detection_precision', _percent),
                       ('Incident F1', 'detection_f1', _percent),
                       ('False-alarm rate', 'false_alarm_rate', _percent)]
    values = []
    for label, key, format_value in fields:
        values.append([label, format_value(before.get(key)), format_value(after.get(key))]
                      + ([] if resources else [_delta(row.get('deltas_pp', {}).get(key))
                                               if not key.endswith('_std') else '—']))
    return _table(['Metric', 'RF + SHAP', 'Enhanced RF'] + ([] if resources else ['Change']),
                  values, 'class="rf-model-metrics"')


def attach_model_comparison(document, comparison):
    """Add a dashboard page and printable table, preserving all existing results/plots."""
    if 'id="rf-panel-models"' in document:
        raise ValueError('Model comparison is already present')
    rows = comparison['rows']
    matched = sum(row['status'] == 'matched' for row in rows)
    source = comparison.get('source_report') or 'No baseline report supplied'
    sha = comparison.get('source_sha256') or 'N/A'
    baseline_protocol = comparison.get('baseline_protocol') or {}
    enhanced_protocol = comparison.get('enhanced_protocol') or {}
    optimized = enhanced_protocol.get('optimization_mode') == 'training_only_cv'
    settings = ('Baseline: ' + str(baseline_protocol.get('n_estimators', 'N/A'))
                + ' trees, depth ' + str(baseline_protocol.get('max_depth', 'N/A'))
                + '. Enhanced: ' + str(enhanced_protocol.get('n_estimators', 'N/A'))
                + ' trees, depth ' + str(enhanced_protocol.get('max_depth', 'N/A')) + '.')
    css = '''<style id="rf-model-styles">
.rf-model-counts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:22px}
.rf-model-count{padding:18px 22px;border:1px solid var(--rf-line);border-radius:11px;background:var(--rf-surface)}
.rf-model-count span{display:block;font-size:11px;color:var(--rf-muted)}.rf-model-count strong{display:block;font-size:27px;letter-spacing:-.8px;margin:8px 0 3px}.rf-model-count small{font-size:10px;color:var(--rf-muted)}
.rf-model-picker{display:flex;align-items:end;gap:14px;flex-wrap:wrap}.rf-model-picker label{flex:1 1 300px;display:grid;gap:8px;font-size:11px;color:var(--rf-muted);font-weight:600}.rf-model-picker button{min-height:38px}
.rf-model-task[hidden]{display:none!important}.rf-model-metrics th,.rf-model-metrics td{white-space:normal!important;overflow-wrap:anywhere}.rf-model-metrics th:first-child{width:34%}.rf-model-metrics td{font-variant-numeric:tabular-nums}
.rf-model-columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.rf-model-columns>.rf-card{min-width:0}.rf-model-columns h3{font-size:15px;margin:10px 0}.rf-model-columns p{overflow-wrap:anywhere}.rf-model-columns .rf-stat-list{margin-top:15px}
.rf-model-provenance{overflow-wrap:anywhere}.rf-model-provenance code{font-size:10px}.rf-model-task .rf-callout p{margin:5px 0 0}.rf-model-key{color:var(--rf-muted);font-size:10px;font-weight:650;letter-spacing:.07em;text-transform:uppercase}
.rf-model-bar-figure{margin:0;padding:0;min-width:0}.rf-model-bar-figure figcaption{font-size:16px;font-weight:650;color:var(--rf-ink);margin-bottom:12px}.rf-model-bar-legend{display:flex;gap:20px;flex-wrap:wrap;font-size:11px;color:var(--rf-muted);margin-bottom:20px}.rf-model-bar-legend span{display:inline-flex;align-items:center;gap:7px}.rf-model-bar-legend i{display:inline-block;width:11px;height:11px;border-radius:3px}.rf-model-bar-baseline{background:var(--rf-blue)}.rf-model-bar-enhanced{background:var(--rf-teal)}
.rf-model-bar-row,.rf-model-bar-axis{display:grid;grid-template-columns:100px minmax(0,1fr) 55px;gap:12px;align-items:center}.rf-model-bar-axis{font-size:10px;color:var(--rf-muted);margin-bottom:16px}.rf-model-bar-axis>div{display:flex;justify-content:space-between;gap:3px}.rf-model-bar-group{margin-bottom:20px}.rf-model-bar-label{font-size:12px;font-weight:650;margin-bottom:10px;color:var(--rf-ink);overflow-wrap:anywhere}.rf-model-bar-row+.rf-model-bar-row{margin-top:8px}.rf-model-bar-series{font-size:11px;color:var(--rf-muted)}.rf-model-bar-track{height:18px;position:relative;background-color:var(--rf-tint);background-image:linear-gradient(to right,var(--rf-line) 1px,transparent 1px);background-size:25% 100%;border-right:1px solid var(--rf-line);border-radius:3px}.rf-model-bar-fill{display:block;height:100%;border-radius:3px}.rf-model-bar-value{font-size:11px;font-weight:600;text-align:right;color:var(--rf-ink);font-variant-numeric:tabular-nums}.rf-model-chart-sr{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap;border:0}
@media(max-width:950px){.rf-model-columns{grid-template-columns:minmax(0,1fr)}}
@media(max-width:600px){.rf-model-counts{gap:9px}.rf-model-count{padding:13px}.rf-model-count strong{font-size:23px}.rf-model-count small{font-size:9px}.rf-model-picker button{flex:1 1 170px}.rf-model-metrics th,.rf-model-metrics td{padding:9px!important;font-size:10px!important}}
@media(max-width:600px){.rf-model-bar-row,.rf-model-bar-axis{grid-template-columns:72px minmax(0,1fr) 43px;gap:7px}.rf-model-bar-series,.rf-model-bar-value{font-size:10px}.rf-model-bar-axis{font-size:9px}.rf-model-bar-legend{font-size:10px;gap:12px}.rf-model-bar-figure figcaption{font-size:15px}}
@media print{.rf-model-bar-figure{--rf-ink:#111;--rf-muted:#444;--rf-blue:#356bb3;--rf-teal:#247f78;--rf-tint:#f2f4f7;--rf-line:#ccc;break-inside:avoid;print-color-adjust:exact;-webkit-print-color-adjust:exact}.rf-model-bar-figure figcaption,.rf-model-bar-label,.rf-model-bar-value{color:#111!important}.rf-model-bar-series,.rf-model-bar-legend,.rf-model-bar-axis{color:#444!important}}
</style>'''
    nav = ''' <button type="button" data-panel="models"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 4h5v12H3zM12 4h5v12h-5zM8 7h4M8 13h4"/></svg>Model comparison</button>
'''
    options = ''.join('<option value="' + str(i) + '">' + _escape(_friendly(row)) + '</option>'
                      for i, row in enumerate(rows))
    pages = []
    for index, row in enumerate(rows):
        verified = row['status'] == 'matched'
        before, after = row.get('baseline') or {}, row.get('enhanced') or {}
        badge = 'Verified main-split pair' if verified else 'Baseline unavailable' if row['status'] == 'unmatched' else 'Comparison unavailable'
        simulation = bool(after.get('incident_labels_simulated') or row.get('incident_labels_simulated'))
        notes = list(row.get('notes') or [])
        if row.get('audit_scope'):
            notes.insert(0, row['audit_scope'])
        pages.append('<div class="rf-model-task" data-model-task="' + str(index) + '"'
                     + (' hidden' if index else '') + '><div class="rf-callout'
                     + (' rf-callout-simulation' if simulation or not verified else '')
                     + '" role="status"><strong>' + _escape(badge) + '</strong><p>'
                     + _escape(row['reason']) + '</p>'
                     + ('<p>SIMULATED incident labels: software-test results only.</p>' if simulation else '')
                     + '</div><div class="rf-model-columns">')
        for label, title, values, description in [
            ('Baseline model', 'Random Forest + SHAP', before,
             ('Ordinal-coded inputs; no SMOTE. SHAP explains the fitted model.'
              if baseline_protocol.get('smote') is False else
              'Preprocessing and resampling follow the supplied baseline protocol.')),
            ('Main system', 'Training-selected Random Forest + SHAP' if optimized else 'Enhanced Random Forest + SMOTE + SHAP', after,
             'Training-only cleanup, selected balancing and sparse one-hot encoding.' if optimized else
             'Training-only cleanup, categorical-aware resampling and sparse one-hot encoding.')]:
            pages.append('<div class="rf-card"><span class="rf-model-key">' + label
                         + '</span><h3>' + title + '</h3><p>' + description
                         + '</p><div class="rf-stat-list">' + ''.join(
                             '<div><span>' + _escape(key) + '</span><strong>' + _escape(value)
                             + '</strong></div>' for key, value in [
                                 ('Accuracy', _percent(values.get('accuracy'))),
                                 ('Macro F1', _percent(values.get('macro_f1'))),
                                 ('Train / test rows', str(values.get('train_rows', 'N/A')) + ' / '
                                  + str(values.get('test_rows', 'N/A')))]) + '</div></div>')
        pages.append('</div>' + _task_bar_graph(row, index) + '<div class="rf-card"><h2>' + _escape(_friendly(row))
                     + '</h2><p class="rf-target"><strong>Prediction target:</strong> '
                     + _escape(row['target']) + '</p><p class="rf-note">'
                     + 'Scores are percentages · Change = enhanced minus baseline, in percentage points.</p>'
                     + _score_table(row) + '</div><div class="rf-card"><h2>Consistency across five splits</h2>'
                     + '<p class="rf-note">Enhanced split seeds: ' + _escape(enhanced_protocol.get('split_seeds', 'N/A'))
                     + '. Standard deviation describes observed variation.</p>'
                     + _score_table(row, repeated=True) + '<p class="rf-note">'
                     + _escape(' '.join(notes)) + '</p></div>'
                     + '<details class="rf-card"><summary>Recorded runtime and memory</summary>'
                     + '<p class="rf-note">These values come from separate recorded runs. The methods and measurement scopes differ; they do not establish a speedup or memory reduction.</p>'
                     + _score_table(row, resources=True) + '</details></div>')
    panel = '''<section id="rf-panel-models" class="rf-panel" aria-label="Model comparison" hidden>
<div class="rf-card"><div class="rf-card-header"><div><h2>Compare the two model pipelines</h2><p>Random Forest + SHAP alongside the enhanced system, using the supplied reports.</p></div><span class="rf-pill">Recorded results</span></div>
<p>''' + _escape(settings) + ''' The enhanced system changes preparation, encoding and training-data balancing. SHAP provides explanations in both systems.</p></div>
<div class="rf-model-counts">''' + ''.join(
        '<div class="rf-model-count"><span>' + label + '</span><strong>' + str(value)
        + '</strong><small>' + note + '</small></div>' for label, value, note in [
            ('Main-system analyses', len(rows), 'Original and incident tasks'),
            ('Verified pairs', matched, 'Same main-split test rows'),
            ('Other analyses', len(rows) - matched, 'See each task for its status')]
    ) + '''</div><div class="rf-card"><div class="rf-model-picker"><label>Dataset and prediction task<select id="rf-model-select" class="rf-select" aria-label="Model comparison analysis">''' + options + '''</select></label><button type="button" class="rf-button" id="rf-model-download">Download selected CSV</button><button type="button" class="rf-button" id="rf-model-download-all">Download all comparisons</button></div><p class="rf-csv-note">CSV scores retain 0–1 proportions; score changes use percentage points.</p></div>
''' + ''.join(pages) + '''<div class="rf-card"><h2>How to interpret this comparison</h2><p>Each dataset and target is kept separate. All increases and decreases are shown. The main-split checks cover input hashes, targets, class labels and row assignments. Five-split means are descriptive: when baseline row audits are absent, only the declared seeds and available records can be checked.</p><p class="rf-note">This compares the complete pipelines. It cannot isolate the effect of SMOTE, one-hot encoding or feature cleanup, and SHAP itself does not improve classification scores. Tasks absent from the baseline remain explicitly unavailable.</p></div>
<details class="rf-card rf-model-provenance"><summary>Baseline source and verification</summary><p>''' + _escape(source) + '</p><p>SHA-256: <code>' + _escape(sha) + '''</code></p><p class="rf-note">The baseline snapshot is bundled with the main system so future reports can reuse the same recorded baseline. Generating a new main-system report does not retrain the baseline.</p></details></section>
'''
    summary_rows = []
    for row in rows:
        before, after = row.get('baseline') or {}, row.get('enhanced') or {}
        summary_rows.append([_friendly(row), row['status'], _percent(before.get('accuracy')),
                             _percent(after.get('accuracy')), _delta(row.get('deltas_pp', {}).get('accuracy')),
                             _percent(before.get('macro_f1')), _percent(after.get('macro_f1')),
                             _delta(row.get('deltas_pp', {}).get('macro_f1'))])
    matched_rows = [row for row in rows if row['status'] == 'matched']
    academic_graphs = ''.join(_bar_graph(
        [(_friendly(row), (row.get('baseline') or {}).get(key),
          (row.get('enhanced') or {}).get(key)) for row in matched_rows],
        title, chart_id,
        'Main split · seed 42. Each dataset has its own prediction target. '
        'Pairs compare matching test rows; no score is pooled across datasets.')
        for key, title, chart_id in [
            ('accuracy', 'Accuracy by dataset', 'rf-model-print-accuracy'),
            ('macro_f1', 'Macro F1 by dataset', 'rf-model-print-f1')]) if matched_rows else ''
    academic = '<section id="rf-model-academic"><h2>Model comparison: RF + SHAP and enhanced RF</h2><p>' \
               + str(matched) + ' main-split pairs verified against the supplied RF + SHAP baseline. Scores are percentages; changes are percentage points (enhanced minus baseline). All other tasks retain their availability status.</p>' \
               + academic_graphs + _table(['Dataset / task', 'Status', 'RF + SHAP accuracy', 'Enhanced accuracy', 'Accuracy change',
                         'RF + SHAP macro F1', 'Enhanced macro F1', 'F1 change'], summary_rows) \
               + '<p>Five-split means are descriptive. The supplied baseline does not necessarily include repeated-split row audits; the dashboard records the audit scope for each pair. Synthetic incident results describe software tests. Separate-run timings do not establish a controlled resource improvement.</p><p>Baseline: ' \
               + _escape(source) + ' · SHA-256: <code>' + _escape(sha) + '</code>.</p></section>'
    script = r'''<script id="rf-model-script">
(function(){'use strict';
const source=JSON.parse(document.getElementById('experiment-results').textContent).model_comparison;
const select=document.getElementById('rf-model-select');
select.addEventListener('change',()=>{document.querySelectorAll('[data-model-task]').forEach(el=>{el.hidden=el.dataset.modelTask!==select.value;});});
const metrics=['accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1','five_split_accuracy_mean','five_split_accuracy_std','five_split_macro_f1_mean','five_split_macro_f1_std','detection_recall','detection_precision','detection_f1','false_alarm_rate','fit_seconds','prediction_batch_seconds','fit_sampled_peak_rss_mib','forest_arrays_mib'];
const deltaMetrics=['accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1','five_split_accuracy_mean','five_split_macro_f1_mean','detection_recall','detection_precision','detection_f1','false_alarm_rate'];
function csvCell(value){if(value==null)return '';let text=String(value);if(typeof value==='string'&&(/^[\s]*[=+\-@]/.test(text)||/^[\t\r\n]/.test(text)))text="'"+text;return /[",\r\n]/.test(text)?'"'+text.replace(/"/g,'""')+'"':text;}
function download(rows){const fields=['dataset','type','task_kind','target','status','reason','audit_scope','baseline_source','baseline_sha256',...metrics.flatMap(key=>['baseline_'+key,'enhanced_'+key,...(deltaMetrics.includes(key)?['change_'+key+'_pp']:[])])];
const records=rows.map(row=>{const out={...row,baseline_source:source.source_report,baseline_sha256:source.source_sha256};metrics.forEach(key=>{out['baseline_'+key]=row.baseline?.[key];out['enhanced_'+key]=row.enhanced?.[key];out['change_'+key+'_pp']=row.deltas_pp?.[key];});return out;});
const csv='\ufeff'+[fields.map(csvCell).join(','),...records.map(row=>fields.map(key=>csvCell(row[key])).join(','))].join('\r\n');const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const link=document.createElement('a');link.href=url;link.download='rf_model_comparison.csv';document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
document.getElementById('rf-model-download').addEventListener('click',()=>download([source.rows[Number(select.value)]]));
document.getElementById('rf-model-download-all').addEventListener('click',()=>download(source.rows));
})();</script>'''
    # Update the existing JSON block in both freshly generated and refreshed reports.
    import re
    pattern = r'(<script type="application/json" id="experiment-results">)(.*?)(</script>)'
    match = re.search(pattern, document, re.S)
    if not match:
        raise ValueError('Report lacks embedded experiment results')
    payload = json.loads(match.group(2))
    payload['model_comparison'] = comparison
    embedded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    document = document[:match.start(2)] + embedded + document[match.end(2):]
    replacements = [('</head>', css + '</head>'),
                    (' <button type="button" data-panel="method">', nav + ' <button type="button" data-panel="method">'),
                    ("compare:'Compare analyses',method:", "compare:'Compare analyses',models:'Model comparison',method:"),
                    ('<section id="rf-panel-method"', panel + '<section id="rf-panel-method"'),
                    ('<section><h2>Matched ordinary-SMOTE baseline and advanced pipeline</h2>',
                     academic + '<section><h2>Matched ordinary-SMOTE baseline and advanced pipeline</h2>'),
                    ('</body>', script + '</body>')]
    for old, new in replacements:
        if document.count(old) != 1:
            raise ValueError('Dashboard structure changed; model comparison could not be attached: ' + old)
        document = document.replace(old, new, 1)
    return document
