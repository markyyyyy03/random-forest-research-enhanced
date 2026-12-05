"""Offline, auditable presentation of training-only RF optimization results."""
from __future__ import annotations

import html
import json
import math
import re


def _escape(value):
    return html.escape(str(value if value is not None else ''), quote=True)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _percent(value):
    return f'{value * 100:.1f}%' if _finite(value) else 'N/A'


def _change(value):
    return f'{value:+.2f} pp' if _finite(value) else 'N/A'


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _kind(row):
    return row.get('task_kind') or 'original'


def _name(row):
    name = row.get('dataset', 'Unknown dataset')
    if name == 'Data Privacy form.xlsx':
        name = 'Data Privacy'
    elif name == 'responses_english (1).xlsx':
        name = 'English survey'
    else:
        name = name.removesuffix('.xlsx').replace('synthetic_dataset_', 'Synthetic ')
    return name + (' · Incident classification' if _kind(row) == 'incident_detection' else ' · Original outcome')


def _table(headers, rows):
    return '<div class="rf-table-wrap table-wrap"><table class="rf-opt-table"><thead><tr>' + ''.join(
        '<th scope="col">' + _escape(value) + '</th>' for value in headers
    ) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(('<th scope="row">' if index == 0 else '<td>') + _escape(value)
                        + ('</th>' if index == 0 else '</td>')
                        for index, value in enumerate(row)) + '</tr>' for row in rows
    ) + '</tbody></table></div>'


def _indices(value):
    return (isinstance(value, list) and bool(value)
            and all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in value)
            and len(set(value)) == len(value))


def _split_valid(row):
    train, test = row.get('train_row_index'), row.get('test_row_index')
    return bool(_indices(train) and _indices(test) and not set(train).intersection(test))


def _audits(row):
    values = row.get('consistency_audit')
    if not isinstance(values, list) or not values:
        return None
    output = {}
    for value in values:
        if not isinstance(value, dict):
            return None
        seed = value.get('split_seed')
        if not isinstance(seed, int) or isinstance(seed, bool) or seed in output:
            return None
        output[seed] = value
    return output


METRICS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
           'weighted_precision', 'weighted_recall', 'weighted_f1',
           'detection_precision', 'detection_recall', 'detection_f1', 'false_alarm_rate',
           'five_split_accuracy_mean', 'five_split_macro_f1_mean', 'five_split_detection_recall_mean')


def _scores(row):
    if not row or row.get('status') != 'completed':
        return {key: None for key in METRICS}
    values = {key: row.get(key) if _finite(row.get(key)) and 0 <= row[key] <= 1 else None
              for key in METRICS}
    if row.get('consistency_status') == 'completed':
        for stat in row.get('consistency_statistics') or []:
            if isinstance(stat, dict) and stat.get('metric') in ('accuracy', 'macro_f1', 'detection_recall'):
                value = stat.get('mean')
                if _finite(value) and 0 <= value <= 1:
                    values['five_split_' + stat['metric'] + '_mean'] = value
    else:
        for key in METRICS:
            if key.startswith('five_split_'):
                values[key] = None
    return values


def _verification(old, new, old_protocol, protocol):
    if old is None:
        return 'unavailable', 'No matching original-system baseline analysis was supplied.', {}
    if old.get('status') != 'completed' or new.get('status') != 'completed':
        return 'unavailable', 'Both analyses must finish before their model scores can be compared.', {}
    checks = {
        'input_sha256': isinstance(old.get('input_sha256'), str) and len(old['input_sha256']) == 64
                        and old['input_sha256'] == new.get('input_sha256'),
        'target': bool(old.get('target')) and old['target'] == new.get('target'),
        'classes': isinstance(old.get('classes'), list) and bool(old['classes'])
                   and old['classes'] == new.get('classes'),
        'dataset_type': old.get('type') == new.get('type'),
        'main_split_integrity': _split_valid(old) and _split_valid(new),
        'main_train_indices': old.get('train_row_index') == new.get('train_row_index'),
        'main_test_indices': old.get('test_row_index') == new.get('test_row_index'),
        'main_row_counts': all(isinstance(old.get(key), int) and old.get(key) > 0
                               and old.get(key) == new.get(key)
                               for key in ('train_rows', 'test_rows', 'rows_used')),
        'main_index_counts': all(isinstance(item.get('train_row_index'), list)
                                 and isinstance(item.get('test_row_index'), list)
                                 and len(item['train_row_index']) == item.get('train_rows')
                                 and len(item['test_row_index']) == item.get('test_rows')
                                 and len(item['train_row_index']) + len(item['test_row_index']) == item.get('rows_used')
                                 for item in (old, new)),
    }
    for key in ('random_state', 'test_size', 'stratified', 'split_seeds'):
        checks['protocol_' + key] = key in old_protocol and key in protocol and old_protocol[key] == protocol[key]
    old_audit, new_audit = _audits(old), _audits(new)
    seeds = protocol.get('split_seeds')
    checks['all_outer_split_rows'] = bool(
        isinstance(seeds, list) and seeds and old_audit and new_audit
        and set(old_audit) == set(new_audit) == set(seeds)
        and all(_split_valid(old_audit[seed]) and _split_valid(new_audit[seed])
                and all(old_audit[seed].get(key) == new_audit[seed].get(key)
                        for key in ('train_row_index', 'test_row_index')) for seed in seeds))
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        return 'incompatible', 'Baseline checks failed: ' + ', '.join(failed) + '. Changes are unavailable.', checks
    return 'matched', 'Same workbook, target, classes and train/test row assignments across every declared outer split.', checks


def _comparison(results, protocol, reference):
    reference = reference or {}
    old_protocol = reference.get('protocol') or {}
    old_rows = {(row.get('dataset'), _kind(row)): row for row in reference.get('datasets', [])}
    rows = []
    for row in results:
        old = old_rows.get((row.get('dataset'), _kind(row)))
        status, reason, checks = _verification(old, row, old_protocol, protocol)
        before, after = _scores(old), _scores(row)
        majority = row.get('majority_baseline') or {}
        if isinstance(majority.get('metrics'), dict):
            majority = majority['metrics']
        rows.append({
            'dataset': row.get('dataset'), 'type': row.get('type'), 'task_kind': _kind(row),
            'target': row.get('target'), 'incident_labels_simulated': bool(row.get('incident_labels_simulated')),
            'status': status, 'reason': reason, 'checks': checks,
            'baseline': before, 'optimized': after,
            'changes_pp': {key: 100 * (after[key] - before[key]) for key in METRICS
                           if status == 'matched' and before[key] is not None and after[key] is not None},
            'optimization': row.get('optimization') or {},
            'optimization_skip_reason': row.get('optimization_skip_reason') or '',
            'majority_baseline': {key: majority.get(key) if _finite(majority.get(key)) else None
                                  for key in METRICS},
            'majority_class': (row.get('majority_baseline') or {}).get('class'),
            'rf_params': (row.get('smote_settings') or {}).get('rf_params') or {},
            'balance_mode': (row.get('smote_settings') or {}).get('balance_mode') or 'Not recorded',
        })
    return {'source_report': reference.get('source_report'), 'source_sha256': reference.get('source_sha256'),
            'rows': rows, 'scope': 'Training-only model selection with matched outer-split evaluation; all gains and losses retained.'}


def _score_table(row, repeated=False):
    metrics = ([('Mean accuracy', 'five_split_accuracy_mean'), ('Mean macro F1', 'five_split_macro_f1_mean')]
               if repeated else [('Accuracy', 'accuracy'), ('Macro precision', 'macro_precision'),
                                 ('Macro recall', 'macro_recall'), ('Macro F1', 'macro_f1')])
    if row['task_kind'] == 'incident_detection':
        metrics += ([('Mean incident recall', 'five_split_detection_recall_mean')]
                    if repeated else [('Incident precision', 'detection_precision'),
                                      ('Incident recall', 'detection_recall'),
                                      ('Incident F1', 'detection_f1'), ('False-alarm rate', 'false_alarm_rate')])
    return _table(['Metric', 'Previous system', 'Current system', 'Change'], [
        [label, _percent(row['baseline'].get(key)), _percent(row['optimized'].get(key)),
         _change(row['changes_pp'].get(key))] for label, key in metrics])


def _candidate_table(audit):
    candidates = audit.get('candidates') or []
    if not isinstance(candidates, list) or not candidates:
        return '<p class="rf-note">No inner-search candidate records are attached to this analysis.</p>'
    rows = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            rows.append([str(index + 1), _json(candidate), 'N/A', 'N/A', 'N/A', 'Unavailable'])
            continue
        name = candidate.get('name', candidate.get('candidate_id', candidate.get('id', index + 1)))
        if candidate.get('candidate_index', index) == audit.get('selected_candidate_index'):
            name = str(name) + ' · selected'
        config = candidate.get('config', candidate.get('parameters', candidate.get('params', {})))
        objective = next((candidate[key] for key in ('mean_score', 'mean_objective', 'cv_score', 'score')
                          if _finite(candidate.get(key))), None)
        accuracy = next((candidate[key] for key in ('mean_accuracy', 'accuracy')
                         if _finite(candidate.get(key))), None)
        macro_f1 = next((candidate[key] for key in ('mean_macro_f1', 'macro_f1')
                         if _finite(candidate.get(key))), None)
        outcome = candidate.get('error') or candidate.get('status') or 'Recorded'
        rows.append([name, _json(config), _percent(accuracy), _percent(macro_f1), _percent(objective), outcome])
    return _table(['Candidate', 'Settings', 'CV accuracy', 'CV macro F1', 'CV objective', 'Outcome'], rows)


def _update_optimized_wording(document):
    """Replace fixed-model claims in the generated presentation, not source code."""
    # Embedded protocols/results are evidence, including historical baseline text.
    # Protect every JSON script while adjusting only visible presentation and JS labels.
    protected = []

    def protect_json(match):
        token = '__RF_OPT_PROTECTED_JSON_6d06a961_' + str(len(protected)) + '__'
        if token in document:
            raise ValueError('Unexpected optimization JSON placeholder collision')
        protected.append((token, match.group(0)))
        return token

    document = re.sub(r'<script\b[^>]*\btype\s*=\s*["\']application/json["\'][^>]*>.*?</script\s*>',
                      protect_json, document, flags=re.I | re.S)
    replacements = [
        ('Fixed Random Forest + categorical resampling + sparse encoding + SHAP',
         'Training-optimized Random Forest + sparse encoding + SHAP'),
        ('<strong>Method:</strong> fixed Random Forest, 200 trees, maximum depth 10,\nRF seed 42, max_features=sqrt over expanded columns and n_jobs=1;',
         '<strong>Method:</strong> Random Forest settings and balancing selected by training-only inner cross-validation for each outer split; RF seed 42 and n_jobs=1;'),
        ('There is no hyperparameter search, best-split selection,\nor test-selected class threshold. Every split uses the same fixed RF settings. Training-only',
         'Hyperparameters and balancing are selected only inside each outer training partition. No outer-test-selected model, best split or class threshold is used. Training-only'),
        ('Fixed model settings, training-only preparation and separate prediction tasks.',
         'Training-only model selection, independent outer evaluation and separate prediction tasks.'),
        ('Use SMOTEN, SMOTENC or SMOTE according to predictor types. Train a fixed 200-tree Random Forest with maximum depth 10 using sparse float32 inputs.',
         'Compare the declared Random Forest and balancing candidates using inner training folds. Refit the selected pipeline on the full outer training partition with sparse float32 inputs.'),
        ('No hyperparameter search, best-split selection or test-selected threshold is used. Every dataset and target has its own model.',
         'Inner cross-validation selects settings independently for each outer split. The objective gives accuracy and macro F1 equal weight. The outer test rows do not select settings or thresholds; each dataset and target has its own model.'),
        ('Fixed depth, tree count, rare-category threshold and all other preprocessing rules are declared in advance rather than searched.',
         'The candidate set and selection objective are declared in advance. Inner cross-validation selects tree settings and balancing; the rare-category threshold and other preprocessing rules remain declared.'),
        ('SMOTEN for all-categorical predictors, SMOTENC for mixed predictors, or SMOTE for numeric-only predictors.',
         'When the selected candidate uses resampling, apply SMOTEN for all-categorical predictors, SMOTENC for mixed predictors, or SMOTE for numeric-only predictors; otherwise retain the original training rows.'),
        ('The same encoding transforms resampled training rows and held-out rows.',
         'The same fitted encoding transforms the selected original or resampled training rows and the held-out rows.'),
        ('Each split fits new preprocessors, sampler and forest.',
         'Each split runs independent inner selection when eligible and fits new preprocessing, its selected optional sampler and the final forest.'),
        ('Each analysis fits its five forests in a fresh model worker with one native thread.',
         'Each analysis evaluates five outer splits and performs its inner searches when eligible in a fresh model worker with one native thread.'),
        ('Because the forest uses max_features=sqrt,',
         'Because the selected max_features rule operates over expanded columns,'),
        ('The pipeline and all its encoding parameters are fixed; no outcome-specific method or model is selected from these test scores.',
         'The candidate set and encoding policy are declared; selected settings use inner training validation, never these outer test scores.'),
        ('Let T = trees (200),', 'Let T = trees in the selected forest,'),
        ('RF uses\nmax_features=sqrt over m,', 'RF uses\nthe selected max_features rule over m,'),
        ('Five splits repeat preprocessing/resampling/RF.',
         'Five outer splits repeat inner selection, preprocessing, optional resampling and final RF fitting. Search cost additionally includes every attempted inner-fold forest fit.'),
        ('fit time includes training-fitted feature preparation,\ntraining-only resampling and the main RF fit.',
         'fit time includes the inner validation search for eligible tasks, training-fitted feature preparation, optional training-only resampling and the final main-split RF fit.'),
        ('Four additional split fits', 'Four additional outer splits with independent training search for eligible tasks'),
        ('Training preparation + sampler + forest', 'Inner search when eligible + final fit'),
        ('reference uses tree-path counts from the resampled-training forest.',
         "reference uses tree-path counts from the final fitted forest, trained on the selected pipeline's resampled or original training rows."),
        ("count(protocol.n_estimators)+' trees'", "String(protocol.n_estimators)+(typeof protocol.n_estimators==='number'?' trees':'')"),
        ('count(protocol.max_depth)', 'String(protocol.max_depth)'),
        ("['Forest fits',protocol.fitted_forests,'Five splits per analysis','RF']",
         "['Forest fits',protocol.fitted_forests,'Inner search plus outer fits','RF']"),
    ]
    for old, new in replacements:
        if '\n' in old:
            # Earlier example exports contain extra blank lines between prose lines.
            pattern = r'\s+'.join(re.escape(word) for word in old.split())
            document = re.sub(pattern, lambda match: new, document)
        else:
            document = document.replace(old, new)
    for token, content in protected:
        if document.count(token) != 1:
            raise ValueError('Optimization presentation could not restore original JSON evidence')
        document = document.replace(token, content, 1)
    return document


def attach_optimization_results(document, results, protocol, reference):
    """Attach comparison, selection audits, printable tables and offline CSV export.

    Call after the dashboard and interaction controls are assembled. The baseline
    is the compact original main-system report, including all five split audits.
    """
    if 'id="rf-panel-optimization"' in document:
        raise ValueError('Optimization results are already attached')
    comparison = _comparison(results, protocol, reference)
    rows = comparison['rows']
    optimized_mode = protocol.get('optimization_mode') == 'training_only_cv' or protocol.get('hyperparameter_tuning') is True
    if optimized_mode:
        document = _update_optimized_wording(document)
    matched = sum(row['status'] == 'matched' for row in rows)
    searched = sum(bool(row['optimization']) and not row['optimization_skip_reason'] for row in rows)
    css = '''<style id="rf-optimization-styles">
.rf-opt-summary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px;margin-bottom:22px}.rf-opt-summary>div{padding:18px 22px;background:var(--rf-surface);border:1px solid var(--rf-line);border-radius:11px}.rf-opt-summary span{display:block;font-size:11px;color:var(--rf-muted)}.rf-opt-summary strong{display:block;font-size:28px;margin:7px 0}.rf-opt-summary small{font-size:10px;color:var(--rf-muted)}
.rf-opt-tools{display:flex;gap:14px;align-items:end;flex-wrap:wrap}.rf-opt-tools label{display:grid;gap:8px;flex:1 1 320px;font-size:11px;color:var(--rf-muted);font-weight:600}.rf-opt-tools button{min-height:38px}.rf-opt-task[hidden]{display:none!important}.rf-opt-table th,.rf-opt-table td{white-space:normal!important;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}.rf-opt-table th:first-child{min-width:100px}.rf-opt-selected{padding:13px 15px;background:var(--rf-tint);border-radius:8px;font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere}.rf-opt-task h3{font-size:14px;margin:20px 0 10px}.rf-opt-provenance{overflow-wrap:anywhere}.rf-opt-audit{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:14px 0}.rf-opt-audit>div{font-size:11px;color:var(--rf-muted);padding:12px;background:var(--rf-tint);border-radius:7px}.rf-opt-audit strong{display:block;color:var(--rf-ink);margin-top:5px}.rf-opt-note{margin-top:15px!important}
@media(max-width:650px){.rf-opt-summary{gap:8px}.rf-opt-summary>div{padding:12px}.rf-opt-summary strong{font-size:24px}.rf-opt-summary small{font-size:9px}.rf-opt-audit{grid-template-columns:minmax(0,1fr)}.rf-opt-tools button{width:100%}.rf-opt-table th,.rf-opt-table td{padding:9px!important;font-size:10px!important}}
</style>'''
    options = ''.join('<option value="' + str(index) + '">' + _escape(_name(row)) + '</option>'
                      for index, row in enumerate(rows))
    pages = []
    for index, row in enumerate(rows):
        audit = row['optimization']
        skipped = row['optimization_skip_reason']
        selected = audit.get('selected_config') or {'rf_params': row['rf_params'], 'balance_mode': row['balance_mode']}
        pages.append('<div class="rf-opt-task" data-optimization-task="' + str(index) + '"'
                     + (' hidden' if index else '') + '><div class="rf-callout'
                     + (' rf-callout-simulation' if skipped or row['status'] != 'matched' else '')
                     + '" role="status"><strong>'
                     + ('All outer splits verified' if row['status'] == 'matched' else 'Comparison unavailable')
                     + '</strong><p>' + _escape(row['reason']) + '</p>'
                     + ('<p><strong>Optimization skipped:</strong> ' + _escape(skipped) + '</p>' if skipped else '')
                     + ('<p>SIMULATED incident task: independent artificial labels provide a software test, not evidence of real detection ability.</p>'
                        if row['incident_labels_simulated'] else '') + '</div>'
                     + '<div class="rf-card"><h2>' + _escape(_name(row)) + '</h2><p class="rf-target"><strong>Target:</strong> '
                     + _escape(row['target']) + '</p><p class="rf-note">Main split uses seed '
                     + _escape(protocol.get('random_state', 42))
                     + '. Changes are percentage points: current minus previous. Every increase and decrease is retained.</p>'
                     + _score_table(row) + '</div><div class="rf-card"><h2>Five-split results</h2>'
                     + '<p class="rf-note">Independent training-only selection is repeated within each outer training partition. The outer split seeds remain unchanged. These overlapping splits provide descriptive consistency, not independent cohorts or a confidence interval.</p>'
                     + _score_table(row, repeated=True) + '</div>')
        majority_rows = [[label, _percent(row['majority_baseline'].get(key)), _percent(row['optimized'].get(key))]
                         for label, key in [('Accuracy', 'accuracy'), ('Macro F1', 'macro_f1')]]
        if row['task_kind'] == 'incident_detection':
            majority_rows.append(['Incident recall', _percent(row['majority_baseline'].get('detection_recall')),
                                  _percent(row['optimized'].get('detection_recall'))])
        pages.append('<div class="rf-card"><h2>Does the model beat a simple reference?</h2><p class="rf-note">The majority-class reference always predicts the most frequent original outer-training class. It uses no test labels to choose that class. Read accuracy together with F1 and recall.</p>'
                     + ('<p class="rf-note">Training-majority label: ' + _escape(row['majority_class']) + '.</p>' if row['majority_class'] else '')
                     + _table(['Metric', 'Training-majority reference', 'Current model'], majority_rows) + '</div>')
        if skipped:
            pages.append('<div class="rf-card"><h2>Selection policy for this task</h2><p>' + _escape(skipped)
                         + '</p><p class="rf-note">The fixed workflow remains available for this software-test task. No search is credited with an improvement.</p></div>')
        else:
            n_candidates = len(audit.get('candidates') or []) if isinstance(audit.get('candidates'), list) else audit.get('candidate_count', 'N/A')
            pages.append('<div class="rf-card"><h2>Settings selected from training data</h2><p>Selection objective: 0.5 × accuracy + 0.5 × macro F1, evaluated only inside the outer training partition. The declared candidate set includes the previous fixed pipeline.</p>'
                         + '<div class="rf-opt-audit">' + ''.join(
                             '<div>' + label + '<strong>' + _escape(value if value is not None else 'N/A')
                             + '</strong></div>' for label, value in [
                                 ('Inner folds', audit.get('inner_folds', 'N/A')),
                                 ('Candidates', n_candidates), ('Forest fit attempts', audit.get('fit_attempt_count', 'N/A'))])
                         + '</div><div class="rf-opt-selected">' + _escape(json.dumps(selected, indent=2, ensure_ascii=False))
                         + '</div><details><summary>Inner-validation candidate records</summary><p class="rf-note">These training-validation scores select settings; they are separate from the outer-test scores above.</p>'
                         + _candidate_table(audit) + '</details></div>')
        pages.append('</div>')
    method = ('The declared candidate set contains eight Random Forest and balancing configurations, including the previous fixed pipeline. '
              'For each outer split, inner stratified folds refit feature cleanup, category mappings, medians, encoding and optional resampling using only their own training rows. '
              'The selected configuration is refitted on the full outer training partition before one outer evaluation. '
              'The four synthetic incident tasks retain the fixed workflow because their labels are deliberately independent of predictors. '
              'SHAP explains the final main-split forests and does not raise their predictive scores.')
    panel = '<section id="rf-panel-optimization" class="rf-panel" aria-label="Optimization results" hidden>' \
            + '<div class="rf-card"><div class="rf-card-header"><div><h2>Training-only optimization results</h2><p>Compare the previous main system with the newly evaluated workflow on matching outer test records.</p></div><span class="rf-pill">All gains and losses</span></div><p>' \
            + _escape(method) + '</p></div><div class="rf-opt-summary">' + ''.join(
                '<div><span>' + label + '</span><strong>' + str(value) + '</strong><small>' + note + '</small></div>'
                for label, value, note in [('Analyses', len(rows), 'Separate dataset / target tasks'),
                                          ('Verified comparisons', matched, 'All declared outer-split rows'),
                                          ('Training searches', searched, 'Synthetic incident tasks excluded')]) \
            + '</div><div class="rf-card"><div class="rf-opt-tools"><label>Dataset and prediction task<select class="rf-select" id="rf-optimization-select" aria-label="Optimization analysis">' \
            + options + '</select></label><button type="button" class="rf-button" id="rf-optimization-download">Download optimization CSV</button></div><p class="rf-csv-note">Exports every task with before/after scores, changes, matching status and selected settings. Scores retain 0–1 proportions; changes use percentage points.</p></div>' \
            + ''.join(pages) + '<div class="rf-card rf-opt-provenance"><h2>Previous-system source</h2><p>' \
            + _escape(comparison.get('source_report') or 'No baseline report supplied') + '</p><p class="rf-note">SHA-256: ' \
            + _escape(comparison.get('source_sha256') or 'N/A') + '</p><p class="rf-note">Different runs and different model-search workloads prevent a controlled speed or memory comparison. Dataset targets remain separate; no pooled overall score or winner is calculated.</p></div></section>'
    academic_rows = []
    for row in rows:
        academic_rows.append([_name(row), row['status'], _percent(row['baseline']['accuracy']),
                              _percent(row['optimized']['accuracy']), _change(row['changes_pp'].get('accuracy')),
                              _percent(row['baseline']['macro_f1']), _percent(row['optimized']['macro_f1']),
                              _change(row['changes_pp'].get('macro_f1'))])
    academic = '<section id="rf-optimization-academic"><h2>Optimization: previous and current main-system results</h2><p>' \
               + _escape(method) + '</p><p>Scores are percentages; changes are percentage points (current minus previous). ' \
               + str(matched) + ' comparisons pass all main and repeated-split row-assignment checks.</p>' \
               + _table(['Dataset / target task', 'Match', 'Previous accuracy', 'Current accuracy', 'Accuracy change',
                         'Previous macro F1', 'Current macro F1', 'F1 change'], academic_rows)
    academic += '<h3>Five-split mean results</h3>' + _table(
        ['Dataset / target task', 'Previous accuracy', 'Current accuracy', 'Accuracy change',
         'Previous macro F1', 'Current macro F1', 'F1 change'], [[
            _name(row), _percent(row['baseline']['five_split_accuracy_mean']), _percent(row['optimized']['five_split_accuracy_mean']),
            _change(row['changes_pp'].get('five_split_accuracy_mean')),
            _percent(row['baseline']['five_split_macro_f1_mean']), _percent(row['optimized']['five_split_macro_f1_mean']),
            _change(row['changes_pp'].get('five_split_macro_f1_mean'))] for row in rows])
    academic += '<h3>Main-split selected settings and task policy</h3>' + _table(
        ['Dataset / target task', 'Settings / skip reason', 'Inner folds'], [[
            _name(row), row['optimization_skip_reason'] or _json(row['optimization'].get('selected_config')
                      or {'rf_params': row['rf_params'], 'balance_mode': row['balance_mode']}),
            row['optimization'].get('inner_folds', 'N/A')] for row in rows])
    academic += '<p>Baseline source: ' + _escape(comparison.get('source_report') or 'Not supplied') \
                + ' · SHA-256: ' + _escape(comparison.get('source_sha256') or 'N/A') + '.</p></section>'
    nav = '<button type="button" data-panel="optimization"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 16h14M4 13l4-5 4 2 5-7M13 3h4v4"/></svg>Optimization results</button>\n '
    script = r'''<script id="rf-optimization-script">
(function(){'use strict';
const source=JSON.parse(document.getElementById('experiment-results').textContent).optimization_comparison;
const select=document.getElementById('rf-optimization-select');
select.addEventListener('change',()=>document.querySelectorAll('[data-optimization-task]').forEach(el=>{el.hidden=el.dataset.optimizationTask!==select.value;}));
function cell(value){if(value==null)return '';let text=String(value);if(typeof value==='string'&&(/^[\s]*[=+\-@]/.test(text)||/^[\t\r\n]/.test(text)))text="'"+text;return /[",\r\n]/.test(text)?'"'+text.replace(/"/g,'""')+'"':text;}
document.getElementById('rf-optimization-download').addEventListener('click',()=>{
const metrics=['accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1','detection_precision','detection_recall','detection_f1','false_alarm_rate','five_split_accuracy_mean','five_split_macro_f1_mean','five_split_detection_recall_mean'];
const fields=['dataset','type','task_kind','target','status','reason','optimization_skip_reason','selected_config','inner_folds','balance_mode','baseline_source','baseline_sha256',...metrics.flatMap(key=>['previous_'+key,'current_'+key,'change_'+key+'_pp'])];
const rows=source.rows.map(row=>{const out={...row,selected_config:JSON.stringify(row.optimization.selected_config||row.rf_params),inner_folds:row.optimization.inner_folds,baseline_source:source.source_report,baseline_sha256:source.source_sha256};metrics.forEach(key=>{out['previous_'+key]=row.baseline[key];out['current_'+key]=row.optimized[key];out['change_'+key+'_pp']=row.changes_pp[key];});return out;});
const csv='\ufeff'+[fields.map(cell).join(','),...rows.map(row=>fields.map(key=>cell(row[key])).join(','))].join('\r\n');const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const link=document.createElement('a');link.href=url;link.download='rf_optimization_comparison.csv';document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
});})();</script>'''
    json_pattern = r'(<script type="application/json" id="experiment-results">)(.*?)(</script>)'
    match = re.search(json_pattern, document, re.S)
    if not match:
        raise ValueError('Optimization presentation requires embedded experiment-results JSON')
    payload = json.loads(match.group(2))
    payload['optimization_comparison'] = comparison
    embedded = _json(payload).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    document = document[:match.start(2)] + embedded + document[match.end(2):]
    for old, new in [('</head>', css + '</head>'),
                     ('<button type="button" data-panel="method">', nav + '<button type="button" data-panel="method">'),
                     ("method:'Method and interpretation'", "optimization:'Optimization results',method:'Method and interpretation'"),
                     ('<section id="rf-panel-method"', panel + '<section id="rf-panel-method"'),
                     ('</body>', script + '</body>')]:
        if document.count(old) != 1:
            raise ValueError('Optimization page could not attach to dashboard marker: ' + old)
        document = document.replace(old, new, 1)
    academic_marker = re.search(r'<section id="rf-model-academic">|<section><h2>Matched ordinary-SMOTE baseline and advanced pipeline</h2>|<section id="dataset-1">', document)
    if not academic_marker:
        raise ValueError('Optimization presentation requires an academic report section')
    document = document[:academic_marker.start()] + academic + document[academic_marker.start():]
    return document
