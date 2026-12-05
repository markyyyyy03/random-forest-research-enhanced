"""Read report evidence and compare predictions on auditable held-out records.

This module uses only the standard library. SHAP-only reports audit the primary
split, but do not export row assignments for the four additional split seeds.
Those additional scores remain descriptive and are explicitly marked as such.
"""

from __future__ import annotations

import hashlib
import json
import math
from html.parser import HTMLParser
from pathlib import Path


SCORE_FIELDS = (
    'accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
    'weighted_precision', 'weighted_recall', 'weighted_f1',
    'five_split_accuracy_mean', 'five_split_accuracy_std',
    'five_split_macro_f1_mean', 'five_split_macro_f1_std',
    'detection_precision', 'detection_recall', 'detection_f1',
    'false_alarm_rate', 'missed_incident_rate',
    'five_split_detection_recall_mean', 'five_split_detection_recall_std',
)
RESOURCE_FIELDS = (
    'fit_seconds', 'prediction_batch_seconds', 'fit_sampled_peak_rss_mib',
    'forest_arrays_mib',
)
AUDIT_FIELDS = (
    'dataset', 'type', 'task_kind', 'outcome', 'target', 'status',
    'consistency_status', 'input_sha256', 'rows_used', 'train_rows',
    'test_rows', 'features', 'feature_names', 'classes', 'train_row_index',
    'test_row_index', 'consistency_audit', 'consistency_runs',
    'consistency_statistics', 'reason', 'incident_labels_simulated',
)
PROTOCOL_FIELDS = (
    'model', 'n_estimators', 'max_depth', 'random_state', 'test_size',
    'stratified', 'split_seeds', 'hyperparameter_tuning',
)
EXPECTED_PROTOCOL = {
    'model': 'RandomForestClassifier', 'n_estimators': 200, 'max_depth': 10,
    'random_state': 42, 'test_size': .3, 'stratified': True,
    'split_seeds': [42, 43, 44, 45, 46], 'hyperparameter_tuning': False,
}


class _ExperimentParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.collecting = False
        self.parts = []
        self.count = 0

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag.lower() == 'script' and values.get('id') == 'experiment-results':
            if values.get('type', '').lower() != 'application/json':
                raise ValueError('The experiment-results script must contain JSON')
            self.count += 1
            self.collecting = True

    def handle_endtag(self, tag):
        if tag.lower() == 'script':
            self.collecting = False

    def handle_data(self, text):
        if self.collecting:
            self.parts.append(text)


def _reject_constant(value):
    raise ValueError(f'Comparison data contains a nonfinite JSON value: {value}')


def _task(row):
    return row.get('task_kind') or 'original'


def _key(row):
    return row.get('dataset'), _task(row)


def _finite(value, maximum=None):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0
            and (maximum is None or value <= maximum))


def _metrics(row):
    output = {name: row.get(name) if _finite(row.get(name), 1) else None
              for name in SCORE_FIELDS}
    output.update({name: row.get(name) if _finite(row.get(name)) else None
                   for name in RESOURCE_FIELDS})
    for stat in row.get('consistency_statistics') or []:
        if not isinstance(stat, dict):
            continue
        metric = stat.get('metric')
        if metric in ('macro_f1', 'detection_recall'):
            for source, suffix in (('mean', 'mean'), ('sample_std', 'std')):
                value = stat.get(source)
                if _finite(value, 1):
                    output[f'five_split_{metric}_{suffix}'] = value
    if row.get('status') != 'completed':
        output = {name: None for name in output}
    if row.get('consistency_status') != 'completed':
        for name in output:
            if name.startswith('five_split_'):
                output[name] = None
    for field in ('train_rows', 'test_rows', 'rows_used'):
        value = row.get(field)
        output[field] = value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
    output['incident_labels_simulated'] = row.get('incident_labels_simulated') is True
    return output


def load_model_reference(path):
    """Load embedded results from HTML, or a compact JSON reference snapshot."""
    if path is None:
        return None
    path = Path(path)
    raw = path.read_bytes()
    text = raw.decode('utf-8-sig')
    if text.lstrip().startswith('{'):
        payload = json.loads(text, parse_constant=_reject_constant)
    else:
        parser = _ExperimentParser()
        parser.feed(text)
        if parser.count != 1:
            raise ValueError('Comparison report must contain exactly one experiment-results JSON block')
        payload = json.loads(''.join(parser.parts), parse_constant=_reject_constant)
    if not isinstance(payload, dict) or not isinstance(payload.get('protocol'), dict):
        raise ValueError('Comparison report lacks a valid protocol object')
    rows = payload.get('datasets')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Comparison report lacks dataset results')
    compact, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('dataset'), str):
            raise ValueError('Comparison dataset entries must identify a dataset filename')
        key = _key(row)
        if key in seen:
            raise ValueError(f'Duplicate comparison analysis: {key[0]} / {key[1]}')
        seen.add(key)
        item = {name: row[name] for name in AUDIT_FIELDS if name in row}
        item['task_kind'] = _task(row)
        item.update(_metrics(row))
        compact.append(item)
    source_hash = payload.get('source_sha256') or hashlib.sha256(raw).hexdigest()
    if (not isinstance(source_hash, str) or len(source_hash) != 64
            or any(char not in '0123456789abcdefABCDEF' for char in source_hash)):
        raise ValueError('Comparison source checksum must be a SHA-256 hexadecimal value')
    return {
        'source_report': payload.get('source_report') or str(path.resolve()),
        'source_sha256': source_hash.lower(),
        'protocol': payload['protocol'],
        'datasets': compact,
    }


def _indices(value):
    if not isinstance(value, list) or not value:
        return False
    return (all(isinstance(index, int) and not isinstance(index, bool) and index >= 0
                for index in value) and len(set(value)) == len(value))


def _split_checks(old, new):
    checks = {}
    for field in ('train_row_index', 'test_row_index'):
        a, b = old.get(field), new.get(field)
        checks[field] = _indices(a) and _indices(b) and a == b
    for row_name, row in (('baseline', old), ('enhanced', new)):
        train, test = row.get('train_row_index'), row.get('test_row_index')
        checks[f'{row_name}_split_integrity'] = bool(
            _indices(train) and _indices(test)
            and not set(train).intersection(test)
            and len(train) == row.get('train_rows')
            and len(test) == row.get('test_rows')
            and len(train) + len(test) == row.get('rows_used'))
    return checks


def _audit_by_seed(row):
    audit = row.get('consistency_audit')
    if not isinstance(audit, list) or not audit:
        return None
    result = {}
    for split in audit:
        if not isinstance(split, dict) or not isinstance(split.get('split_seed'), int):
            return {}
        seed = split['split_seed']
        if seed in result:
            return {}
        result[seed] = split
    return result


def _score_seeds(row):
    runs = row.get('consistency_runs')
    if not isinstance(runs, list) or not runs:
        return None
    seeds = [run.get('split_seed') if isinstance(run, dict) else None for run in runs]
    if (any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        return []
    return seeds


def compare_models(results, protocol, reference):
    """Return compact comparison evidence; emit deltas only for matched tasks.

    `matched` verifies the main held-out split. Additional split metrics require
    matching seed declarations; missing additional row audits are disclosed.
    Feature differences are documented pipeline differences, not target changes.
    """
    reference_protocol = (reference or {}).get('protocol') or {}
    optimized = protocol.get('optimization_mode') == 'training_only_cv' and protocol.get('hyperparameter_tuning') is True
    old_by_key = {_key(row): row for row in (reference or {}).get('datasets', [])}
    comparisons = []
    protocol_checks = {
        f'protocol_{field}': (field in reference_protocol and field in protocol
                              and reference_protocol[field] == protocol[field]
                              and protocol[field] == EXPECTED_PROTOCOL[field])
        for field in PROTOCOL_FIELDS
    }
    if optimized:
        for field in ('n_estimators', 'max_depth', 'hyperparameter_tuning'):
            protocol_checks[f'protocol_{field}'] = reference_protocol.get(field) == EXPECTED_PROTOCOL[field]
    # The sampler is an intentional difference between these two pipelines.
    protocol_checks['baseline_without_smote'] = reference_protocol.get('smote') is False
    protocol_checks['enhanced_with_smote'] = optimized or protocol.get('smote') is True
    for new in results:
        old = old_by_key.get(_key(new))
        item = {field: new.get(field) for field in ('dataset', 'type', 'outcome', 'target')}
        item.update(task_kind=_task(new), status='unmatched', reason='',
                    baseline=_metrics(old) if old else None, enhanced=_metrics(new),
                    checks={}, audit_scope='No matched reference analysis.',
                    notes=[], deltas_pp={})
        item['incident_labels_simulated'] = new.get('incident_labels_simulated') is True
        if optimized:
            item['notes'].append('Enhanced forest settings and balancing are selected using inner training-only cross-validation, separately within each outer split. This compares the complete learning procedures, not fixed model parameters.')
        comparisons.append(item)
        if old is None:
            item['reason'] = ('No comparison reference report was supplied.' if reference is None
                              else 'The reference report has no incident-detection model for this dataset.'
                              if _task(new) == 'incident_detection'
                              else 'The reference report has no matching dataset and task.')
            continue
        if old.get('status') != 'completed' or new.get('status') != 'completed':
            item.update(status='unavailable', reason='Both model analyses must complete before scores can be compared.')
            continue
        checks = dict(protocol_checks)
        checks.update({
            'input_sha256': (isinstance(old.get('input_sha256'), str)
                             and len(old['input_sha256']) == 64
                             and old['input_sha256'] == new.get('input_sha256')),
            'target': bool(old.get('target')) and old.get('target') == new.get('target'),
            'type': bool(old.get('type')) and old.get('type') == new.get('type'),
            'classes': (isinstance(old.get('classes'), list) and bool(old['classes'])
                        and old['classes'] == new.get('classes')),
            'row_counts': all(isinstance(old.get(field), int) and old.get(field) > 0
                              and old.get(field) == new.get(field)
                              for field in ('rows_used', 'train_rows', 'test_rows')),
        })
        checks.update(_split_checks(old, new))
        primary_checks = dict(checks)
        item['checks'] = checks
        old_features, new_features = old.get('feature_names'), new.get('feature_names')
        checks['feature_names'] = old_features == new_features if old_features and new_features else None
        if checks['feature_names'] is False:
            item['notes'].append(
                f'Predictor selection differs: {len(old_features)} baseline and {len(new_features)} enhanced predictors. '
                'The comparison covers the full declared pipelines, including preprocessing and selection.')
        old_audit, new_audit = _audit_by_seed(old), _audit_by_seed(new)
        expected_seeds = reference_protocol.get('split_seeds')
        old_seeds, new_seeds = _score_seeds(old), _score_seeds(new)
        if old.get('consistency_status') == new.get('consistency_status') == 'completed':
            checks['repeated_split_seeds'] = bool(expected_seeds and old_seeds and new_seeds
                                                   and set(old_seeds) == set(new_seeds) == set(expected_seeds))
            primary_checks['repeated_split_seeds'] = checks['repeated_split_seeds']
        else:
            checks['repeated_split_seeds'] = None
        if old_audit is None or new_audit is None:
            checks['repeated_split_indices'] = None
            item['audit_scope'] = 'Primary train/test row assignments verified; additional split row audits unavailable in the reference.'
            item['notes'].append('Five-split scores use the same declared split seeds; the baseline report does not export every split row assignment. These scores are descriptive.')
        else:
            checks['repeated_split_indices'] = bool(
                expected_seeds and set(old_audit) == set(new_audit) == set(expected_seeds)
                and all(_indices(old_audit[seed].get(field))
                        and old_audit[seed].get(field) == new_audit[seed].get(field)
                        for seed in expected_seeds
                        for field in ('train_row_index', 'test_row_index')))
            primary_checks['repeated_split_indices'] = checks['repeated_split_indices']
            item['audit_scope'] = ('All declared train/test split row assignments verified.'
                                   if checks['repeated_split_indices']
                                   else 'Additional train/test split row assignments differ or are incomplete.')
        failed = [name for name, passed in primary_checks.items() if not passed]
        if failed:
            item.update(status='incompatible', reason='Comparison checks failed: ' + ', '.join(failed) + '.',
                        audit_scope='Verification failed; no matched model comparison is available.')
            continue
        if any(item[side]['accuracy'] is None or item[side]['macro_f1'] is None
               for side in ('baseline', 'enhanced')):
            item.update(status='unavailable', reason='Primary accuracy or macro F1 is missing or invalid.',
                        audit_scope='Required model scores are unavailable; no valid comparison can be made.')
            continue
        item.update(status='matched', reason='Same input, target, classes and primary held-out rows.')
        for name in SCORE_FIELDS:
            if name.endswith('_std'):
                continue
            a, b = item['baseline'][name], item['enhanced'][name]
            if a is not None and b is not None:
                item['deltas_pp'][name] = 100 * (b - a)
        item['notes'].append('SHAP explains predictions and does not improve the fitted model scores.')
    return {
        'source_report': (reference or {}).get('source_report'),
        'source_sha256': (reference or {}).get('source_sha256'),
        'model_names': {'baseline': 'Random Forest + SHAP',
                        'enhanced': 'Training-selected Random Forest + SHAP' if optimized else 'Enhanced Random Forest + SMOTE + SHAP'},
        'baseline_protocol': reference_protocol,
        'enhanced_protocol': dict(protocol),
        'rows': comparisons,
        'scope': ('Exploratory comparison of complete pipelines on matching primary held-out rows. '
                  'Repeated splits reuse records and do not establish independent validation. '
                  'Runtime and process-memory readings describe their respective runs; they are not controlled speed or memory comparisons.'),
    }
