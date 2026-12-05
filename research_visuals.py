"""Measured, offline visual evidence for each independent prediction task.

This module does not fit models or alter predictions. All plots are embedded SVG;
their adjacent tables retain the exact counts and scores used to draw them.
"""
from __future__ import annotations

import html
import re
from collections import Counter


def _safe(value):
    return html.escape(str(value), quote=True)


def _number(value, digits=4):
    if value is None:
        return 'N/A'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def _category_display(feature, value):
    """Keep aggregate audit labels useful without adding respondent free text."""
    text = str(value)
    column = re.sub(r'[^a-z0-9]', '', str(feature).lower())
    identifying = column in {'name', 'fullname', 'email', 'emailaddress', 'phone',
                             'phonenumber', 'mobile', 'mobilenumber', 'studentid',
                             'respondentid', 'address', 'timestamp'}
    email = bool(re.search(r'[^\s@]+@[^\s@]+\.[^\s@]+', text))
    telephone = bool(re.search(r'(?<!\d)(?:\+?\d[\s().-]*){7,}(?!\d)', text))
    if identifying or email or telephone:
        return '[Identifier-like category omitted]'
    if len(text) > 80:
        return '[Long/free-text category omitted]'
    return text


def _numeric_summary(series):
    import pandas as pd
    import numpy as np
    values = pd.to_numeric(series, errors='coerce')
    finite = values[np.isfinite(values)]
    return {'missing': int(series.isna().sum()), 'finite_values': int(len(finite)),
            'minimum': float(finite.min()) if len(finite) else None,
            'median': float(finite.median()) if len(finite) else None,
            'maximum': float(finite.max()) if len(finite) else None}


def capture_preprocessing(raw_train, raw_test, encoded_train, encoded_test,
                          category_codes, medians, feature_encoding):
    """Capture the actual before/after frames, without learning another mapping.

    Only aggregate summaries are retained; respondent rows are not exported.
    encoded_train is the original training data after cleaning/imputation/ordinal
    encoding, before synthetic resampling and sparse one-hot expansion.
    """
    import pandas as pd
    categorical = set(category_codes)
    rows = []
    retained = list(encoded_train.columns)
    for name in raw_train.columns:
        before = raw_train[name]
        raw_categorical = str(before.dtype) in {'object', 'string', 'category'} or isinstance(before.dtype, pd.StringDtype)
        cleaned = before.astype('string').str.strip() if raw_categorical else before
        blank = int(cleaned.eq('').fillna(False).sum()) if raw_categorical else 0
        row = {'feature': str(name), 'retained': name in retained,
               'training_missing_before': int(before.isna().sum()),
               'training_blank_before': blank,
               'training_distinct_before': int(before.nunique(dropna=False)),
               'test_missing_before': int(raw_test[name].isna().sum()),
               'fit_scope': 'Original training rows only'}
        if name not in retained:
            dropped = next((item for item in feature_encoding.get('dropped_features', [])
                            if item.get('feature') == name), {})
            row.update(kind='removed', reason=dropped.get('reason', 'Removed by training-only feature selection'))
        elif name in categorical:
            row.update(kind='categorical', training_missing_after=int(encoded_train[name].isna().sum()),
                       test_missing_after=int(encoded_test[name].isna().sum()),
                       training_distinct_after=int(encoded_train[name].nunique(dropna=False)),
                       test_unknown_count=int(encoded_test[name].eq(-1).sum()),
                       mapping={str(code): _category_display(name, value) for code, value in category_codes[name].items()},
                       training_encoded_counts={str(code): int(count) for code, count in
                                                encoded_train[name].value_counts(dropna=False).items()},
                       test_encoded_counts={str(code): int(count) for code, count in
                                            encoded_test[name].value_counts(dropna=False).items()})
        else:
            row.update(kind='numeric', imputation_median=float(medians[name]) if name in medians else None,
                       training_before=_numeric_summary(before),
                       training_after=_numeric_summary(encoded_train[name]),
                       test_before=_numeric_summary(raw_test[name]),
                       test_after=_numeric_summary(encoded_test[name]))
        rows.append(row)
    return {'scope': 'Main-split original training and unchanged held-out rows; before resampling',
            'training_rows': len(raw_train), 'test_rows': len(raw_test),
            'features_before': len(raw_train.columns), 'features_after': len(retained),
            'encoded_rf_columns': len(feature_encoding.get('encoded_feature_names', [])),
            'feature_rows': rows,
            'unknown_category_policy': 'An unseen held-out category receives ordinal code -1; '
                'the training-fitted one-hot encoder maps it to its learned infrequent group, '
                'or to all-zero indicators if no infrequent group exists.',
            'numeric_scale_scope': 'Any numeric StandardScaler is fitted on original training rows '
                'for SMOTE neighbor selection only; values are restored to original units for the forest.'}


def _decode_labels(values, class_names):
    import numpy as np
    result = []
    for value in np.asarray(values).tolist():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer():
            index = int(value)
            if 0 <= index < len(class_names):
                result.append(str(class_names[index]))
                continue
        label = str(value)
        if label not in class_names:
            raise ValueError(f'Unknown evaluation label: {label}')
        result.append(label)
    return result


def build_evaluation_visuals(result, y_test, y_pred, probabilities, target_names,
                             probability_classes=None):
    """Return class counts, one-vs-rest metrics and correctly aligned ROC data.

    Integer labels/probability classes are positions in target_names, matching
    sklearn's LabelEncoder contract used by the surrounding system.
    """
    import numpy as np
    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
    classes = [str(name) for name in target_names]
    if len(classes) < 2 or len(classes) != len(set(classes)):
        raise ValueError('At least two unique target class names are required')
    actual, predicted = _decode_labels(y_test, classes), _decode_labels(y_pred, classes)
    if not actual or len(actual) != len(predicted):
        raise ValueError('Evaluation labels must be nonempty and equally sized')
    probability_labels = (_decode_labels(probability_classes, classes)
                          if probability_classes is not None else classes)
    scores = np.asarray(probabilities, dtype=float)
    if scores.shape != (len(actual), len(probability_labels)):
        raise ValueError('Probability columns must match the supplied classifier class order')
    if len(probability_labels) != len(set(probability_labels)):
        raise ValueError('Probability class labels must be unique')
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Class probabilities must be finite and between zero and one')
    if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError('Each probability row must sum to one')
    matrix = confusion_matrix(actual, predicted, labels=classes)
    total = int(matrix.sum())
    classification, curves = [], []
    for index, name in enumerate(classes):
        tp = int(matrix[index, index]); fp = int(matrix[:, index].sum()) - tp
        fn = int(matrix[index, :].sum()) - tp; tn = total - tp - fp - fn
        support = tp + fn
        classification.append({'class': name, 'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / support if support else 0.0,
            'f1-score': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'support': support, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            'specificity': tn / (tn + fp) if tn + fp else None,
            'precision_defined': bool(tp + fp), 'recall_defined': bool(support)})
        binary = np.asarray([label == name for label in actual], dtype=int)
        reason = ('Class missing from classifier probability columns' if name not in probability_labels
                  else 'ROC requires both positive and negative held-out examples'
                  if not binary.any() or binary.all() else '')
        if reason:
            curves.append({'class': name, 'auc': None, 'reason': reason, 'fpr': [], 'tpr': []})
        else:
            column = scores[:, probability_labels.index(name)]
            fpr, tpr, _ = roc_curve(binary, column)
            curves.append({'class': name, 'auc': float(roc_auc_score(binary, column)),
                           'reason': '', 'fpr': fpr.tolist(), 'tpr': tpr.tolist()})
    complete = all(curve['auc'] is not None for curve in curves)
    macro_auc = float(np.mean([curve['auc'] for curve in curves])) if complete else None
    weighted_auc = (float(sum(curve['auc'] * row['support'] for curve, row in zip(curves, classification)) / total)
                    if complete else None)
    positive = str(result.get('positive_class', classes[-1]))
    positive_curve = next((curve for curve in curves if curve['class'] == positive), None)
    return {'classes': classes, 'confusion_matrix': matrix.tolist(),
            'classification_rows': classification,
            'held_out_class_counts': dict(Counter(actual)),
            'probability_column_order': probability_labels,
            'roc': {'mode': 'Binary' if len(classes) == 2 else 'Multiclass one-vs-rest',
                    'positive_class': positive if len(classes) == 2 else None,
                    'binary_auc': positive_curve['auc'] if len(classes) == 2 and positive_curve else None,
                    'macro_ovr_auc': macro_auc, 'weighted_ovr_auc': weighted_auc,
                    'aggregate_reason': '' if complete else 'Aggregate AUC is N/A because at least one declared class has undefined AUC.',
                    'curves': curves},
            'scope': 'Unresampled held-out main split; class probabilities from this fitted model',
            'zero_division_policy': 'Precision/recall/F1 use zero when their denominator is zero, matching the classification report; undefined denominators are flagged.'}


def _table(headers, rows):
    return '<div class="rv-table"><table><thead><tr>' + ''.join(
        '<th scope="col">' + _safe(header) + '</th>' for header in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + _safe(_number(value)) + '</td>' for value in row) + '</tr>'
        for row in rows) + '</tbody></table></div>'


def _svg_start(width, height, description):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{_safe(description)}"><title>{_safe(description)}</title>')


def _distribution(before, after, test, dataset=None):
    dataset = dataset or {}
    names = list(dict.fromkeys(list(dataset) + list(before) + list(after) + list(test)))
    if not names:
        return '<p>Training class counts are unavailable.</p>'
    width, left, right = 920, 250, 95
    chart_width = width - left - right
    max_count = max([1] + [int(value) for values in (before, after, test) for value in values.values()])
    height = 65 + len(names) * 68
    parts = [_svg_start(width, height, 'Class counts before and after training-only resampling, with unchanged test counts')]
    palette = ('#356bb3', '#17856f', '#a36a10')
    for class_index, name in enumerate(names):
        y = 36 + class_index * 68
        display_name = str(name) if len(str(name)) <= 32 else str(name)[:29] + '…'
        parts.append(f'<text x="8" y="{y + 17}" font-size="13"><title>{_safe(name)}</title>{_safe(display_name)}</text>')
        for offset, values in enumerate((before, after, test)):
            value = int(values.get(name, 0)); bar_y = y + offset * 17
            bar_width = value / max_count * chart_width
            parts.append(f'<rect x="{left}" y="{bar_y}" width="{bar_width:.2f}" height="12" fill="{palette[offset]}"/>'
                         f'<text x="{left + bar_width + 5:.2f}" y="{bar_y + 11}" font-size="12">{value}</text>')
    for offset, label in enumerate(('Training before', 'Training after', 'Unchanged test')):
        x = 8 + offset * 250
        parts.append(f'<rect x="{x}" y="{height-19}" width="12" height="12" fill="{palette[offset]}"/>'
                     f'<text x="{x+19}" y="{height-8}" font-size="13">{label}</text>')
    parts.append('</svg>')
    headers = ['Class'] + (['Usable dataset'] if dataset else []) + ['Training before', 'Training after', 'Held-out test']
    return ''.join(parts) + _table(headers,
        [[name] + ([dataset.get(name, 0)] if dataset else []) + [before.get(name, 0), after.get(name, 0), test.get(name, 0)] for name in names])


def _confusion(evaluation):
    names, matrix = evaluation['classes'], evaluation['confusion_matrix']
    n = len(names); size = max(34, min(64, 520 // n)); left, top = 145, 60
    width, height = left + n * size + 30, top + n * size + 65
    maximum = max([1] + [value for row in matrix for value in row])
    parts = [_svg_start(width, height, 'Confusion matrix: actual class rows and predicted class columns; class keys are listed in the adjacent table'),
             f'<text x="{left}" y="20" font-size="15">Predicted class key</text>',
             f'<text transform="translate(20,{top+n*size/2}) rotate(-90)" font-size="15">Actual class key</text>']
    for i in range(n):
        parts.append(f'<text x="{left+i*size+size/2}" y="{top-12}" text-anchor="middle" font-size="13">C{i+1}</text>'
                     f'<text x="{left-12}" y="{top+i*size+size/2+5}" text-anchor="end" font-size="13">C{i+1}</text>')
        for j in range(n):
            value = matrix[i][j]; intensity = value / maximum
            light = int(246 - intensity * 120)
            fill = f'rgb({light-20},{light},{min(255,light+9)})'
            parts.append(f'<rect x="{left+j*size}" y="{top+i*size}" width="{size}" height="{size}" fill="{fill}" stroke="white"/>'
                         f'<text x="{left+j*size+size/2}" y="{top+i*size+size/2+5}" text-anchor="middle" font-size="14">{value}</text>')
    parts.append('</svg>')
    parts.append(_table(['Class key', 'Class label'], [[f'C{i+1}', name] for i, name in enumerate(names)]))
    parts.append(_table(['Actual / predicted'] + [f'C{i+1}' for i in range(n)],
                        [[f'C{i+1}'] + row for i, row in enumerate(matrix)]))
    return ''.join(parts)


_COLORS = ['#174e89', '#bf4c18', '#087b5c', '#8e46a0', '#b47a00', '#008398', '#a43e65', '#596834', '#5c56ae', '#4b4b4b']


def _roc_chart(roc):
    width, height = 650, 485; left, top, side = 72, 25, 385
    parts = [_svg_start(width, height, 'Held-out one-vs-rest receiver operating characteristic curves'),
             f'<rect x="{left}" y="{top}" width="{side}" height="{side}" fill="white" stroke="#555"/>',
             f'<path d="M {left} {top+side} L {left+side} {top}" stroke="#888" stroke-dasharray="5 5" fill="none"/>']
    for tick in range(6):
        value = tick / 5; x = left + value * side; y = top + side - value * side
        parts.append(f'<text x="{x}" y="{top+side+22}" text-anchor="middle" font-size="12">{value:.1f}</text>'
                     f'<text x="{left-12}" y="{y+4}" text-anchor="end" font-size="12">{value:.1f}</text>')
    for index, curve in enumerate(roc['curves']):
        if curve['auc'] is None:
            continue
        points = ' '.join(f'{left+fpr*side:.3f},{top+side-tpr*side:.3f}'
                          for fpr, tpr in zip(curve['fpr'], curve['tpr']))
        color = _COLORS[index % len(_COLORS)]
        parts.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2.5"><title>{_safe(curve["class"])}: AUC {curve["auc"]:.4f}</title></polyline>'
                     f'<path d="M 475 {45+index*28} h 22" stroke="{color}" stroke-width="3"/>'
                     f'<text x="505" y="{49+index*28}" font-size="12">C{index+1}: {curve["auc"]:.4f}</text>')
    parts.append(f'<text x="{left+side/2}" y="{height-14}" text-anchor="middle" font-size="14">False positive rate</text>'
                 f'<text transform="translate(18,{top+side/2}) rotate(-90)" text-anchor="middle" font-size="14">True positive rate (recall)</text></svg>')
    parts.append(_table(['Class key', 'One-vs-rest class', 'ROC-AUC', 'Availability'],
                        [[f'C{i+1}', curve['class'], curve['auc'], curve['reason'] or 'Measured']
                         for i, curve in enumerate(roc['curves'])]))
    summary = (f'Positive class: {_safe(roc["positive_class"])}; ROC-AUC: {_number(roc["binary_auc"])}.'
               if roc['mode'] == 'Binary' else
               f'Macro one-vs-rest ROC-AUC: {_number(roc["macro_ovr_auc"])}; support-weighted one-vs-rest ROC-AUC: {_number(roc["weighted_ovr_auc"])}.')
    parts.append('<p>' + summary + ' ' + _safe(roc['aggregate_reason']) + '</p>')
    return ''.join(parts)


def _preprocessing(audit):
    if not audit:
        return '<p>Before/after preprocessing values were not captured for this run. Rerun this updated system to measure them.</p>'
    parts = ['<p>' + _safe(audit['scope']) + '. Training features: ' + str(audit['features_before']) +
             ' before, ' + str(audit['features_after']) + ' retained; ' + str(audit['encoded_rf_columns']) + ' sparse forest columns.</p>']
    all_rows, numeric_rows, categorical_rows = [], [], []
    for row in audit['feature_rows']:
        if not row['retained']:
            all_rows.append([row['feature'], 'Removed', row['training_missing_before'], 'N/A', row.get('reason')])
        elif row['kind'] == 'categorical':
            all_rows.append([row['feature'], 'Categorical', row['training_missing_before'] + row['training_blank_before'],
                             row['training_missing_after'], f'{row["test_unknown_count"]} unseen held-out values → -1'])
            for code, value in row['mapping'].items():
                categorical_rows.append([row['feature'], value, code,
                    row['training_encoded_counts'].get(code, 0), row['test_encoded_counts'].get(code, 0)])
        else:
            all_rows.append([row['feature'], 'Numeric', row['training_before']['missing'],
                             row['training_after']['missing'], f'Training median = {_number(row["imputation_median"])}'])
            for population in ('training', 'test'):
                for stage in ('before', 'after'):
                    values = row[f'{population}_{stage}']
                    numeric_rows.append([row['feature'], population, stage, values['missing'],
                        values['minimum'], values['median'], values['maximum']])
    parts.append(_table(['Predictor', 'Treatment', 'Training missing/blank before', 'Training missing after', 'Applied rule / held-out handling'], all_rows))
    if numeric_rows:
        parts.append('<h5>Numerical values before and after imputation (original units)</h5>' + _table(
            ['Predictor', 'Population', 'Stage', 'Missing', 'Minimum', 'Median', 'Maximum'], numeric_rows))
    if categorical_rows:
        parts.append('<details><summary>Category values → learned codes, with measured counts</summary>' + _table(
            ['Predictor', 'Cleaned training category', 'Learned code', 'Training count', 'Test count'], categorical_rows) + '</details>')
    parts.append('<p>' + _safe(audit['unknown_category_policy']) + '</p><p>' + _safe(audit['numeric_scale_scope']) + '</p>')
    return ''.join(parts)


def _shap_global(result):
    entries = sorted(result.get('shap_feature_importance', []), key=lambda row: row['mean_absolute_shap'], reverse=True)[:10]
    if not entries:
        return '<p>Global SHAP evidence is unavailable: ' + _safe(result.get('shap_error') or result.get('shap_status', 'not recorded')) + '.</p>'
    width, left, chart = 950, 570, 290; height = 55 + len(entries) * 36
    maximum = max([row['mean_absolute_shap'] for row in entries] + [1e-12])
    parts = [_svg_start(width, height, 'Top ten mean absolute SHAP contributions for this model only')]
    for i, row in enumerate(entries):
        question = str(row.get('question', row['feature'])); label = question if len(question) <= 75 else question[:72] + '…'
        y = 12 + 36 * i; value = row['mean_absolute_shap']; bar_width = value / maximum * chart
        parts.append(f'<text x="5" y="{y+16}" font-size="12"><title>{_safe(question)}</title>{_safe(label)}</text>'
                     f'<rect x="{left}" y="{y}" width="{bar_width:.2f}" height="23" fill="#17856f"/>'
                     f'<text x="{left+bar_width+5:.2f}" y="{y+16}" font-size="12">{value:.5f}</text>')
    parts.append(f'<text x="{left}" y="{height-10}" font-size="12">Mean absolute contribution to class probability</text></svg>')
    parts.append(_table(['Question / predictor', 'Mean absolute summed contribution'],
        [[row.get('question', row['feature']), row['mean_absolute_shap']] for row in entries]))
    return ''.join(parts)


def render_research_visuals(results):
    """Render all task evidence; never combine incompatible prediction targets."""
    parts = ['''<section class="rv-section"><style>
.rv-section{color:#172b3a;background:#fff;padding:20px;line-height:1.55;font-family:Arial,sans-serif}
.rv-section h2,.rv-section h3,.rv-section h4,.rv-section h5{color:#172b3a;line-height:1.3}
.rv-section h3{border-top:2px solid #ced9df;padding-top:20px;margin-top:35px}
.rv-section svg{width:100%;max-height:none;display:block;margin:15px auto;background:white;color:#172b3a}
.rv-section svg text{fill:#172b3a;font-family:Arial,sans-serif}.rv-section figure{break-inside:avoid}
.rv-section .rv-table{overflow-x:auto;margin:14px 0}.rv-section table{border-collapse:collapse;width:100%;font-size:12px}
.rv-section th,.rv-section td{border:1px solid #ced9df;padding:7px;text-align:left;vertical-align:top;overflow-wrap:anywhere}
.rv-section th{background:#edf3f5}.rv-section .rv-notice{border-left:4px solid #a36a10;padding:10px 16px;background:#fff7e6}
.rv-section summary{cursor:pointer;font-weight:bold;margin:12px 0}.rv-section details{margin-bottom:16px}
@media print{.rv-section{padding:0;font-family:"Times New Roman",serif}.rv-section h3{break-before:page}.rv-section th{background:#eee!important}.rv-section tr{break-inside:avoid}.rv-section thead{display:table-header-group}.rv-section details{display:block}.rv-section details>summary{list-style:none}.rv-section details>*{display:block}}
</style><h2>Research visual evidence</h2><p>Every analysis below uses its own fitted model and unresampled held-out test rows.
Precision measures TP/(TP+FP); true-negative behavior is shown separately as specificity TN/(TN+FP).
For multiclass tasks, TP, FP, FN and TN refer to one class versus all remaining classes.</p>''']
    for index, result in enumerate(results, 1):
        parts.append('<article><h3>Analysis ' + str(index) + ': ' + _safe(result.get('dataset', 'Unknown dataset')) +
                     ' — ' + _safe(result.get('target', 'Unknown target')) + '</h3>')
        if result.get('incident_labels_simulated'):
            parts.append('<p class="rv-notice"><strong>SIMULATED incident labels.</strong> Independent simulated labels test the software; these scores do not establish real-world incident detection.</p>')
        if result.get('status') != 'completed':
            parts.append('<p>Analysis unavailable: ' + _safe(result.get('reason', 'No completed model result')) + '</p></article>')
            continue
        settings = result.get('smote_settings', {})
        evaluation = result.get('research_visuals')
        parts.append('<h4>Class distribution before and after training-only resampling</h4><p>Applied sampler: <strong>' +
                     _safe(settings.get('resampling_method', 'Not recorded')) + '</strong>. ' +
                     ('No resampling selected; equal before/after counts are expected. ' if settings.get('balance_mode') == 'none' else '') +
                     'Test rows are never resampled. Generated training rows are not new respondents.</p>')
        test_counts = (evaluation or {}).get('held_out_class_counts', result.get('heldout_class_counts', dict(Counter(result.get('true_labels', [])))))
        parts.append(_distribution(settings.get('training_class_counts_before', {}), settings.get('training_class_counts_after', {}), test_counts, result.get('dataset_class_counts')))
        parts.append('<h4>Preprocessing values before and after</h4>' + _preprocessing(settings.get('preprocessing_visual_audit')))
        if evaluation:
            parts.append('<h4>Held-out confusion matrix</h4>' + _confusion(evaluation))
            parts.append('<h4>Classification report and true/false counts</h4><p>' + _safe(evaluation['zero_division_policy']) + '</p>')
            parts.append(_table(['Class', 'Precision', 'Recall', 'F1', 'Support', 'TP', 'FP', 'FN', 'TN', 'Specificity', 'Undefined score'],
                [[row['class'], row['precision'], row['recall'], row['f1-score'], row['support'],
                  row['TP'], row['FP'], row['FN'], row['TN'], row['specificity'],
                  ', '.join(name for name in ('precision', 'recall') if not row[name + '_defined']) or 'None']
                 for row in evaluation['classification_rows']]))
            report = result.get('classification_report', {})
            parts.append(_table(['Aggregate', 'Precision', 'Recall', 'F1', 'Support'],
                [[name, report[name].get('precision'), report[name].get('recall'), report[name].get('f1-score'), report[name].get('support')]
                 for name in ('macro avg', 'weighted avg') if isinstance(report.get(name), dict)]))
            parts.append('<h4>ROC-AUC</h4><p>' + _safe(evaluation['roc']['mode']) +
                         '; thresholds are swept over held-out predicted probabilities. Undefined curves are labeled N/A.</p>' + _roc_chart(evaluation['roc']))
        else:
            parts.append('<p class="rv-notice">ROC probabilities and class-wise diagnostic visuals were not captured in this result. Rerun the updated system; they cannot be recovered from hard predicted labels alone.</p>')
        parts.append('<h4>Overall SHAP result for this fitted model</h4><p>Mean absolute contributions are averaged over this model’s test rows and classes. '
                     'Encoded-feature contributions are summed by question after calculation. Models with different targets are kept separate; '
                     'these bars are not a pooled overall score or a causal effect. The complete class-specific SHAP plots remain in SHAP explanations.</p>' + _shap_global(result))
        parts.append('</article>')
    parts.append('</section>')
    return ''.join(parts)
