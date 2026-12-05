"""Small, reproducible Random Forest search using outer-training rows only.

The callback must fit every preprocessing and resampling step anew on its first
argument. No held-out outer data or labels are accepted by this interface.
"""

from copy import deepcopy


def _candidate(balance_mode, trees, depth, features, leaf, weight=None):
    return {'balance_mode': balance_mode, 'rf_params': {
        'n_estimators': trees, 'max_depth': depth, 'max_features': features,
        'min_samples_leaf': leaf, 'class_weight': weight,
    }}


# This roster is declared before looking at any outer hold-out measurements.
# Candidate 0 exactly preserves the earlier fixed forest and sampler policy.
CANDIDATES = (
    _candidate('smote', 200, 10, 'sqrt', 1),
    _candidate('smote', 300, None, 'sqrt', 1),
    _candidate('smote', 300, None, .5, 2),
    _candidate('smote', 300, 6, 1.0, 4),
    _candidate('none', 300, None, 'sqrt', 1, 'balanced_subsample'),
    _candidate('none', 300, 10, .5, 2, 'balanced_subsample'),
    _candidate('none', 300, 6, 1.0, 4, 'balanced'),
    _candidate('none', 300, None, .5, 2),
)


class RFOptimizationError(ValueError):
    """No candidate could be validated; the attempted-fold audit is retained."""

    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


def _plain(value):
    return value.item() if hasattr(value, 'item') else value


def _row_indices(frame):
    return [_plain(value) for value in frame.index]


def _class_counts(values, classes):
    import numpy as np
    labels, counts = np.unique(values, return_counts=True)
    return {str(classes[int(label)]): int(count) for label, count in zip(labels, counts)}


def select_rf_configuration(X_train, y_train, y_le, fit_candidate, seed=42):
    """Return ``(config, audit)`` selected solely by stratified inner CV.

    ``fit_candidate(Xfit, Xvalidation, yfit, y_le, config)`` must return the
    existing six-tuple ``(clf, Xtest, codes, medians, settings, model_test)``.
    This function fits candidates on inner-training rows and asks each fitted
    forest to predict only its inner validation matrix. It does not perform the
    final fit on all outer-training rows; the caller does that with ``config``.

    Selection maximizes mean ``0.5 * accuracy + 0.5 * macro F1``. Macro F1
    includes every declared target class, with zero for absent predictions.
    Ties prefer the earlier candidate, including the original fixed pipeline.
    """
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(y_train)
    if y.ndim != 1 or len(X_train) != len(y) or not len(y):
        raise ValueError('RF optimization needs matching nonempty predictor and label rows')
    if not hasattr(X_train, 'iloc') or not hasattr(X_train, 'index'):
        raise TypeError('RF optimization needs a predictor DataFrame with source row indices')
    if not X_train.index.is_unique:
        raise ValueError('RF optimization requires unique source row indices')
    classes = np.asarray(y_le.classes_)
    labels = np.arange(len(classes))
    if len(classes) < 2 or not np.isin(y, labels).all():
        raise ValueError('RF optimization requires encoded labels from at least two declared classes')
    observed, counts = np.unique(y, return_counts=True)
    n_splits = min(3, int(counts.min()))
    audit = {
        'method': 'Stratified inner cross-validation within each outer training split',
        'selection_scope': 'Outer-training rows only; preprocessing and resampling refitted in every inner training fold',
        'objective': '0.5 * accuracy + 0.5 * macro_f1',
        'class_labels': [str(value) for value in classes],
        'inner_seed': int(seed), 'inner_folds': n_splits,
        'outer_training_row_index': _row_indices(X_train),
        'outer_training_class_counts': _class_counts(y, classes),
        'candidate_count': len(CANDIDATES), 'fit_attempt_count': 0,
        'successful_fit_count': 0, 'actual_rf_fit_count': 0,
        'folds': [], 'candidates': [], 'selected_candidate_index': None,
        'selected_config': None, 'status': 'not_started',
        'test_data_used_for_selection': False,
        'tie_policy': 'Earlier declared candidate; fixed original candidate is first',
    }
    if len(observed) != len(classes) or n_splits < 2:
        config = deepcopy(CANDIDATES[0])
        audit.update(status='fixed_fallback', inner_folds=0,
                     selected_candidate_index=0, selected_config=deepcopy(config),
                     fallback_reason='Insufficient outer-training class support for at least two stratified inner folds; unchanged fixed candidate retained')
        return config, audit

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(X_train, y))
    for fold, (train, validation) in enumerate(splits, start=1):
        audit['folds'].append({
            'fold': fold,
            'train_row_index': _row_indices(X_train.iloc[train]),
            'validation_row_index': _row_indices(X_train.iloc[validation]),
            'train_class_counts': _class_counts(y[train], classes),
            'validation_class_counts': _class_counts(y[validation], classes),
        })

    best_index, best_score = None, -float('inf')
    for candidate_index, config in enumerate(CANDIDATES):
        record = {'candidate_index': candidate_index, 'config': deepcopy(config),
                  'fold_scores': [], 'status': 'running', 'mean_score': None,
                  'mean_accuracy': None, 'mean_macro_f1': None, 'error': None}
        audit['candidates'].append(record)
        for fold, (train, validation) in enumerate(splits, start=1):
            try:
                audit['fit_attempt_count'] += 1
                fitted = fit_candidate(X_train.iloc[train].copy(),
                                       X_train.iloc[validation].copy(), y[train].copy(),
                                       y_le, deepcopy(config))
                clf, _, _, _, _, model_validation = fitted
                audit['successful_fit_count'] += 1
                audit['actual_rf_fit_count'] += 1
                predictions = np.asarray(clf.predict(model_validation))
                if predictions.shape != y[validation].shape or not np.isin(predictions, labels).all():
                    raise ValueError('Candidate returned invalid validation predictions')
                accuracy = float(accuracy_score(y[validation], predictions))
                macro_f1 = float(f1_score(y[validation], predictions, labels=labels,
                                         average='macro', zero_division=0))
                score = .5 * accuracy + .5 * macro_f1
                if not np.isfinite(score):
                    raise ValueError('Candidate returned a nonfinite validation score')
                record['fold_scores'].append({'fold': fold, 'accuracy': accuracy,
                                               'macro_f1': macro_f1, 'score': score})
            except Exception as error:
                record.update(status='failed', error=f'Inner fold {fold}: {type(error).__name__}: {error}')
                break
        if record['status'] == 'failed':
            continue
        record.update(status='completed',
                      mean_score=float(np.mean([row['score'] for row in record['fold_scores']])),
                      mean_accuracy=float(np.mean([row['accuracy'] for row in record['fold_scores']])),
                      mean_macro_f1=float(np.mean([row['macro_f1'] for row in record['fold_scores']])))
        # A numerical tie must not accidentally displace the original candidate.
        if best_index is None or record['mean_score'] > best_score + 1e-12:
            best_index, best_score = candidate_index, record['mean_score']

    if best_index is None:
        audit['status'] = 'failed'
        raise RFOptimizationError('All Random Forest configurations failed inner validation; inspect candidate errors', audit)
    selected = deepcopy(CANDIDATES[best_index])
    audit.update(status='completed', selected_candidate_index=best_index,
                 selected_config=deepcopy(selected), selected_mean_score=best_score)
    return selected, audit
