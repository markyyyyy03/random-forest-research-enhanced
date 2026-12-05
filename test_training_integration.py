"""Real preprocessing and forest fits for the optimization callback contract."""
import importlib.util
import json
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Training-only tests do not need the still-independent report presenter.
if importlib.util.find_spec('rf_optimization_report') is None:
    module = types.ModuleType('rf_optimization_report')
    module.attach_optimization_results = lambda document, *args: document
    sys.modules['rf_optimization_report'] = module

import random_forest_smote_shap_security_recall_advanced as system
import rf_optimization


class TrainingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.encoder = LabelEncoder().fit(['No', 'Yes'])
        self.config = {'balance_mode': 'none', 'rf_params': {
            'n_estimators': 7, 'max_depth': 3, 'max_features': 1.0,
            'min_samples_leaf': 2, 'class_weight': 'balanced',
        }}

    def test_no_resampling_keeps_training_statistics_and_selected_forest_params(self):
        train = pd.DataFrame({
            'category': ['a'] * 4 + ['b'] * 4,
            'numeric': [1, np.nan, 3, 5, 7, 9, 11, 13],
            'constant': ['same'] * 8,
            'duplicate': ['a'] * 4 + ['b'] * 4,
        }, index=range(100, 108))
        validation = pd.DataFrame({
            'category': ['OUTER_ONLY', 'a'], 'numeric': [np.nan, 1e9],
            'constant': ['new1', 'new2'], 'duplicate': ['different1', 'different2'],
        }, index=[900, 901])
        labels = np.array([0, 0, 0, 0, 0, 0, 1, 1])
        clf, prepared, codes, medians, settings, matrix = system.fit_rf_with_smote(
            train, validation, labels, self.encoder, 'categorical', self.config)
        self.assertEqual(prepared.columns.tolist(), ['category', 'numeric'])
        self.assertNotIn('OUTER_ONLY', codes['category'].values())
        self.assertEqual(prepared.loc[900, 'category'], -1)
        self.assertEqual(medians['numeric'], 7)
        self.assertEqual(prepared.loc[900, 'numeric'], 7)
        self.assertEqual(settings['resampling_method'], 'No resampling')
        self.assertIsNone(settings['k_neighbors'])
        self.assertEqual(settings['resampled_training_rows'], len(train))
        self.assertEqual(settings['training_class_counts_before'], settings['training_class_counts_after'])
        self.assertEqual(settings['feature_encoding']['unknown_test_counts']['category'], 1)
        self.assertEqual(matrix.shape[0], len(validation))
        self.assertEqual(settings['rf_params'], self.config['rf_params'])
        for key, value in self.config['rf_params'].items():
            self.assertEqual(clf.get_params()[key], value)
        self.assertTrue(train['numeric'].isna().any())
        self.assertEqual(validation.loc[900, 'category'], 'OUTER_ONLY')

    def test_smoten_resamples_training_only_with_valid_categorical_codes(self):
        train = pd.DataFrame({'category': ['a', 'b', 'a', 'b', 'a', 'b'],
                              'other': ['x', 'x', 'y', 'y', 'x', 'y']})
        validation = pd.DataFrame({'category': ['UNSEEN'], 'other': ['x']}, index=[900])
        labels = np.array([0, 0, 0, 0, 1, 1])
        config = {'balance_mode': 'smote', 'rf_params': dict(self.config['rf_params'], class_weight=None)}
        _, prepared, codes, _, settings, matrix = system.fit_rf_with_smote(
            train, validation, labels, self.encoder, 'categorical', config)
        self.assertEqual(settings['resampling_method'], 'SMOTEN')
        self.assertEqual(settings['k_neighbors'], 1)
        self.assertEqual(settings['resampled_training_rows'], 8)
        self.assertTrue(settings['generated_category_codes_valid'])
        self.assertEqual(len(prepared), 1)
        self.assertEqual(matrix.shape[0], 1)
        self.assertNotIn('UNSEEN', codes['category'].values())

    def test_optimized_recursion_runs_real_inner_fits_without_outer_rows(self):
        train = pd.DataFrame({'category': [f'row-{i}' for i in range(18)],
                              'numeric': np.arange(18)}, index=range(100, 118))
        labels = np.array([0, 1] * 9)
        outer = pd.DataFrame({'category': ['OUTER_SECRET'], 'numeric': [1000000]}, index=[900])
        candidates = (dict(self.config, rf_params=dict(self.config['rf_params'], class_weight=None)),
                      dict(self.config, balance_mode='smote'))
        real_select = rf_optimization.select_rf_configuration
        inner_results = []

        def tracked_select(X, y, encoder, fit_candidate, seed=42):
            self.assertEqual(X.index.tolist(), train.index.tolist())

            def tracked_fit(Xfit, Xvalidation, yfit, y_le, config):
                result = fit_candidate(Xfit, Xvalidation, yfit, y_le, config)
                self.assertFalse(set(Xfit.index) & set(Xvalidation.index))
                self.assertNotIn(900, Xfit.index)
                self.assertNotIn(900, Xvalidation.index)
                training_categories = set(result[2]['category'].values())
                self.assertEqual(training_categories, set(Xfit['category']))
                self.assertFalse(training_categories & set(Xvalidation['category']))
                self.assertNotIn('OUTER_SECRET', training_categories)
                self.assertEqual(result[4]['feature_encoding']['unknown_test_counts']['category'], len(Xvalidation))
                inner_results.append(result[4])
                return result

            return real_select(X, y, encoder, tracked_fit, seed=seed)

        with patch.object(rf_optimization, 'CANDIDATES', candidates), \
                patch.object(system, 'select_rf_configuration', side_effect=tracked_select):
            clf, prepared, codes, _, settings, matrix = system.fit_rf_with_smote(
                train, outer, labels, self.encoder, 'optimized', selection_seed=44)
        audit = settings['optimization']
        self.assertEqual(audit['status'], 'completed')
        self.assertEqual(audit['actual_rf_fit_count'], 6)
        self.assertEqual(len(inner_results), 6)
        self.assertEqual(audit['inner_seed'], 44)
        self.assertEqual(audit['outer_training_row_index'], train.index.tolist())
        self.assertNotIn('OUTER_SECRET', codes['category'].values())
        self.assertEqual(prepared.index.tolist(), [900])
        self.assertEqual(settings['rf_params'], audit['selected_config']['rf_params'])
        self.assertEqual(clf.n_estimators, 7)
        self.assertEqual(matrix.shape[0], 1)

    def test_fixed_data_privacy_primary_split_preserves_previous_scores(self):
        self._verify_fixed_public_primary(0)

    def test_fixed_english_primary_split_preserves_previous_scores(self):
        self._verify_fixed_public_primary(1)

    def _verify_fixed_public_primary(self, dataset_index):
        started = time.perf_counter()
        reference = json.loads((system.BASE_DIR / 'fixed_model_reference.json').read_text(encoding='utf-8'))
        filename, dataset_type, sheet, target = system.DATASETS[dataset_index]
        baseline = next(row for row in reference['datasets']
                        if row['dataset'] == filename
                        and row.get('task_kind', 'original') == 'original')
        X, y, encoder, _ = system.load_dataset(filename, dataset_type, sheet, target)
        train, test, y_train, y_test = system.train_test_split(
            X, y, test_size=.3, random_state=42, stratify=y)
        clf, _, _, _, settings, matrix = system.fit_rf_with_smote(
            train, test, y_train, encoder, 'categorical')
        predictions = clf.predict(matrix)
        accuracy = system.accuracy_score(y_test, predictions)
        report = system.classification_report(y_test, predictions,
                                              labels=np.arange(len(encoder.classes_)),
                                              output_dict=True, zero_division=0)
        self.assertEqual(train.index.tolist(), baseline['train_row_index'])
        self.assertEqual(test.index.tolist(), baseline['test_row_index'])
        self.assertEqual(accuracy, baseline['accuracy'])
        self.assertEqual(report['macro avg']['f1-score'], baseline['macro_f1'])
        primary_audit = next(row for row in baseline['consistency_audit'] if row['split_seed'] == 42)
        self.assertEqual(encoder.inverse_transform(predictions).tolist(), primary_audit['predicted_labels'])
        self.assertEqual(encoder.inverse_transform(y_test).tolist(), primary_audit['true_labels'])
        if dataset_index == 0:
            self.assertEqual(accuracy, .43042071197411)
        self.assertEqual(settings['resampling_method'], 'SMOTEN' if dataset_index == 0 else 'SMOTENC')
        self.assertEqual(clf.n_estimators, 200)
        self.assertEqual(clf.max_depth, 10)
        print(f'Fixed {filename} reproduced: accuracy={accuracy:.15f}, '
              f'macro_f1={report["macro avg"]["f1-score"]:.15f}, '
              f'elapsed={time.perf_counter() - started:.2f}s')


if __name__ == '__main__':
    unittest.main()
