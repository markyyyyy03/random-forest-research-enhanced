"""Regression coverage for fixed and training-selected report comparisons."""
import copy
import unittest

from model_comparison import compare_models


def fixture():
    protocol = {
        'model': 'RandomForestClassifier', 'n_estimators': 200, 'max_depth': 10,
        'random_state': 42, 'test_size': .3, 'stratified': True,
        'split_seeds': [42, 43, 44, 45, 46], 'hyperparameter_tuning': False,
        'smote': False,
    }
    row = {
        'dataset': 'example.xlsx', 'type': 'public', 'task_kind': 'original',
        'target': 'response', 'outcome': 'Example response', 'status': 'completed',
        'consistency_status': 'completed', 'input_sha256': 'a' * 64,
        'rows_used': 6, 'train_rows': 4, 'test_rows': 2,
        'train_row_index': [0, 1, 2, 3], 'test_row_index': [4, 5],
        'classes': ['No', 'Yes'], 'feature_names': ['question'],
        'accuracy': .5, 'macro_f1': .4, 'five_split_accuracy_mean': .55,
        'consistency_runs': [{'split_seed': seed} for seed in protocol['split_seeds']],
        'consistency_statistics': [{'metric': 'macro_f1', 'mean': .45, 'sample_std': .1}],
    }
    reference = {
        'protocol': protocol, 'datasets': [row],
        'source_report': 'baseline.html', 'source_sha256': 'b' * 64,
    }
    current = copy.deepcopy(row)
    current.update(accuracy=.7, macro_f1=.6)
    return protocol, reference, current


class ComparisonOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.baseline_protocol, self.reference, self.row = fixture()
        self.protocol = dict(self.baseline_protocol, smote=True)

    def optimized(self):
        self.protocol.update(
            optimization_mode='training_only_cv', hyperparameter_tuning=True,
            n_estimators='Selected per analysis', max_depth='Selected per analysis',
            smote='Training-selected or fixed software test')

    def result(self):
        return compare_models([self.row], self.protocol, self.reference)['rows'][0]

    def assert_no_comparison(self):
        row = self.result()
        self.assertEqual(row['status'], 'incompatible')
        self.assertEqual(row['deltas_pp'], {})
        self.assertNotIn('verified', row['audit_scope'].lower())

    def test_fixed_matching_protocol_keeps_existing_comparison(self):
        row = self.result()
        self.assertEqual(row['status'], 'matched')
        self.assertAlmostEqual(row['deltas_pp']['accuracy'], 20)

    def test_fixed_model_changes_stay_strict(self):
        for key, value in [('n_estimators', 300), ('max_depth', None), ('hyperparameter_tuning', True)]:
            with self.subTest(key=key):
                original = self.protocol[key]
                self.protocol[key] = value
                self.assert_no_comparison()
                self.protocol[key] = original

    def test_explicit_training_only_mode_permits_declared_pipeline_changes(self):
        self.optimized()
        row = self.result()
        self.assertEqual(row['status'], 'matched')
        self.assertAlmostEqual(row['deltas_pp']['accuracy'], 20)
        self.assertTrue(row['checks']['protocol_n_estimators'])
        self.assertIn('inner training-only', ' '.join(row['notes']))

    def test_partial_optimization_declaration_cannot_relax_fixed_protocol(self):
        self.protocol.update(n_estimators=300, optimization_mode='training_only_cv')
        self.assert_no_comparison()
        self.protocol.pop('optimization_mode')
        self.protocol['hyperparameter_tuning'] = True
        self.assert_no_comparison()

    def test_optimization_never_relaxes_input_target_class_or_main_split_checks(self):
        self.optimized()
        cases = [('input_sha256', 'c' * 64), ('target', 'other response'),
                 ('classes', ['Maybe', 'Yes']), ('train_row_index', [0, 1, 2, 4]),
                 ('test_row_index', [4, 3]), ('rows_used', 7)]
        for key, value in cases:
            with self.subTest(key=key):
                original = self.row[key]
                self.row[key] = value
                self.assert_no_comparison()
                self.row[key] = original

    def test_optimization_never_relaxes_outer_protocol(self):
        self.optimized()
        cases = [('model', 'OtherClassifier'), ('random_state', 43), ('test_size', .2),
                 ('stratified', False), ('split_seeds', [42, 43, 44])]
        for key, value in cases:
            with self.subTest(key=key):
                original = self.protocol[key]
                self.protocol[key] = value
                self.assert_no_comparison()
                self.protocol[key] = original

    def test_optimization_still_requires_expected_shap_baseline(self):
        self.optimized()
        for key, value in [('n_estimators', 300), ('max_depth', None),
                           ('hyperparameter_tuning', True), ('smote', True)]:
            with self.subTest(key=key):
                original = self.baseline_protocol[key]
                self.baseline_protocol[key] = value
                self.assert_no_comparison()
                self.baseline_protocol[key] = original

    def test_repeated_split_audits_cannot_change_under_optimization(self):
        self.optimized()
        audit = [{'split_seed': seed, 'train_row_index': [0, 1, 2, 3],
                  'test_row_index': [4, 5]} for seed in self.protocol['split_seeds']]
        self.reference['datasets'][0]['consistency_audit'] = copy.deepcopy(audit)
        self.row['consistency_audit'] = copy.deepcopy(audit)
        self.assertEqual(self.result()['status'], 'matched')
        self.row['consistency_audit'][2]['test_row_index'] = [4, 3]
        self.assert_no_comparison()

    def test_missing_repeated_audits_are_disclosed_without_fabrication(self):
        self.optimized()
        row = self.result()
        self.assertEqual(row['status'], 'matched')
        self.assertIsNone(row['checks']['repeated_split_indices'])
        self.assertIn('unavailable', row['audit_scope'])
        self.assertIn('descriptive', ' '.join(row['notes']))

    def test_no_baseline_retains_current_scores_and_no_deltas(self):
        self.optimized()
        self.row['incident_labels_simulated'] = True
        result = compare_models([self.row], self.protocol, None)
        row = result['rows'][0]
        self.assertEqual(row['status'], 'unmatched')
        self.assertIsNone(row['baseline'])
        self.assertEqual(row['enhanced']['accuracy'], .7)
        self.assertEqual(row['enhanced']['test_rows'], 2)
        self.assertTrue(row['incident_labels_simulated'])
        self.assertEqual(row['deltas_pp'], {})

    def test_failed_optimized_analysis_cannot_report_an_improvement(self):
        self.optimized()
        self.row['status'] = 'failed'
        row = self.result()
        self.assertEqual(row['status'], 'unavailable')
        self.assertIsNone(row['enhanced']['accuracy'])
        self.assertEqual(row['deltas_pp'], {})


if __name__ == '__main__':
    unittest.main()
