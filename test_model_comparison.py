import copy
import json
import tempfile
import unittest
from pathlib import Path

from model_comparison import compare_models, load_model_reference


def sample():
    protocol = dict(model='RandomForestClassifier', n_estimators=200, max_depth=10,
                    random_state=42, test_size=.3, stratified=True,
                    split_seeds=[42, 43, 44, 45, 46], hyperparameter_tuning=False,
                    smote=False)
    row = dict(dataset='example.xlsx', type='public', target='target',
               outcome='Example', status='completed', consistency_status='completed',
               input_sha256='a' * 64, rows_used=5, train_rows=3, test_rows=2,
               classes=['No', 'Yes'], feature_names=['one', 'two'],
               train_row_index=[0, 1, 2], test_row_index=[3, 4],
               accuracy=.5, macro_f1=.4, macro_precision=.45, macro_recall=.5,
               five_split_accuracy_mean=.6, five_split_accuracy_std=.1,
               consistency_runs=[dict(split_seed=seed) for seed in [42, 43, 44, 45, 46]],
               consistency_statistics=[dict(metric='macro_f1', mean=.5, sample_std=.1)],
               graphs=['do not retain'], resources={'raw': 'do not retain'})
    return protocol, row


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.protocol, self.old = sample()
        self.new = copy.deepcopy(self.old)
        self.new.update(task_kind='original', accuracy=.7, macro_f1=.6)
        self.main_protocol = dict(self.protocol, smote=True)
        self.reference = dict(protocol=self.protocol, datasets=[self.old],
                              source_report='baseline.html', source_sha256='b' * 64)

    def result(self):
        return compare_models([self.new], self.main_protocol, self.reference)['rows'][0]

    def test_primary_match_and_missing_repeated_audit_are_explicit(self):
        result = self.result()
        self.assertEqual(result['status'], 'matched')
        self.assertAlmostEqual(result['deltas_pp']['accuracy'], 20)
        self.assertIsNone(result['checks']['repeated_split_indices'])
        self.assertEqual(result['baseline']['five_split_macro_f1_mean'], .5)
        self.assertNotIn('train_row_index', result['baseline'])
        self.assertNotIn('resources', result['baseline'])
        self.assertEqual(result['baseline']['test_rows'], 2)

    def test_incompatible_input_split_target_or_protocol_never_emits_deltas(self):
        cases = [('input_sha256', 'c' * 64), ('test_row_index', [3, 1]),
                 ('target', 'other'), ('classes', ['Maybe', 'Yes'])]
        for field, value in cases:
            with self.subTest(field=field):
                original = self.new[field]
                self.new[field] = value
                self.assertEqual(self.result()['status'], 'incompatible')
                self.assertFalse(self.result()['deltas_pp'])
                self.new[field] = original
        self.main_protocol['random_state'] = 43
        self.assertEqual(self.result()['status'], 'incompatible')

    def test_feature_selection_is_disclosed_as_pipeline_difference(self):
        self.new['feature_names'] = ['one']
        result = self.result()
        self.assertEqual(result['status'], 'matched')
        self.assertFalse(result['checks']['feature_names'])
        self.assertIn('Predictor selection differs', ' '.join(result['notes']))

    def test_missing_incident_baseline_has_no_scores_or_deltas(self):
        self.new['task_kind'] = 'incident_detection'
        result = self.result()
        self.assertEqual(result['status'], 'unmatched')
        self.assertIsNone(result['baseline'])
        self.assertFalse(result['deltas_pp'])

    def test_no_reference_still_renders_unmatched_main_models(self):
        self.new['incident_labels_simulated'] = True
        result = compare_models([self.new], self.main_protocol, None)['rows'][0]
        self.assertEqual(result['status'], 'unmatched')
        self.assertIsNone(result['baseline'])
        self.assertEqual(result['enhanced']['test_rows'], 2)
        self.assertEqual(result['enhanced']['accuracy'], .7)
        self.assertTrue(result['enhanced']['incident_labels_simulated'])

    def test_smote_baseline_and_changed_fixed_model_are_incompatible(self):
        self.protocol['smote'] = True
        result = self.result()
        self.assertEqual(result['status'], 'incompatible')
        self.assertNotIn('verified', result['audit_scope'].lower())
        self.protocol['smote'] = False
        self.protocol['n_estimators'] = self.main_protocol['n_estimators'] = 50
        self.assertEqual(self.result()['status'], 'incompatible')

    def test_failed_and_nonfinite_scores_are_unavailable(self):
        self.new['status'] = 'failed'
        self.assertEqual(self.result()['status'], 'unavailable')
        self.assertIsNone(self.result()['enhanced']['accuracy'])
        self.new['status'] = 'completed'
        self.new['accuracy'] = float('nan')
        self.assertEqual(self.result()['status'], 'unavailable')

    def test_repeated_split_audit_mismatch_is_incompatible(self):
        audit = [dict(split_seed=seed, train_row_index=[0, 1, 2], test_row_index=[3, 4])
                 for seed in self.protocol['split_seeds']]
        self.old['consistency_audit'] = copy.deepcopy(audit)
        self.new['consistency_audit'] = copy.deepcopy(audit)
        self.assertTrue(self.result()['checks']['repeated_split_indices'])
        self.new['consistency_audit'][2]['test_row_index'] = [3, 1]
        self.assertEqual(self.result()['status'], 'incompatible')

    def test_repeated_score_seeds_must_match_the_declared_protocol(self):
        self.old['consistency_runs'][2]['split_seed'] = 90
        self.assertEqual(self.result()['status'], 'incompatible')
        self.assertFalse(self.result()['deltas_pp'])

    def test_incomplete_consistency_does_not_emit_repeated_scores(self):
        self.old['consistency_status'] = 'failed'
        result = self.result()
        self.assertEqual(result['status'], 'matched')
        self.assertIsNone(result['baseline']['five_split_accuracy_mean'])
        self.assertNotIn('five_split_accuracy_mean', result['deltas_pp'])

    def test_html_and_snapshot_preserve_source_provenance_and_compact_data(self):
        payload = dict(protocol=self.protocol, datasets=[self.old])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'baseline.html'
            path.write_text('<script id="experiment-results" type="application/json">'
                            + json.dumps(payload) + '</script>', encoding='utf-8')
            reference = load_model_reference(path)
            self.assertEqual(reference['datasets'][0]['task_kind'], 'original')
            self.assertNotIn('graphs', reference['datasets'][0])
            self.assertNotIn('resources', reference['datasets'][0])
            snapshot = Path(directory) / 'snapshot.json'
            snapshot.write_text(json.dumps(reference), encoding='utf-8')
            restored = load_model_reference(snapshot)
            self.assertEqual(restored, reference)
            path.write_text('<script type="application/json" id="experiment-results">'
                            + json.dumps(dict(protocol=self.protocol, datasets=[self.old, self.old]))
                            + '</script>', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                load_model_reference(path)

    def test_missing_or_nonfinite_report_evidence_is_rejected(self):
        self.assertIsNone(load_model_reference(None))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'report.html'
            path.write_text('<html>No results</html>', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_model_reference(path)
            path.write_text('{"protocol":{},"datasets":[],"invalid":NaN}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                load_model_reference(path)


if __name__ == '__main__':
    unittest.main()
