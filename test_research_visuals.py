"""Probability alignment, undefined metrics, and leakage-resistant audit checks."""
import copy
import json
import unittest

import numpy as np
import pandas as pd

from research_visuals import (build_evaluation_visuals, capture_preprocessing,
                              render_research_visuals)


class EvaluationVisualTests(unittest.TestCase):
    def test_probability_columns_are_aligned_to_classifier_classes(self):
        # Classifier columns are deliberately reversed; column 0 is Yes.
        audit = build_evaluation_visuals({'positive_class': 'Yes'},
            [0, 0, 1, 1], [0, 1, 1, 1],
            [[.1, .9], [.6, .4], [.8, .2], [.9, .1]], ['No', 'Yes'], [1, 0])
        self.assertAlmostEqual(audit['roc']['binary_auc'], 1.0)
        yes = audit['classification_rows'][1]
        self.assertEqual((yes['TP'], yes['FP'], yes['FN'], yes['TN']), (2, 1, 0, 1))
        self.assertAlmostEqual(yes['precision'], 2 / 3)
        self.assertAlmostEqual(yes['specificity'], .5)
        self.assertEqual(audit['confusion_matrix'], [[1, 1], [0, 2]])
        json.dumps(audit, allow_nan=False)

    def test_multiclass_absent_test_class_is_explicitly_undefined(self):
        audit = build_evaluation_visuals({}, [0, 1, 0, 1], [0, 1, 1, 1],
            [[.7, .2, .1], [.1, .7, .2], [.4, .5, .1], [.1, .8, .1]], ['A', 'B', 'C'], [0, 1, 2])
        self.assertIsNone(audit['roc']['macro_ovr_auc'])
        self.assertIsNone(audit['roc']['curves'][2]['auc'])
        self.assertIn('positive and negative', audit['roc']['curves'][2]['reason'])
        self.assertFalse(audit['classification_rows'][2]['recall_defined'])
        self.assertFalse(audit['classification_rows'][2]['precision_defined'])

    def test_hard_labels_cannot_be_substituted_for_probabilities(self):
        with self.assertRaisesRegex(ValueError, 'Probability columns'):
            build_evaluation_visuals({}, [0, 1], [0, 1], [0, 1], ['No', 'Yes'])
        with self.assertRaisesRegex(ValueError, 'sum to one'):
            build_evaluation_visuals({}, [0, 1], [0, 1], [[.4, .2], [.1, .7]], ['No', 'Yes'])

    def test_all_twelve_analyses_have_visible_diagnostics_without_pooling(self):
        evaluation = build_evaluation_visuals({}, [0, 1], [0, 1], [[.9, .1], [.1, .9]], ['N', 'Y'])
        result = {'dataset': '<script>alert(1)</script>', 'target': 'different target', 'status': 'completed',
            'smote_settings': {'resampling_method': 'No resampling', 'balance_mode': 'none',
                'training_class_counts_before': {'N': 5, 'Y': 2},
                'training_class_counts_after': {'N': 5, 'Y': 2}},
            'research_visuals': evaluation, 'shap_status': 'completed',
            'shap_feature_importance': [{'feature': 'q1', 'question': 'Example question', 'mean_absolute_shap': .1}]}
        markup = render_research_visuals([copy.deepcopy(result) for _ in range(12)])
        self.assertEqual(markup.count('<h4>Held-out confusion matrix'), 12)
        self.assertEqual(markup.count('<h4>Classification report'), 12)
        self.assertEqual(markup.count('<h4>ROC-AUC'), 12)
        self.assertEqual(markup.count('<h4>Overall SHAP result for this fitted model'), 12)
        self.assertIn('No resampling selected', markup)
        self.assertNotIn('<script>alert', markup)
        self.assertNotIn(' id=', markup)


class PreprocessingAuditTests(unittest.TestCase):
    def test_actual_training_median_and_unseen_heldout_values_are_reported(self):
        train = pd.DataFrame({'category': [' a ', 'b', None], 'numeric': [1., 3., np.nan], 'constant': [1, 1, 1]})
        test = pd.DataFrame({'category': ['OUTER_ONLY'], 'numeric': [np.nan], 'constant': [5]})
        prepared_train = pd.DataFrame({'category': [1, 2, 0], 'numeric': [1., 3., 2.]})
        prepared_test = pd.DataFrame({'category': [-1], 'numeric': [2.]})
        original = train.copy(deep=True)
        audit = capture_preprocessing(train, test, prepared_train, prepared_test,
            {'category': {'0': '<missing>', '1': 'a', '2': 'b'}}, {'numeric': 2.},
            {'encoded_feature_names': ['a', 'b', 'missing', 'numeric'],
             'dropped_features': [{'feature': 'constant', 'reason': 'constant in training'}]})
        pd.testing.assert_frame_equal(train, original)
        numeric = next(row for row in audit['feature_rows'] if row['feature'] == 'numeric')
        self.assertEqual(numeric['test_before']['missing'], 1)
        self.assertEqual(numeric['test_after']['median'], 2.)
        self.assertEqual(numeric['training_after']['missing'], 0)
        category = audit['feature_rows'][0]
        self.assertEqual(category['test_unknown_count'], 1)
        self.assertNotIn('OUTER_ONLY', category['mapping'].values())
        self.assertEqual(audit['features_before'], 3)
        self.assertEqual(audit['features_after'], 2)
        json.dumps(audit, allow_nan=False)

    def test_added_audit_does_not_export_identifier_or_long_free_text_values(self):
        long_text = 'private answer ' * 20
        train = pd.DataFrame({'email': ['name@example.com', 'other@example.com'], 'question': [long_text, 'No']})
        encoded = pd.DataFrame({'email': [0, 1], 'question': [0, 1]})
        audit = capture_preprocessing(train, train, encoded, encoded,
            {'email': {'0': 'name@example.com', '1': 'other@example.com'},
             'question': {'0': long_text, '1': 'No'}}, {}, {})
        serialized = json.dumps(audit)
        self.assertNotIn('name@example.com', serialized)
        self.assertNotIn(long_text, serialized)
        self.assertIn('Identifier-like category omitted', serialized)


if __name__ == '__main__':
    unittest.main()
