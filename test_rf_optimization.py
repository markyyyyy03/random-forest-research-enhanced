import copy
import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from rf_optimization import CANDIDATES, RFOptimizationError, select_rf_configuration


class FixedPredictor:
    def __init__(self, values):
        self.values = values

    def predict(self, _):
        return self.values


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({'predictor': np.arange(18)}, index=np.arange(100, 118))
        self.y = np.array([0, 1, 2] * 6)
        self.encoder = LabelEncoder().fit(['A', 'B', 'C'])

    def run_search(self, callback=None):
        return select_rf_configuration(self.X, self.y, self.encoder,
                                       callback or self.constant_callback, seed=42)

    @staticmethod
    def constant_callback(train, validation, labels, encoder, config):
        return FixedPredictor(np.zeros(len(validation), dtype=int)), validation, {}, {}, {}, validation

    def test_each_candidate_refits_only_disjoint_inner_rows_and_audits_source_indices(self):
        observations = []

        def spy(train, validation, labels, encoder, config):
            observations.append((train.index.tolist(), validation.index.tolist(), labels.tolist()))
            self.assertFalse(set(train.index).intersection(validation.index))
            self.assertEqual(set(train.index) | set(validation.index), set(self.X.index))
            self.assertTrue(np.array_equal(labels, self.y[self.X.index.get_indexer(train.index)]))
            # A fitted transformation may mutate its copy without contaminating another fold.
            train.iloc[0, 0] = -10000
            return self.constant_callback(train, validation, labels, encoder, config)

        selected, audit = self.run_search(spy)
        self.assertEqual(len(observations), 8 * 3)
        self.assertEqual(audit['fit_attempt_count'], 24)
        self.assertEqual(audit['actual_rf_fit_count'], 24)
        self.assertEqual(audit['outer_training_row_index'], self.X.index.tolist())
        self.assertFalse(audit['test_data_used_for_selection'])
        self.assertEqual(len(audit['folds']), 3)
        self.assertTrue((self.X['predictor'] >= 0).all())
        for fold in audit['folds']:
            self.assertFalse(set(fold['train_row_index']) & set(fold['validation_row_index']))
            self.assertEqual(set(fold['train_row_index']) | set(fold['validation_row_index']), set(self.X.index))

    def test_ties_deterministically_retain_fixed_original_and_return_independent_copy(self):
        selected, audit = self.run_search()
        selected_again, audit_again = self.run_search()
        self.assertEqual(selected, CANDIDATES[0])
        self.assertEqual(audit['selected_candidate_index'], 0)
        self.assertEqual(selected_again, selected)
        self.assertEqual(audit_again, audit)
        selected['rf_params']['max_depth'] = 123
        self.assertEqual(CANDIDATES[0]['rf_params']['max_depth'], 10)
        self.assertEqual(audit['selected_config']['rf_params']['max_depth'], 10)

    def test_validation_objective_selects_candidate_and_retains_all_class_macro_f1(self):
        # Validation labels are reconstructed solely by this test spy, not sent
        # to fit_candidate by the production selector.
        def spy(train, validation, labels, encoder, config):
            actual = self.y[self.X.index.get_indexer(validation.index)]
            predictions = actual if config == CANDIDATES[5] else np.zeros(len(validation), dtype=int)
            return FixedPredictor(predictions), validation, {}, {}, {}, validation

        selected, audit = self.run_search(spy)
        self.assertEqual(selected, CANDIDATES[5])
        self.assertEqual(audit['selected_mean_score'], 1.0)
        self.assertLess(audit['candidates'][0]['mean_macro_f1'], .3)

    def test_fold_count_adapts_to_rare_training_class(self):
        self.y = np.array([0, 1] + [2] * 14 + [0, 1])
        _, audit = self.run_search()
        self.assertEqual(audit['inner_folds'], 2)
        self.assertEqual(audit['actual_rf_fit_count'], 16)
        for fold in audit['folds']:
            self.assertEqual(fold['train_class_counts']['A'], 1)
            self.assertEqual(fold['train_class_counts']['B'], 1)

    def test_insufficient_class_support_retains_fixed_with_explicit_reason_without_fits(self):
        self.y = np.array([0, 1] + [2] * 16)

        def forbidden(*args):
            self.fail('Insufficient-support fallback must not run inner fits')

        selected, audit = self.run_search(forbidden)
        self.assertEqual(selected, CANDIDATES[0])
        self.assertEqual(audit['status'], 'fixed_fallback')
        self.assertIn('Insufficient', audit['fallback_reason'])
        self.assertEqual(audit['fit_attempt_count'], 0)

    def test_failed_candidate_is_excluded_and_error_recorded(self):
        def spy(train, validation, labels, encoder, config):
            if config == CANDIDATES[0]:
                raise ValueError('sampler cannot fit rare class')
            return self.constant_callback(train, validation, labels, encoder, config)

        selected, audit = self.run_search(spy)
        self.assertEqual(selected, CANDIDATES[1])
        self.assertEqual(audit['candidates'][0]['status'], 'failed')
        self.assertIn('sampler cannot fit', audit['candidates'][0]['error'])
        self.assertEqual(audit['fit_attempt_count'], 22)
        self.assertEqual(audit['actual_rf_fit_count'], 21)

    def test_all_failed_candidates_raise_with_complete_failure_audit(self):
        def fail(*args):
            raise RuntimeError('no fit')

        with self.assertRaises(RFOptimizationError) as caught:
            self.run_search(fail)
        self.assertEqual(caught.exception.audit['status'], 'failed')
        self.assertEqual(caught.exception.audit['fit_attempt_count'], 8)
        self.assertEqual(caught.exception.audit['actual_rf_fit_count'], 0)
        self.assertTrue(all(row['status'] == 'failed' for row in caught.exception.audit['candidates']))

    def test_invalid_prediction_rejects_candidate_even_after_fit(self):
        def invalid(train, validation, labels, encoder, config):
            return FixedPredictor(np.full(len(validation), 42)), validation, {}, {}, {}, validation

        with self.assertRaises(RFOptimizationError) as caught:
            self.run_search(invalid)
        self.assertIn('invalid validation predictions', caught.exception.audit['candidates'][0]['error'])
        self.assertEqual(caught.exception.audit['actual_rf_fit_count'], 8)

    def test_input_integrity_rejects_row_mismatch_and_duplicate_indices(self):
        with self.assertRaises(ValueError):
            select_rf_configuration(self.X, self.y[:-1], self.encoder, self.constant_callback)
        broken = self.X.copy()
        broken.index = [100] * len(broken)
        with self.assertRaisesRegex(ValueError, 'unique source'):
            select_rf_configuration(broken, self.y, self.encoder, self.constant_callback)


if __name__ == '__main__':
    unittest.main()
