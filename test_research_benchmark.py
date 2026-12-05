"""Checks for paired source rows, training-only selection and real-row scaling."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd

import research_benchmark as benchmark


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.temp.name)
        rng = np.random.default_rng(2026)
        n = 120
        target = np.array(['A']*80+['B']*40)
        pd.DataFrame({'signal':(target=='B').astype(int)+rng.normal(0,.3,n),
                      'category':rng.choice(['a','b','c'],n),
                      'target':target}).to_excel(cls.data/'Toy.xlsx',index=False,sheet_name='Data')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def job(self,**changes):
        values=dict(main_path=str(Path(__file__).with_name('random_forest_smote_shap_security_recall_advanced.py')),
                    task=['Toy.xlsx','public','Data','target'],data_dir=str(self.data),
                    dataset='Toy.xlsx',target='target',variant='test',balance=False,optimization=False,
                    seed=42,repeat=1,fraction=1.0,run_order=1,kind='ablation',measure_shap=False)
        values.update(changes)
        return values

    def test_paired_rows_are_unchanged_when_balancing_switches(self):
        off=benchmark._run_cell(self.job())
        on=benchmark._run_cell(self.job(balance=True))
        self.assertEqual(off['status'],'completed',off.get('reason'))
        self.assertEqual(on['status'],'completed',on.get('reason'))
        self.assertEqual(off['split_fingerprint'],on['split_fingerprint'])
        self.assertEqual(off['test_row_index'],on['test_row_index'])
        self.assertFalse(set(on['train_row_index']) & set(on['test_row_index']))
        self.assertEqual(off['train_class_counts_before'],off['train_class_counts_after'])
        self.assertGreater(on['resampled_training_rows'],on['train_rows'])
        self.assertEqual(len(set(on['train_class_counts_after'].values())),1)
        matrix=np.asarray(on['confusion_matrix'])
        self.assertEqual(matrix.sum(),on['test_rows'])

    def test_cv_uses_only_outer_training_rows(self):
        saved=benchmark.SEARCH_RF
        try:
            benchmark.SEARCH_RF=tuple(dict(benchmark.FIXED_RF,n_estimators=12,max_depth=depth)
                                      for depth in (2,5))
            result=benchmark._run_cell(self.job(optimization=True))
        finally:
            benchmark.SEARCH_RF=saved
        self.assertEqual(result['status'],'completed',result.get('reason'))
        audit=result['optimization_audit']
        outer=set(result['train_row_index'])
        test=set(result['test_row_index'])
        self.assertEqual(audit['candidate_count'],2)
        self.assertFalse(audit['test_data_used_for_selection'])
        for fold in audit['folds']:
            train=set(fold['train_row_index']); valid=set(fold['validation_row_index'])
            self.assertEqual(train|valid,outer)
            self.assertFalse(train&valid)
            self.assertFalse((train|valid)&test)

    def test_scaling_uses_unique_original_rows_and_fixed_holdout(self):
        full=benchmark._run_cell(self.job(kind='scalability',balance=True))
        small=benchmark._run_cell(self.job(kind='scalability',balance=True,fraction=.25))
        self.assertEqual(small['status'],'completed',small.get('reason'))
        self.assertEqual(full['held_out_fingerprint'],small['held_out_fingerprint'])
        self.assertLess(small['train_rows'],full['train_rows'])
        self.assertEqual(len(set(small['train_row_index'])),small['train_rows'])
        self.assertTrue(set(small['train_row_index']) <= set(full['train_row_index']))

    def test_unsupported_subset_is_explicit_and_invalid_contrast_rejected(self):
        with self.assertRaises(ValueError):
            benchmark._subset_positions(np.array([0]*20+[1]*2),.25,42)
        row=dict(dataset='x',target='y',seed=42,repeat=1,kind='ablation',status='completed',
                 balance=False,optimization=False,split_fingerprint='a',input_sha256='x')
        changed=dict(row,balance=True,split_fingerprint='b')
        with self.assertRaises(ValueError): benchmark._deltas([row,changed])

    def test_nonfinite_roc_auc_is_unavailable(self):
        for value in (float('nan'),float('inf')):
            with self.subTest(value=value), patch('sklearn.metrics.roc_auc_score',return_value=value):
                result=benchmark._measure_scores(np.array([0,1]),np.array([0,1]),
                                                 np.array([[.9,.1],[.1,.9]]),['A','B'])
            self.assertIsNone(result['roc_auc'])
            self.assertEqual(result['roc_auc_status'],'unavailable')

    def test_shap_failure_keeps_predictive_contrast_and_renders(self):
        def unavailable(): raise RuntimeError('deliberate explanation setup failure')
        explanation=benchmark._measure_shap(SimpleNamespace(ensure_plotting=unavailable),None,
                                             None,['A','B'],np.array([0,1]),None,1.0,1.0)
        self.assertEqual(explanation['status'],'failed')
        self.assertIn('deliberate explanation',explanation['reason'])
        row=dict(dataset='x',target='y',seed=42,repeat=1,kind='ablation',status='completed',reason='',
                 variant='RF baseline',fraction=1,train_rows=4,test_rows=2,balance=False,
                 optimization=False,split_fingerprint='a',input_sha256='x',accuracy=1.,macro_f1=1.,
                 fit_seconds=.1,fit_resources={'sampled_peak_rss_mib':10})
        changed=dict(row,balance=True,shap_ablation=explanation)
        self.assertEqual(len(benchmark._deltas([row,changed])),1)
        self.assertEqual(benchmark._benchmark_status([row,changed]),'partial')
        rendered=benchmark.render_benchmark_section(dict(protocol={},runs=[changed],
                      paired_component_changes=[],limitations=[]))
        self.assertIn('deliberate explanation setup failure',rendered)
        self.assertIn('N/A',rendered)

    def test_partial_scaling_keeps_valid_measurement_visual(self):
        row=dict(dataset='x.xlsx',target='y',kind='scalability',status='completed',train_rows=10,
                 fit_seconds=.2,fit_resources={'sampled_peak_rss_mib':10})
        with tempfile.TemporaryDirectory() as folder:
            figures=benchmark._figures({'runs':[row]},Path(folder))
            self.assertEqual(len(figures),1)
            self.assertTrue((Path(folder)/figures[0]['filename']).is_file())
            self.assertIn('Fewer than 3 supported sizes',figures[0]['caption'])


if __name__=='__main__':
    unittest.main()
