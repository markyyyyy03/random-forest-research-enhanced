"""Attachment and synthetic reproducibility checks independent of model scores."""
import tempfile
import unittest
import csv
from pathlib import Path
from unittest.mock import patch

from synthetic_generation_audit import simulated_value, reproducible_fraction, verify_questionnaire
from research_report import attach_research_sections, export_research_results
from research_visuals import build_evaluation_visuals


class ResearchIntegrationTests(unittest.TestCase):
    def test_partial_requested_benchmarks_signal_incomplete_run(self):
        from random_forest_smote_shap_security_recall_advanced import result_exit_status
        completed = [{'status':'completed','shap_status':'completed','consistency_status':'completed'}]
        self.assertEqual(result_exit_status(completed), 0)
        self.assertEqual(result_exit_status(completed, {'status':'completed'}), 0)
        self.assertEqual(result_exit_status(completed, {'status':'partial'}), 1)
        self.assertEqual(result_exit_status([{'status':'failed','shap_status':'not_run','consistency_status':'not_run'}]), 1)

    def test_generation_is_stable_and_field_specific(self):
        self.assertEqual(reproducible_fraction(123, 'ID1', 'field'), reproducible_fraction(123, 'ID1', 'field'))
        self.assertNotEqual(reproducible_fraction(123, 'ID1', 'field'), reproducible_fraction(124, 'ID1', 'field'))
        self.assertIn(simulated_value(123, 'ID1', 'edu_incident_past_12_months'), ['Yes', 'No'])
        self.assertIn(simulated_value(123, 'ID1', 'edu_ethics_scenario_01'), 'ABCD')
        self.assertIn(simulated_value(123, 'ID1', 'edu_privacy_awareness_01'), range(1, 6))

    def test_missing_simulation_files_are_explicit_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            audit = verify_questionnaire(folder)
        self.assertFalse(audit['all_verified'])
        self.assertEqual(len(audit['records']), 4)
        self.assertTrue(all(row['status'] == 'failed' and row.get('error') for row in audit['records']))

    def test_attachment_preserves_main_report_and_has_unique_ids(self):
        document = '<html><head></head><body><button type="button" data-panel="method">Method</button><script>const titles={method:\'Method and interpretation\'};</script><section id="rf-panel-method"></section><section id="dataset-1">Original results</section></body></html>'
        content = '<section id="local"><h2>Evidence</h2></section>'
        with patch('research_visuals.render_research_visuals', return_value=content), patch('research_context.render_context', return_value='<section>Environment</section>'):
            result = attach_research_sections(document, [], {})
        self.assertIn('Original results', result)
        self.assertEqual(result.count('id="dash-local"'), 1)
        self.assertEqual(result.count('id="paper-local"'), 1)
        self.assertIn('Not run for this report', result)
        self.assertIn('data-panel="evidence"', result)

    def test_paper_exports_preserve_true_false_counts_and_probability_auc(self):
        row = {'dataset':'fixture.xlsx', 'target':'label', 'type':'public',
               'status':'completed', 'classes':['No','Yes'], 'confusion_matrix':[[2,0],[1,1]],
               'smote_settings':{}, 'shap_status':'not_run'}
        row['research_visuals'] = build_evaluation_visuals(
            row, [0,1,1,0], [0,0,1,0], [[.9,.1],[.6,.4],[.2,.8],[.8,.2]], ['No','Yes'], [0,1])
        with tempfile.TemporaryDirectory() as folder:
            output = export_research_results([row], {}, Path(folder)/'report.html')
            with (output/'class_diagnostics.csv').open(encoding='utf-8-sig', newline='') as stream:
                diagnostics = list(csv.DictReader(stream))
            self.assertEqual((diagnostics[0]['TP'],diagnostics[0]['FP'],diagnostics[0]['FN'],diagnostics[0]['TN']), ('2','1','0','1'))
            with (output/'roc_auc_per_class.csv').open(encoding='utf-8-sig', newline='') as stream:
                auc = list(csv.DictReader(stream))
            self.assertEqual(len(auc), 2)
            self.assertTrue(all(float(r['auc']) == 1 for r in auc))
            figures = list((output/'paper_figures').glob('*.svg'))
            self.assertGreaterEqual(len(figures), 3)
            self.assertTrue(all('xmlns="http://www.w3.org/2000/svg"' in p.read_text(encoding='utf-8') for p in figures))


if __name__ == '__main__':
    unittest.main()
