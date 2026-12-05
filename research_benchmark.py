"""Paired, newly executed component ablations and finite-data scaling checks.

This module never substitutes recorded report timings for fresh measurements.
Every fit cell runs sequentially in its own spawned process. The parent program
may call ``run_benchmarks`` after its ordinary analyses, or use this module's CLI.
"""
from __future__ import annotations

import argparse
import base64
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import html
import importlib.util
import io
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import sys


FIXED_RF = dict(n_estimators=200, max_depth=10, max_features='sqrt',
                min_samples_leaf=1, class_weight=None)
# Exactly the same RF settings in both sampling arms; class weights stay off.
SEARCH_RF = (
    FIXED_RF,
    dict(n_estimators=300, max_depth=None, max_features='sqrt', min_samples_leaf=1, class_weight=None),
    dict(n_estimators=300, max_depth=None, max_features=.5, min_samples_leaf=2, class_weight=None),
    dict(n_estimators=300, max_depth=6, max_features=1.0, min_samples_leaf=4, class_weight=None),
)
VARIANTS = (
    ('RF baseline', False, False),
    ('RF + SMOTE-family', True, False),
    ('RF + CV selection', False, True),
    ('RF + SMOTE-family + CV selection', True, True),
)


def _json_value(value):
    if hasattr(value, 'item'):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _indices(frame):
    return [value.item() if hasattr(value, 'item') else value for value in frame.index]


def _digest(values):
    return hashlib.sha256(json.dumps(values, default=_json_value, sort_keys=True).encode()).hexdigest()


def _load_main(path):
    path = Path(path).resolve()
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('rf_research_benchmark_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _subset_positions(y, fraction, seed):
    """Return an original-row-only stratified subset or an explicit support error."""
    import numpy as np
    from sklearn.model_selection import train_test_split
    if not 0 < fraction <= 1:
        raise ValueError('Training fractions must be in (0, 1]')
    positions = np.arange(len(y))
    size = int(len(y) * fraction)
    if size >= len(y):
        chosen = positions
    else:
        chosen, _ = train_test_split(positions, train_size=size, random_state=seed, stratify=y)
    labels, counts = np.unique(np.asarray(y)[chosen], return_counts=True)
    if len(labels) != len(np.unique(y)) or counts.min() < 2:
        raise ValueError('Training subset lacks two original rows per class for SMOTE-family fitting')
    return np.sort(chosen)


def _measure_scores(y_test, predicted, probability, classes):
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
    labels = np.arange(len(classes))
    report = classification_report(y_test, predicted, labels=labels,
                                   target_names=[str(v) for v in classes], zero_division=0, output_dict=True)
    result = dict(accuracy=float(accuracy_score(y_test, predicted)),
                  macro_precision=float(report['macro avg']['precision']),
                  macro_recall=float(report['macro avg']['recall']),
                  macro_f1=float(report['macro avg']['f1-score']),
                  weighted_f1=float(report['weighted avg']['f1-score']),
                  classification_report=report,
                  confusion_matrix=confusion_matrix(y_test, predicted, labels=labels).tolist())
    try:
        if len(classes) == 2:
            result['roc_auc'] = float(roc_auc_score(y_test, probability[:, 1]))
        else:
            result['roc_auc'] = float(roc_auc_score(y_test, probability, labels=labels,
                                                   average='macro', multi_class='ovr'))
        if not np.isfinite(result['roc_auc']):
            raise ValueError('ROC-AUC is nonfinite for this held-out class support')
        result['roc_auc_status'] = 'completed'
    except ValueError as error:
        result.update(roc_auc=None, roc_auc_status='unavailable', roc_auc_reason=str(error))
    return result


def _measure_shap(module, clf, model_test, class_names, predicted, probability, accuracy, macro_f1):
    """Keep explanation failure separate from valid predictive measurements."""
    import numpy as np
    record = dict(status='failed', reason='', off_seconds=0.0,
                  explanation_rows=len(predicted), accuracy_off=accuracy,
                  macro_f1_off=macro_f1,
                  scope='Same fitted fixed balanced model and held-out rows; dense expansion and Tree SHAP only; imports and plot rendering excluded',
                  interpretation='SHAP explains predictions; it does not improve this fitted classifier or its scores.')
    try:
        # Import/setup is excluded. Dense expansion and contributions for every
        # held-out row are measured together.
        module.ensure_plotting()
        with module.StageMeasurement(process_role='fresh_sequential_benchmark_cell') as measured:
            dense_test = model_test.toarray() if hasattr(model_test, 'toarray') else np.asarray(model_test)
            values, base, error = module.explain_model(clf, dense_test, class_names)
        after = clf.predict(model_test)
        after_probability = clf.predict_proba(model_test)
        if not (np.array_equal(predicted, after) and np.array_equal(probability, after_probability)):
            raise ValueError('Explanation changed fitted-model predictions')
        record.update(status='completed', on_seconds=measured.elapsed,
                      resources=measured.as_dict(), explained_encoded_features=dense_test.shape[1],
                      max_additivity_error=error, predictions_identical=True,
                      probabilities_identical=True, accuracy_on=accuracy, macro_f1_on=macro_f1)
    except Exception as error:
        record['reason'] = f'{type(error).__name__}: {error}'
    return record


def _benchmark_status(runs):
    return 'completed' if all(
        row['status'] in {'completed', 'skipped'} and
        (not row.get('shap_ablation') or row['shap_ablation']['status'] == 'completed')
        for row in runs) else 'partial'


def _run_cell(job):
    # Fixed computational budget is an implementation control, not a thesis row.
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    import numpy as np
    from threadpoolctl import threadpool_limits
    result = {key: job[key] for key in ('kind', 'dataset', 'target', 'variant', 'balance',
                                       'optimization', 'seed', 'repeat', 'fraction', 'run_order')}
    result.update(status='failed', reason='')
    try:
        module = _load_main(job['main_path'])
        module.ensure_ml()
        module.SEED = int(job['seed'])
        filename, dataset_type, sheet, target = job['task']
        X, y, encoder, details = module.load_dataset(filename, dataset_type, sheet, target, job['data_dir'])
        X_train, X_test, y_train, y_test = module.train_test_split(
            X, y, test_size=.3, random_state=job['seed'], stratify=y)
        outer_train = _indices(X_train)
        test_rows = _indices(X_test)
        if job['fraction'] < 1:
            try:
                subset = _subset_positions(y_train, job['fraction'], job['seed'])
            except ValueError as error:
                result.update(status='skipped', reason=str(error), test_row_index=test_rows,
                              outer_train_row_index=outer_train, input_sha256=details['input_sha256'])
                return result
            X_train, y_train = X_train.iloc[subset].copy(), y_train[subset].copy()
        if set(_indices(X_train)) & set(test_rows):
            raise ValueError('Training/test source rows overlap')
        result.update(input_sha256=details['input_sha256'],
                      incident_labels_simulated=details.get('incident_labels_simulated', False),
                      train_row_index=_indices(X_train), outer_train_row_index=outer_train,
                      test_row_index=test_rows, train_rows=len(X_train), test_rows=len(X_test),
                      split_fingerprint=_digest([outer_train, test_rows]),
                      held_out_fingerprint=_digest(test_rows), class_labels=encoder.classes_.tolist())
        balance_mode = 'smote' if job['balance'] else 'none'
        config = dict(balance_mode=balance_mode, rf_params=deepcopy(FIXED_RF))
        with threadpool_limits(limits=1):
            with module.StageMeasurement(process_role='fresh_sequential_benchmark_cell') as measured:
                if job['optimization']:
                    import rf_optimization
                    saved = rf_optimization.CANDIDATES
                    try:
                        rf_optimization.CANDIDATES = tuple(
                            dict(balance_mode=balance_mode, rf_params=deepcopy(params)) for params in SEARCH_RF)
                        def fit_candidate(train, validation, labels, label_encoder, candidate):
                            return module.fit_rf_with_smote(train, validation, labels, label_encoder,
                                                            'categorical', candidate, job['seed'])
                        config, audit = rf_optimization.select_rf_configuration(
                            X_train, y_train, encoder, fit_candidate, seed=job['seed'])
                    finally:
                        rf_optimization.CANDIDATES = saved
                    result['optimization_audit'] = audit
                fitted = module.fit_rf_with_smote(X_train, X_test, y_train, encoder,
                                                 'categorical', config, job['seed'])
            clf, _, _, _, settings, model_test = fitted
            result['fit_resources'] = measured.as_dict()
            result['fit_seconds'] = measured.elapsed
            latencies = []
            predicted = clf.predict(model_test)
            for _ in range(5):
                import time
                started = time.perf_counter()
                clf.predict(model_test)
                latencies.append(time.perf_counter() - started)
            probability = clf.predict_proba(model_test)
            result['prediction_batch_seconds'] = float(np.median(latencies))
            result['prediction_per_record_seconds'] = result['prediction_batch_seconds'] / len(y_test)
            result.update(_measure_scores(y_test, predicted, probability, encoder.classes_))
            result.update(selected_config=config, train_class_counts_before=settings['training_class_counts_before'],
                          train_class_counts_after=settings['training_class_counts_after'],
                          resampled_training_rows=settings['resampled_training_rows'],
                          sampler=settings['resampling_method'], forest_storage=module.forest_storage(clf),
                          prediction_fingerprint=_digest(predicted.tolist()))
            if job.get('measure_shap'):
                result['shap_ablation'] = _measure_shap(
                    module, clf, model_test, encoder.classes_.tolist(), predicted,
                    probability, result['accuracy'], result['macro_f1'])
        result.update(status='completed', reason='')
    except Exception as error:
        result.update(reason=f'{type(error).__name__}: {error}')
    return result


def _deltas(rows):
    """Compute paired component contrasts; never compare unlike held-out rows."""
    groups = {}
    for row in rows:
        if row['kind'] == 'ablation' and row['status'] == 'completed':
            groups.setdefault((row['dataset'], row['target'], row['seed'], row['repeat']), {})[
                (row['balance'], row['optimization'])] = row
    contrasts = []
    for (dataset, target, seed, repeat), group in groups.items():
        for factor, other, before, after in (
            ('SMOTE-family', 'CV off', (False, False), (True, False)),
            ('SMOTE-family', 'CV on', (False, True), (True, True)),
            ('CV selection', 'SMOTE-family off', (False, False), (False, True)),
            ('CV selection', 'SMOTE-family on', (True, False), (True, True))):
            if before not in group or after not in group:
                continue
            a, b = group[before], group[after]
            if a['split_fingerprint'] != b['split_fingerprint'] or a['input_sha256'] != b['input_sha256']:
                raise ValueError('Cannot compare different source data or outer split rows')
            contrasts.append(dict(dataset=dataset, target=target, seed=seed, repeat=repeat,
                                  component=factor, other_condition=other,
                                  accuracy_change_pp=100*(b['accuracy']-a['accuracy']),
                                  macro_f1_change_pp=100*(b['macro_f1']-a['macro_f1']),
                                  fit_seconds_change=b['fit_seconds']-a['fit_seconds'],
                                  sampled_peak_rss_mib_change=(b['fit_resources']['sampled_peak_rss_mib']-
                                                             a['fit_resources']['sampled_peak_rss_mib'])))
    return contrasts


def _export(data, output_dir):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'research_benchmarks.json').write_text(json.dumps(data, indent=2, default=_json_value), encoding='utf-8')
    columns = ['dataset', 'target', 'kind', 'variant', 'seed', 'repeat', 'fraction', 'status', 'reason',
               'train_rows', 'test_rows', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
               'weighted_f1', 'roc_auc', 'fit_seconds', 'prediction_batch_seconds']
    with (folder / 'research_benchmarks.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(data['runs'])
    contrasts = data['paired_component_changes']
    if contrasts:
        with (folder / 'paired_component_changes.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(contrasts[0]))
            writer.writeheader()
            writer.writerows(contrasts)
    # Save figures as native shareable images, plus embed the exact same figures.
    data['figures'] = _figures(data, folder)
    (folder / 'research_benchmarks.json').write_text(json.dumps(data, indent=2, default=_json_value), encoding='utf-8')
    report = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
              'content="width=device-width, initial-scale=1"><title>Controlled ablation and scaling</title>'
              '<style>body{font:16px/1.6 Arial,sans-serif;max-width:1180px;margin:30px auto;padding:0 20px}'
              'table{border-collapse:collapse;width:100%;font-size:12px}th,td{border:1px solid #ccd3df;'
              'padding:7px;text-align:left}thead{background:#edf2f8}img{max-width:100%}section{margin:36px 0}'
              '.rb-scroll{overflow:auto}figure{margin:25px 0}figcaption{font-size:13px;color:#334155}'
              '</style></head><body>' + render_benchmark_section(data) + '</body></html>')
    (folder / 'research_benchmarks.html').write_text(report, encoding='utf-8')


def run_benchmarks(main_module, task_specs=None, data_dir=None, output_dir=None, options=None):
    """Run all requested cells freshly, and return auditable JSON-compatible data.

    options: seeds=(42,), repeats=1, fractions=(.25,.5,1), include_shap=True,
    include_ablation=True, include_scalability=True. Full existing forest sizes
    are used. More seeds/repeats improve stability but take longer.
    """
    settings = dict(seeds=[42], repeats=1, fractions=[.25, .5, 1.0], include_shap=True,
                    include_ablation=True, include_scalability=True)
    settings.update(options or {})
    if output_dir is not None and (Path(output_dir)/'research_benchmarks.json').exists():
        raise FileExistsError('Benchmark evidence already exists; choose a new output directory')
    if not settings['seeds'] or int(settings['repeats']) < 1:
        raise ValueError('At least one seed and one repeat are required')
    fractions = sorted(set(float(v) for v in settings['fractions']))
    if settings['include_scalability'] and (len(fractions) < 3 or any(not 0 < v <= 1 for v in fractions)):
        raise ValueError('Scalability requires at least three distinct original-training fractions in (0,1]')
    tasks = list(task_specs if task_specs is not None else list(main_module.DATASETS) + list(main_module.SECURITY_DATASETS))
    jobs = []
    for seed in settings['seeds']:
        for repeat in range(1, int(settings['repeats'])+1):
            for task in tasks:
                shared = dict(main_path=str(Path(main_module.__file__).resolve()), task=list(task),
                              data_dir=str(Path(data_dir).resolve()) if data_dir is not None else None,
                              dataset=task[0], target=task[3], seed=int(seed), repeat=repeat)
                if settings['include_ablation']:
                    variants = list(VARIANTS)
                    random.Random(int(seed)+repeat).shuffle(variants)
                    for name, balance, optimization in variants:
                        jobs.append(dict(shared, kind='ablation', variant=name, balance=balance,
                                         optimization=optimization, fraction=1.0,
                                         measure_shap=bool(settings['include_shap'] and balance and not optimization)))
                if settings['include_scalability']:
                    # Hold the model specification fixed: size, rather than search,
                    # is the independent variable in these finite-data fits.
                    for fraction in fractions:
                        jobs.append(dict(shared, kind='scalability', variant='Fixed RF + SMOTE-family',
                                         balance=True, optimization=False, fraction=fraction, measure_shap=False))
    runs = []
    for order, job in enumerate(jobs, start=1):
        job['run_order'] = order
        print(f'  Research benchmark {order}/{len(jobs)}: {job["dataset"]} | '
              f'{job["kind"]} | {job["variant"]} | fraction={job["fraction"]}', flush=True)
        # A separate executor per cell guarantees process/cache isolation even on
        # Python versions without max_tasks_per_child.
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as executor:
            result = executor.submit(_run_cell, job).result()
        runs.append(result)
    data = dict(schema_version=1, generated_at_utc=datetime.now(timezone.utc).isoformat(),
                status=_benchmark_status(runs),
                protocol=dict(settings, outer_training_ratio=.7, outer_testing_ratio=.3,
                              task_count=len(tasks), fixed_rf=FIXED_RF, cv_rf_candidates=list(SEARCH_RF),
                              model_source_sha256=hashlib.sha256(Path(main_module.__file__).read_bytes()).hexdigest(),
                              benchmark_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              split_policy='Identical stratified outer source-row split within each task and seed',
                              preparation_scope='All learned preprocessing and resampling refitted on training rows only; inside each CV fold for selection',
                              selection_objective='0.5 * accuracy + 0.5 * macro F1',
                              candidate_policy='Four identical RF candidates in each balance arm; class weights off to isolate resampling',
                              timing_scope='Fit time includes training preparation, optional sampler, optional inner search and final forest; imports, data loading, plot rendering and process startup excluded',
                              memory_scope='Sampled current-cell process RSS, not whole-system RAM; includes loaded libraries. A 10 ms sampler can miss short peaks.',
                              prediction_scope='Median of five RF-only batches on already encoded held-out rows',
                              isolation='Fresh sequential process per variant and size with a fixed computational budget',
                              scaling_scope='Stratified subsets of original outer-training rows only; no duplicated or synthetic expansion to claim scale; full held-out test rows stay fixed',
                              shap_scope='Explanation on/off for the same fixed balanced fitted model. Imports and rendering excluded; probabilities checked unchanged.',
                              runtime_environment='The new benchmark run only; recorded historical report timings are not compared'),
                runs=runs, paired_component_changes=_deltas(runs), limitations=[
                    'Single-machine measurements and limited supplied dataset sizes cannot establish big-data scalability or general speedup.',
                    'One repeat/seed is a descriptive pilot; increase repeats and outer seeds for more stable cost and score comparisons.',
                    'Overlapping hold-outs across seeds are not independent cohorts; paired changes are descriptive, not significance tests.',
                    'Timing order and operating-system background activity may affect measurements despite fresh sequential process isolation.',
                    'Search time is intentionally part of optimized fit cost; this is not a comparison of forest fitting alone.',
                    'The ablation candidate roster isolates balancing and differs from the production eight-candidate mixed search.',
                    'Synthetic incident labels are independent simulation labels. Positive differences can arise by chance and do not establish real incident detection.',
                    'SHAP on/off changes explanation cost only. It is not a predictive component and receives no accuracy credit.',
                    'Failed and unsupported small-data cells remain visible; no value is fabricated or silently replaced.'
                ])
    if output_dir is not None:
        _export(data, output_dir)
    return data


def _figures(data, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = []
    complete = [r for r in data['runs'] if r['status']=='completed']
    tasks = list(dict.fromkeys((r['dataset'],r['target']) for r in complete))
    labels = {task: f'{index+1:02d} {Path(task[0]).stem[:23]}' for index,task in enumerate(tasks)}
    for dataset, target in tasks:
        selected = [r for r in complete if r['dataset']==dataset and r['target']==target]
        ablation = [r for r in selected if r['kind']=='ablation']
        scaling = [r for r in selected if r['kind']=='scalability']
        index = tasks.index((dataset,target))+1
        if ablation:
            fig, axes = plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
            names = [v[0] for v in VARIANTS]
            for axis, metric, title in ((axes[0],'macro_f1','Held-out macro F1'),(axes[1],'fit_seconds','Fit + preparation + optional search (s)')):
                values = [[r[metric] for r in ablation if r['variant']==name] for name in names]
                means = [sum(v)/len(v) if v else float('nan') for v in values]
                axis.bar(range(4),means,color=['#64748b','#0284c7','#f59e0b','#10b981'])
                axis.set_xticks(range(4),['RF','RF + balance','RF + CV','RF + balance\n+ CV'],rotation=12)
                axis.set_title(title)
                if metric=='macro_f1': axis.set_ylim(0,1)
            fig.suptitle(labels[(dataset,target)]+' — separate target: '+str(target)[:70],fontsize=10)
            filename=f'ablation_{index:02d}.png'
            fig.savefig(folder/filename,dpi=160); plt.close(fig)
            figures.append(dict(filename=filename,caption=f'{dataset} — {target}. Mean of the declared repeats/seeds; raw values and failures remain in the tables.'))
        if scaling:
            supported_sizes = len(set(r['train_rows'] for r in scaling))
            partial_note = (' Fewer than 3 supported sizes; insufficient for a trend or scalability claim.'
                            if supported_sizes < 3 else '')
            fig, axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
            for axis,metric,title in ((axes[0],'fit_seconds','Fit + preparation (s)'),(axes[1],'rss','Sampled process peak RSS (MiB)')):
                pairs=sorted((r['train_rows'],r['fit_resources']['sampled_peak_rss_mib'] if metric=='rss' else r[metric]) for r in scaling)
                axis.plot([p[0] for p in pairs],[p[1] for p in pairs],
                          'o' if supported_sizes == 1 else 'o-',color='#0369a1')
                axis.set(xlabel='Original training rows',ylabel=title,title=title)
            fig.suptitle(labels[(dataset,target)]+(' — partial size test' if supported_sizes < 3
                                                 else ' — finite-data scaling only'),fontsize=11)
            filename=f'scalability_{index:02d}.png'
            fig.savefig(folder/filename,dpi=160); plt.close(fig)
            figures.append(dict(filename=filename,caption=f'{dataset} — {target}. Original-row subsets; unchanged held-out test set. No big-data extrapolation.'+partial_note))
    for figure in figures:
        figure['image_data_uri']='data:image/png;base64,'+base64.b64encode((folder/figure['filename']).read_bytes()).decode('ascii')
    return figures


def render_benchmark_section(data):
    """Return a printable section for the ordinary report or a standalone page."""
    esc=lambda value: html.escape(str(value))
    def table(headers,rows):
        return '<div class="rb-scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    def num(value): return 'N/A' if value is None else f'{value:.4f}'
    content=['<section id="research-benchmarks"><h2>Controlled component ablation and finite-data scaling</h2>',
             '<p>These are newly executed paired experiments. Every task has its own target and unchanged held-out source rows; scores from different targets are not pooled. Both positive and negative changes are retained.</p>',
             '<h3>Declared protocol</h3>',table(['Control','Specification'],data['protocol'].items()),
             '<h3>All fresh runs, including skipped or failed cells</h3>']
    content.append(table(['Dataset / target','Experiment','Variant / training fraction','Seed / repeat','Status','Train / test rows','Accuracy','Macro F1','ROC-AUC','Fit time (s)','Sampled peak RSS (MiB)','Reason'],[
        [r['dataset']+' / '+r['target'],r['kind'],r['variant']+' / '+str(r['fraction']),str(r['seed'])+' / '+str(r['repeat']),r['status'],
         str(r.get('train_rows','N/A'))+' / '+str(r.get('test_rows','N/A')),num(r.get('accuracy')),num(r.get('macro_f1')),num(r.get('roc_auc')),num(r.get('fit_seconds')),
         num(r.get('fit_resources',{}).get('sampled_peak_rss_mib')),r.get('reason','')] for r in data['runs']]))
    content.extend(['<h3>Paired on/off changes</h3><p>Changes are on minus off. Score changes use percentage points; negative cost differences mean lower observed cost. A positive score change on one hold-out is descriptive evidence only.</p>',
                    table(['Dataset / target','Component switched on','Other setting','Seed / repeat','Accuracy change (pp)','Macro F1 change (pp)','Fit-time change (s)','Peak RSS change (MiB)'],[
                        [r['dataset']+' / '+r['target'],r['component'],r['other_condition'],str(r['seed'])+' / '+str(r['repeat']),num(r['accuracy_change_pp']),num(r['macro_f1_change_pp']),num(r['fit_seconds_change']),num(r['sampled_peak_rss_mib_change'])] for r in data['paired_component_changes']])])
    shap_rows=[r for r in data['runs'] if r.get('shap_ablation')]
    content.extend(['<h3>SHAP explanation on/off</h3><p>SHAP explains an already fitted forest. Its off condition has zero explanation work by definition. Successful checks verify unchanged predictions and scores. Failed explanations retain valid predictive results and show an explicit reason.</p>',table(['Dataset / target','Status / reason','Held-out rows','SHAP off / on (s)','Predictions / probabilities identical','Accuracy off / on','Macro F1 off / on'],[
        [r['dataset']+' / '+r['target'],r['shap_ablation']['status']+' / '+r['shap_ablation'].get('reason',''),r['shap_ablation'].get('explanation_rows',r.get('test_rows','N/A')),'0 / '+num(r['shap_ablation'].get('on_seconds')),str(r['shap_ablation'].get('predictions_identical','N/A'))+' / '+str(r['shap_ablation'].get('probabilities_identical','N/A')),num(r['accuracy'])+' / '+num(r['shap_ablation'].get('accuracy_on')),num(r['macro_f1'])+' / '+num(r['shap_ablation'].get('macro_f1_on'))] for r in shap_rows])])
    for figure in data.get('figures',[]):
        content.append('<figure><img alt="'+esc(figure['caption'])+'" src="'+figure['image_data_uri']+'"><figcaption>'+esc(figure['caption'])+'</figcaption></figure>')
    content.extend(['<h3>Limits of the benchmark</h3><ul>'+''.join('<li>'+esc(v)+'</li>' for v in data['limitations'])+'</ul></section>'])
    return ''.join(content)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=Path(__file__).with_name('random_forest_smote_shap_security_recall_advanced.py'))
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--task-index',type=int,nargs='+',help='Optional zero-based task indices; default all12')
    parser.add_argument('--no-shap',action='store_true')
    args=parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Choose a new, empty output directory to preserve earlier evidence')
    module=_load_main(args.model)
    tasks=list(module.DATASETS)+list(module.SECURITY_DATASETS)
    if args.task_index is not None:
        try: tasks=[tasks[index] for index in args.task_index]
        except IndexError: parser.error('Task index is outside the available task roster')
    data=run_benchmarks(module,tasks,args.data_dir,args.output_dir,
                        dict(seeds=args.seeds,repeats=args.repeats,include_shap=not args.no_shap))
    print('Saved:',args.output_dir.resolve()/'research_benchmarks.html')
    return 0 if data['status']=='completed' else 1


if __name__=='__main__':
    raise SystemExit(main())
