"""Random Forest with training-only model selection and sparse one-hot inputs.

Training-only cross-validation selects RF settings and balancing; --fixed-model retains the earlier pipeline. Includes efficacy,
five-split consistency, runtime, memory, complexity, and SHAP explanations.
Each dataset trains its own models. All graphs stay inside the HTML file.
"""
from pathlib import Path
from uuid import uuid4
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import html
import io
import json
import os
from multiprocessing import get_context
import tempfile
import textwrap
import threading
import time

import numpy as np
import pandas as pd

import psutil
from threadpoolctl import threadpool_limits
from model_comparison import load_model_reference, compare_models
from model_comparison_report import attach_model_comparison
from rf_optimization import select_rf_configuration
from rf_optimization_report import attach_optimization_results
from research_visuals import capture_preprocessing, build_evaluation_visuals
from research_context import capture_environment
from research_report import attach_research_sections, export_research_results


# --------------------------- DATASET SETTINGS ---------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
SYNTHETIC_DATA_DIR = DATA_DIR
OUTPUT_DIR = BASE_DIR / 'outputs' / 'random_forest_advanced'
SEED = 42
SPLIT_SEEDS = [42, 43, 44, 45, 46]
MIB = 2 ** 20
MODEL_MEASUREMENT_ROLE = 'fresh_model_worker'
INDIA_FEATURES = [
    'Age_Group', 'Gender', 'Platform_Used', 'Privacy_Concern_Level',
    'Data_Utility_Importance', 'Trust_in_Platform', 'Awareness_of_Data_Rights',
    'Digital_Engagement_Level',
]
SYNTHETIC_COLUMNS = {
    'india_age_group': 'Age_Group', 'gender': 'Gender',
    'india_platform_used': 'Platform_Used',
    'india_privacy_concern': 'Privacy_Concern_Level',
    'india_utility_importance': 'Data_Utility_Importance',
    'india_platform_trust': 'Trust_in_Platform',
    'india_data_rights_awareness': 'Awareness_of_Data_Rights',
    'india_digital_engagement': 'Digital_Engagement_Level',
    'india_tradeoff_acceptance': 'Trade_Off_Acceptance',
}
# Filename, dataset type, worksheet, prediction target.
DATASETS = [
    ('Data Privacy form.xlsx', 'public', 'Form Responses 1',
     '2. How concerned are you about your privacy online?'),
    ('responses_english (1).xlsx', 'public', ' Data',
     'S4Q2) How do you assess the extent of your knowledge of basic '
     'cybersecurity, given the questions answered previously?'),
] + [
    (f'synthetic_dataset_{number:02d}.xlsx', 'synthetic', 'Data', 'Trade_Off_Acceptance')
    for number in range(1, 5)
]
SECURED_LABEL = 'Secured (no incident reported)'
INCIDENT_LABEL = 'Reported incident'
EDUCATION_INCIDENT_TARGET = 'edu_incident_past_12_months'
EDUCATION_AWARENESS = [f'edu_privacy_awareness_{number:02d}' for number in range(1, 8)]
EDUCATION_ETHICS = [f'edu_ethics_scenario_{number:02d}' for number in range(1, 4)]
EDUCATION_FEATURES = EDUCATION_AWARENESS + EDUCATION_ETHICS
SIMULATED_INCIDENT_OUTCOME = 'SIMULATED past-12-month incident classification'
EDUCATION_QUESTIONS = dict(zip(EDUCATION_FEATURES + [EDUCATION_INCIDENT_TARGET], [
    'I am concerned that the school or online platforms I use collect too much personal information about me.',
    'I read the privacy policy or terms of use before sharing my personal information on an app, website, or school portal.',
    'I know my rights as a data subject under the Data Privacy Act of 2012 (RA 10173), such as the right to access, correct, or object to the use of my data.',
    'I am aware of how my school stores and protects my personal and academic records.',
    'I check my privacy settings on social media and school platforms to control who can see my information.',
    'I would feel uneasy if my personal data were shared with third parties without my permission.',
    'I know who to contact (e.g., the school’s Data Protection Officer) if my personal data is misused or leaked.',
    'You are a class officer with access to a spreadsheet of your classmates’ names, contact numbers, and grades. A friend from another organization asks for the contact numbers for an event promotion. What would you do?',
    'While using a shared computer in the school lab, you notice a classmate left their student portal logged in, showing their grades and personal details. What would you do?',
    'Your professor asks you to use a free online tool to analyze student survey data that includes names and student numbers. The tool stores uploaded files on its own servers. What would you do?',
    'Have you experienced a data breach, identity theft, an online scam, or unauthorized access to a school or personal account in the past 12 months?',
]))
EDUCATION_LIKERT_LABELS = {
    '1': 'Strongly Disagree', '2': 'Disagree', '3': 'Neutral',
    '4': 'Agree', '5': 'Strongly Agree',
}
EDUCATION_ETHICS_OPTIONS = {
    'edu_ethics_scenario_01': {
        'A': 'Send the whole spreadsheet since it is for a good cause',
        'B': 'Send only the contact numbers without asking anyone',
        'C': 'Refuse and suggest they ask classmates for their consent, or go through the school',
        'D': 'Ignore the request',
    },
    'edu_ethics_scenario_02': {
        'A': 'Look through their information out of curiosity',
        'B': 'Take a screenshot to show other classmates',
        'C': 'Leave it open and walk away',
        'D': 'Log out of the account and tell the classmate later',
    },
    'edu_ethics_scenario_03': {
        'A': 'Upload the data as is, since the professor approved it',
        'B': 'Remove or anonymize names and student numbers before uploading',
        'C': 'Upload it and delete the file afterward',
        'D': 'Ask the professor whether the tool is approved for sensitive data before using it',
    },
}
EDUCATION_RESPONSE_LABELS = {
    **{name: EDUCATION_LIKERT_LABELS for name in EDUCATION_AWARENESS},
    **EDUCATION_ETHICS_OPTIONS,
    EDUCATION_INCIDENT_TARGET: {'Yes': 'Simulated incident in the past 12 months',
                              'No': 'Simulated no incident in the past 12 months'},
}
SECURITY_DATASETS = [
    ('Data Privacy form.xlsx', 'public', 'Form Responses 1',
     '11.  Have you ever experienced a data breach or identity theft?'),
    ('responses_english (1).xlsx', 'public', ' Data',
     'S2Q16) Have you ever been a victim of online scams or had any of your accounts '
     'hacked through purely digital means? (This does not take into account access due '
     'to theft of electronic devices and physical intrusions.)'),
] + [(f'synthetic_dataset_{number:02d}.xlsx', 'synthetic', 'Data', EDUCATION_INCIDENT_TARGET)
     for number in range(1, 5)]
DETECTION_METRICS = [
    'detection_recall', 'detection_precision', 'detection_f1', 'false_alarm_rate',
    'missed_incident_rate',
]

def ensure_ml():
    """Model workers import only the libraries needed for fitting/prediction."""
    global RandomForestClassifier, accuracy_score, classification_report, confusion_matrix
    global train_test_split, LabelEncoder, StandardScaler, OneHotEncoder, SMOTE, SMOTEN, SMOTENC, sparse
    if 'RandomForestClassifier' in globals():
        return
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
    from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
    from scipy import sparse


def ensure_plotting():
    """Load the plotting stack once in the process used for explanations."""
    global plt, shap, _plot_cache
    if 'plt' in globals():
        return
    _plot_cache = tempfile.TemporaryDirectory(prefix='rf_optimized_plotting_')
    os.environ.setdefault('MPLCONFIGDIR', _plot_cache.name)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import shap
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.facecolor': 'white',
    })


class StageMeasurement:
    """Operation time and sampled current-worker RSS; these are empirical costs."""

    def __init__(self, process_role=None):
        self.process_role = process_role or MODEL_MEASUREMENT_ROLE

    def __enter__(self):
        gc.collect()
        self.process = psutil.Process()
        self.rss_start = self.process.memory_info().rss
        self.rss_peak = self.rss_start
        self.samples = 1
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample_loop, daemon=True)
        self.thread.start()
        self.started = time.perf_counter()
        return self

    def sample_loop(self):
        while not self.stop.wait(0.01):
            self.rss_peak = max(self.rss_peak, self.process.memory_info().rss)
            self.samples += 1

    def __exit__(self, exc_type, exc_value, traceback):
        self.elapsed = time.perf_counter() - self.started
        self.stop.set()
        self.thread.join()
        self.rss_end = self.process.memory_info().rss
        self.rss_peak = max(self.rss_peak, self.rss_end)
        self.samples += 1
        return False

    def as_dict(self):
        return {
            'elapsed_seconds': self.elapsed,
            'rss_start_mib': self.rss_start / MIB,
            'sampled_peak_rss_mib': self.rss_peak / MIB,
            'rss_increase_mib': (self.rss_peak - self.rss_start) / MIB,
            'rss_end_mib': self.rss_end / MIB, 'samples': self.samples,
            'requested_sample_interval_seconds': 0.01,
            'process_role': self.process_role,
            'memory_scope': 'Current process RSS only; includes its loaded libraries and objects',
        }


def outcome_label(filename):
    if filename == 'Data Privacy form.xlsx':
        return 'Privacy concern'
    if filename == 'responses_english (1).xlsx':
        return 'Self-rated cybersecurity knowledge (1-10)'
    return 'India tradeoff acceptance'


def resolve_input_path(filename, dataset_type, data_dir=None):
    """An explicit directory overrides the six Excel files bundled in data/."""
    if data_dir is not None:
        return Path(data_dir) / filename
    if dataset_type == 'synthetic':
        candidate = SYNTHETIC_DATA_DIR / filename
        if candidate.is_file():
            columns = pd.read_excel(candidate, sheet_name='Data', nrows=0).columns
            if set(EDUCATION_FEATURES + [EDUCATION_INCIDENT_TARGET]).issubset(columns):
                return candidate
    return DATA_DIR / filename


def incident_outcome(dataset_type):
    return (SIMULATED_INCIDENT_OUTCOME if dataset_type == 'synthetic'
            else 'Self-reported past-incident detection')


def load_dataset(filename, dataset_type, sheet, target, data_dir=None):
    ensure_ml()
    input_path = resolve_input_path(filename, dataset_type, data_dir)
    df = pd.read_excel(input_path, sheet_name=sheet)
    df.columns = df.columns.astype(str).str.strip()
    if df.empty or df.columns.duplicated().any():
        raise ValueError('Empty dataset or duplicate column names after trimming')
    is_security = any(filename == item[0] and target == item[3] for item in SECURITY_DATASETS)
    simulated = dataset_type == 'synthetic' and is_security
    details = {'rows_input': len(df), 'invalid_rows_removed': 0, 'task_kind': 'original',
               'input_path': str(input_path.resolve()),
               'incident_labels_simulated': simulated,
               'data_provenance': ('Generated synthetic records' if dataset_type == 'synthetic'
                                   else 'Public survey responses'),
               'input_sha256': hashlib.sha256(input_path.read_bytes()).hexdigest()}

    if dataset_type == 'synthetic' and not is_security:
        # Other survey schemas did not answer the India questions.
        df = df.loc[df['source_schema'].eq('INDIA')].copy()
        df = df.rename(columns=SYNTHETIC_COLUMNS)
    if filename == 'Data Privacy form.xlsx':
        # Retain the existing rule excluding known malformed responses.
        valid = df['4.How often do you use Online Platforms?'].isin(
            ['Sometimes', 'Always', 'Never'])
        details['invalid_rows_removed'] = int((~valid).sum())
        df = df.loc[valid].copy()

    details['rows_selected'] = len(df)
    if is_security:
        if simulated:
            required = EDUCATION_FEATURES + [target, 'edu_questionnaire_is_simulated',
                                           'edu_questionnaire_generation_version', 'edu_questionnaire_seed']
            missing_columns = sorted(set(required) - set(df.columns))
            if missing_columns:
                raise ValueError('Synthetic education questionnaire columns missing: ' + ', '.join(missing_columns))
            markers = df['edu_questionnaire_is_simulated'].astype('string').str.lower()
            if not markers.isin(['true', '1']).all():
                raise ValueError('Every added questionnaire response must be explicitly marked simulated')
            if not df['edu_questionnaire_generation_version'].eq('education_incident_v1').all():
                raise ValueError('Unsupported synthetic questionnaire generation version')
            if not df[EDUCATION_AWARENESS].apply(lambda values: values.isin(range(1, 6))).all().all():
                raise ValueError('Synthetic awareness responses must be integer values 1–5')
            if not df[EDUCATION_ETHICS].apply(lambda values: values.isin(list('ABCD'))).all().all():
                raise ValueError('Synthetic ethics responses must be A, B, C or D')
            details.update(
                data_provenance='SIMULATED education questionnaire and incident responses; no new real respondents',
                questionnaire_generation_version='education_incident_v1',
                questionnaire_seeds=sorted(int(value) for value in df['edu_questionnaire_seed'].unique()),
                questionnaire_population='All synthetic rows across the three legacy source schemas',
                questionnaire_generation_policy='Independent uniform Likert 1–5 and A–D answers; independent Bernoulli(0.25) incident target; no intended predictor/target relationship',
                incident_evidence_scope='Simulation workflow test only; not real-world security or incident prevalence evidence',
                questionnaire_items={col: EDUCATION_QUESTIONS[col] for col in EDUCATION_FEATURES + [target]},
                questionnaire_response_labels={col: EDUCATION_RESPONSE_LABELS[col]
                                               for col in EDUCATION_FEATURES + [target]})
        # Only explicit Yes/No answers establish an incident-history class.
        # Missing and declined answers are never recoded as Secured.
        values = df[target].astype('string').str.strip()
        mapping = {'Yes': INCIDENT_LABEL, 'Yes.': INCIDENT_LABEL,
                   'No': SECURED_LABEL, 'No.': SECURED_LABEL}
        missing = values.isna() | values.fillna('').eq('')
        declined = values.fillna('').eq("I'd rather not say.")
        unknown = ~(values.isin(mapping) | missing | declined)
        if unknown.any():
            raise ValueError('Unrecognized incident response; update the documented mapping explicitly')
        details.update(
            task_kind='incident_detection', positive_class=INCIDENT_LABEL,
            negative_class=SECURED_LABEL,
            outcome=incident_outcome(dataset_type),
            missing_targets_removed=int(missing.sum()),
            declined_targets_removed=int(declined.sum()))
        df = df.loc[values.isin(mapping)].copy()
        y_values = values.loc[df.index].map(mapping)
        details['rows_used'] = len(df)
        if simulated:
            # These new simulated responses form their own task. Legacy source-schema
            # columns, other incident answers and generation metadata cannot be predictors.
            X = df[EDUCATION_FEATURES].copy()
            for col in EDUCATION_AWARENESS:
                X[col] = X[col].astype('category')
        elif filename == 'Data Privacy form.xlsx':
            excluded = [col for col in df if col == 'Timestamp' or col.startswith('Location')]
            X = df.drop(columns=[target] + excluded).copy()
        else:
            excluded = [col for col in df
                        if col.startswith(('S2Q13) If you are working,', 'S4Q1)', 'S4Q3)'))]
            X = df.drop(columns=[target] + excluded).copy()
        if target in X.columns:
            raise ValueError('Incident target leaked into predictors')
        y_le = LabelEncoder()
        y = y_le.fit_transform(y_values.astype(str))
        if set(y_le.classes_) != {SECURED_LABEL, INCIDENT_LABEL}:
            raise ValueError('Incident analysis requires both explicit response classes')
        details['features'] = X.shape[1]
        details['target_class_count'] = len(y_le.classes_)
        return X, y, y_le, details
    valid = df[target].notna() & df[target].astype(str).str.strip().ne('')
    details['missing_targets_removed'] = int((~valid).sum())
    df = df.loc[valid].copy()
    details['rows_used'] = len(df)
    if target == 'Trade_Off_Acceptance':
        X = df[INDIA_FEATURES].copy()
    elif filename == 'Data Privacy form.xlsx':
        excluded = [col for col in df if col == 'Timestamp' or col.startswith('Location')]
        X = df.drop(columns=[target] + excluded).copy()
    else:
        excluded = [col for col in df
                    if col.startswith(('S2Q13) If you are working,', 'S4Q1)', 'S4Q3)'))]
        X = df.drop(columns=[target] + excluded).copy()
    y = df[target]
    if filename == 'responses_english (1).xlsx':
        y = y.astype(int)  # Keep the original ten response classes.
    y_le = LabelEncoder()
    y = y_le.fit_transform(y.astype(str))
    if X.shape[1] == 0 or len(y_le.classes_) < 2:
        raise ValueError('At least one predictor and two target classes are required')
    details['features'] = X.shape[1]
    details['target_class_count'] = len(y_le.classes_)
    return X, y, y_le, details


def encode_predictors(X_train, X_test):
    """Fit all category mappings and numeric medians on training rows only."""
    ensure_ml()
    X_train, X_test = X_train.copy(), X_test.copy()
    le_cols = X_train.select_dtypes(include=['object', 'string', 'category']).columns
    label_encoders = {}
    for col in le_cols:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype('string').fillna('<missing>'))
        codes = {value: code for code, value in enumerate(le.classes_)}
        X_test[col] = (X_test[col].astype('string').fillna('<missing>')
                       .map(codes).fillna(-1).astype(int))
        label_encoders[col] = le
    numeric_cols = [col for col in X_train if col not in le_cols]
    medians = X_train[numeric_cols].median()
    if medians.isna().any():
        raise ValueError('A numeric predictor has no observed training values')
    if numeric_cols:
        X_train[numeric_cols] = X_train[numeric_cols].fillna(medians)
        X_test[numeric_cols] = X_test[numeric_cols].fillna(medians)
    if not all(np.isfinite(frame.to_numpy(dtype=float)).all()
               for frame in (X_train, X_test)):
        raise ValueError('Prepared predictors contain nonfinite values')
    category_codes = {
        col: {str(code): str(value) for code, value in enumerate(le.classes_)}
        for col, le in label_encoders.items()
    }
    return X_train, X_test, category_codes, medians.to_dict()


def figure_html(fig, caption):
    """Embed a PNG directly into the report; create no sidecar image files."""
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format='png', dpi=130, bbox_inches='tight',
                    pil_kwargs={'compress_level': 3})
        encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    finally:
        plt.close(fig)
        buffer.close()
    safe_caption = html.escape(caption, quote=True)
    return (f'<figure><img loading="lazy" alt="{safe_caption}" '
            f'src="data:image/png;base64,{encoded}">'
            f'<figcaption>{safe_caption}</figcaption></figure>')


def explain_model(clf, X_test, class_names):
    """Check that SHAP explains the probabilities of this already-fitted RF."""
    ensure_plotting()
    explainer = shap.TreeExplainer(
        clf, feature_perturbation='tree_path_dependent', model_output='raw')
    values = explainer.shap_values(X_test, check_additivity=True)
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    expected = (len(X_test), X_test.shape[1], len(class_names))
    if values.shape != expected:
        raise ValueError(f'Unexpected SHAP dimensions: {values.shape}; expected {expected}')
    base = np.asarray(explainer.expected_value)
    probabilities = clf.predict_proba(X_test)
    reconstructed = base[None, :] + values.sum(axis=1)
    if not np.allclose(reconstructed, probabilities, atol=1e-6, rtol=1e-5):
        raise ValueError('SHAP contributions do not reconstruct predicted probabilities')
    return values, base, float(np.max(np.abs(reconstructed - probabilities)))


def shap_graphs(values, base, X_test, class_names, graph_items):
    ensure_plotting()
    features = X_test.columns.tolist()
    plot_labels = [f'{index:02d} | ' + textwrap.shorten(
        ' '.join(EDUCATION_QUESTIONS.get(name, name).replace('_', ' ').split()), width=66, placeholder='...')
        for index, name in enumerate(features, start=1)]
    per_class = np.abs(values).mean(axis=0)
    importance = per_class.mean(axis=1)
    top = np.argsort(importance)[-min(15, len(features)):]
    fig, ax = plt.subplots(figsize=(12, max(5, len(top) * 0.43 + 2)))
    ax.barh(np.arange(len(top)), importance[top], color='#147d83')
    ax.set_yticks(np.arange(len(top)), [plot_labels[index] for index in top], fontsize=9)
    ax.set_xlabel('Mean absolute summed encoded-feature contribution to class probability')
    ax.set_title('Encoded-feature SHAP contributions summed by survey question', pad=16)
    ax.grid(axis='x', alpha=0.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    graph_items.append(figure_html(fig, 'Encoded-feature contributions summed by survey question (post-hoc)'))

    plot_data = X_test.to_numpy(dtype=float)
    for class_index, class_name in enumerate(class_names):
        explanation = shap.Explanation(
            values=values[:, :, class_index],
            base_values=np.full(len(X_test), base[class_index]),
            data=plot_data, feature_names=plot_labels)
        random_state = np.random.get_state()
        try:
            np.random.seed(SEED)
            # One color: numeric category codes do not imply a meaningful ranking.
            ax = shap.plots.beeswarm(
                explanation, max_display=min(12, len(features)), color='#356bb3',
                color_bar=False, show=False, plot_size=(12, 7))
        finally:
            np.random.set_state(random_state)
        ax.set_title(f'Summed question contributions for class: {class_name}', pad=18)
        ax.set_xlabel(f'Summed encoded-feature SHAP contribution to probability of class {class_name}')
        fig = ax.figure
        fig.tight_layout()
        graph_items.append(figure_html(fig, f'Summed encoded-feature contributions for class {class_name}'))
    return [
        {'feature_id': index + 1, 'feature': feature,
         'question': EDUCATION_QUESTIONS.get(feature, feature),
         'mean_absolute_shap': float(importance[index])}
        for index, feature in enumerate(features)
    ]


# ---------------------- ORIGINAL RANDOM FOREST LOGIC ----------------------
METRIC_NAMES = [
    'accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
    'weighted_precision', 'weighted_recall', 'weighted_f1',
]


def detection_metrics(actual, predicted):
    """Incident is positive. An absent incident question never reaches this function."""
    ensure_ml()
    actual, predicted = np.asarray(actual, dtype=str), np.asarray(predicted, dtype=str)
    allowed = {SECURED_LABEL, INCIDENT_LABEL}
    if len(actual) != len(predicted) or not len(actual):
        raise ValueError('Detection metrics require equal, nonempty label arrays')
    if not set(actual).issubset(allowed) or not set(predicted).issubset(allowed):
        raise ValueError('Unknown incident class; missing information must not be recoded as Secured')
    tn, fp, fn, tp = [int(value) for value in confusion_matrix(
        actual, predicted, labels=[SECURED_LABEL, INCIDENT_LABEL]).ravel()]
    positive, negative = tp + fn, tn + fp
    return {
        'detection_recall': tp / positive if positive else None,
        'detection_precision': tp / (tp + fp) if tp + fp else 0.0,
        'detection_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        'false_alarm_rate': fp / negative if negative else None,
        'missed_incident_rate': fn / positive if positive else None,
        'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
        'positive_support': positive, 'negative_support': negative,
    }

def security_summary(results):
    incident_tasks = {row['dataset']: row for row in results
                      if row.get('task_kind') == 'incident_detection'}
    summary = []
    for filename, dataset_type, _, _ in DATASETS:
        task = incident_tasks.get(filename)
        measured = task is not None and task.get('status') == 'completed'
        recall = task.get('detection_recall') if measured else None
        summary.append({
            'dataset': filename,
            'type': dataset_type,
            'incident_information': ('SIMULATED incident labels — software test only' if measured and dataset_type == 'synthetic'
                                     else 'Public survey incident answers' if measured
                                     else 'Incident analysis failed' if task is not None
                                     else 'Incident status not collected'),
            'model_status': task['status'] if task is not None else 'N/A',
            'detection_recall_percent': recall * 100 if recall is not None else None,
            'precision': task.get('detection_precision') if measured else None,
            'F1': task.get('detection_f1') if measured else None,
            'false_alarm_rate': task.get('false_alarm_rate') if measured else None,
            'missed_incident_rate': task.get('missed_incident_rate') if measured else None,
            'positive_support': task.get('positive_support') if measured else None,
            'five_split_recall_mean': task.get('five_split_detection_recall_mean') if measured else None,
            'five_split_recall_std': task.get('five_split_detection_recall_std') if measured else None,
        })
    return summary


def clean_predictor_values(frame):
    """Trim only surrounding whitespace; preserve answer case and internal characters."""
    cleaned = frame.copy()
    for col in cleaned.select_dtypes(include=['object','string','category']).columns:
        values = cleaned[col].astype('string').str.strip()
        cleaned[col] = values.mask(values.eq(''), pd.NA)
    return cleaned


def filter_training_features(X_train, X_test):
    """Remove constants/exact duplicates using original training rows only."""
    selected, dropped, signatures = [], [], {}
    for col in X_train:
        if X_train[col].nunique(dropna=False) <= 1:
            dropped.append({'feature':col,'reason':'constant or entirely missing in training'})
            continue
        signature = (str(X_train[col].dtype), hashlib.sha256(
            pd.util.hash_pandas_object(X_train[col], index=False).to_numpy().tobytes()).hexdigest())
        duplicates = signatures.get(signature, [])
        duplicate_of = next((old for old in duplicates if X_train[col].equals(X_train[old])), None)
        if duplicate_of is not None:
            dropped.append({'feature':col,'reason':'exact duplicate in training','duplicate_of':duplicate_of})
            continue
        signatures.setdefault(signature, []).append(col)
        selected.append(col)
    if not selected:
        raise ValueError('No nonconstant predictors remain in the training split')
    return X_train[selected].copy(), X_test[selected].copy(), dropped


def sparse_model_inputs(X_train, X_resampled, X_test, cats, nums, category_codes, dropped):
    """Fit rare-category pooling on ORIGINAL training rows, then encode resampled/test rows."""
    selected = X_train.columns.tolist()
    matrices, tests, encoded_names, group_ids = [], [], [], []
    categories, infrequent = {}, {}
    if cats:
        encoder = OneHotEncoder(min_frequency=2, handle_unknown='infrequent_if_exist',
                                sparse_output=True, dtype=np.float32)
        encoder.fit(X_train[cats])
        matrices.append(encoder.transform(X_resampled[cats]))
        tests.append(encoder.transform(X_test[cats]))
        for index, col in enumerate(cats):
            levels = encoder.categories_[index]
            rare = encoder.infrequent_categories_[index]
            rare_codes = set() if rare is None else set(rare.tolist())
            categories[col] = [int(value) for value in levels]
            infrequent[col] = [int(value) for value in rare_codes]
            for code in levels:
                if code not in rare_codes:
                    decoded = category_codes[col][str(int(code))]
                    encoded_names.append(f'{col} = {decoded}')
                    group_ids.append(selected.index(col))
            if rare_codes:
                encoded_names.append(f'{col} = <infrequent training categories>')
                group_ids.append(selected.index(col))
    if nums:
        matrices.append(sparse.csr_matrix(X_resampled[nums].to_numpy(dtype=np.float32)))
        tests.append(sparse.csr_matrix(X_test[nums].to_numpy(dtype=np.float32)))
        encoded_names.extend(nums)
        group_ids.extend(selected.index(col) for col in nums)
    training_matrix = sparse.hstack(matrices, format='csc', dtype=np.float32)
    test_matrix = sparse.hstack(tests, format='csr', dtype=np.float32)
    training_matrix.sort_indices()
    test_matrix.sort_indices()
    if training_matrix.shape[1] != len(encoded_names) or len(encoded_names) != len(group_ids):
        raise ValueError('Encoded feature mapping does not match model inputs')
    metadata = {
        'selected_features':selected, 'dropped_features':dropped,
        'categorical_columns':cats, 'numeric_columns':nums,
        'encoded_feature_names':encoded_names, 'encoded_group_index':group_ids,
        'rare_category_min_frequency':2, 'original_train_rows':len(X_train),
        'onehot_categories':categories, 'onehot_infrequent_categories':infrequent,
        'unknown_test_counts':{col:int(X_test[col].eq(-1).sum()) for col in cats},
        'training_format':'csc', 'prediction_format':'csr', 'dtype':'float32',
        'sparse_train_bytes':int(training_matrix.data.nbytes+training_matrix.indices.nbytes+training_matrix.indptr.nbytes),
        'sparse_test_bytes':int(test_matrix.data.nbytes+test_matrix.indices.nbytes+test_matrix.indptr.nbytes),
    }
    return training_matrix, test_matrix, metadata


def fit_rf_with_smote(X_train, X_test, y_train, y_le, resampling_policy='categorical',
                      model_config=None, selection_seed=SEED, collect_research=False):
    """Fit preprocessing and SMOTE using training rows; leave the test rows real."""
    ensure_ml()
    if resampling_policy == 'optimized' and model_config is None:
        def fit_candidate(train, validation, labels, encoder, config):
            return fit_rf_with_smote(train, validation, labels, encoder, 'categorical', config)
        selected, audit = select_rf_configuration(
            X_train, y_train, y_le, fit_candidate, seed=selection_seed)
        fitted = fit_rf_with_smote(X_train, X_test, y_train, y_le, 'categorical', selected,
                                  collect_research=collect_research)
        fitted[4]['optimization'] = audit
        return fitted
    if resampling_policy != 'categorical':
        raise ValueError('Unknown fitting policy')
    model_config = model_config or {'balance_mode':'smote', 'rf_params':{}}
    balance_mode = model_config['balance_mode']
    if balance_mode not in {'smote', 'none'}:
        raise ValueError('Unknown training balancing mode')
    if collect_research:
        raw_train, raw_test = X_train.copy(), X_test.copy()
    X_train, X_test = clean_predictor_values(X_train), clean_predictor_values(X_test)
    X_train, X_test, dropped = filter_training_features(X_train, X_test)
    cat_columns = X_train.select_dtypes(include=['object','string','category']).columns.tolist()
    numeric_columns = [col for col in X_train if col not in cat_columns]
    X_train, X_test, category_codes, medians = encode_predictors(X_train, X_test)
    counts = pd.Series(y_train).value_counts()
    if len(counts) < 2 or (balance_mode == 'smote' and counts.min() < 2):
        raise ValueError('SMOTE requires at least two classes and two training rows per class')
    k_neighbors = min(5, int(counts.min()) - 1) if balance_mode == 'smote' else None
    numeric_scale = None
    X_sampling = X_train
    smote = None
    if balance_mode == 'smote':
        if not numeric_columns:
            smote = SMOTEN(random_state=SEED, k_neighbors=k_neighbors)
        else:
            # Scale only for neighbor selection; restore original numeric units for RF/SHAP.
            numeric_scale = StandardScaler()
            scaled = numeric_scale.fit_transform(X_train[numeric_columns])
            X_sampling = X_train.copy()
            for index, col in enumerate(numeric_columns):
                X_sampling[col] = scaled[:,index]
            if cat_columns:
                mask = [col in cat_columns for col in X_train]
                smote = SMOTENC(categorical_features=mask, random_state=SEED,
                                k_neighbors=k_neighbors)
            else:
                smote = SMOTE(random_state=SEED, k_neighbors=k_neighbors)
    X_resampled, y_resampled = (smote.fit_resample(X_sampling, y_train)
                               if smote is not None else (X_train.copy(), np.asarray(y_train).copy()))
    if numeric_scale is not None:
        restored = numeric_scale.inverse_transform(X_resampled[numeric_columns])
        for index, col in enumerate(numeric_columns):
            X_resampled[col] = restored[:,index]
    valid_categories = all(set(X_resampled[col]).issubset(set(X_train[col]))
                           for col in cat_columns)
    if resampling_policy == 'categorical' and not valid_categories:
        raise ValueError('Categorical oversampling generated an unknown category')
    rf_params = {'n_estimators':200, 'max_depth':10, 'max_features':'sqrt',
                 'min_samples_leaf':1, 'class_weight':None}
    rf_params.update(model_config.get('rf_params') or {})
    clf = RandomForestClassifier(**rf_params, random_state=SEED, n_jobs=1)
    training_matrix, test_matrix, feature_encoding = sparse_model_inputs(
        X_train,X_resampled,X_test,cat_columns,numeric_columns,category_codes,dropped)
    clf.fit(training_matrix, y_resampled)
    settings = {
        'resampling_method': type(smote).__name__ if smote is not None else 'No resampling',
        'resampling_policy': resampling_policy, 'balance_mode':balance_mode,
        'rf_params':rf_params,
        'feature_encoding':feature_encoding,
        'categorical_columns': cat_columns, 'numeric_columns': numeric_columns,
        'generated_category_codes_valid': valid_categories,
        'numeric_neighbor_scaling': ({'columns': numeric_columns,
                                     'training_mean': numeric_scale.mean_.tolist(),
                                     'training_scale': numeric_scale.scale_.tolist()}
                                    if numeric_scale is not None else None),
        'k_neighbors': k_neighbors,
        'original_training_rows': len(y_train), 'resampled_training_rows': len(y_resampled),
        'test_rows_unchanged': len(X_test),
        'training_class_counts_before': {
            str(y_le.classes_[int(label)]): int(count) for label, count in counts.items()},
        'training_class_counts_after': {
            str(y_le.classes_[int(label)]): int(count)
            for label, count in pd.Series(y_resampled).value_counts().items()},
    }
    if collect_research:
        settings['preprocessing_visual_audit'] = capture_preprocessing(
            raw_train, raw_test, X_train, X_test, category_codes, medians, feature_encoding)
    return clf, X_test, category_codes, medians, settings, test_matrix


def repeated_split_consistency(X, y, y_le, primary, resampling_policy):
    """Refit the complete fitting/selection procedure independently per outer split."""
    is_security = primary.get('task_kind') == 'incident_detection'
    metrics = METRIC_NAMES + (DETECTION_METRICS if is_security else [])
    rows = [dict(split_seed=SEED,
                 smote_k_neighbors=primary['smote_settings']['k_neighbors'],
                 resampled_training_rows=primary['smote_settings']['resampled_training_rows'],
                 **{key: primary[key] for key in metrics})]
    if is_security:
        rows[0].update(detection_metrics(primary['true_labels'], primary['predicted_labels']))
    audits = [{'split_seed': SEED, 'smote_settings': primary['smote_settings'],
               'train_row_index': primary['train_row_index'],
               'test_row_index': primary['test_row_index'],
               'true_labels': primary['true_labels'],
               'predicted_labels': primary['predicted_labels']}]
    labels = np.arange(len(y_le.classes_))
    for split_seed in SPLIT_SEEDS[1:]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=split_seed, stratify=y)
        train_indices = [int(index) for index in X_train.index]
        test_indices = [int(index) for index in X_test.index]
        clf, X_test, _, _, settings, model_test = fit_rf_with_smote(
            X_train, X_test, y_train, y_le, resampling_policy, selection_seed=split_seed)
        predicted = clf.predict(model_test)
        report = classification_report(
            y_test, predicted, labels=labels, target_names=y_le.classes_.tolist(),
            output_dict=True, zero_division=0)
        rows.append({
            'split_seed': split_seed, 'accuracy': float(accuracy_score(y_test, predicted)),
            'macro_precision': report['macro avg']['precision'],
            'macro_recall': report['macro avg']['recall'],
            'macro_f1': report['macro avg']['f1-score'],
            'weighted_precision': report['weighted avg']['precision'],
            'weighted_recall': report['weighted avg']['recall'],
            'weighted_f1': report['weighted avg']['f1-score'],
            'smote_k_neighbors': settings['k_neighbors'],
            'resampled_training_rows': settings['resampled_training_rows'],
        })
        if is_security:
            rows[-1].update(detection_metrics(
                y_le.inverse_transform(y_test), y_le.inverse_transform(predicted)))
        audits.append({'split_seed': split_seed, 'smote_settings': settings,
                       'train_row_index': train_indices, 'test_row_index': test_indices,
                       'true_labels': y_le.inverse_transform(y_test).tolist(),
                       'predicted_labels': y_le.inverse_transform(predicted).tolist()})
    scores = pd.DataFrame(rows)
    statistics = []
    for key in metrics:
        values = scores[key].dropna()
        statistics.append({
            'metric': key, 'mean': float(values.mean()) if len(values) else None,
            'sample_std': float(values.std(ddof=1)) if len(values) > 1 else None,
            'minimum': float(values.min()) if len(values) else None,
            'maximum': float(values.max()) if len(values) else None,
        })
    return rows, statistics, audits


def forest_storage(clf):
    trees = [estimator.tree_ for estimator in clf.estimators_]
    array_bytes = 0
    for tree in trees:
        state = tree.__getstate__()
        array_bytes += state['nodes'].nbytes + state['values'].nbytes
    return {
        'trees': len(trees), 'total_nodes': int(sum(tree.node_count for tree in trees)),
        'total_leaves': int(sum(int(tree.n_leaves) for tree in trees)),
        'maximum_depth': int(max(tree.max_depth for tree in trees)),
        'tree_state_arrays_mib': array_bytes / MIB,
    }


def run_dataset(filename, dataset_type, sheet, target, data_dir, resampling_policy):
    # Each dataset uses a fresh worker. Limit native pools for comparable costs.
    ensure_ml()
    with threadpool_limits(limits=1):
        return run_dataset_worker(filename, dataset_type, sheet, target, data_dir, resampling_policy)


def run_dataset_worker(filename, dataset_type, sheet, target, data_dir, resampling_policy):
    is_security = any(filename == item[0] and target == item[3] for item in SECURITY_DATASETS)
    result = {'dataset': filename, 'type': dataset_type, 'target': target,
              'task_kind': 'incident_detection' if is_security else 'original',
              'outcome': incident_outcome(dataset_type) if is_security else outcome_label(filename),
              'incident_labels_simulated': bool(is_security and dataset_type == 'synthetic'),
              'status': 'failed',
              'shap_status': 'not_run', 'reason': '', 'shap_error': '',
              'consistency_status': 'not_run', 'consistency_error': '', 'resources': {}}
    explanation_payload = None
    if resampling_policy == 'optimized' and result['incident_labels_simulated']:
        resampling_policy = 'categorical'
        result['optimization_skip_reason'] = (
            'Independent simulated incident labels contain no designed predictive signal; '
            'the fixed software-test configuration is retained without hyperparameter search.')
    try:
        X, y, y_le, details = load_dataset(filename, dataset_type, sheet, target, data_dir)
        result.update(details)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=SEED, stratify=y)
        result.update(train_rows=len(X_train), test_rows=len(X_test),
                      train_row_index=[int(index) for index in X_train.index],
                      test_row_index=[int(index) for index in X_test.index])
        result['dataset_class_counts'] = {
            str(y_le.classes_[int(label)]): int(count)
            for label, count in pd.Series(y).value_counts().items()}
        result['heldout_class_counts'] = {
            str(y_le.classes_[int(label)]): int(count)
            for label, count in pd.Series(y_test).value_counts().items()}
        # Fit time includes preprocessing, training-only SMOTE, and fitting the RF.
        with StageMeasurement() as measured:
            clf, X_test, category_codes, medians, settings, model_test = fit_rf_with_smote(
                X_train, X_test, y_train, y_le, resampling_policy, collect_research=True)
        result.update(original_features=result['features'], features=X_test.shape[1],
                      encoded_features=model_test.shape[1], feature_encoding=settings['feature_encoding'])
        result['smote_settings'] = settings
        if settings.get('optimization'):
            result['optimization'] = settings['optimization']
        result['smote_k_neighbors'] = settings['k_neighbors']
        result['resampled_training_rows'] = settings['resampled_training_rows']
        result['resources']['fit_and_preparation'] = measured.as_dict()
        # Latency covers RF prediction on already-encoded test rows.
        with StageMeasurement() as measured:
            latencies, y_pred = [], None
            for _ in range(5):
                started = time.perf_counter()
                predicted = clf.predict(model_test)
                latencies.append(time.perf_counter() - started)
                if y_pred is None:
                    y_pred = predicted
                elif not np.array_equal(y_pred, predicted):
                    raise ValueError('Repeated inference changed predictions')
        result['resources']['prediction_five_batches'] = measured.as_dict()
        result['fit_seconds'] = result['resources']['fit_and_preparation']['elapsed_seconds']
        result['prediction_batch_seconds'] = float(np.median(latencies))
        result['prediction_per_record_seconds'] = result['prediction_batch_seconds'] / len(X_test)
        result['fit_sampled_peak_rss_mib'] = result['resources'][
            'fit_and_preparation']['sampled_peak_rss_mib']
        result['forest_structure'] = forest_storage(clf)
        result['forest_arrays_mib'] = result['forest_structure']['tree_state_arrays_mib']

        labels = np.arange(len(y_le.classes_))
        target_names = y_le.classes_.tolist()
        report = classification_report(
            y_test, y_pred, labels=labels, target_names=target_names,
            zero_division=0, output_dict=True)
        result.update(
            status='completed', accuracy=float(accuracy_score(y_test, y_pred)),
            macro_precision=report['macro avg']['precision'],
            macro_recall=report['macro avg']['recall'], macro_f1=report['macro avg']['f1-score'],
            weighted_precision=report['weighted avg']['precision'],
            weighted_recall=report['weighted avg']['recall'],
            weighted_f1=report['weighted avg']['f1-score'],
            classes=target_names, classification_report=report,
            confusion_matrix=confusion_matrix(y_test, y_pred, labels=labels).tolist(),
            true_labels=y_le.inverse_transform(y_test).tolist(),
            predicted_labels=y_le.inverse_transform(y_pred).tolist(),
            feature_names=X_test.columns.tolist(), category_codes=category_codes,
            training_numeric_medians=medians)
        result['research_visuals'] = build_evaluation_visuals(
            result, y_test, y_pred, clf.predict_proba(model_test), target_names,
            probability_classes=clf.classes_)
        majority_label = int(pd.Series(y_train).value_counts().index[0])
        majority_pred = np.full(len(y_test), majority_label, dtype=int)
        majority_report = classification_report(y_test, majority_pred, labels=labels,
                                               output_dict=True, zero_division=0)
        result['majority_baseline'] = {
            'class':str(y_le.classes_[majority_label]),
            'accuracy':float(accuracy_score(y_test, majority_pred)),
            'macro_f1':float(majority_report['macro avg']['f1-score']),
            'selection_scope':'Most frequent label in this outer training split only'}
        if is_security:
            result['majority_baseline'].update(detection_metrics(
                y_le.inverse_transform(y_test), y_le.inverse_transform(majority_pred)))
        if is_security:
            result.update(detection_metrics(result['true_labels'], result['predicted_labels']))
        try:
            with StageMeasurement() as measured:
                observations, statistics, audits = repeated_split_consistency(
                    X, y, y_le, result, resampling_policy)
            result['resources']['four_additional_splits'] = measured.as_dict()
            result['consistency_runs'] = observations
            result['consistency_statistics'] = statistics
            result['consistency_audit'] = audits
            accuracy_stats = next(row for row in statistics if row['metric'] == 'accuracy')
            result['five_split_accuracy_mean'] = accuracy_stats['mean']
            result['five_split_accuracy_std'] = accuracy_stats['sample_std']
            if is_security:
                recall_stats = next(row for row in statistics if row['metric'] == 'detection_recall')
                result['five_split_detection_recall_mean'] = recall_stats['mean']
                result['five_split_detection_recall_std'] = recall_stats['sample_std']
            result['consistency_status'] = 'completed'
        except Exception as error:
            result.update(consistency_status='failed',
                          consistency_error=f'{type(error).__name__}: {error}')
        explanation_payload = {
            'clf': clf, 'X_test': X_test, 'y_pred': y_pred,
            'model_test':model_test, 'feature_encoding':settings['feature_encoding'],
            'class_names': y_le.inverse_transform(clf.classes_.astype(int)).tolist(),
        }
    except Exception as error:
        if getattr(error, 'audit', None) is not None:
            result['optimization'] = error.audit
        result['reason'] = f'{type(error).__name__}: {error}'
    return result, explanation_payload


def explain_in_parent(result, explanation_payload, process_role='shared_explanation_parent'):
    """Reuse one plotting stack while model-fit workers remain fresh and isolated."""
    graphs = []
    if explanation_payload is None:
        return graphs
    try:
        with StageMeasurement(process_role) as measured:
            ensure_plotting()
        result['resources']['explanation_setup'] = measured.as_dict()
        clf, X_test = explanation_payload['clf'], explanation_payload['X_test']
        model_test = explanation_payload['model_test']
        encoding = explanation_payload['feature_encoding']
        class_names = explanation_payload['class_names']
        with threadpool_limits(limits=1), StageMeasurement(process_role) as measured:
            dense_test = model_test.toarray()
            encoded_values, base, error = explain_model(clf, dense_test, class_names)
            group_ids = encoding['encoded_group_index']
            values = np.zeros((len(X_test),X_test.shape[1],len(class_names)), dtype=float)
            for encoded_index, original_index in enumerate(group_ids):
                values[:,original_index,:] += encoded_values[:,encoded_index,:]
            reconstructed = base[None,:]+values.sum(axis=1)
            probabilities = clf.predict_proba(model_test)
            if not np.allclose(reconstructed,probabilities,atol=1e-6,rtol=1e-5):
                raise ValueError('Summed SHAP contributions do not reconstruct sparse-input probabilities')
            grouped_error = float(np.max(np.abs(reconstructed-probabilities)))
            encoded_importance = np.abs(encoded_values).mean(axis=(0,2))
            result['encoded_shap_feature_importance'] = [{
                'encoded_feature':name, 'original_feature':X_test.columns[group_ids[index]],
                'mean_absolute_shap':float(encoded_importance[index])}
                for index,name in enumerate(encoding['encoded_feature_names'])]
        result['resources']['shap_computation'] = measured.as_dict()
        result.update(max_shap_additivity_error=max(error,grouped_error),
                      encoded_shap_additivity_error=error, grouped_shap_additivity_error=grouped_error,
                      shap_expected_values=base.tolist(), shap_explained_rows=len(X_test),
                      shap_values_array_mib=values.nbytes/MIB,
                      encoded_shap_values_array_mib=encoded_values.nbytes/MIB,
                      shap_grouping='Post-hoc sum of encoded-feature contributions by original question; not coalition Shapley values')
        with threadpool_limits(limits=1), StageMeasurement(process_role) as measured:
            result['shap_feature_importance'] = shap_graphs(values,base,X_test,class_names,graphs)
        result['resources']['shap_graph_rendering'] = measured.as_dict()
        if not np.array_equal(explanation_payload['y_pred'],clf.predict(model_test)):
            raise ValueError('Explaining the model changed predictions')
        result['shap_status'] = 'completed'
    except Exception as error:
        result.update(shap_status='failed',shap_error=f'{type(error).__name__}: {error}')
        if 'plt' in globals():
            plt.close('all')
    return graphs


def run_complete_analysis(filename, dataset_type, sheet, target, data_dir, resampling_policy='optimized'):
    """Reuse imports/caches, never fitted encoders, samplers, or models between analyses."""
    global MODEL_MEASUREMENT_ROLE
    MODEL_MEASUREMENT_ROLE = 'serial_analysis_worker'
    ensure_ml()
    with threadpool_limits(limits=1):
        result, payload = run_dataset_worker(filename,dataset_type,sheet,target,data_dir,resampling_policy)
        graphs = explain_in_parent(result,payload,process_role='serial_analysis_worker')
    del payload
    gc.collect()
    return result, graphs


def table_html(frame, index=False):
    return '<div class="table-wrap">' + frame.to_html(
        index=index, escape=True, border=0, na_rep='N/A',
        float_format=lambda value: f'{value:.6f}') + '</div>'


def build_dashboard(document, results=None, all_graphs=None, metadata=None):
    """Progressively enhance the complete offline report without changing its data.

    The original main, all plots, and the experiment-results JSON remain intact.
    Only one selected plot is cloned at runtime; no base64 image is duplicated in
    the serialized HTML. With scripting unavailable the complete report remains.
    """
    if 'id="experiment-results"' not in document:
        raise ValueError('The dashboard requires the existing experiment-results JSON')
    css = r'''<style id="rf-dashboard-styles">
:root{--rf-bg:#f4f7fb;--rf-surface:#fff;--rf-tint:#eef3f8;--rf-ink:#18283c;--rf-muted:#607187;--rf-line:#dfe7ef;--rf-blue:#315dd7;--rf-blue-soft:#edf2ff;--rf-teal:#087e86;--rf-teal-soft:#e5f5f3;--rf-orange:#96601c;--rf-orange-soft:#fff4df;--rf-red:#af3d43;--rf-shadow:0 5px 22px rgba(28,48,77,.035);color-scheme:light}
html[data-rf-theme="dark"]{--rf-bg:#101722;--rf-surface:#182231;--rf-tint:#202d3e;--rf-ink:#edf2fa;--rf-muted:#a5b5c9;--rf-line:#304055;--rf-blue:#91afff;--rf-blue-soft:#253958;--rf-teal:#77cfc6;--rf-teal-soft:#1c3c3e;--rf-orange:#edc27d;--rf-orange-soft:#403522;--rf-red:#ffabb0;--rf-shadow:none;color-scheme:dark}
body{background:var(--rf-bg);color:var(--rf-ink);font-family:Inter,"Segoe UI",Arial,sans-serif}
[hidden]{display:none!important}button,select{font:inherit}button,a,select{ -webkit-tap-highlight-color:transparent}button{cursor:pointer}button:focus-visible,a:focus-visible,select:focus-visible{outline:3px solid var(--rf-blue);outline-offset:3px}
#rf-app{font-size:14px;line-height:1.5}#rf-app *{box-sizing:border-box}#rf-app button{border:0}#rf-app a{color:var(--rf-blue)}
.rf-sidebar{position:fixed;inset:0 auto 0 0;width:240px;background:var(--rf-surface);border-right:1px solid var(--rf-line);padding:30px 18px;display:flex;flex-direction:column;z-index:20}
.rf-brand{display:flex;align-items:center;gap:12px;padding:0 12px 32px}.rf-brand-mark{display:grid;place-items:center;width:39px;height:39px;border-radius:12px;background:var(--rf-blue);color:var(--rf-surface);font-size:16px;font-weight:750;letter-spacing:-1px}.rf-brand strong{display:block;font-size:17px;letter-spacing:-.4px}.rf-brand small{display:block;color:var(--rf-muted);font-size:11px;letter-spacing:.05em;text-transform:uppercase;margin-top:1px}
.rf-nav-label{font-size:10px;letter-spacing:.13em;font-weight:700;text-transform:uppercase;color:var(--rf-muted);margin:8px 14px 12px}.rf-nav{display:grid;gap:5px}.rf-nav button{width:100%;display:flex;align-items:center;gap:12px;text-align:left;padding:12px 14px;color:var(--rf-muted);background:transparent;border-radius:9px;font-size:13px;font-weight:600}.rf-nav button:hover{background:var(--rf-tint);color:var(--rf-ink)}.rf-nav button[aria-current="page"]{background:var(--rf-blue-soft);color:var(--rf-blue)}.rf-nav svg{height:18px;width:18px;flex:none;stroke:currentColor;fill:none;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}
.rf-sidebar-bottom{margin-top:auto;padding:26px 13px 0;color:var(--rf-muted);font-size:11px}.rf-sidebar-bottom strong{display:block;color:var(--rf-ink);font-size:12px;margin-bottom:5px}.rf-offline-dot{display:inline-block;width:6px;height:6px;background:var(--rf-teal);border-radius:50%;margin-right:5px}
.rf-stage{margin-left:240px;min-width:0}.rf-topbar{height:77px;display:flex;align-items:center;justify-content:space-between;gap:20px;background:var(--rf-surface);border-bottom:1px solid var(--rf-line);padding:0 36px}.rf-topbar-title small{font-size:10px;letter-spacing:.11em;text-transform:uppercase;color:var(--rf-muted);display:block}.rf-topbar-title strong{font-size:14px;font-weight:600;display:block;margin-top:3px}.rf-topbar-actions{display:flex;align-items:center;gap:8px}.rf-button{padding:9px 13px;background:var(--rf-surface);color:var(--rf-ink);border:1px solid var(--rf-line)!important;border-radius:8px;font-size:12px;font-weight:600;white-space:nowrap}.rf-button:hover{background:var(--rf-tint)}.rf-button-primary{background:var(--rf-blue);color:var(--rf-surface);border-color:var(--rf-blue)!important}.rf-button-primary:hover{filter:brightness(.95);background:var(--rf-blue)}
#rf-dashboard{max-width:1560px;padding:34px 36px 50px;margin:0 auto}.rf-hero{display:flex;align-items:flex-start;justify-content:space-between;gap:24px;margin-bottom:27px}.rf-eyebrow{color:var(--rf-teal);text-transform:uppercase;font-size:10px;font-weight:750;letter-spacing:.14em;margin:0 0 8px}.rf-hero h1{font-size:29px;line-height:1.2;letter-spacing:-.9px;margin:0 0 10px;font-weight:700}.rf-hero p{font-size:13px;color:var(--rf-muted);max-width:720px;margin:0}.rf-pill{display:inline-flex;align-items:center;gap:6px;padding:6px 10px;border-radius:30px;background:var(--rf-tint);font-size:10px;line-height:1.4;font-weight:650;white-space:nowrap;color:var(--rf-muted)}.rf-pill-success{color:var(--rf-teal);background:var(--rf-teal-soft)}.rf-pill-simulated{color:var(--rf-orange);background:var(--rf-orange-soft)}.rf-hero-pills{display:flex;flex-direction:column;align-items:flex-end;gap:8px;padding-top:4px}
.rf-panel{margin:0;padding:0;background:transparent;border:0;border-radius:0;scroll-margin-top:20px}.rf-grid{display:grid;gap:18px}.rf-count-grid{grid-template-columns:repeat(4,minmax(0,1fr));margin-bottom:26px}.rf-count,.rf-card{background:var(--rf-surface);border:1px solid var(--rf-line);border-radius:12px;box-shadow:var(--rf-shadow)}.rf-count{padding:20px 22px;position:relative}.rf-count-label{font-size:11px;color:var(--rf-muted);font-weight:600}.rf-count-value{font-size:30px;line-height:1.2;letter-spacing:-1px;font-weight:700;margin:9px 0 5px;font-variant-numeric:tabular-nums}.rf-count small{font-size:10px;color:var(--rf-muted)}.rf-count-symbol{position:absolute;right:19px;top:20px;height:30px;width:30px;display:grid;place-items:center;background:var(--rf-blue-soft);color:var(--rf-blue);border-radius:8px;font-size:13px;font-weight:650}
.rf-card{padding:24px;margin-bottom:22px;min-width:0}.rf-card-header{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:20px}.rf-card h2{font-size:16px;letter-spacing:-.25px;margin:0 0 5px;font-weight:650}.rf-card h3{font-size:13px;margin:0 0 10px;font-weight:650}.rf-card p,.rf-note{font-size:12px;color:var(--rf-muted);margin:0;line-height:1.65}.rf-note{margin-top:14px}.rf-table-wrap{overflow-x:auto;max-width:100%;border-radius:5px}#rf-app table{border-collapse:collapse;width:100%;font-size:12px;line-height:1.5;table-layout:auto}#rf-app th{background:var(--rf-tint);font-size:10px;color:var(--rf-muted);font-weight:650;text-align:left;padding:12px 14px;border-bottom:1px solid var(--rf-line);white-space:nowrap}#rf-app td{padding:15px 14px;border-bottom:1px solid var(--rf-line);vertical-align:middle;color:var(--rf-ink)}#rf-app tr:last-child td{border-bottom:0}#rf-app td.rf-number{font-variant-numeric:tabular-nums;white-space:nowrap}.rf-table-name{border:0;background:transparent;color:var(--rf-ink);font-size:12px;font-weight:650;padding:0;text-align:left}.rf-table-name:hover{color:var(--rf-blue);text-decoration:underline}.rf-filename{color:var(--rf-muted);font-size:9px;display:block;margin-top:5px;max-width:290px;overflow-wrap:anywhere}.rf-table-tag{display:block;color:var(--rf-muted);font-size:9px;margin-top:3px}.rf-short-outcome{max-width:255px;color:var(--rf-muted);font-size:11px}.rf-table-status{font-size:10px;color:var(--rf-teal)}
.rf-method-strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:18px;padding:18px 22px;background:var(--rf-surface);border:1px solid var(--rf-line);border-radius:10px}.rf-method-strip span{font-size:10px;color:var(--rf-muted);display:block;margin-bottom:3px}.rf-method-strip strong{font-size:12px;font-weight:600}.rf-context{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr) auto;align-items:end;gap:16px;padding:20px;background:var(--rf-surface);border:1px solid var(--rf-line);border-radius:12px;margin-bottom:22px}.rf-context label{font-size:10px;font-weight:650;color:var(--rf-muted);display:grid;gap:7px;text-transform:uppercase;letter-spacing:.06em}.rf-select{width:100%;padding:10px 32px 10px 12px;border:1px solid var(--rf-line);border-radius:7px;background:var(--rf-surface);color:var(--rf-ink);font-size:12px;line-height:1.3;min-height:38px}.rf-context-tag{align-self:center;padding-top:12px}.rf-target{font-size:12px;color:var(--rf-muted);margin-top:8px!important;overflow-wrap:anywhere}
.rf-metric-grid{grid-template-columns:repeat(4,minmax(0,1fr));margin-bottom:22px}.rf-metric{padding:20px;background:var(--rf-surface);border:1px solid var(--rf-line);border-radius:11px}.rf-metric label{color:var(--rf-muted);font-size:11px;display:block}.rf-metric strong{font-size:27px;font-weight:700;letter-spacing:-.8px;display:block;margin:8px 0 4px;font-variant-numeric:tabular-nums}.rf-metric small{font-size:10px;color:var(--rf-muted)}.rf-metric:first-child{border-top:3px solid var(--rf-blue);padding-top:18px}.rf-two-col{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:22px}.rf-two-col>.rf-card{margin-bottom:22px}.rf-score-list{display:grid;gap:18px}.rf-score-row{display:grid;grid-template-columns:120px minmax(0,1fr) 54px;gap:12px;align-items:center;font-size:11px}.rf-score-track{height:7px;background:var(--rf-tint);border-radius:5px;overflow:hidden}.rf-score-fill{height:100%;background:var(--rf-blue);border-radius:5px}.rf-score-value{text-align:right;color:var(--rf-ink);font-variant-numeric:tabular-nums}.rf-score-label{color:var(--rf-muted)}.rf-stat-list{display:grid;gap:0}.rf-stat-list>div{display:flex;justify-content:space-between;gap:14px;font-size:11px;padding:10px 0;border-bottom:1px solid var(--rf-line)}.rf-stat-list>div:last-child{border-bottom:0}.rf-stat-list span{color:var(--rf-muted)}.rf-stat-list strong{font-weight:600;text-align:right;font-variant-numeric:tabular-nums}.rf-callout{border-left:3px solid var(--rf-blue);padding:14px 17px;background:var(--rf-blue-soft);border-radius:0 7px 7px 0;color:var(--rf-ink);font-size:11px;line-height:1.7;margin:0 0 22px}.rf-callout-simulation{border-left-color:var(--rf-orange);background:var(--rf-orange-soft)}.rf-callout strong{font-weight:650}.rf-confusion th,.rf-confusion td{font-size:10px!important;text-align:center!important;padding:10px!important}.rf-confusion thead th:first-child{text-align:left!important}.rf-confusion tbody th{text-align:left!important;white-space:normal!important;min-width:90px}.rf-confusion td{font-variant-numeric:tabular-nums;min-width:39px}.rf-empty{padding:30px 12px;text-align:center;color:var(--rf-muted);font-size:12px}
.rf-gallery-header{display:flex;align-items:flex-start;justify-content:space-between;gap:20px}.rf-gallery-select{min-width:200px;max-width:350px}.rf-gallery{border:1px solid var(--rf-line);background:#fff;border-radius:9px;overflow:hidden;margin-top:20px}.rf-gallery figure{margin:0;padding:16px}.rf-gallery img{display:block;width:100%;height:auto}.rf-gallery figcaption{font-size:11px;color:#526678;padding:12px 5px 0;line-height:1.6}.rf-gallery-counter{font-size:10px;color:var(--rf-muted);margin-top:10px}.rf-muted{color:var(--rf-muted)}.rf-method-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}.rf-method-block{padding:20px;background:var(--rf-tint);border-radius:9px}.rf-method-block span{font-size:10px;color:var(--rf-blue);font-weight:700;display:block;margin-bottom:8px}.rf-method-block h3{font-size:13px;margin:0 0 7px}.rf-method-block p{font-size:11px}.rf-footer{font-size:10px;color:var(--rf-muted);margin-top:30px;padding-top:18px;border-top:1px solid var(--rf-line);display:flex;justify-content:space-between;gap:20px}.rf-bare-list{padding-left:18px;font-size:12px;color:var(--rf-muted);line-height:1.9}.rf-footer a{color:var(--rf-muted)}
.rf-ready:not(.rf-detail) #rf-legacy{display:none}.rf-ready.rf-detail #rf-dashboard{display:none}.rf-ready.rf-detail #rf-legacy{display:block;margin-left:240px;max-width:none;padding:32px 36px;background:var(--rf-bg)}#rf-legacy{color:var(--rf-ink)}#rf-legacy section,#rf-legacy .intro{background:var(--rf-surface);border-color:var(--rf-line)}#rf-legacy th{background:var(--rf-tint);color:var(--rf-ink)}#rf-legacy td,#rf-legacy th{border-color:var(--rf-line)}#rf-legacy a{color:var(--rf-blue)}#rf-legacy pre{background:var(--rf-tint);padding:18px;border-radius:8px;font-size:12px;color:var(--rf-ink)}#rf-legacy p,#rf-legacy figcaption{color:var(--rf-muted)}#rf-legacy h1{font-size:27px}#rf-legacy h2{font-size:20px}#rf-legacy h3{font-size:16px}#rf-legacy figure{background:#fff;padding:12px;border-radius:8px}#rf-legacy figure figcaption{color:#526678}
@media(min-width:1700px){.rf-stage{margin-left:260px}.rf-sidebar{width:260px}.rf-ready.rf-detail #rf-legacy{margin-left:260px}#rf-dashboard{padding:40px 48px}}
@media(max-width:1150px){.rf-sidebar{width:205px;padding-inline:12px}.rf-stage{margin-left:205px}.rf-ready.rf-detail #rf-legacy{margin-left:205px}.rf-topbar{padding-inline:25px}#rf-dashboard{padding:28px 25px}.rf-metric-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.rf-count{padding:17px}.rf-count-symbol{display:none}.rf-two-col{grid-template-columns:minmax(0,1fr)}.rf-method-grid{grid-template-columns:minmax(0,1fr)}.rf-context{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.rf-context-tag{grid-column:1/-1;padding:0}.rf-hero{gap:14px}.rf-hero h1{font-size:26px}.rf-topbar-title small{display:none}}
@media(max-width:780px){.rf-sidebar{position:static;width:auto;padding:16px;border-right:0;border-bottom:1px solid var(--rf-line)}.rf-brand{padding:0 0 15px;gap:10px}.rf-brand-mark{width:34px;height:34px}.rf-brand strong{font-size:15px}.rf-brand small{font-size:9px}.rf-nav-label,.rf-sidebar-bottom{display:none}.rf-nav{display:flex;overflow-x:auto;gap:5px;padding:2px 0 5px}.rf-nav button{width:auto;white-space:nowrap;padding:9px 11px;gap:7px;font-size:11px}.rf-nav svg{width:15px;height:15px}.rf-stage{margin-left:0}.rf-topbar{height:auto;min-height:67px;padding:13px 18px;gap:10px;flex-wrap:wrap}.rf-topbar-title{margin-right:auto}.rf-button{font-size:11px;padding:8px 10px}.rf-topbar-actions{gap:6px}#rf-dashboard{padding:25px 18px 35px}.rf-ready.rf-detail #rf-legacy{margin-left:0;padding:24px 18px}.rf-hero{display:block;margin-bottom:22px}.rf-hero-pills{align-items:flex-start;flex-direction:row;flex-wrap:wrap;margin-top:16px}.rf-count-grid{gap:10px;grid-template-columns:repeat(2,minmax(0,1fr));margin-bottom:20px}.rf-count-value{font-size:27px}.rf-card{padding:19px}.rf-card-header{margin-bottom:15px}.rf-context{padding:16px;gap:12px}.rf-method-strip{grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.rf-gallery-header{display:block}.rf-gallery-select{max-width:none;margin-top:16px;width:100%}.rf-score-row{grid-template-columns:115px minmax(0,1fr) 48px;gap:8px}.rf-footer{display:block}.rf-footer span{display:block;margin-top:6px}}
@media(max-width:430px){.rf-context{grid-template-columns:minmax(0,1fr)}.rf-context-tag{grid-column:auto}.rf-metric-grid{gap:10px}.rf-metric{padding:15px}.rf-metric:first-child{padding-top:13px}.rf-metric strong{font-size:24px}.rf-hero h1{font-size:25px}.rf-topbar-actions{flex-wrap:wrap}.rf-card{padding:16px}.rf-score-row{grid-template-columns:100px minmax(0,1fr) 43px;font-size:10px}.rf-gallery figure{padding:6px}.rf-pill{font-size:9px}.rf-card-header{display:block}.rf-card-header .rf-pill{margin-top:10px}}
@page{size:A4 landscape;margin:12mm}
@media print{html,body{background:#fff!important;color:#111!important}#rf-app{display:none!important}#rf-legacy,.rf-ready:not(.rf-detail) #rf-legacy,.rf-ready.rf-detail #rf-legacy{display:block!important;margin:0!important;padding:0!important;max-width:none!important;background:#fff!important;color:#111!important}#rf-legacy section,#rf-legacy .intro{background:#fff!important;border:0;border-radius:0;padding:0;margin:15px 0;box-shadow:none}#rf-legacy h1{font-size:18pt}#rf-legacy h2{font-size:13pt;break-after:avoid}#rf-legacy h3{font-size:10pt;break-after:avoid}#rf-legacy p{font-size:8.5pt;color:#333!important;line-height:1.5}#rf-legacy pre,#rf-legacy details{display:none!important}#rf-legacy .table-wrap{overflow:visible}#rf-legacy table{font-size:8pt;table-layout:fixed;max-width:100%;width:100%;border-collapse:collapse}#rf-legacy th,#rf-legacy td{padding:5px;overflow-wrap:anywhere;white-space:normal;background:#fff!important;color:#111!important;border-color:#ccc}#rf-legacy th{font-weight:700}#rf-legacy tr{break-inside:avoid}#rf-legacy section[id^="dataset-"]{break-before:page}#rf-legacy figure{break-inside:avoid;page-break-inside:avoid;padding:0;margin:18px 0;background:#fff!important}#rf-legacy figure img{display:block;max-height:155mm;max-width:100%;width:auto;margin:auto;object-fit:contain}#rf-legacy figcaption{font-size:8pt!important;color:#333!important}#rf-legacy .rf-wide thead{display:none}#rf-legacy .rf-wide tbody{display:block}#rf-legacy .rf-wide tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));margin:10px 0;border-top:1px solid #aaa}#rf-legacy .rf-wide td,#rf-legacy .rf-wide tbody th{display:block;padding:6px 9px;font-size:9pt;max-width:none;font-weight:400}#rf-legacy .rf-wide td:before,#rf-legacy .rf-wide tbody th:before{content:attr(data-label);display:block;font-size:7pt;color:#555;font-weight:600;margin-bottom:2px}#rf-legacy a{color:#222!important;text-decoration:none}}
</style>'''
    shell = r'''<div id="rf-app" hidden>
<aside class="rf-sidebar" aria-label="Report navigation">
 <div class="rf-brand"><span class="rf-brand-mark" aria-hidden="true">RF</span><div><strong>Research Analytics</strong><small>Random Forest study</small></div></div>
 <p class="rf-nav-label">Workspace</p><nav class="rf-nav" aria-label="Dashboard sections">
 <button type="button" data-panel="overview" aria-current="page"><svg viewBox="0 0 20 20" aria-hidden="true"><rect x="3" y="3" width="5" height="5" rx="1"/><rect x="12" y="3" width="5" height="5" rx="1"/><rect x="3" y="12" width="5" height="5" rx="1"/><rect x="12" y="12" width="5" height="5" rx="1"/></svg>Overview</button>
 <button type="button" data-panel="explore"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 5h14M3 10h14M3 15h14M7 3v14"/></svg>Dataset explorer</button>
 <button type="button" data-panel="incidents"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 2l7 3v5c0 4-7 8-7 8s-7-4-7-8V5zM7 10l2 2 4-4"/></svg>Incident recall</button>
 <button type="button" data-panel="efficiency"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 15a8 8 0 1112 0M10 11l4-5M5 14h10"/></svg>Runtime &amp; memory</button>
 <button type="button" data-panel="shap"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 16h14M5 12V8M10 12V3M15 12V6"/><circle cx="5" cy="6" r="1"/><circle cx="15" cy="4" r="1"/></svg>SHAP explanations</button>
 <button type="button" data-panel="method"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 3h10v14H5zM8 7h4M8 10h4M8 13h3"/></svg>Method &amp; interpretation</button>
 </nav><div class="rf-sidebar-bottom"><strong><span class="rf-offline-dot"></span>Self-contained report</strong>All results and images are embedded.<br>No connection needed to explore.</div>
</aside>
<div class="rf-stage"><header class="rf-topbar"><div class="rf-topbar-title"><small>Privacy awareness research</small><strong id="rf-panel-title">Study overview</strong></div><div class="rf-topbar-actions"><button type="button" class="rf-button" id="rf-theme-toggle" aria-pressed="false">Dark mode</button><button type="button" class="rf-button" id="rf-academic-view">Academic report</button><button type="button" class="rf-button" id="rf-dashboard-view" hidden>Dashboard</button><button type="button" class="rf-button rf-button-primary" id="rf-print">Print report</button></div></header>
<main id="rf-dashboard">
<div class="rf-hero"><div><p class="rf-eyebrow">Enhanced Random Forest</p><h1>Random Forest results</h1><p>Explore model performance, consistency, resource use and explanations for each prediction task.</p></div><div class="rf-hero-pills"><span class="rf-pill rf-pill-success" id="rf-completion"></span><span class="rf-pill" id="rf-refresh-status"></span></div></div>
<div class="rf-context" id="rf-context" hidden><label>Dataset<select id="rf-dataset-select" class="rf-select" aria-label="Dataset"></select></label><label>Analysis<select id="rf-task-select" class="rf-select" aria-label="Analysis"></select></label><div class="rf-context-tag"><span id="rf-context-label" class="rf-pill"></span></div></div>
<section id="rf-panel-overview" class="rf-panel" aria-label="Study overview"><div id="rf-counts" class="rf-grid rf-count-grid"></div><div class="rf-card"><div class="rf-card-header"><div><h2>Original outcome results</h2><p>Held-out scores for each dataset. Select a dataset to inspect its model.</p></div><span class="rf-pill">Main split · seed 42</span></div><div id="rf-overview-table" class="rf-table-wrap"></div><p class="rf-note">Different surveys predict different outcomes. Scores are kept separate, without an overall pooled accuracy.</p></div><div id="rf-method-strip" class="rf-method-strip"></div></section>
<section id="rf-panel-explore" class="rf-panel" aria-label="Dataset explorer" hidden><div class="rf-card"><h2 id="rf-analysis-heading"></h2><p id="rf-analysis-target" class="rf-target"></p><p id="rf-analysis-status" class="rf-note"></p></div><div id="rf-simulation-explore" class="rf-callout rf-callout-simulation" hidden></div><div id="rf-metrics" class="rf-grid rf-metric-grid"></div><div class="rf-two-col"><div class="rf-card"><div class="rf-card-header"><div><h2>Held-out performance</h2><p>Macro metrics give each class equal weight.</p></div></div><div id="rf-performance-bars" class="rf-score-list"></div><p class="rf-note">All dashboard scores are displayed as percentages. The academic report retains the original proportions.</p></div><div class="rf-card"><div class="rf-card-header"><div><h2>Consistency across splits</h2><p>Five independently refitted train/test splits.</p></div></div><div id="rf-consistency" class="rf-table-wrap"></div><p class="rf-note">Variation is descriptive. Overlapping splits are not independent cohorts or a confidence interval.</p></div></div><div class="rf-two-col"><div class="rf-card"><h2>Confusion matrix</h2><p>Actual classes are rows. Predicted classes are columns.</p><div id="rf-confusion" class="rf-table-wrap" style="margin-top:17px"></div></div><div class="rf-card"><h2>Data and training</h2><div id="rf-training-summary" class="rf-stat-list"></div></div></div></section>
<section id="rf-panel-incidents" class="rf-panel" aria-label="Incident detection recall" hidden><div class="rf-card"><div class="rf-card-header"><div><h2>Incident detection recall</h2><p>Positive-class recall measures how many incident-positive test records were identified.</p></div><span class="rf-pill">TP / (TP + FN)</span></div><div id="rf-incidents-table" class="rf-table-wrap"></div></div><div class="rf-callout rf-callout-simulation"><strong>Public and simulated results have different meanings.</strong> Public tasks classify survey answers about past incidents. The four synthetic incident targets and their predictors were generated independently for software testing. Their recall does not establish real-world detection ability or student security.</div><div class="rf-card"><h2>Read recall alongside false alarms</h2><p>Recall should be considered with precision, F1 and the false-alarm rate. An explicit “No” response is a response label, not verification that a respondent is secure. Missing incident answers are excluded; missing information is never interpreted as no incident.</p></div></section>
<section id="rf-panel-efficiency" class="rf-panel" aria-label="Runtime and memory" hidden><div id="rf-resource-metrics" class="rf-grid rf-metric-grid"></div><div class="rf-card"><div class="rf-card-header"><div><h2>Measured operation costs</h2><p id="rf-resource-target"></p></div><span class="rf-pill">Empirical measurements</span></div><div id="rf-resource-table" class="rf-table-wrap"></div></div><div class="rf-callout"><strong>Memory scope matters.</strong> Stage RAM values are sampled RSS for the process that performed the operation. They include loaded libraries and allocator caches, and are not isolated model memory. Do not sum stage peaks. Forest-array storage is a separate partial storage measurement.</div><div class="rf-card"><h2>Measured costs and theoretical complexity</h2><p>Runtime is measured in seconds and memory in MiB. Big-O describes how work or storage can grow under stated assumptions. The full complexity analysis and measurement definitions are preserved in the academic report.</p><button type="button" class="rf-button" data-open-academic style="margin-top:16px">Open complete methodology</button></div></section>
<section id="rf-panel-shap" class="rf-panel" aria-label="SHAP explanations" hidden><div id="rf-simulation-shap" class="rf-callout rf-callout-simulation" hidden></div><div class="rf-card"><div class="rf-gallery-header"><div><h2>What influenced this model?</h2><p id="rf-shap-subtitle"></p></div><label class="rf-gallery-select"><span class="rf-muted" style="display:block;font-size:10px;margin-bottom:7px">EXPLANATION</span><select id="rf-shap-select" class="rf-select" aria-label="SHAP explanation"></select></label></div><div id="rf-gallery" class="rf-gallery"></div><p id="rf-shap-caption" class="rf-gallery-counter"></p><p class="rf-note">SHAP explains the fitted model; it does not change accuracy or establish causation. Encoded-feature contributions are summed by survey question after calculation.</p></div><div class="rf-card"><h2>How to read the plots</h2><ul class="rf-bare-list"><li>Global bars show mean absolute summed contributions across test records and classes.</li><li>Each beeswarm dot represents a held-out test record.</li><li>Right of zero increases the class probability; left of zero decreases it.</li><li>Question-level sums preserve probability reconstruction, but are not coalition/group Shapley values.</li></ul></div></section>
<section id="rf-panel-method" class="rf-panel" aria-label="Method and interpretation" hidden><div class="rf-card"><div class="rf-card-header"><div><h2>One declared workflow, refitted for every split</h2><p>Fixed model settings, training-only preparation and separate prediction tasks.</p></div></div><div class="rf-method-grid"><div class="rf-method-block"><span>01 · PREPARE</span><h3>Split before learning mappings</h3><p>Use stratified 70/30 splits. Fit feature selection, categorical mappings, numeric imputation and rare-category grouping on original training rows.</p></div><div class="rf-method-block"><span>02 · TRAIN</span><h3>Balance training data only</h3><p>Use SMOTEN, SMOTENC or SMOTE according to predictor types. Train a fixed 200-tree Random Forest with maximum depth 10 using sparse float32 inputs.</p></div><div class="rf-method-block"><span>03 · EVALUATE</span><h3>Predict and explain held-out rows</h3><p>Keep test records unresampled. Measure classification scores, incident recall and resource costs. Explain the main-split model with SHAP.</p></div></div><p class="rf-note">No hyperparameter search, best-split selection or test-selected threshold is used. Every dataset and target has its own model.</p></div><div class="rf-card"><h2>What the evidence supports</h2><p>These results describe held-out prediction and five-split consistency for the supplied datasets. They do not alone establish big-data scalability, formal anonymization, privacy compliance, fairness or ethical decision-making ability. Synthetic records and SHAP explanations do not certify those properties.</p></div><div class="rf-card"><h2>Complete records remain available</h2><p>The academic report contains all classification reports, confusion matrices, resource tables, 49 planned SHAP plots when all analyses succeed, question wording, category mappings and full audit records. Audit details can be expanded on screen. Printing keeps the score tables and graphs while omitting raw JSON appendices.</p><button type="button" class="rf-button" data-open-academic style="margin-top:16px">Open academic report and audits</button></div></section>
<footer class="rf-footer"><span>Random Forest research report · Main split and five-split consistency</span><span>Offline HTML · Embedded data and images</span></footer>
</main></div></div>'''
    script = r'''<script id="rf-dashboard-script">
(function(){'use strict';
const byId=id=>document.getElementById(id);
const esc=value=>String(value==null?'':value).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const number=value=>typeof value==='number'&&Number.isFinite(value);
const percent=(value,digits=1)=>number(value)?(value*100).toFixed(digits)+'%':'N/A';
const fixed=(value,digits=3)=>number(value)?value.toFixed(digits):'N/A';
const count=value=>number(value)?value.toLocaleString():'N/A';
const seconds=value=>number(value)?(value<.001?value.toFixed(6):value.toFixed(3))+' s':'N/A';
const mib=value=>number(value)?value.toFixed(2)+' MiB':'N/A';
const friendly=name=>name==='Data Privacy form.xlsx'?'Data Privacy':name==='responses_english (1).xlsx'?'English survey':name.replace(/^synthetic_dataset_(\d+)\.xlsx$/,'Synthetic $1');
const titles={overview:'Study overview',explore:'Dataset explorer',incidents:'Incident detection recall',efficiency:'Runtime and memory',shap:'SHAP explanations',method:'Method and interpretation'};
let payload,rows,protocol,files,state={panel:'overview',file:'',task:'original'},figureGroups=[];
function current(){return rows.find(row=>row.dataset===state.file&&(row.task_kind||'original')===state.task)||null;}
function badge(row){return row.incident_labels_simulated?'<span class="rf-pill rf-pill-simulated">SIMULATED labels</span>':row.type==='synthetic'?'<span class="rf-pill">Synthetic data</span>':'<span class="rf-pill rf-pill-success">Public survey</span>';}
function table(headers,body,extra=''){return '<table '+extra+'><thead><tr>'+headers.map(h=>'<th scope="col">'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+body+'</tbody></table>';}
function cell(value,cls=''){return '<td'+(cls?' class="'+cls+'"':'')+'>'+value+'</td>';}
function statList(items){return items.map(([label,value])=>'<div><span>'+esc(label)+'</span><strong>'+esc(value)+'</strong></div>').join('');}
function metric(label,value,note){return '<div class="rf-metric"><label>'+esc(label)+'</label><strong>'+esc(value)+'</strong><small>'+esc(note)+'</small></div>';}
function analysisName(row){return row.task_kind==='incident_detection'?'Incident classification':row.outcome||'Original outcome';}
function scoreBars(items){return items.map(([label,value])=>'<div class="rf-score-row"><span class="rf-score-label">'+esc(label)+'</span><div class="rf-score-track" aria-hidden="true"><div class="rf-score-fill" style="width:'+(number(value)?Math.max(0,Math.min(100,value*100)):0)+'%"></div></div><span class="rf-score-value">'+esc(percent(value))+'</span></div>').join('');}
function simulationText(row){return '<strong>Simulated incident task.</strong> All ten predictor answers and the incident target were generated independently. These scores test the software workflow; they do not measure actual student security or real-world incident detection.';}
function setTheme(theme){document.documentElement.dataset.rfTheme=theme;byId('rf-theme-toggle').textContent=theme==='dark'?'Light mode':'Dark mode';byId('rf-theme-toggle').setAttribute('aria-pressed',String(theme==='dark'));try{localStorage.setItem('rf-report-theme',theme);}catch(error){}}
function academic(active){document.documentElement.classList.toggle('rf-detail',active);byId('rf-academic-view').hidden=active;byId('rf-dashboard-view').hidden=!active;byId('rf-panel-title').textContent=active?'Academic report and audits':titles[state.panel];window.scrollTo({top:0,behavior:'auto'});}
function showPanel(panel){if(!titles[panel])return;state.panel=panel;academic(false);document.querySelectorAll('#rf-dashboard .rf-panel').forEach(el=>{el.hidden=el.id!=='rf-panel-'+panel;});document.querySelectorAll('.rf-nav [data-panel]').forEach(el=>{if(el.dataset.panel===panel)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');});byId('rf-panel-title').textContent=titles[panel];byId('rf-context').hidden=!['explore','efficiency','shap'].includes(panel);renderSelected();}
function fillTaskOptions(){const tasks=rows.filter(row=>row.dataset===state.file);const select=byId('rf-task-select');select.replaceChildren();tasks.forEach(row=>{const value=row.task_kind||'original';select.add(new Option(value==='incident_detection'?'Incident classification':'Original outcome',value));});if(!tasks.some(row=>(row.task_kind||'original')===state.task))state.task=tasks[0]?(tasks[0].task_kind||'original'):'original';select.value=state.task;select.disabled=!tasks.length;}
function choose(file,task='original',panel='explore'){state.file=file;state.task=task;byId('rf-dataset-select').value=file;fillTaskOptions();showPanel(panel);}
function renderOverview(){const completed=rows.filter(row=>row.status==='completed').length;byId('rf-completion').textContent=completed+' of '+rows.length+' analyses completed';byId('rf-completion').classList.toggle('rf-pill-success',completed===rows.length);const refreshed=Boolean(payload.run_metadata&&payload.run_metadata.presentation_refresh);byId('rf-refresh-status').textContent=refreshed?'Layout refreshed · verified results':'Recorded execution results';
const counts=[['Datasets',protocol.dataset_count,'Separate source files','06'],['Analyses',protocol.analysis_count,'Outcomes and incident targets','12'],['Forest fits',protocol.fitted_forests,'Five splits per analysis','RF'],['SHAP plots',protocol.embedded_shap_graphs,'Embedded explanations','SH']];byId('rf-counts').innerHTML=counts.map(([label,value,note,symbol])=>'<div class="rf-count"><span class="rf-count-label">'+esc(label)+'</span><span class="rf-count-symbol" aria-hidden="true">'+esc(symbol)+'</span><div class="rf-count-value">'+esc(count(value))+'</div><small>'+esc(note)+'</small></div>').join('');
const originals=rows.filter(row=>row.task_kind!=='incident_detection');byId('rf-overview-table').innerHTML=table(['Dataset','Prediction outcome','Accuracy','Macro F1','Five-split accuracy','Status'],originals.map(row=>'<tr>'+cell('<button type="button" class="rf-table-name" data-choose-file="'+esc(row.dataset)+'">'+esc(friendly(row.dataset))+'</button><small class="rf-table-tag">'+esc(row.type==='synthetic'?'Synthetic records':'Public survey')+'</small>')+cell('<span class="rf-short-outcome">'+esc(row.outcome)+'</span>')+cell(esc(percent(row.accuracy)),'rf-number')+cell(esc(percent(row.macro_f1)),'rf-number')+cell(esc(percent(row.five_split_accuracy_mean))+'<small class="rf-table-tag">SD '+esc(number(row.five_split_accuracy_std)?(row.five_split_accuracy_std*100).toFixed(2)+' pp':'N/A')+'</small>','rf-number')+cell('<span class="rf-table-status">'+esc(row.status)+'</span>')+'</tr>').join(''));
byId('rf-method-strip').innerHTML=[['Random Forest',count(protocol.n_estimators)+' trees'],['Maximum depth',String(protocol.max_depth??'N/A')],['Train / test','70% / 30%'],['Consistency',(protocol.split_seeds||[]).join(', ')]].map(([label,value])=>'<div><span>'+esc(label)+'</span><strong>'+esc(value)+'</strong></div>').join('');}
function renderIncidents(){const incidentRows=rows.filter(row=>row.task_kind==='incident_detection');byId('rf-incidents-table').innerHTML=table(['Dataset','Evidence','Recall','Precision','F1','False-alarm rate','Incident test rows'],incidentRows.map(row=>'<tr>'+cell('<button type="button" class="rf-table-name" data-choose-file="'+esc(row.dataset)+'" data-choose-task="incident_detection">'+esc(friendly(row.dataset))+'</button>')+cell(badge(row))+cell(esc(percent(row.detection_recall)),'rf-number')+cell(esc(percent(row.detection_precision)),'rf-number')+cell(esc(percent(row.detection_f1)),'rf-number')+cell(esc(percent(row.false_alarm_rate)),'rf-number')+cell(esc(count(row.positive_support)),'rf-number')+'</tr>').join('')||'<tr><td colspan="7" class="rf-empty">No incident analyses are available.</td></tr>');}
function renderSelected(){const raw=current();if(!raw)return;const row=raw.status==='completed'?raw:{...raw,accuracy:null,macro_f1:null,macro_precision:null,macro_recall:null,weighted_f1:null,detection_f1:null,detection_precision:null,detection_recall:null,confusion_matrix:[],classes:[]};const selectedIndex=rows.indexOf(raw);const sim=Boolean(row.incident_labels_simulated);const marker=byId('rf-context-label');marker.textContent=sim?'SIMULATED incident labels':row.type==='synthetic'?'Synthetic records':'Public survey';marker.className='rf-pill '+(sim?'rf-pill-simulated':row.type==='public'?'rf-pill-success':'');byId('rf-analysis-heading').textContent=friendly(row.dataset)+' · '+analysisName(row);byId('rf-analysis-target').textContent='Prediction target: '+row.target;byId('rf-analysis-status').textContent='Model '+row.status+' · Consistency '+row.consistency_status+' · SHAP '+row.shap_status+(row.reason?' · '+row.reason:'');['rf-simulation-explore','rf-simulation-shap'].forEach(id=>{byId(id).hidden=!sim;if(sim)byId(id).innerHTML=simulationText(row);});
byId('rf-metrics').innerHTML=metric('Accuracy',percent(row.accuracy),'Main held-out split')+(row.task_kind==='incident_detection'?metric('Incident F1',percent(row.detection_f1),'Positive incident class')+metric('Incident precision',percent(row.detection_precision),'Positive incident class')+metric('Incident recall',percent(row.detection_recall),'TP / (TP + FN)'):metric('Macro F1',percent(row.macro_f1),'Equal weight for every class')+metric('Macro precision',percent(row.macro_precision),'Equal weight for every class')+metric('Macro recall',percent(row.macro_recall),'Equal weight for every class'));byId('rf-performance-bars').innerHTML=scoreBars([['Accuracy',row.accuracy],['Macro precision',row.macro_precision],['Macro recall',row.macro_recall],['Macro F1',row.macro_f1],['Weighted F1',row.weighted_f1]]);
const splits=row.status==='completed'&&row.consistency_status==='completed'?(row.consistency_runs||[]):[];byId('rf-consistency').innerHTML=table(['Split seed','Accuracy','Macro F1'],splits.map(split=>'<tr>'+cell(esc(split.split_seed))+cell(esc(percent(split.accuracy)),'rf-number')+cell(esc(percent(split.macro_f1)),'rf-number')+'</tr>').join(''))+'<p class="rf-note">Mean accuracy <strong>'+esc(percent(row.five_split_accuracy_mean))+'</strong> · sample SD '+esc(number(row.five_split_accuracy_std)?(row.five_split_accuracy_std*100).toFixed(2)+' percentage points':'N/A')+'.</p>';
const classes=row.classes||[];const matrix=row.confusion_matrix||[];let max=0;matrix.forEach(line=>line.forEach(value=>{if(number(value))max=Math.max(max,value);}));byId('rf-confusion').innerHTML=classes.length?table(['Actual / predicted',...classes],matrix.map((line,i)=>'<tr><th scope="row">'+esc(classes[i])+'</th>'+line.map(value=>'<td style="background:rgba(49,93,215,'+(max?(.04+.18*value/max):.04).toFixed(3)+')">'+esc(value)+'</td>').join('')+'</tr>'),'class="rf-confusion"'):'<p class="rf-empty">A confusion matrix is not available.</p>';
byId('rf-training-summary').innerHTML=statList([['Rows used',count(row.rows_used)],['Training / test rows',count(row.train_rows)+' / '+count(row.test_rows)],['Survey predictors',count(row.features)],['Encoded RF columns',count(row.encoded_features)],['Training sampler',row.smote_settings?.resampling_method||'N/A'],['SMOTE neighbors',count(row.smote_k_neighbors)],['Balanced training rows',count(row.resampled_training_rows)],['Weighted F1',percent(row.weighted_f1)]]);
byId('rf-resource-metrics').innerHTML=metric('Fit and preparation',seconds(row.fit_seconds),'Training preparation + sampler + forest')+metric('Prediction batch',seconds(row.prediction_batch_seconds),'Median of five RF-only batches')+metric('Fit-stage sampled RSS',mib(row.fit_sampled_peak_rss_mib),'Includes loaded libraries and caches')+metric('Forest arrays',mib(row.forest_arrays_mib),'Partial model storage');byId('rf-resource-target').textContent=friendly(row.dataset)+' · '+analysisName(row);const phases={fit_and_preparation:'Fit and preparation',prediction_five_batches:'Five prediction batches',four_additional_splits:'Four additional split fits',explanation_setup:'Explanation setup',shap_computation:'SHAP computation',shap_graph_rendering:'SHAP rendering'};byId('rf-resource-table').innerHTML=table(['Operation','Elapsed time','Sampled peak RSS','RSS increase','Process role'],Object.entries(row.resources||{}).map(([key,value])=>'<tr>'+cell(esc(phases[key]||key))+cell(esc(seconds(value.elapsed_seconds)),'rf-number')+cell(esc(mib(value.sampled_peak_rss_mib)),'rf-number')+cell(esc(mib(value.rss_increase_mib)),'rf-number')+cell(esc(value.process_role||'N/A'))+'</tr>').join(''));
const plots=figureGroups[selectedIndex]||[];const select=byId('rf-shap-select');const previous=select.value;select.replaceChildren();plots.forEach((figure,index)=>select.add(new Option(index===0?'Global feature importance':'Class: '+(classes[index-1]??index-1),String(index))));if(plots.some((figure,index)=>String(index)===previous))select.value=previous;select.disabled=!plots.length;byId('rf-shap-subtitle').textContent=friendly(row.dataset)+' · '+analysisName(row)+' · '+count(row.shap_explained_rows)+' held-out rows';renderPlot();}
function renderPlot(){const row=current();if(!row)return;const plots=figureGroups[rows.indexOf(row)]||[];const index=Number(byId('rf-shap-select').value||0);const figure=plots[index];const gallery=byId('rf-gallery');gallery.replaceChildren();if(figure){const clone=figure.cloneNode(true);clone.querySelectorAll('[id]').forEach(el=>el.removeAttribute('id'));const image=clone.querySelector('img');if(image){image.loading='eager';image.decoding='async';}gallery.append(clone);byId('rf-shap-caption').textContent='Plot '+(index+1)+' of '+plots.length+' for this analysis. All '+protocol.embedded_shap_graphs+' report plots remain available in the academic report.';}else{const empty=document.createElement('p');empty.className='rf-empty';empty.textContent='No SHAP plot is available for this analysis.';gallery.append(empty);byId('rf-shap-caption').textContent=row.shap_error||'SHAP status: '+row.shap_status;}}
function prepareAcademicPrint(){document.querySelectorAll('#rf-legacy table').forEach(tableEl=>{const header=tableEl.querySelector('thead tr:last-child');if(!header)return;const heads=Array.from(header.children).map(th=>th.textContent.trim());if(heads.length<=10)return;tableEl.classList.add('rf-wide');tableEl.querySelectorAll('tbody tr').forEach(tr=>Array.from(tr.children).forEach((cell,index)=>{cell.dataset.label=heads[index]||'Value';}));});}
try{payload=JSON.parse(byId('experiment-results').textContent);rows=Array.isArray(payload.datasets)?payload.datasets:[];protocol=payload.protocol||{};files=[...new Set(rows.map(row=>row.dataset))];figureGroups=rows.map((row,index)=>row.shap_status==='completed'?Array.from(document.querySelectorAll('#dataset-'+(index+1)+' figure')):[]);const select=byId('rf-dataset-select');files.forEach(file=>select.add(new Option(friendly(file),file)));select.disabled=!files.length;state.file=files[0]||'';select.value=state.file;fillTaskOptions();renderOverview();renderIncidents();renderSelected();prepareAcademicPrint();let theme='light';try{const stored=localStorage.getItem('rf-report-theme');if(stored==='dark'||stored==='light')theme=stored;}catch(error){}setTheme(theme);byId('rf-theme-toggle').addEventListener('click',()=>setTheme(document.documentElement.dataset.rfTheme==='dark'?'light':'dark'));byId('rf-dataset-select').addEventListener('change',event=>{state.file=event.target.value;fillTaskOptions();renderSelected();});byId('rf-task-select').addEventListener('change',event=>{state.task=event.target.value;renderSelected();});byId('rf-shap-select').addEventListener('change',renderPlot);document.querySelectorAll('.rf-nav [data-panel]').forEach(button=>button.addEventListener('click',()=>showPanel(button.dataset.panel)));document.querySelectorAll('[data-open-academic],#rf-academic-view').forEach(button=>button.addEventListener('click',()=>academic(true)));byId('rf-dashboard-view').addEventListener('click',()=>academic(false));byId('rf-print').addEventListener('click',()=>window.print());byId('rf-app').addEventListener('click',event=>{const button=event.target.closest('[data-choose-file]');if(button)choose(button.dataset.chooseFile,button.dataset.chooseTask||'original');});window.addEventListener('beforeprint',()=>document.querySelectorAll('#rf-legacy figure img').forEach(image=>{image.loading='eager';}));document.documentElement.classList.add('rf-ready');byId('rf-app').hidden=false;
}catch(error){console.error('Dashboard unavailable; the complete report remains visible.',error);document.documentElement.classList.remove('rf-ready');byId('rf-app').hidden=true;}
})();
</script>'''
    document = document.replace('</head>', css + '</head>', 1)
    document = document.replace('<main>', '<main id="rf-legacy">', 1)
    document = document.replace('<body>', '<body>' + shell, 1)
    document = document.replace('</body>', script + '</body>', 1)
    return document


def extend_dashboard_interactions(document):
    """Add offline filters, explicit CSV downloads, and descriptive comparisons."""
    def replace_once(old, new):
        nonlocal document
        if document.count(old) != 1:
            raise ValueError('The dashboard markup changed; review the interactive control integration')
        document = document.replace(old, new, 1)

    css = r'''<style id="rf-interaction-styles">
.rf-filter-tools{display:flex;align-items:flex-end;gap:12px;flex-wrap:wrap;margin:0 0 15px}
.rf-filter-tools label,.rf-compare-controls label{display:grid;gap:7px;color:var(--rf-muted);font-size:11px;font-weight:600;min-width:0}
.rf-filter-search{flex:1 1 240px}.rf-filter-type{flex:0 1 175px}.rf-search{font:inherit;font-size:12px;width:100%;box-sizing:border-box;min-height:38px;padding:10px 12px;border:1px solid var(--rf-line);border-radius:7px;background:var(--rf-surface);color:var(--rf-ink)}
.rf-search::placeholder{color:var(--rf-muted)}.rf-search:focus-visible{outline:3px solid var(--rf-blue);outline-offset:3px}
.rf-filter-tools .rf-button{min-height:38px}#rf-app button:disabled{opacity:.5;cursor:default}
.rf-filter-result{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:11px;color:var(--rf-muted);margin:0 0 15px}.rf-csv-note{font-size:10px;color:var(--rf-muted);margin:10px 0 0!important}
.rf-compare-controls{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px}.rf-compare-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px;margin-bottom:20px}.rf-compare-grid>.rf-card{margin-bottom:0}.rf-compare-grid h3{font-size:15px;margin:10px 0}.rf-compare-grid p{overflow-wrap:anywhere}.rf-compare-label{font-size:10px;color:var(--rf-blue);text-transform:uppercase;letter-spacing:.06em;font-weight:650}
.rf-compare-table th,.rf-compare-table td{white-space:normal!important;overflow-wrap:anywhere}.rf-compare-table th{width:33.333%}.rf-compare-table td:not(:first-child){font-variant-numeric:tabular-nums}.rf-compare-note{margin-bottom:20px}.rf-compare-actions{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;margin-top:18px}.rf-compare-actions p{max-width:700px}
@media(max-width:780px){.rf-filter-tools{gap:10px}.rf-filter-search{flex-basis:100%}.rf-filter-type{flex:1 1 130px}.rf-filter-tools .rf-button{flex:0 1 auto}.rf-compare-controls,.rf-compare-grid{grid-template-columns:minmax(0,1fr);gap:14px}.rf-compare-table th,.rf-compare-table td{padding:9px!important;font-size:11px!important}.rf-compare-actions{align-items:stretch}.rf-compare-actions button{width:100%}}
@media print{.rf-filter-tools,.rf-filter-result,.rf-csv-note{display:none!important}}
</style>'''
    replace_once('</head>', css + '</head>')

    for scope, target, description in [
        ('overview', 'rf-overview-table', 'Search datasets or prediction outcomes'),
        ('incidents', 'rf-incidents-table', 'Search datasets or incident questions'),
    ]:
        tools = f'''<div class="rf-filter-tools" role="group" aria-label="{scope.capitalize()} table filters">
<label class="rf-filter-search">Search<input class="rf-search" type="search" id="rf-{scope}-search" placeholder="{description}" autocomplete="off"></label>
<label class="rf-filter-type">Dataset type<select class="rf-select" id="rf-{scope}-type"><option value="all">All types</option><option value="public">Public surveys</option><option value="synthetic">Synthetic datasets</option></select></label>
<button type="button" class="rf-button" id="rf-{scope}-clear">Clear filters</button><button type="button" class="rf-button" id="rf-{scope}-download">Download CSV</button>
</div><div class="rf-filter-result"><span id="rf-{scope}-count" role="status" aria-live="polite"></span><span>Export includes the rows currently shown.</span></div>
<p class="rf-empty" id="rf-{scope}-empty" hidden>No matching analyses. Clear the search or filters to see the results.</p>'''
        replace_once(f'<div id="{target}" class="rf-table-wrap"></div>', tools + f'<div id="{target}" class="rf-table-wrap"></div><p class="rf-csv-note">CSV scores use the original 0–1 proportions. Times are seconds and memory values are MiB.</p>')

    nav = '''<button type="button" data-panel="compare"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 4h5v12H3zM12 4h5v12h-5zM8 10h4"/></svg>Compare analyses</button>
 '''
    replace_once(' <button type="button" data-panel="method">', nav + '<button type="button" data-panel="method">')
    replace_once("shap:'SHAP explanations',method:'Method and interpretation'", "shap:'SHAP explanations',compare:'Compare analyses',method:'Method and interpretation'")
    panel = '''<section id="rf-panel-compare" class="rf-panel" aria-label="Compare analyses" hidden>
<div class="rf-card"><div class="rf-card-header"><div><h2>Compare two analyses</h2><p>Inspect recorded results side by side. Each selection is a separate dataset and prediction task.</p></div></div>
<div class="rf-compare-controls"><label>Left analysis<select class="rf-select" id="rf-compare-left" aria-label="Left analysis"></select></label><label>Right analysis<select class="rf-select" id="rf-compare-right" aria-label="Right analysis"></select></label></div></div>
<div id="rf-compare-warning" class="rf-callout rf-compare-note" role="status" aria-live="polite"></div>
<div class="rf-compare-grid"><div class="rf-card" id="rf-compare-left-summary"></div><div class="rf-card" id="rf-compare-right-summary"></div></div>
<div class="rf-card"><div class="rf-card-header"><div><h2>Recorded metrics</h2><p>Metrics with different definitions are listed separately. No overall score or winner is calculated.</p></div></div><div id="rf-compare-table" class="rf-table-wrap"></div>
<div class="rf-compare-actions"><p>Runtime and sampled RSS include the execution context. This view is not a controlled speed or memory benchmark.</p><button type="button" class="rf-button" id="rf-compare-download">Download comparison CSV</button></div><p class="rf-csv-note">CSV contains two labeled rows. Scores remain 0–1 proportions, not displayed percentages.</p></div></section>
'''
    replace_once('<section id="rf-panel-method"', panel + '<section id="rf-panel-method"')

    script = r'''<script id="rf-interaction-script">
(function () {
  'use strict';
  if (!document.documentElement.classList.contains('rf-ready')) return;
  const byId = id => document.getElementById(id);
  const source = JSON.parse(byId('experiment-results').textContent);
  const records = Array.isArray(source.datasets) ? source.datasets : [];
  const numeric = value => typeof value === 'number' && Number.isFinite(value);
  const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const percent = value => numeric(value) ? (value * 100).toFixed(1) + '%' : 'N/A';
  const decimal = (value, suffix = '') => numeric(value) ? value.toFixed(3) + suffix : 'N/A';
  const whole = value => numeric(value) ? value.toLocaleString() : 'N/A';
  const kind = row => row?.task_kind || 'original';
  const completed = row => row?.status === 'completed';
  const measured = (row, key) => completed(row) ? row[key] : null;
  const incident = row => kind(row) === 'incident_detection';
  const friendly = filename => filename === 'Data Privacy form.xlsx' ? 'Data Privacy' : filename === 'responses_english (1).xlsx' ? 'English survey' : String(filename).replace(/\.xlsx$/i, '').replace('synthetic_dataset_', 'Synthetic ');
  const evidence = row => row.incident_labels_simulated ? 'SIMULATED incident labels — software test only' : row.type === 'synthetic' ? 'Synthetic records' : 'Public survey';
  const taskName = row => incident(row) ? 'Incident classification' : row.outcome || 'Original outcome';
  const scopes = {
    overview: records.filter(row => !incident(row)),
    incidents: records.filter(row => incident(row)),
  };
  function normalized(value) { return String(value ?? '').normalize('NFKC').toLocaleLowerCase().trim(); }
  function matching(scope) {
    const query = normalized(byId('rf-' + scope + '-search').value);
    const type = byId('rf-' + scope + '-type').value;
    return scopes[scope].filter(row => (type === 'all' || row.type === type) && (!query || normalized([friendly(row.dataset), row.dataset, row.outcome, row.target, row.type, row.status, evidence(row)].join(' ')).includes(query)));
  }
  function filterTable(scope) {
    const visible = matching(scope);
    const allowed = new Set(visible);
    const wrapper = byId(scope === 'overview' ? 'rf-overview-table' : 'rf-incidents-table');
    const tableRows = [...wrapper.querySelectorAll('tbody tr')];
    scopes[scope].forEach((row, index) => { if (tableRows[index]) tableRows[index].hidden = !allowed.has(row); });
    wrapper.hidden = !visible.length;
    byId('rf-' + scope + '-empty').hidden = Boolean(visible.length);
    byId('rf-' + scope + '-count').textContent = visible.length + ' of ' + scopes[scope].length + ' rows shown';
    byId('rf-' + scope + '-download').disabled = !visible.length;
    return visible;
  }
  // Text fields that spreadsheet applications could treat as formulas are escaped.
  // Actual numbers, including negative measurements, retain their numeric representation.
  function csvCell(value) {
    if (value === null || value === undefined || (typeof value === 'number' && !Number.isFinite(value))) return '';
    let text = String(value);
    if (typeof value === 'string' && (/^[\s]*[=+\-@]/.test(text) || /^[\t\r\n]/.test(text))) text = "'" + text;
    return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
  }
  const commonFields = ['dataset','type','task_kind','outcome','target','status','rows_used','train_rows','test_rows','accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1','five_split_accuracy_mean','five_split_accuracy_std','fit_seconds','prediction_batch_seconds','fit_sampled_peak_rss_mib','forest_arrays_mib'];
  const incidentFields = ['incident_labels_simulated','positive_class','negative_class','detection_recall','detection_precision','detection_f1','false_alarm_rate','missed_incident_rate','tp','fn','fp','tn','positive_support','negative_support','five_split_detection_recall_mean','five_split_detection_recall_std'];
  function exportRecord(row) {
    const output = {...row};
    output.task_kind = kind(row);
    output.incident_labels_simulated = Boolean(row.incident_labels_simulated);
    output.evidence = evidence(row);
    if (!completed(row)) {
      for (const key of ['accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1','five_split_accuracy_mean','five_split_accuracy_std',...incidentFields.filter(name => name.startsWith('detection_') || name.endsWith('_rate') || name.startsWith('five_split_'))]) output[key] = null;
    }
    return output;
  }
  function downloadCSV(filename, fields, data) {
    if (!data.length) return;
    const csv = '\uFEFF' + [fields, ...data.map(row => fields.map(field => row[field]))].map(row => row.map(csvCell).join(',')).join('\r\n') + '\r\n';
    const url = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8'}));
    const anchor = document.createElement('a');
    anchor.href = url; anchor.download = filename; anchor.hidden = true;
    document.body.append(anchor); anchor.click(); anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  for (const scope of Object.keys(scopes)) {
    byId('rf-' + scope + '-search').addEventListener('input', () => filterTable(scope));
    byId('rf-' + scope + '-type').addEventListener('change', () => filterTable(scope));
    byId('rf-' + scope + '-clear').addEventListener('click', () => {
      byId('rf-' + scope + '-search').value = ''; byId('rf-' + scope + '-type').value = 'all'; filterTable(scope);
    });
    byId('rf-' + scope + '-download').addEventListener('click', () => {
      const fields = scope === 'incidents' ? [...commonFields, ...incidentFields, 'evidence'] : [...commonFields, 'evidence'];
      downloadCSV('rf_' + (scope === 'incidents' ? 'incident' : 'original') + '_results_filtered.csv', fields, matching(scope).map(exportRecord));
    });
    filterTable(scope);
  }
  const leftSelect = byId('rf-compare-left'), rightSelect = byId('rf-compare-right');
  records.forEach((row, index) => {
    const label = friendly(row.dataset) + ' · ' + taskName(row) + (row.incident_labels_simulated ? ' · SIMULATED' : '');
    leftSelect.add(new Option(label, String(index))); rightSelect.add(new Option(label, String(index)));
  });
  const originalSynthetic = records.map((row, index) => ({row,index})).filter(item => item.row.type === 'synthetic' && !incident(item.row));
  leftSelect.value = String(originalSynthetic[0]?.index ?? 0);
  rightSelect.value = String(originalSynthetic[1]?.index ?? Math.min(1, records.length - 1));
  leftSelect.disabled = rightSelect.disabled = !records.length;
  function chosen(select) {
    if (select.value === '') return null;
    return records[Number(select.value)] || null;
  }
  function comparisonNote(left, right) {
    if (!left || !right) return 'Choose two available analyses to inspect their recorded results.';
    let text;
    if (left === right) text = 'The same analysis is selected twice. Values describe the same model evaluation.';
    else if (kind(left) !== kind(right) || left.target !== right.target || left.outcome !== right.outcome || Boolean(left.incident_labels_simulated) !== Boolean(right.incident_labels_simulated)) text = 'Different targets or incident definitions: these scores describe different prediction tasks and do not establish that one model is better.';
    else text = 'The target definition matches, but records and train/test samples differ. This is a descriptive comparison, not a matched benchmark.';
    if (left.type === 'synthetic' || right.type === 'synthetic') text += ' Synthetic inputs are generated records; simulated incident scores test the software workflow only.';
    return text + ' No pooled score or winner is calculated.';
  }
  function summary(row, side) {
    if (!row) return '<p class="rf-empty">No analysis is available.</p>';
    const badge = row.incident_labels_simulated ? 'rf-pill-simulated' : row.type === 'public' ? 'rf-pill-success' : '';
    return '<span class="rf-compare-label">' + side + ' analysis</span><h3>' + escapeHTML(friendly(row.dataset)) + '</h3><span class="rf-pill ' + badge + '">' + escapeHTML(evidence(row)) + '</span><p class="rf-target">' + escapeHTML(taskName(row)) + '</p><p class="rf-target"><strong>Target:</strong> ' + escapeHTML(row.target) + '</p><p class="rf-note">Rows used: ' + escapeHTML(whole(row.rows_used)) + ' · Train / test: ' + escapeHTML(whole(row.train_rows)) + ' / ' + escapeHTML(whole(row.test_rows)) + '<br>Status: ' + escapeHTML(row.status || 'Unavailable') + '</p>';
  }
  function renderComparison() {
    const left = chosen(leftSelect), right = chosen(rightSelect);
    const note = comparisonNote(left, right);
    byId('rf-compare-warning').textContent = note;
    byId('rf-compare-warning').classList.toggle('rf-callout-simulation', Boolean(left?.incident_labels_simulated || right?.incident_labels_simulated));
    byId('rf-compare-left-summary').innerHTML = summary(left, 'Left');
    byId('rf-compare-right-summary').innerHTML = summary(right, 'Right');
    byId('rf-compare-download').disabled = !left || !right;
    const metrics = [
      ['Accuracy', row => percent(measured(row, 'accuracy'))],
      ['Macro F1', row => percent(measured(row, 'macro_f1'))],
      ['Macro precision', row => percent(measured(row, 'macro_precision'))],
      ['Macro recall', row => percent(measured(row, 'macro_recall'))],
      ['Weighted F1', row => percent(measured(row, 'weighted_f1'))],
      ['Incident recall (positive class)', row => incident(row) ? percent(measured(row, 'detection_recall')) : 'N/A'],
      ['Incident precision (positive class)', row => incident(row) ? percent(measured(row, 'detection_precision')) : 'N/A'],
      ['Incident F1 (positive class)', row => incident(row) ? percent(measured(row, 'detection_f1')) : 'N/A'],
      ['Five-split mean accuracy', row => row.consistency_status === 'completed' ? percent(measured(row, 'five_split_accuracy_mean')) : 'N/A'],
      ['Five-split accuracy SD', row => row.consistency_status === 'completed' ? decimal(numeric(measured(row, 'five_split_accuracy_std')) ? row.five_split_accuracy_std * 100 : null, ' pp') : 'N/A'],
      ['Fit and preparation', row => decimal(row.fit_seconds, ' s')],
      ['Prediction batch (median)', row => decimal(row.prediction_batch_seconds, ' s')],
      ['Fit-stage sampled RSS', row => decimal(row.fit_sampled_peak_rss_mib, ' MiB')],
      ['Forest-array storage (partial)', row => decimal(row.forest_arrays_mib, ' MiB')],
    ];
    byId('rf-compare-table').innerHTML = '<table class="rf-compare-table"><thead><tr><th scope="col">Metric</th><th scope="col">Left analysis</th><th scope="col">Right analysis</th></tr></thead><tbody>' + metrics.map(([label, format]) => '<tr><th scope="row">' + escapeHTML(label) + '</th><td>' + escapeHTML(left ? format(left) : 'N/A') + '</td><td>' + escapeHTML(right ? format(right) : 'N/A') + '</td></tr>').join('') + '</tbody></table>';
  }
  leftSelect.addEventListener('change', renderComparison);
  rightSelect.addEventListener('change', renderComparison);
  byId('rf-compare-download').addEventListener('click', () => {
    const left = chosen(leftSelect), right = chosen(rightSelect);
    if (!left || !right) return;
    const note = comparisonNote(left, right);
    downloadCSV('rf_analysis_comparison.csv', ['side', ...commonFields, ...incidentFields, 'evidence', 'comparison_note'], [
      {...exportRecord(left), side:'left', comparison_note:note},
      {...exportRecord(right), side:'right', comparison_note:note},
    ]);
  });
  renderComparison();
})();
</script>'''
    replace_once('</body>', script + '</body>')
    return document


def add_dashboard_effects(document):
    """Add optional motion and an accessible graph viewer without changing results."""
    def replace_once(old, new):
        nonlocal document
        if document.count(old) != 1:
            raise ValueError('Review the dashboard effect integration after markup changes')
        document = document.replace(old, new, 1)

    css = r'''<style id="rf-effects-styles">
#rf-reading-progress{position:fixed;top:0;left:0;z-index:100;width:100%;height:3px;background:var(--rf-blue);transform:scaleX(0);transform-origin:left;pointer-events:none}
#rf-app button,.rf-shap-dialog button{position:relative;overflow:hidden}
.rf-ripple{position:absolute;pointer-events:none;border-radius:50%;background:currentColor;opacity:0;transform:scale(0);z-index:2}
.rf-effects-on .rf-ripple{animation:rf-ripple .5s ease-out}
@keyframes rf-ripple{from{opacity:.18;transform:scale(0)}to{opacity:0;transform:scale(1)}}
.rf-topbar{position:sticky;top:0;z-index:30}
@supports(backdrop-filter:blur(12px)){.rf-topbar{background:color-mix(in srgb,var(--rf-surface) 92%,transparent);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px)}}
.rf-count,.rf-metric{position:relative;isolation:isolate}
.rf-count:before,.rf-metric:before{content:"";position:absolute;inset:0;border-radius:inherit;pointer-events:none;z-index:-1;opacity:0;background:radial-gradient(280px circle at var(--rf-light-x,50%) var(--rf-light-y,50%),color-mix(in srgb,var(--rf-blue) 13%,transparent),transparent 70%)}
.rf-effects-on .rf-count,.rf-effects-on .rf-metric{transition:transform .18s ease-out,box-shadow .18s ease-out,border-color .18s ease-out;transform:perspective(950px) rotateX(var(--rf-tilt-x,0deg)) rotateY(var(--rf-tilt-y,0deg)) translateY(var(--rf-lift,0px))}
.rf-effects-on .rf-count:before,.rf-effects-on .rf-metric:before{transition:opacity .2s ease}
@media(hover:hover) and (pointer:fine){.rf-effects-on .rf-count:hover,.rf-effects-on .rf-metric:hover{box-shadow:0 12px 28px rgba(20,40,75,.10);border-color:var(--rf-blue)}.rf-effects-on .rf-count:hover:before,.rf-effects-on .rf-metric:hover:before{opacity:1}.rf-effects-on .rf-button:hover{transform:translateY(-1px)}.rf-effects-on .rf-button{transition:transform .16s ease,background .16s ease,box-shadow .16s ease}.rf-effects-on .rf-card{transition:box-shadow .2s ease}.rf-effects-on .rf-card:hover{box-shadow:0 8px 25px rgba(20,40,75,.06)}}
#rf-app a,#rf-legacy a{background-image:linear-gradient(currentColor,currentColor);background-repeat:no-repeat;background-position:0 100%;background-size:0 1px;text-decoration:none}
.rf-effects-on #rf-app a,.rf-effects-on #rf-legacy a{transition:background-size .2s ease}
#rf-app a:hover,#rf-app a:focus-visible,#rf-legacy a:hover,#rf-legacy a:focus-visible{background-size:100% 1px}
.rf-viewer-launch{display:flex;justify-content:flex-end;align-items:center;gap:12px;margin:0 0 14px;flex-wrap:wrap}.rf-viewer-launch span{font-size:11px;color:var(--rf-muted)}#rf-gallery img{cursor:zoom-in}
.rf-shap-dialog{padding:0;width:min(94vw,1500px);max-width:94vw;max-height:94vh;border:1px solid var(--rf-line);border-radius:14px;background:var(--rf-surface);color:var(--rf-ink);box-shadow:0 30px 100px rgba(0,0,0,.3);overflow:hidden;font:14px/1.5 "Segoe UI",Arial,sans-serif}
.rf-shap-dialog[open]{display:flex;flex-direction:column}.rf-shap-dialog::backdrop{background:rgba(6,14,28,.68);backdrop-filter:blur(4px)}
.rf-viewer-head{display:flex;justify-content:space-between;align-items:flex-start;gap:18px;padding:18px 22px;border-bottom:1px solid var(--rf-line)}.rf-viewer-head h2{font-size:18px;margin:0 0 5px}.rf-viewer-head p{font-size:12px;color:var(--rf-muted);margin:0;overflow-wrap:anywhere}.rf-viewer-controls{display:flex;align-items:center;gap:15px;flex-wrap:wrap;padding:13px 22px}.rf-viewer-controls label{display:flex;align-items:center;gap:10px;font-size:12px}.rf-viewer-controls input{width:180px;max-width:40vw;accent-color:var(--rf-blue)}.rf-viewer-controls output{min-width:42px;font-variant-numeric:tabular-nums}.rf-viewer-controls p{margin:0;font-size:11px;color:var(--rf-muted)}
#rf-shap-viewport{overflow:auto;min-height:100px;max-height:67vh;flex:1 1 auto;background:#fff;border-top:1px solid var(--rf-line);overscroll-behavior:contain;touch-action:pan-x pan-y}
#rf-shap-viewport img{display:block;max-width:none;height:auto;user-select:none;-webkit-user-drag:none;cursor:inherit}
#rf-shap-viewport[data-zoomed="true"]{cursor:grab}#rf-shap-viewport.rf-dragging{cursor:grabbing}
.rf-viewer-note{font-size:11px;color:var(--rf-muted);margin:0;padding:10px 22px 14px;border-top:1px solid var(--rf-line)}
@media(max-width:780px){.rf-topbar{position:static}.rf-viewer-head{padding:14px;gap:10px}.rf-viewer-head h2{font-size:15px}.rf-viewer-controls{padding:12px 14px;gap:10px}.rf-viewer-note{padding:10px 14px}.rf-viewer-launch{justify-content:flex-start}.rf-shap-dialog{width:96vw;max-width:96vw}#rf-shap-viewport{max-height:62vh}}
@media(prefers-reduced-motion:reduce){.rf-ripple{animation:none!important}.rf-count,.rf-metric,.rf-button{transform:none!important;transition:none!important}.rf-count:before,.rf-metric:before{transition:none!important}}
@media print{#rf-reading-progress,.rf-ripple,.rf-shap-dialog,.rf-viewer-launch{display:none!important}.rf-shap-dialog::backdrop{display:none!important;background:transparent}.rf-topbar{position:static}}
</style>'''
    replace_once('</head>', css + '</head>')
    replace_once('<button type="button" class="rf-button" id="rf-theme-toggle"', '<button type="button" class="rf-button" id="rf-motion-toggle" aria-pressed="true" title="Turn decorative motion on or off">Effects on</button><button type="button" class="rf-button" id="rf-theme-toggle"')
    replace_once('<div id="rf-gallery" class="rf-gallery"></div>', '<div class="rf-viewer-launch"><span>Click the graph to inspect it at a larger size.</span><button type="button" class="rf-button" id="rf-expand-shap" aria-haspopup="dialog">Expand graph</button></div><div id="rf-gallery" class="rf-gallery"></div>')
    dialog = '''<div id="rf-reading-progress" aria-hidden="true"></div>
<dialog id="rf-shap-dialog" class="rf-shap-dialog" aria-labelledby="rf-viewer-title" aria-describedby="rf-viewer-source rf-viewer-note">
<div class="rf-viewer-head"><div><h2 id="rf-viewer-title">SHAP graph</h2><p id="rf-viewer-source"></p></div><button type="button" class="rf-button" id="rf-close-viewer" autofocus aria-label="Close graph viewer">Close</button></div>
<div class="rf-viewer-controls"><label for="rf-viewer-zoom">Zoom<input id="rf-viewer-zoom" type="range" min="100" max="250" step="25" value="100"><output id="rf-viewer-zoom-value" for="rf-viewer-zoom">100%</output></label><button type="button" class="rf-button" id="rf-viewer-reset">Reset view</button><p>Zoom, then drag to pan. Touch and keyboard scrolling are supported. Press Escape to close.</p></div>
<div id="rf-shap-viewport" tabindex="0" aria-label="Scrollable SHAP graph"><img id="rf-viewer-image" alt="Selected SHAP graph" draggable="false"></div><p id="rf-viewer-note" class="rf-viewer-note"></p>
</dialog>'''
    script = r'''<script id="rf-effects-script">
(function () {
  'use strict';
  if (!document.documentElement.classList.contains('rf-ready')) return;
  const root = document.documentElement;
  const app = document.getElementById('rf-app');
  const byId = id => document.getElementById(id);
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  const pointer = window.matchMedia('(hover: hover) and (pointer: fine)');
  const toggle = byId('rf-motion-toggle');
  const animations = new Set();
  let preference = 'auto', enabled = false;
  try { preference = localStorage.getItem('rf-report-effects') || 'auto'; } catch (error) {}
  function animate(element, frames, options) {
    if (!enabled || typeof element.animate !== 'function') return;
    const effect = element.animate(frames, options);
    animations.add(effect);
    effect.finished.catch(() => {}).finally(() => animations.delete(effect));
  }
  function updateMotion() {
    enabled = !reduce.matches && preference !== 'off';
    root.classList.toggle('rf-effects-on', enabled);
    root.dataset.rfMotion = enabled ? 'on' : 'off';
    toggle.disabled = reduce.matches;
    toggle.textContent = reduce.matches ? 'Reduced motion' : enabled ? 'Effects on' : 'Effects off';
    toggle.setAttribute('aria-pressed', String(enabled));
    toggle.title = reduce.matches ? 'Effects are off to respect your system reduced-motion preference' : 'Turn decorative motion on or off';
    if (!enabled) {
      animations.forEach(effect => effect.cancel());
      document.querySelectorAll('.rf-ripple').forEach(node => node.remove());
      app.querySelectorAll('.rf-count,.rf-metric').forEach(resetCard);
    }
  }
  toggle.addEventListener('click', () => {
    preference = enabled ? 'off' : 'on';
    try { localStorage.setItem('rf-report-effects', preference); } catch (error) {}
    updateMotion();
  });
  if (typeof reduce.addEventListener === 'function') reduce.addEventListener('change', updateMotion);
  updateMotion();
  function resetCard(card) {
    for (const key of ['--rf-tilt-x','--rf-tilt-y','--rf-lift','--rf-light-x','--rf-light-y']) card.style.removeProperty(key);
  }
  let pointerFrame = 0, hovered = null;
  app.addEventListener('pointermove', event => {
    if (!enabled || !pointer.matches || event.pointerType === 'touch') return;
    const card = event.target.closest('.rf-count,.rf-metric');
    if (hovered && hovered !== card) resetCard(hovered);
    hovered = card;
    if (!card || pointerFrame) return;
    const x = event.clientX, y = event.clientY;
    pointerFrame = requestAnimationFrame(() => {
      pointerFrame = 0;
      if (!enabled || hovered !== card) return;
      const box = card.getBoundingClientRect();
      const dx = Math.max(-.5,Math.min(.5,(x-box.left)/box.width-.5));
      const dy = Math.max(-.5,Math.min(.5,(y-box.top)/box.height-.5));
      card.style.setProperty('--rf-tilt-x',(-dy*4).toFixed(2)+'deg');
      card.style.setProperty('--rf-tilt-y',(dx*4).toFixed(2)+'deg');
      card.style.setProperty('--rf-lift','-2px');
      card.style.setProperty('--rf-light-x',(x-box.left).toFixed(1)+'px');
      card.style.setProperty('--rf-light-y',(y-box.top).toFixed(1)+'px');
    });
  }, {passive:true});
  app.addEventListener('pointerout', event => {
    const card = event.target.closest('.rf-count,.rf-metric');
    if (card && !card.contains(event.relatedTarget)) { resetCard(card); if (hovered === card) hovered = null; }
  });
  function ripple(button, x, y) {
    if (!enabled || button.disabled) return;
    const rect = button.getBoundingClientRect(), size = Math.hypot(rect.width,rect.height)*2;
    const dot = document.createElement('span');
    dot.className = 'rf-ripple'; dot.setAttribute('aria-hidden','true');
    Object.assign(dot.style,{width:size+'px',height:size+'px',left:(x-size/2)+'px',top:(y-size/2)+'px'});
    button.append(dot); setTimeout(() => dot.remove(),650);
  }
  document.addEventListener('pointerdown', event => {
    const button = event.target.closest('#rf-app button,.rf-shap-dialog button');
    if (!button || event.button !== 0) return;
    const box = button.getBoundingClientRect(); ripple(button,event.clientX-box.left,event.clientY-box.top);
  }, {passive:true});
  document.addEventListener('click', event => {
    const button = event.target.closest('#rf-app button,.rf-shap-dialog button');
    if (button && (event.detail === 0 || !button.querySelector('.rf-ripple'))) {
      const box = button.getBoundingClientRect();
      ripple(button,event.detail === 0 ? button.clientWidth/2 : event.clientX-box.left,event.detail === 0 ? button.clientHeight/2 : event.clientY-box.top);
    }
  });
  const seen = new WeakSet();
  const reveal = typeof IntersectionObserver === 'function' ? new IntersectionObserver(entries => {
    for (const entry of entries) if (entry.isIntersecting) {
      reveal.unobserve(entry.target);
      animate(entry.target,[{opacity:.6,translate:'0 10px'},{opacity:1,translate:'0 0'}],{duration:340,easing:'ease-out'});
    }
  },{threshold:.06}) : null;
  function register(node) {
    if (!reveal || node.nodeType !== 1) return;
    const elements = [...(node.matches('.rf-card,.rf-count,.rf-metric,.rf-callout') ? [node] : []), ...node.querySelectorAll('.rf-card,.rf-count,.rf-metric,.rf-callout')];
    for (const element of elements) if (!seen.has(element)) { seen.add(element); reveal.observe(element); }
  }
  register(app);
  new MutationObserver(changes => changes.forEach(change => change.addedNodes.forEach(register))).observe(app,{childList:true,subtree:true});
  document.addEventListener('toggle', event => {
    if (event.target.tagName !== 'DETAILS' || !event.target.open || !event.target.closest('#rf-legacy')) return;
    [...event.target.children].filter(child => child.tagName !== 'SUMMARY').forEach(child => animate(child,[{opacity:.3,translate:'0 -4px'},{opacity:1,translate:'0 0'}],{duration:180,easing:'ease-out'}));
  },true);
  let progressFrame = 0;
  function progress() {
    progressFrame = 0;
    const length = root.scrollHeight-root.clientHeight;
    byId('rf-reading-progress').style.transform = 'scaleX('+(length > 0 ? Math.max(0,Math.min(1,scrollY/length)) : 0)+')';
  }
  function scheduleProgress() { if (!progressFrame) progressFrame = requestAnimationFrame(progress); }
  window.addEventListener('scroll',scheduleProgress,{passive:true});
  window.addEventListener('resize',scheduleProgress,{passive:true});
  app.addEventListener('click',scheduleProgress);
  app.addEventListener('input',scheduleProgress);
  app.addEventListener('change',scheduleProgress);
  document.addEventListener('toggle',scheduleProgress,true);
  progress();
  const dialog = byId('rf-shap-dialog'), viewport = byId('rf-shap-viewport'), image = byId('rf-viewer-image');
  const zoom = byId('rf-viewer-zoom'), launch = byId('rf-expand-shap');
  let opener = null, dragging = null;
  function updateLaunch() { launch.disabled = !byId('rf-gallery').querySelector('img') || typeof dialog.showModal !== 'function'; }
  new MutationObserver(updateLaunch).observe(byId('rf-gallery'),{childList:true,subtree:true});
  updateLaunch();
  function applyZoom() {
    image.style.width = zoom.value+'%';
    viewport.dataset.zoomed = String(Number(zoom.value) > 100);
    byId('rf-viewer-zoom-value').textContent = zoom.value+'%';
    zoom.setAttribute('aria-valuetext',zoom.value+' percent');
  }
  function resetView() { zoom.value = '100'; applyZoom(); viewport.scrollTo(0,0); }
  function openViewer() {
    const original = byId('rf-gallery').querySelector('img');
    if (!original || dialog.open || typeof dialog.showModal !== 'function') return;
    opener = document.activeElement;
    image.src = original.src; image.alt = original.alt || 'Selected SHAP graph';
    byId('rf-viewer-title').textContent = 'SHAP · '+(byId('rf-shap-select').selectedOptions[0]?.textContent || 'Graph');
    byId('rf-viewer-source').textContent = byId('rf-shap-subtitle').textContent;
    const simulation = byId('rf-simulation-shap');
    byId('rf-viewer-note').textContent = !simulation.hidden ? simulation.textContent : 'SHAP explains fitted-model predictions. Feature contributions do not establish causal effects.';
    resetView(); dialog.showModal();
    animate(dialog,[{opacity:.6,scale:'.985'},{opacity:1,scale:'1'}],{duration:180,easing:'ease-out'});
  }
  launch.addEventListener('click',openViewer);
  byId('rf-gallery').addEventListener('click',event => { if (event.target.closest('img')) openViewer(); });
  byId('rf-close-viewer').addEventListener('click',()=>dialog.close());
  zoom.addEventListener('input',applyZoom);
  byId('rf-viewer-reset').addEventListener('click',resetView);
  dialog.addEventListener('click',event => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) dialog.close();
  });
  dialog.addEventListener('close',()=>{ image.removeAttribute('src'); dragging = null; viewport.classList.remove('rf-dragging'); if (opener?.isConnected) opener.focus({preventScroll:true}); });
  viewport.addEventListener('pointerdown',event => {
    if (event.pointerType === 'touch' || event.button !== 0 || Number(zoom.value) <= 100) return;
    dragging = {id:event.pointerId,x:event.clientX,y:event.clientY,left:viewport.scrollLeft,top:viewport.scrollTop};
    viewport.setPointerCapture(event.pointerId); viewport.classList.add('rf-dragging'); viewport.focus({preventScroll:true}); event.preventDefault();
  });
  viewport.addEventListener('pointermove',event => {
    if (!dragging || dragging.id !== event.pointerId) return;
    viewport.scrollLeft = dragging.left+dragging.x-event.clientX;
    viewport.scrollTop = dragging.top+dragging.y-event.clientY;
  });
  function finishDrag(event) {
    if (!dragging || dragging.id !== event.pointerId) return;
    if (viewport.hasPointerCapture(event.pointerId)) viewport.releasePointerCapture(event.pointerId);
    dragging = null; viewport.classList.remove('rf-dragging');
  }
  viewport.addEventListener('pointerup',finishDrag); viewport.addEventListener('pointercancel',finishDrag);
  window.addEventListener('beforeprint',()=>{ if (dialog.open) dialog.close(); });
})();
</script>'''
    replace_once('</body>', dialog + script + '</body>')
    return document


def save_report(results, all_graphs, output_path, run_metadata=None):
    """Write every advanced-pipeline result, plot and audit into one offline HTML."""
    run_metadata = dict(run_metadata or {})
    model_reference = run_metadata.pop('model_comparison_reference', None)
    optimization_reference = run_metadata.pop('optimization_reference', None)
    optimized = run_metadata.get('optimization_mode') == 'training_only_cv'
    presentation_refresh = bool(run_metadata.get('presentation_refresh'))
    analysis_count = len(results)
    planned_forests = analysis_count * len(SPLIT_SEEDS)
    if optimized:
        planned_forests += sum(not row.get('incident_labels_simulated') for row in results) * len(SPLIT_SEEDS) * 24
    planned_graphs = sum(1 + row['target_class_count'] for row in results
                         if row.get('target_class_count') is not None)
    worker_mode = run_metadata.get('worker_mode', 'serial')
    if worker_mode not in {'serial', 'isolated'}:
        raise ValueError('Unknown worker mode')
    run_metadata['worker_mode'] = worker_mode
    if worker_mode == 'serial':
        execution_explanation = (
            '<p><strong>Execution mode: serial.</strong> One persistent analysis worker '
            'sequentially performs fitting, prediction, consistency fits, SHAP and rendering '
            'for every analysis, with one native thread. The lightweight controller '
            'assembles the HTML. Models stay in the analysis worker, avoiding repeated '
            'model transfer and repeated heavy-library imports. Each split fits new '
            'preprocessors, sampler and forest. Only imported libraries and allocator '
            'caches are reused across analyses; learned objects are not reused.</p>')
        stage_memory_explanation = (
            '<p>All six stage records use the serial_analysis_worker role. Stage RSS '
            'includes loaded libraries, live data and allocator '
            'caches. The first fit runs before SHAP/plotting imports; later fits include '
            'those warm libraries and caches. Cold and warm stage RSS are not comparable '
            'model-only RAM measurements. Do not add stage peaks to estimate the '
            'whole-process-tree peak; use the external benchmark for that quantity.</p>')
        fit_scope = (
            'Fresh training-fitted preprocessing, training-only resampling and RF fit '
            'for each split in one persistent serial analysis worker')
        memory_scope = (
            'Sampled persistent serial-analysis-worker RSS for all six stages; later '
            'fits include warm SHAP/plotting libraries and allocator caches; not '
            'model-only RAM; requested interval 10ms')
        explanation_scope = (
            'SHAP and rendering run in the same persistent serial analysis worker as '
            'fitting; plotting libraries loaded once after the first model fit; '
            'setup/import cost recorded separately')
        execution_policy = (
            'One persistent analysis worker runs every analysis sequentially; '
            'lightweight controller assembles report; library/allocator caches reused, '
            'no learned model/preprocessor/sampler reused, no model transfer to controller')
    else:
        execution_explanation = (
            '<p><strong>Execution mode: isolated.</strong> Each analysis fits its five '
            'forests in a fresh model worker with one native thread. Model workers do '
            'not import SHAP or matplotlib. The shared parent performs SHAP and '
            'rendering, importing the plotting stack once after the first fit and '
            'reusing it across analyses. Each split fits new preprocessors, sampler '
            'and forest. This optional mode supports a controlled execution comparison.</p>')
        stage_memory_explanation = (
            '<p>RSS values apply to the process role named in each row. Fresh model-worker '
            'RSS and warm shared-parent explanation/rendering RSS include different '
            'libraries and live data, so they are not directly comparable model-only '
            'RAM measurements. Do not add stage peaks to estimate the whole-process-tree '
            'peak; use the external benchmark for that quantity.</p>')
        fit_scope = (
            'Fresh training-fitted preprocessing, training-only resampling and RF fit '
            'for each split in a fresh per-analysis model worker')
        memory_scope = (
            'Sampled current-process RSS per stage; fresh model-worker and warm '
            'shared-parent explanation scopes differ; not model-only RAM; requested '
            'interval 10ms')
        explanation_scope = (
            'SHAP and rendering run in the shared parent; plotting libraries loaded '
            'once after the first model fit; setup/import cost recorded separately')
        execution_policy = (
            'Fresh per-analysis model workers; shared explanation/rendering parent; '
            'new learned model/preprocessor/sampler for every split')
    policy = run_metadata.get('resampling_policy', 'categorical')
    if policy not in {'categorical', 'optimized'}:
        raise ValueError('The advanced pipeline requires its declared categorical policy')
    if len(results) != len(all_graphs):
        raise ValueError('Every result must have a corresponding graph collection')
    original_results = [row for row in results if row.get('task_kind') != 'incident_detection']
    incident_results = [row for row in results if row.get('task_kind') == 'incident_detection']
    public_incident_count = sum(row['type'] == 'public' for row in incident_results)
    simulated_incident_count = sum(row['type'] == 'synthetic' for row in incident_results)
    incident_summary = pd.DataFrame(security_summary(results))
    methods = sorted({row.get('smote_settings', {}).get('resampling_method', 'SMOTE')
                      for row in results if row.get('status') == 'completed'})
    graph_count = sum(len(graphs) for graphs in all_graphs)
    fitted_forests = sum(
        (1 if row.get('status') == 'completed' else 0)
        + max(0, len(row.get('consistency_runs', [])) - 1) for row in results)
    evaluation_forests = fitted_forests
    search_forests = sum(
        (audit.get('smote_settings', {}).get('optimization') or {}).get('actual_rf_fit_count', 0)
        for row in results for audit in (row.get('consistency_audit') or [
            {'smote_settings':row.get('smote_settings', {})}]))
    fitted_forests += search_forests
    detection_scores = pd.DataFrame(incident_results).reindex(columns=[
        'dataset', 'type', 'outcome', 'status', 'rows_used', 'detection_recall', 'detection_precision',
        'detection_f1', 'false_alarm_rate', 'missed_incident_rate',
        'positive_support', 'negative_support', 'tp', 'fn', 'fp', 'tn',
        'five_split_detection_recall_mean', 'five_split_detection_recall_std',
        'consistency_status', 'shap_status'])
    summary = pd.DataFrame(original_results).reindex(columns=[
        'dataset', 'type', 'outcome', 'status', 'rows_used',
        'original_features', 'features', 'encoded_features', 'accuracy',
        'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1',
        'smote_k_neighbors', 'resampled_training_rows',
        'five_split_accuracy_mean', 'five_split_accuracy_std',
        'consistency_status', 'shap_status'])
    # Expose feature/storage dimensions without changing the saved model results.
    cost_rows = []
    for result in results:
        cost_row = dict(result)
        encoding = result.get('feature_encoding', {})
        for key in ['sparse_train_bytes', 'sparse_test_bytes']:
            cost_row[key] = encoding.get(key)
        cost_rows.append(cost_row)
    cost_summary = pd.DataFrame(cost_rows).reindex(columns=[
        'dataset', 'outcome', 'original_features', 'features', 'encoded_features',
        'fit_seconds', 'prediction_batch_seconds', 'prediction_per_record_seconds',
        'fit_sampled_peak_rss_mib', 'forest_arrays_mib',
        'sparse_train_bytes', 'sparse_test_bytes'])

    comparison = run_metadata.get('comparison') or {}
    comparison_rows = comparison.get('rows', [])
    comparison_content = [
        '<section><h2>Matched ordinary-SMOTE baseline and advanced pipeline</h2>',
        '<p>Each row compares the same dataset and prediction target on matched split seeds '
        '42–46. Main-split results use seed 42; five-split results are descriptive means. '
        'Scores are proportions from 0 to 1. Changes are percentage points (after minus before). '
        'Targets are kept separate; there is no overall average across outcomes. '
        'The complete table retains gains and losses. These previously examined data '
        'and splits provide exploratory evidence, not independent final validation. '
        'The pipeline and all its encoding parameters are fixed; no outcome-specific '
        'method or model is selected from these test scores. Accuracy, F1 and incident '
        'recall can rise or fall, and any observed change is specific to these analyses.</p>']
    if comparison_rows:
        source = comparison.get('source_report', 'Supplied baseline report')
        comparison_content.append('<p><strong>Baseline:</strong> ' + html.escape(str(source))
                                  + '</p>')
        if comparison.get('source_sha256'):
            comparison_content.append('<p>Baseline SHA-256: <code>'
                                      + html.escape(str(comparison['source_sha256']))
                                      + '</code>.</p>')
        compared = pd.DataFrame(comparison_rows)
        accuracy_columns = [
            'dataset', 'outcome', 'baseline_accuracy', 'new_accuracy', 'accuracy_change_pp',
            'baseline_five_split_accuracy_mean', 'new_five_split_accuracy_mean',
            'mean_accuracy_change_pp']
        comparison_content.extend(['<h3>Accuracy</h3>',
                                   table_html(compared.reindex(columns=accuracy_columns))])
        f1_columns = [
            'dataset', 'outcome', 'baseline_macro_f1', 'new_macro_f1',
            'baseline_five_split_macro_f1_mean', 'new_five_split_macro_f1_mean']
        f1_comparison = compared.reindex(columns=f1_columns).copy()
        f1_comparison['macro_f1_change_pp'] = 100 * (
            f1_comparison['new_macro_f1'] - f1_comparison['baseline_macro_f1'])
        f1_comparison['five_split_macro_f1_change_pp'] = 100 * (
            f1_comparison['new_five_split_macro_f1_mean']
            - f1_comparison['baseline_five_split_macro_f1_mean'])
        comparison_content.extend(['<h3>Macro F1</h3>', table_html(f1_comparison)])
        recall_columns = [
            'dataset', 'outcome', 'baseline_detection_recall', 'new_detection_recall',
            'baseline_five_split_detection_recall_mean', 'new_five_split_detection_recall_mean']
        recall_comparison = compared.reindex(columns=recall_columns).copy()
        recall_comparison = recall_comparison.loc[
            recall_comparison['baseline_detection_recall'].notna()
            | recall_comparison['new_detection_recall'].notna()].copy()
        if not recall_comparison.empty:
            recall_comparison['detection_recall_change_pp'] = 100 * (
                recall_comparison['new_detection_recall']
                - recall_comparison['baseline_detection_recall'])
            recall_comparison['five_split_detection_recall_change_pp'] = 100 * (
                recall_comparison['new_five_split_detection_recall_mean']
                - recall_comparison['baseline_five_split_detection_recall_mean'])
            comparison_content.extend(['<h3>Reported-incident recall</h3>',
                                       table_html(recall_comparison)])
        comparison_content.append(
            '<p>The supplied baseline is used for predictive comparisons. Its previously '
            'recorded stage timings are not a controlled speed or memory comparison.</p>')
    else:
        comparison_content.append(
            '<p>No matched baseline report was supplied. The measured results below '
            'describe this execution; they do not establish an improvement.</p>')
    if comparison_rows:
        survey_rows = [row for row in comparison_rows
                       if row.get('task_kind', 'original') == 'original']
        acc_gains = sum(row['new_five_split_accuracy_mean'] > row['baseline_five_split_accuracy_mean']
                        for row in survey_rows)
        f1_gains = sum(row['new_five_split_macro_f1_mean'] > row['baseline_five_split_macro_f1_mean']
                       for row in survey_rows)
        comparison_content.append(
            '<p><strong>Five-split result:</strong> mean accuracy increased on '
            + str(acc_gains) + ' of ' + str(len(survey_rows))
            + ' original tasks; mean macro F1 increased on ' + str(f1_gains) + ' of '
            + str(len(survey_rows)) + '. All gains and losses are retained above. '
            'These task counts are not an overall accuracy score.</p>')
        incident_changes = [{
            'dataset':row['dataset'],
            'baseline_mean_recall_percent':100*row['baseline_five_split_detection_recall_mean'],
            'new_mean_recall_percent':100*row['new_five_split_detection_recall_mean'],
        } for row in comparison_rows if row.get('new_five_split_detection_recall_mean') is not None]
        if incident_changes:
            comparison_content.extend([
                '<p><strong>Incident-detection tradeoff:</strong> review the recall changes '
                'separately from survey accuracy and F1. Improvements in those survey tasks '
                'do not establish improved incident detection.</p>',
                table_html(pd.DataFrame(incident_changes))])
    comparison_content.append('</section>')

    benchmark = run_metadata.get('external_benchmark')
    benchmark_content = [
        '<section><h2>Whole-process speed and memory comparison</h2>',
        '<p>A controlled resource comparison requires external measurements of complete '
        'baseline and updated runs under the same data, environment, settings and report '
        'requirements. Stage timers from an earlier report cannot establish such a speedup. '
        f'The procedure requests {planned_forests} forest fits, all test rows explained, and '
        f'{planned_graphs} SHAP plots for successfully loaded targets; reducing the workload '
        'does not establish an optimization.</p>']
    if benchmark:
        benchmark_content.extend([
            '<p>The following externally recorded measurements accompany this execution. '
            'Read the recorded command, environment, repetition and sampling details '
            'when interpreting any change.</p>',
            '<pre>' + html.escape(json.dumps(benchmark, ensure_ascii=False, indent=2))
            + '</pre>'])
    else:
        benchmark_content.append(
            '<p>No controlled external benchmark is attached. This report makes no '
            'measured whole-process speedup or memory-reduction claim.</p>')
    benchmark_content.extend([
        '<p>Whole-process wall time includes startup, imports, computation, inter-process '
        'transfer, SHAP rendering and HTML writing. Peak process-tree RSS is the maximum '
        'sampled sum of parent and live child RSS. Shared pages can be counted in more than '
        'one process: this is aggregate RSS, not unique physical memory used by the OS. '
        'Sampling can miss short peaks. These external costs differ from the scoped '
        'operation measurements below.</p></section>'])

    sections = []
    for number, (result, graphs) in enumerate(zip(results, all_graphs), start=1):
        is_incident = result.get('task_kind') == 'incident_detection'
        simulated = result.get('incident_labels_simulated', False)
        title = html.escape(result['dataset'] + (
            ' | SIMULATED incident classification' if simulated
            else ' | Public reported-incident detection' if is_incident else ' | Original outcome'))
        content = [f'<section id="dataset-{number}"><h2>{number}. {title}</h2>',
                   '<p><strong>Prediction target:</strong> ' + html.escape(result['target']) + '</p>']
        content.append('<p><strong>Data provenance:</strong> '
                       + html.escape(result.get('data_provenance', result['type'])) + '.</p>')
        if simulated:
            content.extend([
                '<p><strong>Simulated questionnaire:</strong> all added awareness, ethics and incident '
                'answers were generated. Incident labels are independent of predictors. These results '
                'test the software workflow and cannot demonstrate real-world incident detection, '
                'security, privacy compliance or incident prevalence. Chance patterns may appear.</p>',
                '<p>All synthetic rows are used for this task, irrespective of legacy source_schema. '
                'Only the ten new awareness/ethics questions are predictors. The target, generation '
                'metadata and all legacy columns are excluded. Likert responses are treated as '
                'categorical values so resampling retains allowed answer categories.</p>',
                table_html(pd.DataFrame([{'column': name, 'question': EDUCATION_QUESTIONS[name],
                                          'response': 'Yes / No' if name == EDUCATION_INCIDENT_TARGET
                                          else '1–5 Likert' if name in EDUCATION_AWARENESS else 'A / B / C / D'}
                                         for name in EDUCATION_FEATURES + [EDUCATION_INCIDENT_TARGET]])),
                '<h3>Awareness response scale</h3>',
                table_html(pd.DataFrame([{'value': value, 'meaning': meaning}
                                         for value, meaning in EDUCATION_LIKERT_LABELS.items()])),
                '<h3>Ethics scenario response options</h3>',
                table_html(pd.DataFrame([{'scenario': name, 'answer': code, 'option': meaning}
                                         for name, options in EDUCATION_ETHICS_OPTIONS.items()
                                         for code, meaning in options.items()])),
                '<p>The A–D codes identify the user-provided options. No correct-answer '
                'label or ethical score is assigned.</p>',
                '<pre>' + html.escape(json.dumps({key: result.get(key) for key in [
                    'questionnaire_generation_version', 'questionnaire_seeds',
                    'questionnaire_generation_policy', 'incident_evidence_scope']},
                    ensure_ascii=False, indent=2)) + '</pre>'])
        if result['status'] == 'completed':
            content.append('<p>Original rows: {rows_input}; used: {rows_used}; training: '
                           '{train_rows}; test: {test_rows}; input predictors: {original_features}; '
                           'retained survey predictors: {features}; RF encoded columns: {encoded_features}. '
                           'Malformed rows removed: {invalid_rows_removed}; missing targets '
                           'removed: {missing_targets_removed}.</p>'.format(**result))
            if is_incident:
                content.append('<p>Declined incident answers removed: '
                               + str(int(result.get('declined_targets_removed', 0))) + '.</p>')
                content.extend([
                    '<h3>Incident detection recall</h3>',
                    '<p>The positive class is <strong>' + html.escape(INCIDENT_LABEL)
                    + '</strong>. Recall = TP / (TP + FN). The negative class is <strong>'
                    + html.escape(SECURED_LABEL) + '</strong>, the proxy label for an explicit '
                    'No answer. It does not establish verified security.</p>',
                    table_html(pd.DataFrame([{key: result.get(key) for key in [
                        'detection_recall', 'detection_precision', 'detection_f1',
                        'false_alarm_rate', 'missed_incident_rate',
                        'positive_support', 'negative_support']} ])),
                    table_html(pd.DataFrame([{
                        'TP: incident detected': result['tp'],
                        'FN: incident missed': result['fn'],
                        'FP: false incident alarm': result['fp'],
                        'TN: no-incident response identified': result['tn']} ])),
                    '<p>False-alarm rate = FP / (FP + TN). Missed-incident rate = FN / (TP + FN). '
                    'Read recall alongside precision and false alarms. Recall and error rates '
                    'are N/A for zero denominators; precision and F1 use zero_division=0.</p>'])
            encoding = result.get('feature_encoding', {})
            content.extend([
                '<h3>Training-fitted feature preparation and sparse RF encoding</h3>',
                '<p>Each training split independently removes constant and exact-duplicate '
                'predictor columns. It fits categorical ordinal mappings and numeric medians '
                'on the retained original training records. The ordinal representation '
                'supports the sampler and the plot display; the RF receives one-hot category '
                'indicators plus numeric predictors in their original units. Case and internal '
                'characters are preserved; only surrounding whitespace is trimmed.</p>',
                '<p>The one-hot encoder is fitted on the original training records before '
                'resampling, with min_frequency=2 and handle_unknown=infrequent_if_exist. '
                'Rare-category frequencies therefore count observed respondents, not synthetic '
                'records. An unseen category maps to the learned infrequent group when that '
                'group exists; otherwise its category indicator block is all zero. The ordinal '
                'display uses code -1 for unseen categories. Unknown counts and complete '
                'mappings are recorded below and separately for every consistency split.</p>',
                table_html(pd.DataFrame([{
                    'input predictors': result.get('original_features'),
                    'retained survey predictors': result.get('features'),
                    'encoded RF columns': result.get('encoded_features'),
                    'training sparse format': encoding.get('training_format'),
                    'prediction sparse format': encoding.get('prediction_format'),
                    'RF input dtype': encoding.get('dtype'),
                    'sparse training bytes': encoding.get('sparse_train_bytes'),
                    'sparse test bytes': encoding.get('sparse_test_bytes'),
                }]))])
            if encoding.get('dropped_features'):
                content.extend(['<details><summary>Dropped training-constant and duplicate predictors</summary>',
                                table_html(pd.DataFrame(encoding['dropped_features'])), '</details>'])
            content.extend(['<h3>Training-only SMOTE-family resampling</h3><pre>',
                            html.escape(json.dumps(result['smote_settings'],
                                                   ensure_ascii=False, indent=2)), '</pre>'])
            content.extend([
                '<h3>Runtime and space use</h3>',
                table_html(pd.DataFrame.from_dict(result['resources'], orient='index'), index=True),
                stage_memory_explanation,
                '<p>RF median prediction batch: '
                f'{result["prediction_batch_seconds"]:.6f} seconds; '
                'median batch time divided by test rows: '
                f'{result["prediction_per_record_seconds"]:.9f} seconds per record.</p>',
                '<h3>Forest structure and storage</h3>',
                table_html(pd.DataFrame([result['forest_structure']]))])
            if result['consistency_status'] == 'completed':
                content.extend([
                    '<h3>Predictability: consistency across five splits</h3>',
                    table_html(pd.DataFrame(result['consistency_runs'])),
                    table_html(pd.DataFrame(result['consistency_statistics'])),
                    '<p>Means, sample standard deviations, and ranges are descriptive. '
                    'A lower standard deviation means less observed variation; accuracy '
                    'and F1 must also be considered. Overlapping splits are not independent '
                    'cohorts or a confidence interval.</p>',
                    '<details><summary>Split assignments, resampling counts, and prediction audit</summary><pre>',
                    html.escape(json.dumps(result['consistency_audit'], ensure_ascii=False, indent=2)),
                    '</pre></details>'])
            else:
                content.append('<p class="error">Consistency analysis failed: '
                               + html.escape(result['consistency_error']) + '</p>')
            report = pd.DataFrame.from_dict({
                key: value for key, value in result['classification_report'].items()
                if isinstance(value, dict)}, orient='index')
            report.index.name = 'Class / average'
            content.extend([
                '<h3>Classification report</h3>', table_html(report, index=True),
                '<h3>Confusion matrix</h3><p>Rows: actual; columns: predicted.</p>',
                table_html(pd.DataFrame(result['confusion_matrix'], index=result['classes'],
                                        columns=result['classes']), index=True)])
            if result['shap_status'] == 'completed':
                content.append('<p>SHAP completed on every encoded test row, followed by '
                               'summed encoded-feature contributions by survey question. '
                               'Maximum probability '
                               f'reconstruction error: {result["max_shap_additivity_error"]:.3g}.</p>')
            else:
                content.append('<p class="error">SHAP failed: '
                               + html.escape(result['shap_error']) + '</p>')
            content.extend(graphs)
            if 'shap_feature_importance' in result:
                content.extend(['<details><summary>Survey questions and mean absolute summed contributions</summary>',
                                table_html(pd.DataFrame(result['shap_feature_importance'])), '</details>'])
            if 'encoded_shap_feature_importance' in result:
                content.extend(['<details><summary>Individual encoded-column SHAP importance</summary>',
                                table_html(pd.DataFrame(result['encoded_shap_feature_importance'])),
                                '</details>'])
            encoded_names = encoding.get('encoded_feature_names', [])
            group_index = encoding.get('encoded_group_index', [])
            retained_names = encoding.get('selected_features', result.get('feature_names', []))
            mappings = []
            for encoded_index, (encoded_name, group) in enumerate(zip(encoded_names, group_index)):
                group_number = int(group)
                mappings.append({'encoded_column_index': encoded_index,
                                 'encoded_feature': encoded_name,
                                 'survey_question_index': group_number,
                                 'survey_question': retained_names[group_number]})
            if mappings:
                content.extend(['<details><summary>Every encoded column mapped to its survey question</summary>',
                                table_html(pd.DataFrame(mappings)), '</details>'])
            codes = json.dumps({'feature_encoding': encoding,
                                'category_codes': result['category_codes'],
                                'training_numeric_medians': result['training_numeric_medians']},
                               ensure_ascii=False, indent=2)
            content.append('<details><summary>Complete original-training preprocessing audit</summary><pre>'
                           + html.escape(codes) + '</pre></details>')
        else:
            content.append('<p class="error">Dataset failed: '
                           + html.escape(result['reason']) + '</p>')
        sections.append(''.join(content) + '</section>')

    preprocessing_policy = (
        'Trim surrounding whitespace only; preserve case and internal characters. '
        'Within each training split remove constant/exact-duplicate columns, fit ordinal '
        'category mappings and numeric medians, and fit one-hot category grouping on original '
        'training rows with min_frequency=2 and handle_unknown=infrequent_if_exist. '
        'SMOTEN for all-categorical predictors; SMOTENC with training-only numeric '
        'StandardScaler and inverse transform for mixed predictors; SMOTE for numeric-only '
        'predictors. Transform resampled training and held-out rows with the original-training '
        'one-hot encoder; append numeric predictors in original units; use float32 CSC for '
        'RF fit and float32 CSR for prediction.')
    policy_explanation = (
        '<p><strong>Declared advanced pipeline:</strong> training-only constant and exact-duplicate '
        'column removal; training-fitted ordinal categories and numeric medians; SMOTEN for '
        'all-categorical predictors, SMOTENC for mixed predictors, or SMOTE for numeric-only '
        'predictors. Mixed-data numeric scaling is fitted on original training rows for '
        'SMOTENC neighbor calculations and inverted afterwards. One-hot encoding is fitted '
        'on original training rows, with categories observed fewer than twice pooled into a '
        'learned infrequent group. The same encoding transforms resampled training rows and '
        'held-out rows. Numeric RF columns retain original units. RF fitting uses float32 '
        'CSC and prediction uses float32 CSR. No SMOTE-generated row enters an encoder fit.</p>'
        '<p>One-hot indicators avoid an arbitrary ordinal threshold on nominal category '
        'codes in the RF. Because the forest uses max_features=sqrt, expanding the feature '
        'space also changes its candidate-feature sampling and can change predictive '
        'performance. Fixed depth, tree count, rare-category threshold and all other '
        'preprocessing rules are declared in advance rather than searched. The comparison '
        'measures the complete preprocessing change, not a single isolated mechanism. '
        'Generated training examples are not new real survey respondents.</p>')
    protocol = {
        'model': 'RandomForestClassifier',
        'n_estimators': 'Selected per analysis' if optimized else 200,
        'max_depth': 'Selected per analysis' if optimized else 10,
        'max_features': 'sqrt', 'max_features_scope': 'Expanded RF input columns',
        'dataset_count': len(DATASETS), 'analysis_count': len(results),
        'original_analysis_count': len(original_results),
        'incident_analysis_count': len(incident_results),
        'new_analysis_count': 0 if presentation_refresh else len(results),
        'reused_analysis_count': len(results) if presentation_refresh else 0,
        'planned_fitted_forests': planned_forests,
        'fitted_forests': fitted_forests, 'planned_shap_graphs': planned_graphs,
        'embedded_shap_graphs': graph_count,
        'public_incident_analysis_count': public_incident_count,
        'simulated_incident_analysis_count': simulated_incident_count,
        'security_metric': 'Positive-class recall: public self-reported incidents and separately identified simulated labels',
        'security_positive_class': INCIDENT_LABEL, 'security_negative_class': SECURED_LABEL,
        'security_recall_formula': 'TP / (TP + FN)',
        'security_false_alarm_formula': 'FP / (FP + TN)',
        'security_missed_incident_formula': 'FN / (TP + FN)',
        'security_unknown_policy': 'Incident status not collected; recall N/A. Absence is never Secured.',
        'security_scope': 'Retrospective survey-response classification, not present/future risk or verified security',
        'synthetic_incident_scope': 'Software workflow test with independent simulated predictors and incident labels; not real-world detection evidence',
        'synthetic_incident_target': EDUCATION_INCIDENT_TARGET,
        'synthetic_incident_predictors': EDUCATION_FEATURES,
        'synthetic_incident_population': 'All rows across legacy source schemas; original tradeoff tasks remain INDIA-only',
        'random_state': SEED, 'test_size': 0.3, 'stratified': True,
        'smote': 'Training-selected or fixed software test' if optimized else True,
        'hyperparameter_tuning': optimized,
        'optimization_mode': 'training_only_cv' if optimized else 'fixed',
        'evaluation_forest_fits':evaluation_forests, 'inner_search_forest_fits':search_forests,
        'selection_objective':'0.5 * accuracy + 0.5 * macro_f1' if optimized else None,
        'resampling_policy': policy, 'resampling_methods': methods,
        'resampling_scope': 'Refit the declared SMOTE-family sampler on each training split only; test rows unchanged',
        'smote_algorithm': 'Declared predictor-type policy; k=min(5, smallest training-class count minus 1)',
        'preprocessing_policy': preprocessing_policy,
        'constant_duplicate_selection_scope': 'Original training rows only, refitted per split',
        'text_normalization': 'Surrounding whitespace stripped; case and internal characters preserved',
        'onehot_fit_scope': 'Original training rows only, before synthetic resampling',
        'onehot_min_frequency': 2,
        'onehot_handle_unknown': 'infrequent_if_exist',
        'onehot_unknown_behavior': 'Learned infrequent group when present; otherwise all-zero category block',
        'rf_training_format': 'csc', 'rf_prediction_format': 'csr', 'rf_input_dtype': 'float32',
        'runtime_memory_measurements': True, 'split_seeds': SPLIT_SEEDS,
        'predictability': 'Descriptive consistency across five stratified 70/30 splits',
        'efficacy': 'Accuracy, precision, recall and F1 on held-out records; no extra efficacy score',
        'rf_random_state_for_every_split': SEED, 'native_threads': 1, 'rf_jobs': 1,
        'selection_policy': 'No hyperparameter search, encoding-parameter search, best-split selection, or test-selected class threshold',
        'comparative_scope': 'Exploratory matched-split comparison of the declared pipeline; all gains and losses retained',
        'worker_mode': worker_mode, 'execution_policy': execution_policy,
        'learned_object_reuse': False,
        'timing_scope': 'Stage operation times exclude worker startup, imports outside measured stages, GC outside stages, IPC and final HTML writing; explanation setup includes imports performed inside that stage; workflow wall time and optional external benchmark are separately reported',
        'fit_scope': fit_scope,
        'prediction_scope': 'Median of five RF-only batches on already-encoded test rows',
        'memory_scope': memory_scope,
        'explanation_scope': explanation_scope,
        'external_memory_scope': 'Peak sampled sum of parent and live-child RSS; shared pages may be counted multiple times; not unique physical OS memory',
        'forest_storage_scope': 'Tree-state nodes/values array bytes; excludes Python objects and working data',
        'feature_preprocessing': preprocessing_policy,
        'shap_reference': 'Tree path counts of each forest fitted on resampled training rows',
        'shap_output': 'Class probabilities; additivity checked against predict_proba',
        'shap_global_importance': 'Mean absolute summed encoded-feature contributions by survey question over every test row and class',
        'shap_computation': 'Tree SHAP on every dense expanded test row; encoded-column contributions summed afterwards by original retained predictor',
        'shap_group_interpretation': 'Post-hoc sums of encoded-feature SHAP, not coalition/group Shapley values for the original question game',
        'shap_plot_display': 'Original selected predictors: ordinal category codes and numeric original units; uniform blue dots',
        'row_index': 'Zero-based source row index; add 2 for the original Excel row number',
    }
    if optimized:
        protocol.update(
            max_features='Selected within each outer training split',
            selection_policy='Eight declared configurations selected by inner stratified CV within every outer training split; outer test labels never select settings',
            resampling_scope='Balancing selected within inner training folds; final sampler fitted on outer training rows only; test rows unchanged',
            comparative_scope='Matched outer-split comparison of learning procedures; all gains and losses retained',
            fit_scope=fit_scope + '; includes inner model selection and final training',
            shap_reference='Tree path counts of the final training-selected forest; resampled only when selected',
            predictability='Five outer stratified 70/30 splits with independent inner model selection per split')
    embedded = json.dumps({'protocol': protocol, 'run_metadata': run_metadata,
                           'datasets': results, 'security_summary': security_summary(results)},
                          ensure_ascii=False, allow_nan=False)
    embedded = embedded.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    document = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fixed Random Forest + categorical resampling + sparse encoding + SHAP</title>
<style>
body{font:16px/1.6 system-ui,sans-serif;color:#183044;background:#f4f7fa;margin:0}
main{max-width:1400px;margin:auto;padding:28px}h1,h2,h3{line-height:1.3}
section,.intro{background:white;border:1px solid #dce4eb;border-radius:10px;padding:24px;margin:24px 0}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-bottom:1px solid #dce4eb;padding:9px;text-align:left;vertical-align:top}
th{background:#edf3f7}img{display:block;width:100%;height:auto}figure{margin:24px 0}
figcaption{color:#526678;font-size:14px}pre{white-space:pre-wrap;overflow-wrap:anywhere}
details{margin:18px 0}summary{cursor:pointer;font-weight:600}.error{color:#a52626}
@media print{body{background:white}main{padding:0}section{break-before:page}img{break-inside:avoid}}
</style></head><body><main><h1>Fixed Random Forest + categorical resampling + sparse encoding + SHAP</h1>
<p>__ORIGINAL_COUNT__ original dataset outcomes, __PUBLIC_INCIDENT_COUNT__ public-survey incident analyses and
__SIMULATED_INCIDENT_COUNT__ clearly identified synthetic incident analyses | One combined report</p>
<div class="intro"><p><strong>Method:</strong> fixed Random Forest, 200 trees, maximum depth 10,
RF seed 42, max_features=sqrt over expanded columns and n_jobs=1; stratified 70% training / 30% testing. The main results and SHAP graphs
use split seed 42. Four additional splits (43–46) measure consistency. The __ORIGINAL_COUNT__ original analyses
and __INCIDENT_COUNT__ incident analyses request __PLANNED_FORESTS__ forest fits across
__ANALYSIS_COUNT__ analyses from __DATASET_COUNT__ datasets.
SHAP explains all held-out rows for the main-split models, with __PLANNED_GRAPHS__ planned plots
for successfully loaded targets.
__RESULTS_ORIGIN__ There is no hyperparameter search, best-split selection,
or test-selected class threshold. Every split uses the same fixed RF settings. Training-only
feature removal, category encoders, numeric medians, rare-category grouping and resampling are refitted
separately for each split. Category encoder fits use original training respondents only. Test records
are never resampled. Case and internal characters are preserved; surrounding whitespace is trimmed.
Unknown ordinal codes use -1; RF one-hot encoding routes unknowns to a learned infrequent group when
available, otherwise to an all-zero category block. Every sampler uses
k=min(5, smallest training-class count minus 1); at least two training records per class are required.</p>'''
    for placeholder, value in {
        '__ORIGINAL_COUNT__': len(original_results), '__DATASET_COUNT__': len(DATASETS),
        '__RESULTS_ORIGIN__': (
            'This presentation refresh uses previously verified model results. Models were not '
            'refitted; recorded measurements describe the source execution.'
            if presentation_refresh else 'All results are newly run in this execution.'),
        '__PUBLIC_INCIDENT_COUNT__': public_incident_count,
        '__SIMULATED_INCIDENT_COUNT__': simulated_incident_count,
        '__INCIDENT_COUNT__': len(incident_results), '__PLANNED_FORESTS__': planned_forests,
        '__ANALYSIS_COUNT__': analysis_count, '__PLANNED_GRAPHS__': planned_graphs,
    }.items():
        document = document.replace(placeholder, str(value))
    document += policy_explanation + execution_explanation
    document += '<p><strong>Observed sampler methods:</strong> ' + html.escape(', '.join(methods) or 'N/A') + '.</p>'
    document += ('<p><strong>Completed workload:</strong> ' + str(fitted_forests)
                 + ' fitted forests; ' + str(graph_count) + ' embedded SHAP plots.</p>')
    if run_metadata.get('workflow_seconds') is not None:
        document += ('<p>In-program workflow elapsed time: '
                     + f'{run_metadata["workflow_seconds"]:.3f}'
                     + ' seconds. This is the in-program interval recorded by the runner; '
                     'use the external benchmark for complete process wall time.</p>')
    document += '''<p><strong>Incident detection rate:</strong> recall for the positive class.
In the public surveys this class represents respondents who explicitly reported a previous
breach/identity theft or scam/account hacking. The four new synthetic incident tasks use generated
Yes/No answers to the past-12-month question. Their labels and all ten new predictor answers are
independently simulated; their scores are software tests, not real-world incident-detection evidence.
This is a separate outcome from privacy concern, tradeoff acceptance and self-rated knowledge.
An explicit No answer receives “Secured (no incident reported)” as a response-label proxy;
the label does not verify security, and simulated No answers describe no actual respondent.
A dataset without an incident question receives
“Incident status not collected” and recall N/A. Missing or declined individual incident answers
are excluded, never recoded as Secured. The incident question is excluded from predictors.
Recall is computed from predictions and actual labels; it does not fit another model or choose settings.</p>
<p>Scores are proportions from 0 to 1 unless stated otherwise. Macro averages give each class equal
weight; weighted averages use test-class support. Different prediction targets are reported separately,
without an overall pooled score. Original synthetic tradeoff analyses use only INDIA-schema rows.
The new synthetic questionnaire incident analyses use all rows and exactly the ten new awareness
and ethics predictors. No ethics score or correct-answer target is inferred.</p>
<p><strong>Efficacy:</strong> accuracy, precision, recall and F1 on held-out records.
<strong>Predictability:</strong> consistency across five data splits, with means, sample standard
deviations and ranges. A consistently low score still indicates poor predictive performance.
Overlapping splits provide descriptive evidence, not independent final validation.</p>
<p><strong>Measured time and space:</strong> fit time includes training-fitted feature preparation,
training-only resampling and the main RF fit. Prediction is the median of five RF-only batches on
already-encoded test rows. Four additional split fits, explanation setup, SHAP computation and graph
rendering have separate stage records. Explanation setup includes the first SHAP/plotting imports
when they occur inside that stage. Stage times exclude worker startup, imports performed outside
the measured stages, garbage collection outside stages, inter-process transfer and final HTML
writing. RSS sampling may miss short peaks, particularly native code holding the GIL. Tree-state
array sizes are a separate partial storage measure and exclude Python objects and working data.</p>'''
    document += stage_memory_explanation
    document += '''<p>SHAP computes encoded-column contributions on a dense copy of every expanded held-out row. Its
reference uses tree-path counts from the resampled-training forest. The displayed question values are
<strong>summed encoded-feature contributions by survey question</strong>: encoded-column contributions
are added afterwards for each retained original predictor. These post-hoc sums preserve the
probability reconstruction but are not coalition/group Shapley values obtained by treating each
original survey question as one player. Global bars show the mean absolute summed contribution over
all held-out rows and classes; cancellation within a question can make this differ from the sum of
its encoded-column absolute importances. In class beeswarms, every blue dot is a test record: right
increases the class probability and left decreases it. Plot display data use original selected
predictors with ordinal category codes and numeric original units; RF decisions use the expanded
encoding. Category codes do not express a ranking. Feature numbers refer to full-name tables.
Explanations describe this model, not causal effects. Main metrics and SHAP use seed 42; consistency
uses splits 42–46.</p>
<p>These survey experiments do not by themselves establish big-data scalability, privacy compliance,
fairness, causal security effects or ethical decision-making ability. Synthetic data and resampling
do not certify anonymization; SHAP does not establish that a model is fair or privacy-preserving.</p></div>'''
    document += ''.join(comparison_content) + ''.join(benchmark_content)
    document += f'<h2>Incident detection recall across {len(DATASETS)} datasets</h2>'
    document += '<p>The recall-percent column uses 0–100. Other rate columns use 0–1. Public survey and SIMULATED results are explicitly distinguished and must not be pooled. N/A means no supported incident label or an undefined rate.</p>'
    document += table_html(incident_summary)
    document += '<h2>Incident-model metrics and confusion counts</h2>'
    document += '<p>Rates below are proportions from 0 to 1.</p>' + table_html(detection_scores)
    document += f'<h2>Original outcomes across {len(DATASETS)} datasets</h2>' + table_html(summary)
    document += '<h2>Scoped runtime and space summary</h2>' + table_html(cost_summary)
    document += '''<section><h2>Theoretical time and space complexity</h2>
<p>Let T = trees (200), n = original training records, n<sub>s</sub> = records after resampling,
p = retained original survey predictors, m = expanded RF columns, C = classes, D = maximum
depth, q = predicted records, z = nonzero sparse entries and S = total forest nodes. Input predictor
count before training-only selection can exceed p. All counts and selection mappings are recorded
for every split.
Big-O describes growth under stated assumptions; it is not seconds or MiB. These small experiments
do not establish scalability.</p>
<table><tr><th>Operation</th><th>Analytical cost / interpretation</th></tr>
<tr><td>RF training</td><td>A conservative sorting/scanning bound is
O(T × m × n<sub>s</sub> × (D + 1) × (log n<sub>s</sub> + C)), from feature sorting and multiclass
impurity scans across tree levels. All m expanded features are a conservative upper bound; RF uses
max_features=sqrt over m, while actual costs depend on split selection, sparsity, depth, candidate
features and implementation. This is not an exact scikit-learn time formula.
SMOTE-family neighbor calculations, categorical handling and sample generation add cost; categorical
methods can require additional encoded working space. Five splits repeat preprocessing/resampling/RF.</td></tr>
<tr><td>RF prediction</td><td>Traversal O(q × T × D); including multiclass probability accumulation
O(q × T × (D + C)). Preprocessing and SHAP are separate.</td></tr>
<tr><td>Forest storage</td><td>O(S × (C + 1)) for node structures and class values.
Tree-state array bytes provide a concrete partial storage measure.</td></tr>
<tr><td>Preprocessing and encoded data</td><td>Training-only constant and exact-duplicate
column checks, category fitting and native ordinal/numeric working arrays depend on n and the input
predictor count. The sparse expanded RF matrix stores its nonzeros and index arrays: CSC storage
O(z<sub>train</sub> + m), CSR storage O(z<sub>test</sub> + q), with byte counts recorded separately.
One-hot encoding and SMOTE-family sampler working representations add temporary storage.</td></tr>
<tr><td>SHAP computation and question aggregation</td><td>Dense expanded held-out input O(q × m);
encoded attribution output O(q × m × C); post-hoc survey-question attribution output O(q × p × C).
Encoded and grouped arrays can coexist during aggregation. Tree SHAP runtime also depends on
forest structure, depth, rows and classes; sparse RF input does not make this dense SHAP step free.
Explainer working space, figures and base64 HTML images add memory.</td></tr></table>
<p>The training bound is an analytical inference from the documented split-selection process.
Primary references:
<a href="https://scikit-learn.org/stable/modules/tree.html#complexity">decision-tree complexity</a>,
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html">Random Forest parameters and sparse inputs</a>,
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html">one-hot rare and unknown categories</a>,
<a href="https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html">SMOTE</a>,
<a href="https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTEN.html">SMOTEN for categorical predictors</a>,
<a href="https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html">SMOTENC for mixed predictors</a>,
<a href="https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html">tree structure</a>,
<a href="https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html">TreeExplainer</a>.
The report opens offline; optional reference links require internet.</p></section>'''
    document += ''.join(sections)
    document += '<script type="application/json" id="experiment-results">' + embedded + '</script>'
    document += '</main></body></html>'
    document = build_dashboard(document, results, all_graphs, run_metadata)
    document = extend_dashboard_interactions(document)
    document = attach_model_comparison(document, compare_models(results, protocol, model_reference))
    if optimized:
        document = attach_optimization_results(document, results, protocol, optimization_reference)
    document = add_dashboard_effects(document)
    document = attach_research_sections(document, results, run_metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('x', encoding='utf-8') as output:
        output.write(document)
    return summary


def load_comparison_reference(path, data_dir):
    if path is None:
        return None
    raw = path.read_bytes()
    import re
    match = re.search(r'<script type="application/json" id="experiment-results">(.*?)</script>',
                      raw.decode('utf-8'), re.S)
    if match is None:
        raise ValueError('Comparison report lacks experiment data')
    payload = json.loads(match.group(1))
    protocol = payload['protocol']
    for key, value in {'n_estimators':200, 'max_depth':10, 'random_state':SEED,
                       'split_seeds':SPLIT_SEEDS, 'test_size':0.3, 'smote':True,
                       'hyperparameter_tuning':False}.items():
        if protocol.get(key) != value:
            raise ValueError(f'Comparison protocol differs: {key}')
    rows = payload['datasets']
    definitions = list(DATASETS) + SECURITY_DATASETS
    if len(rows) != len(definitions):
        raise ValueError(f'Comparison requires all {len(definitions)} current original/incident analyses')
    for row, (filename, dataset_type, _, target) in zip(rows, definitions):
        if (row['dataset'],row['type'],row['target']) != (filename,dataset_type,target):
            raise ValueError('Comparison targets/order differ')
        if row['status'] != 'completed' or row['consistency_status'] != 'completed':
            raise ValueError('Comparison contains failed analyses')
        input_path = resolve_input_path(filename, dataset_type, data_dir)
        if row['input_sha256'] != hashlib.sha256(input_path.read_bytes()).hexdigest():
            raise ValueError('Comparison inputs differ; omit the comparison or use matching input data')
    return {'source_report':str(path.resolve()), 'source_sha256':hashlib.sha256(raw).hexdigest(),
            'datasets':rows}


def predictive_comparison(results, reference):
    if reference is None:
        return None
    comparisons = []
    for new, old in zip(results, reference['datasets']):
        if new.get('status') != 'completed' or new.get('consistency_status') != 'completed':
            continue
        for old_split, new_split in zip(old['consistency_audit'],new['consistency_audit']):
            if (old_split['train_row_index'] != new_split['train_row_index']
                    or old_split['test_row_index'] != new_split['test_row_index']):
                raise ValueError('Comparison requires identical outer train/test assignments')
        old_macro = next(row['mean'] for row in old['consistency_statistics'] if row['metric']=='macro_f1')
        new_macro = next(row['mean'] for row in new['consistency_statistics'] if row['metric']=='macro_f1')
        comparisons.append({
            'dataset':new['dataset'], 'outcome':new['outcome'],
            'task_kind':new['task_kind'],
            'incident_labels_simulated':new.get('incident_labels_simulated', False),
            'baseline_accuracy':old['accuracy'], 'new_accuracy':new['accuracy'],
            'accuracy_change_pp':100*(new['accuracy']-old['accuracy']),
            'baseline_five_split_accuracy_mean':old['five_split_accuracy_mean'],
            'new_five_split_accuracy_mean':new['five_split_accuracy_mean'],
            'mean_accuracy_change_pp':100*(new['five_split_accuracy_mean']-old['five_split_accuracy_mean']),
            'baseline_macro_f1':old['macro_f1'], 'new_macro_f1':new['macro_f1'],
            'baseline_five_split_macro_f1_mean':old_macro,
            'new_five_split_macro_f1_mean':new_macro,
            'baseline_detection_recall':old.get('detection_recall'),
            'new_detection_recall':new.get('detection_recall'),
            'baseline_five_split_detection_recall_mean':old.get('five_split_detection_recall_mean'),
            'new_five_split_detection_recall_mean':new.get('five_split_detection_recall_mean'),
        })
    return {'source_report':reference['source_report'], 'source_sha256':reference['source_sha256'],
            'rows':comparisons}


def print_report_link(output_path, stream=None):
    """Print a portable file link without opening a browser or launching an app."""
    import sys
    stream = sys.stdout if stream is None else stream
    report_path = Path(output_path).resolve()
    report_uri = report_path.as_uri()
    print('\nONE combined report saved to:', report_path, file=stream)
    print('HTML report link:', report_uri, file=stream)
    supports_hyperlinks = (
        getattr(stream, 'isatty', lambda: False)()
        and os.environ.get('TERM', '') != 'dumb'
        and (os.environ.get('WT_SESSION')
             or os.environ.get('TERM_PROGRAM', '').casefold()
             in {'vscode', 'wezterm', 'iterm.app', 'ghostty'})
    )
    if supports_hyperlinks:
        print(f'\033]8;;{report_uri}\033\\Open HTML report\033]8;;\033\\', file=stream)
    print('Ctrl+click the link in supported terminals, or copy it into your browser.', file=stream)
    return report_uri


def result_exit_status(results, research_benchmarks=None):
    """Retain saved evidence, but signal incomplete requested experiments."""
    analyses_complete = all(r['status'] == r['shap_status'] == r['consistency_status'] == 'completed'
                            for r in results)
    benchmarks_complete = research_benchmarks is None or research_benchmarks.get('status') == 'completed'
    return 0 if analyses_complete and benchmarks_complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=None,
                        help=f'Optional folder containing all {len(DATASETS)} Excel files. The default is the data folder beside this script.')
    parser.add_argument('--output', type=Path,
                        default=OUTPUT_DIR / f'advanced_rf_report_{uuid4().hex[:8]}.html',
                        help='The single HTML result file; must not already exist')
    parser.add_argument('--comparison-report', type=Path,
                        default=None,
                        help=f'Optional matching fixed-model report with the current inputs and all {len(DATASETS) + len(SECURITY_DATASETS)} analyses. Earlier reports with a different task roster or input hashes are not auto-compared.')
    parser.add_argument('--model-comparison-report', type=Path,
                        default=(BASE_DIR / 'model_comparison_reference.json'
                                 if (BASE_DIR / 'model_comparison_reference.json').exists() else None),
                        help='RF + SHAP baseline HTML or JSON snapshot for the Model comparison page. Defaults to the bundled baseline when available; unmatched tasks stay unavailable.')
    parser.add_argument('--worker-mode',choices=['serial','isolated'],default='serial',
                        help='Serial reuses one analysis process; isolated uses fresh fit workers and parent plotting')
    parser.add_argument('--fixed-model', action='store_true',
                        help='Use the earlier fixed 200-tree SMOTE pipeline without training-only optimization')
    parser.add_argument('--research-benchmarks', action='store_true',
                        help='Run fresh paired ablation and finite training-size resource experiments on all 12 tasks')
    parser.add_argument('--benchmark-repeats', type=int, default=1,
                        help='Paired benchmark repeats; one is descriptive, three or more helps assess timing variation')
    parser.add_argument('--optimization-baseline', type=Path,
                        default=(BASE_DIR / 'fixed_model_reference.json'
                                 if (BASE_DIR / 'fixed_model_reference.json').exists() else None),
                        help='Earlier main-system results for the before/after optimization comparison')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.html':
        parser.error('--output must name an .html file')
    if args.output.exists():
        parser.error('The output already exists. Choose a new filename to preserve previous results.')
    if args.benchmark_repeats < 1:
        parser.error('--benchmark-repeats must be at least 1')
    workflow_started = time.perf_counter()
    environment = capture_environment()
    from synthetic_generation_audit import verify_questionnaire
    environment['synthetic_generation_audit'] = verify_questionnaire(args.data_dir or DATA_DIR)
    reference = load_comparison_reference(args.comparison_report,args.data_dir)
    model_reference = load_model_reference(args.model_comparison_report)
    optimization_reference = load_model_reference(args.optimization_baseline)
    fitting_policy = 'categorical' if args.fixed_model else 'optimized'
    results, all_graphs = [], []
    serial_pool = (ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn'))
                   if args.worker_mode=='serial' else None)
    try:
        for filename, dataset_type, sheet, target in list(DATASETS) + SECURITY_DATASETS:
            print(f'Running {fitting_policy} RF with sparse one-hot preprocessing ({args.worker_mode}): '
                  f'{filename} | {target}',flush=True)
            worker_started=time.perf_counter()
            if serial_pool is not None:
                result,graphs=serial_pool.submit(
                    run_complete_analysis,filename,dataset_type,sheet,target,args.data_dir,fitting_policy).result()
                result['analysis_worker_wall_seconds']=time.perf_counter()-worker_started
            else:
                with ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn')) as pool:
                    result,payload=pool.submit(
                        run_dataset,filename,dataset_type,sheet,target,args.data_dir,fitting_policy).result()
                result['model_worker_wall_seconds']=time.perf_counter()-worker_started
                graphs=explain_in_parent(result,payload)
                del payload
                gc.collect()
            results.append(result)
            all_graphs.append(graphs)
            print(f'  Model: {result["status"]}; consistency: {result["consistency_status"]}; '
                  f'SHAP: {result["shap_status"]}',flush=True)
            if result['reason'] or result['shap_error'] or result['consistency_error']:
                print(' ',result['reason'] or result['shap_error'] or result['consistency_error'],flush=True)
    finally:
        if serial_pool is not None:
            serial_pool.shutdown(wait=True)
    benchmark_data = None
    if args.research_benchmarks:
        from research_benchmark import run_benchmarks
        import sys
        benchmark_data = run_benchmarks(
            sys.modules[__name__], list(DATASETS) + SECURITY_DATASETS, args.data_dir,
            args.output.parent / (args.output.stem + '_evidence'),
            options={'repeats': args.benchmark_repeats})
    metadata = {'resampling_policy':fitting_policy, 'encoding_policy':'training-only rare-category one-hot',
                'research_environment': environment,
                'research_benchmarks': benchmark_data,
                'optimization_mode':'fixed' if args.fixed_model else 'training_only_cv',
                'optimization_reference':optimization_reference,
                'model_comparison_reference':model_reference,
                'worker_mode':args.worker_mode,
                'input_directory_override': str(args.data_dir.resolve()) if args.data_dir is not None else None,
                'default_public_directory': str(DATA_DIR),
                'default_synthetic_directory': str(SYNTHETIC_DATA_DIR),
                'workflow_seconds':time.perf_counter()-workflow_started,
                'comparison':predictive_comparison(results,reference)}
    summary = save_report(results, all_graphs, args.output, metadata)
    export_research_results(results, metadata, args.output, all_graphs)
    print(f'\n=== Original {len(DATASETS)}-dataset summary: {fitting_policy} Random Forest + SHAP ===')
    print(summary.to_string(index=False))
    print('\n=== Incident recall: public survey answers and SIMULATED software-test labels ===')
    print(pd.DataFrame(security_summary(results)).to_string(index=False, na_rep='N/A'))
    print('\n=== Runtime and space use ===')
    print(pd.DataFrame(results).reindex(columns=[
        'dataset', 'outcome', 'fit_seconds', 'prediction_batch_seconds',
        'fit_sampled_peak_rss_mib', 'forest_arrays_mib']).to_string(index=False))
    print_report_link(args.output)
    # Still save all successful results if an input or explanation fails.
    return result_exit_status(results, benchmark_data)


if __name__ == '__main__':
    raise SystemExit(main())

# ==================== END OF COMPLETE FILE ====================
