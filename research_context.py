"""Execution evidence and research scope for newly generated RF reports.

This module never treats current machine information as proof of an old run.
It does not fit models, alter inputs, install packages, or infer missing results.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys


PACKAGE_NAMES = (
    'numpy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'shap',
    'matplotlib', 'psutil', 'scipy', 'joblib', 'openpyxl', 'threadpoolctl',
    'cloudpickle', 'tqdm', 'pillow',
)
LEGACY_GENERATION_SEEDS = (2026112001, 2026112002, 2026112003, 2026112004)
QUESTIONNAIRE_SEEDS = (2026112101, 2026112102, 2026112103, 2026112104)


def _windows_hardware():
    """Return selected non-identifying CIM facts; failure never blocks a run."""
    if sys.platform != 'win32':
        return {'status': 'not_applicable', 'reason': 'Windows CIM query not applicable.'}
    executable = shutil.which('powershell.exe') or shutil.which('pwsh.exe')
    if not executable:
        return {'status': 'unavailable', 'reason': 'PowerShell was not found.'}
    command = r'''
$ErrorActionPreference = 'Stop'
$computer = Get-CimInstance Win32_ComputerSystem
$processors = @(Get-CimInstance Win32_Processor | ForEach-Object {
    [ordered]@{name=$_.Name; cores=$_.NumberOfCores; logical_processors=$_.NumberOfLogicalProcessors; maximum_clock_mhz=$_.MaxClockSpeed}
})
$memory = @(Get-CimInstance Win32_PhysicalMemory | ForEach-Object { [double]$_.Capacity })
$graphics = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name })
$disks = @(Get-CimInstance Win32_DiskDrive | ForEach-Object {
    [ordered]@{model=$_.Model; capacity_bytes=[double]$_.Size; reported_interface=$_.InterfaceType; media_type=$_.MediaType}
})
[ordered]@{manufacturer=$computer.Manufacturer; model=$computer.Model; installed_memory_bytes=($memory | Measure-Object -Sum).Sum; os_visible_memory_bytes=[double]$computer.TotalPhysicalMemory; processors=$processors; graphics=$graphics; disks=$disks} | ConvertTo-Json -Depth 6 -Compress
'''
    try:
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
        completed = subprocess.run(
            [executable, '-NoProfile', '-NonInteractive', '-Command', command],
            capture_output=True, text=True, timeout=12, check=True,
            creationflags=flags,
        )
        value = json.loads(completed.stdout.lstrip('\ufeff').strip())
        if not isinstance(value, dict):
            raise ValueError('CIM response was not an object')
        return {'status': 'collected', 'source': 'Read-only Windows CIM query', **value}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {'status': 'unavailable', 'reason': f'{type(error).__name__}: hardware query unavailable.'}


def capture_environment():
    """Capture the calling interpreter and host for a NEW execution.

    Call at the beginning of model execution and preserve the returned object
    with that execution's results. Calling this during a presentation refresh
    describes the refresh host, not the machine used for the recorded fits.
    """
    collected = datetime.now(timezone.utc).isoformat()
    packages = {}
    for name in PACKAGE_NAMES:
        try:
            packages[name] = {'version': metadata.version(name), 'status': 'installed'}
        except metadata.PackageNotFoundError:
            packages[name] = {'version': None, 'status': 'not_found'}
        except Exception as error:
            packages[name] = {'version': None, 'status': 'unavailable', 'reason': type(error).__name__}
    hardware = {
        'logical_processors': os.cpu_count(),
        'processor_description': platform.processor() or None,
        'source': 'platform/os; psutil where available',
    }
    try:
        import psutil
        hardware.update(
            physical_cores=psutil.cpu_count(logical=False),
            logical_processors=psutil.cpu_count(logical=True),
            os_visible_memory_bytes=int(psutil.virtual_memory().total),
        )
        frequency = psutil.cpu_freq()
        if frequency is not None:
            hardware['reported_frequency_mhz'] = {
                'current': frequency.current, 'minimum': frequency.min, 'maximum': frequency.max,
                'qualification': 'OS-reported frequency at capture; not a verified base clock.'}
    except Exception as error:
        hardware['psutil_status'] = f'Unavailable: {type(error).__name__}'
    hardware['windows_cim'] = _windows_hardware()
    root = Path(__file__).resolve().parent
    hashes = {}
    for name in ('research_context.py', 'SYNTHETIC_DATA_NOTES.txt', 'requirements.txt',
                 'random_forest_smote_shap_security_recall_advanced.py', 'rf_optimization.py'):
        path = root / name
        if path.is_file():
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        'schema_version': 1,
        'collected_at_utc': collected,
        'scope': 'Calling process and current host at collection time; not historical-run verification.',
        'interpreter': {
            'executable': sys.executable, 'version': sys.version,
            'version_short': platform.python_version(), 'implementation': platform.python_implementation(),
            'pointer_bits': struct.calcsize('P') * 8, 'prefix': sys.prefix,
            'base_prefix': sys.base_prefix, 'is_virtual_environment': sys.prefix != sys.base_prefix,
        },
        'platform': {
            'system': platform.system(), 'release': platform.release(),
            'version': platform.version(), 'machine': platform.machine(),
            'description': platform.platform(),
        },
        'hardware': hardware, 'packages': packages,
        'provenance': {
            'source_sha256': hashes,
            'historical_run_environment': 'Unverified: present files do not establish which interpreter/hardware generated previous thesis results.',
            'reported_laptop': {
                'manufacturer': 'Acer', 'model': 'Nitro ANV15-41',
                'processor': 'AMD Ryzen 5 6600H', 'reported_ram_gb': 32,
                'earlier_screenshot_ram_approximately_gb': 16,
                'graphics': 'NVIDIA GeForce RTX 3050', 'storage': '1 TB NVMe PCIe 4.0 SSD',
                'status': 'Reported in prior thesis discussion; not independently established for past runs.',
            },
            'python_context': 'The project interpreter was directly checked as Python 3.15.2 during preparation of this research package; pyvenv.cfg also records 3.15.2. The calling process for this execution is recorded above. README and requirements header state workflow testing with Python 3.12.14. These current checks do not establish the interpreter for earlier thesis results.',
        },
    }


def _escape(value):
    return html.escape(str(value if value is not None else 'Not recorded'), quote=True)


def _table(headers, rows):
    return '<div class="rc-table-wrap"><table><thead><tr>' + ''.join(
        '<th scope="col">' + _escape(item) + '</th>' for item in headers
    ) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(('<th scope="row">' if i == 0 else '<td>') + _escape(item)
                         + ('</th>' if i == 0 else '</td>') for i, item in enumerate(row)) + '</tr>'
        for row in rows) + '</tbody></table></div>'


def _gib(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return f'{value / 1024**3:.2f} GiB ({value:,.0f} bytes)'
    return 'Not collected'


def _list(value):
    if isinstance(value, list):
        return value
    return [value] if isinstance(value, dict) else []


def _rows(results):
    if isinstance(results, dict):
        results = results.get('datasets', results.get('results', []))
    return [row for row in (results or []) if isinstance(row, dict)]


def _generation_audit(environment):
    value = environment.get('synthetic_generation_audit')
    if not isinstance(value, dict):
        return '<p>No reconstruction audit was supplied for this execution; documented seeds and methods above are provenance records, not a newly completed regeneration check.</p>'
    flat = []
    for key, item in value.items():
        if not isinstance(item, (dict, list)):
            flat.append((key.replace('_', ' '), item))
    return '<h3>Executed questionnaire reconstruction audit</h3><p>The following evidence is supplied by the new questionnaire audit. Reconstructing appended questionnaire fields does not regenerate or validate the older source-derived Chow–Liu records.</p>' + \
        (_table(('Audit property', 'Recorded result'), flat) if flat else '') + \
        '<details><summary>Full synthetic reconstruction evidence</summary><pre>' + _escape(json.dumps(value, ensure_ascii=False, indent=2, default=str)) + '</pre></details>'


def _optimizations(row):
    seen, output = set(), []
    values = [row.get('optimization'), row.get('smote_settings', {}).get('optimization')]
    values += [audit.get('smote_settings', {}).get('optimization')
               for audit in row.get('consistency_audit', []) if isinstance(audit, dict)]
    for value in values:
        if isinstance(value, dict):
            fingerprint = json.dumps(value, sort_keys=True, default=str)
            if fingerprint not in seen:
                seen.add(fingerprint)
                output.append(value)
    return output


def _observations(rows):
    """Use actual recorded statuses, rather than assuming every stage succeeded."""
    table_rows, findings = [], []
    for row in rows:
        label = str(row.get('dataset', 'Unnamed dataset')) + ' / ' + str(row.get('task_kind', 'original'))
        audits = _optimizations(row)
        folds = sorted({a.get('inner_folds') for a in audits if isinstance(a.get('inner_folds'), int)})
        failed = sum(c.get('status') == 'failed' for a in audits for c in a.get('candidates', []) if isinstance(c, dict))
        fallbacks = [a for a in audits if a.get('status') == 'fixed_fallback']
        counts = row.get('smote_settings', {}).get('training_class_counts_before', {})
        valid_counts = [v for v in counts.values() if isinstance(v, (int, float))]
        smallest = min(valid_counts) if valid_counts else None
        table_rows.append((label, row.get('rows_used'), row.get('status', 'not recorded'),
                           row.get('consistency_status', 'not recorded'), row.get('shap_status', 'not recorded'),
                           ', '.join(map(str, folds)) if folds else 'Not applied / not recorded',
                           str(smallest) if smallest is not None else 'Not recorded', failed, len(fallbacks)))
        for key, reason_key in (('status', 'reason'), ('consistency_status', 'consistency_error'), ('shap_status', 'shap_error')):
            status = row.get(key)
            if status and status != 'completed':
                findings.append(f'{label}: {key}={status}. {row.get(reason_key) or "No additional reason recorded."}')
        if row.get('optimization_skip_reason'):
            findings.append(f'{label}: {row["optimization_skip_reason"]}')
        for audit in fallbacks:
            findings.append(f'{label}: fixed-model fallback. {audit.get("fallback_reason", "Reason not recorded.")}')
        if any(f < 3 for f in folds if f > 0):
            findings.append(f'{label}: recorded inner cross-validation used fewer than three folds because class support limits the fold count.')
        if failed:
            failures = Counter(str(c.get('error') or 'No reason recorded') for a in audits
                               for c in a.get('candidates', []) if isinstance(c, dict) and c.get('status') == 'failed')
            for reason, count in failures.items():
                findings.append(f'{label}: {count} failed candidate evaluation(s): {reason}')
        if smallest is not None and smallest < 6:
            findings.append(f'{label}: the smallest primary training class has {smallest} records; resampling neighbors and validation support are constrained.')
    return table_rows, list(dict.fromkeys(findings))


def render_context(environment, results, benchmarks=None):
    """Return escaped, offline HTML for environment, generation and limitations.

    `results` can be the result list or a payload with a `datasets`/`results` key.
    `benchmarks` is optional contextual evidence; timings are rendered elsewhere.
    """
    environment = environment if isinstance(environment, dict) else {}
    rows = _rows(results)
    system = environment.get('platform') or {}
    interpreter = environment.get('interpreter') or {}
    hardware = environment.get('hardware') or {}
    cim = hardware.get('windows_cim') or {}
    processors = _list(cim.get('processors'))
    cpu = '; '.join(str(p.get('name')) for p in processors if p.get('name')) or hardware.get('processor_description')
    graphics = cim.get('graphics') or []
    if isinstance(graphics, str):
        graphics = [graphics]
    disks = _list(cim.get('disks'))
    disk_text = '; '.join(str(d.get('model', 'Disk')) + ': ' + _gib(d.get('capacity_bytes'))
                          + ' (reported interface: ' + str(d.get('reported_interface') or 'unknown') + ')' for d in disks)
    hardware_rows = [
        ('Manufacturer / model', ' / '.join(str(v) for v in (cim.get('manufacturer'), cim.get('model')) if v) or 'Not collected'),
        ('Processor', cpu or 'Not collected'),
        ('Physical cores / logical processors', f'{hardware.get("physical_cores", "Not collected")} / {hardware.get("logical_processors", "Not collected")}'),
        ('Installed memory reported by CIM', _gib(cim.get('installed_memory_bytes'))),
        ('OS-visible memory', _gib(hardware.get('os_visible_memory_bytes', cim.get('os_visible_memory_bytes')))),
        ('Graphics adapters', '; '.join(map(str, graphics)) or 'Not collected'),
        ('Physical disks', disk_text or 'Not collected; capacity/technology not inferred'),
        ('Architecture', f'{system.get("machine", "Not collected")}; interpreter {interpreter.get("pointer_bits", "unknown")}-bit'),
        ('Hardware query status', cim.get('status', 'Not collected')),
    ]
    software_rows = [
        ('Operating system', system.get('description') or 'Not collected', 'platform.platform() at capture'),
        ('OS version/build', system.get('version') or 'Not collected', 'platform.version() at capture'),
        ('Python', interpreter.get('version') or 'Not collected', 'sys.version of the calling process'),
        ('Interpreter', interpreter.get('executable') or 'Not collected', 'sys.executable of the calling process'),
        ('Environment isolation', str(interpreter.get('is_virtual_environment', 'Not collected')), 'sys.prefix differs from sys.base_prefix'),
    ]
    for name, item in (environment.get('packages') or {}).items():
        if isinstance(item, dict):
            software_rows.append((name, item.get('version') or item.get('status', 'Not collected'), 'Installed distribution metadata for this interpreter'))
    status_rows, findings = _observations(rows)
    completed = sum(row.get('status') == 'completed' for row in rows)
    summary = (f'{completed} of {len(rows)} model analyses completed. '
               f'{sum(r.get("consistency_status") == "completed" for r in rows)} consistency stages and '
               f'{sum(r.get("shap_status") == "completed" for r in rows)} SHAP stages completed.') if rows else 'No result rows were supplied; success, rare-class behavior and fallbacks cannot be established here.'
    findings_html = '<ul>' + ''.join('<li>' + _escape(v) + '</li>' for v in findings) + '</ul>' if findings else '<p>No explicit stage failure, fallback, or reduced-fold condition was found in the supplied audit fields. Missing audit fields do not establish that a stage succeeded.</p>'
    seed_rows = [
        ('Source-derived synthetic replicas 01–04', ', '.join(map(str, LEGACY_GENERATION_SEEDS)), 'NumPy default_rng; documented in notes and workbook Method sheets'),
        ('Questionnaire/incident simulation 01–04', ', '.join(map(str, QUESTIONNAIRE_SEEDS)), 'SHA-256 per record and field; distinct from model seeds'),
        ('Primary outer split / forest / resampling', '42', 'Separate randomization roles happen to use the same declared integer'),
        ('Additional outer split seeds', '43, 44, 45, 46', 'Refit complete procedure; records can overlap across splits'),
        ('Inner CV shuffle', 'Current outer split seed', 'Up to 3 stratified folds; limited by smallest training-class support'),
    ]
    steps = [
        ('Prepare source schemas', 'Use the documented cleaned DP (1,029), INDIA (472), and ENGLISH (199) source records. Keep schemas separate; harmonize gender only. Do not link respondents or invent unmeasured cross-survey fields.'),
        ('Fit source-specific categorical models', 'Fit a Chow–Liu maximum-mutual-information spanning tree per source, rooted at gender. Sample the empirical root and smoothed child conditionals using prior strength 5. Treat within-schema missingness as a modeled category.'),
        ('Generate four replicas', 'Use NumPy default_rng seeds 2026112001–2026112004. Allocate 167 DP, 167 INDIA, and 166 ENGLISH rows per 500-row file. Apply documented English age-bin and employment consistency rules.'),
        ('Reject exact copies and shuffle', 'Reject complete cleaned responses matching a source record or another generated response across the replicas. Deterministically shuffle each replica after generation. Exact-copy rejection is not a formal privacy guarantee.'),
        ('Append independent simulated responses', 'For each field, hash UTF-8 seed|synthetic_id|field_name with SHA-256. Convert the first 64 bits to a 53-bit fraction u. Seeds 2026112101–2026112104 give awareness 1+floor(5u), scenarios ABCD[floor(4u)], and independent incident Yes when u<0.25. Mark every record education_incident_v1 and simulated.'),
        ('Evaluate distinct prediction tasks', 'Original synthetic tradeoff analyses use the 167 INDIA rows and eight legacy predictors per file. Added incident analyses use all 500 rows and ten simulated awareness/ethics predictors; exclude target, IDs, legacy answers and generation metadata.'),
    ]
    pipeline = '<ol class="rc-pipeline">' + ''.join('<li><strong>' + _escape(title) + '</strong><p>' + _escape(body) + '</p></li>' for title, body in steps) + '</ol>'
    limitations = [
        'The public surveys and the synthetic replicas represent the supplied samples and schemas. The smaller English source has 199 accepted records before task-specific exclusions; original synthetic tradeoff tasks use 167 rows per file. These are finite datasets, not evidence of big-data scalability or population generalization.',
        'Four replicas share the same source surveys and generation method. They are synthetic replicas, not four independent sampled populations. Public provenance and licensing of the supplied source workbooks were not independently verified.',
        'The added questionnaire predictors and incident labels are independent simulations. The 25% incident probability is a testing assumption. Scores on these tasks demonstrate workflow behavior, not real student security, incident prevalence, or real-world detection ability.',
        'Public incident targets are self-reported past events; the synthetic target uses a past-12-month definition. These are not current/future risk estimates. Missing or declined answers do not establish a person is secured.',
        'Rare classes constrain stratification, SMOTE neighbors and inner-fold counts. Failed candidates, fixed fallbacks, unavailable metrics and failed SHAP/consistency stages must be read in the execution audit; they must not be replaced by invented successful results.',
        'The five 70/30 splits reuse records. Their mean and sample standard deviation describe split sensitivity, not five independent cohorts or a confidence interval. Cross-validation selects candidates using training rows; held-out test rows do not choose settings.',
        'Timing and sampled memory are specific to this host, workload, software, sampling interval and run conditions. Finite-scale benchmark measurements do not prove an asymptotic complexity improvement. Sampled RSS can miss brief peaks; stored tree arrays are only part of total process memory.',
        'Predictive associations and SHAP explanations do not establish causality, privacy protection, anonymity, fairness, ethical decision-making, or compliance. Exact-copy rejection does not establish differential privacy.',
    ]
    benchmark_note = ('Benchmark records accompany this report. Interpret their actual sample sizes, repetitions, statuses and same-environment pairing; no speed or memory improvement is asserted by this context section.' if benchmarks is not None else 'No external benchmark object was supplied to this context section; do not infer a controlled baseline comparison from stage timings alone.')
    style = '''<style>
.research-context{margin:24px 0;line-height:1.65;color:inherit}.research-context h2,.research-context h3{break-after:avoid}.research-context h3{margin:1.5em 0 .5em}.research-context p{margin:.65em 0}.research-context .rc-note{padding:12px 16px;border-left:4px solid #b7791f;background:rgba(183,121,31,.09)}.research-context .rc-table-wrap{overflow-x:auto;margin:12px 0}.research-context table{width:100%;border-collapse:collapse;font-size:.92em}.research-context th,.research-context td{padding:9px 11px;border:1px solid #b8bec8;text-align:left;vertical-align:top;overflow-wrap:anywhere}.research-context thead th{background:rgba(100,116,139,.12)}.research-context .rc-pipeline{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;list-style:none;counter-reset:rc-step;padding:0}.research-context .rc-pipeline li{counter-increment:rc-step;padding:16px;border:1px solid #98a5b5;border-radius:8px;break-inside:avoid}.research-context .rc-pipeline strong:before{content:counter(rc-step) '  ';font-size:1.15em;color:#496988}.research-context li{margin:.4em 0}.research-context details pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.8em}@media(max-width:720px){.research-context .rc-pipeline{grid-template-columns:1fr}}@media print{.research-context{font-family:'Times New Roman',serif;color:#000}.research-context .rc-pipeline{display:block}.research-context .rc-pipeline li{margin:10px 0}.research-context thead{display:table-header-group}.research-context tr{break-inside:avoid}.research-context .rc-table-wrap{overflow:visible}.research-context details{display:none}}
</style>'''
    provenance = environment.get('provenance') or {}
    capture_text = environment.get('collected_at_utc') or 'Not supplied'
    return style + '<section class="research-context" id="research-context"><h2>Research context and execution environment</h2>' + \
        '<p class="rc-note"><strong>Evidence boundary.</strong> Environment collected at ' + _escape(capture_text) + ' UTC. This describes the calling process at collection time. It supports this new execution only when captured and saved with its fits; a later layout refresh does not verify earlier results.</p>' + \
        '<h3>Hardware observed for this execution</h3>' + _table(('Component', 'Current observation'), hardware_rows) + \
        '<p>Installed memory and OS-visible memory are different measurements. Disk interface labels from CIM do not independently verify NVMe generation or PCIe speed. Unavailable hardware fields remain unconfirmed.</p>' + \
        '<p class="rc-note"><strong>Reported laptop and RAM discrepancy.</strong> The prior thesis discussion reports Acer Nitro ANV15-41, AMD Ryzen 5 6600H, RTX 3050, 1 TB NVMe PCIe 4.0 SSD, and <strong>32 GB RAM</strong>, while the earlier screenshot was described as approximately <strong>16 GB</strong>. The amount installed during the historical experiments remains unresolved. Current observations above do not settle the historical discrepancy.</p>' + \
        '<h3>Software observed for this execution</h3>' + _table(('Software / property', 'Observed value', 'Evidence'), software_rows) + \
        '<p class="rc-note"><strong>Historical Python and software versions remain unverified.</strong> ' + _escape(provenance.get('python_context') or 'The earlier draft reported Python 3.15.2 without confirming its historical virtual-environment interpreter. Current sys.version is collected separately above.') + ' The prior Windows build 26300 and Visual Studio Code 1.149.0 were reported values; this collector does not establish the editor used for past results. Installed distribution metadata describes the current interpreter environment, not a guarantee that every package was imported or used in an old run.</p>' + \
        '<h3>Experimental configuration and distinct seeds</h3>' + _table(('Randomization role', 'Declared seed(s)', 'Scope'), seed_rows) + \
        '<p>The declared main split is stratified 70% training and 30% testing. Training-only candidate selection uses up to three stratified inner folds, reduced when class counts require it, and a fixed fallback when valid folds are unavailable. The default optimized workflow selects among eight candidates for eight eligible tasks; four independent simulated incident tasks keep fixed software-test settings. SMOTE, SMOTEN, SMOTENC or no resampling can be selected where applicable; test records remain unresampled. Actual modes and statuses must be taken from the execution audits.</p>' + \
        '<h3>Documented synthetic data procedure</h3><p>This visual procedure follows SYNTHETIC_DATA_NOTES.txt and the Method/Validation sheets in the four delivered workbooks.</p>' + pipeline + \
        '<p class="rc-note"><strong>Regeneration limitation.</strong> The notes and workbooks record the seed families and generation method. The original legacy generator and questionnaire extension builder are described as archived in the author’s original project and are absent from this sharing package. The original INDIA source workbook is also absent from the six-input package. Exact raw-source regeneration, legacy generator source/version, and any undocumented original command-line flags therefore remain unverified; this report does not claim to have regenerated the older source-derived records.</p>' + _generation_audit(environment) + \
        '<h3>Observed execution completeness and constraints</h3><p>' + _escape(summary) + '</p>' + \
        (_table(('Dataset / task', 'Rows used', 'Model', 'Consistency', 'SHAP', 'Recorded inner folds', 'Smallest primary training class', 'Failed candidates', 'Fixed fallbacks'), status_rows) if status_rows else '') + findings_html + \
        '<h3>Limitations and contribution scope</h3><ul>' + ''.join('<li>' + _escape(value) + '</li>' for value in limitations) + '</ul><p>' + _escape(benchmark_note) + '</p>' + \
        '<p><strong>Contribution framing.</strong> The supported contribution is an integrated and auditable evaluation workflow combining declared preprocessing, categorical-aware balancing, training-only model selection, resource measurement, held-out evaluation and SHAP interpretation across the supplied tasks. These experiments do not establish a new Random Forest algorithm, a proven asymptotic improvement, or theoretical novelty. Any stronger novelty claim requires a separate literature comparison and evidence.</p>' + \
        '<p>Implementation references already used by this project: <a href="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html">RandomForestClassifier</a>, <a href="https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html">SMOTE</a>, <a href="https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTEN.html">SMOTEN</a>, <a href="https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html">SMOTENC</a>, and <a href="https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html">TreeExplainer</a>. Local input methods and provenance are documented in SYNTHETIC_DATA_NOTES.txt and workbook Method, Dictionary, Value labels and Validation sheets. These optional external links require internet; the report itself is offline.</p>' + \
        '<details><summary>Environment evidence record</summary><pre>' + _escape(json.dumps(environment, ensure_ascii=False, indent=2, default=str)) + '</pre></details></section>'
