RESEARCH VISUALS AND ABLATION COPY

Open Research_Report.html for the newly executed report supplied with this copy.
Use the Research visuals, Ablation and scalability, and Environment and
limitations sidebar pages. The original source folder and six input workbooks
were preserved. example_report.html is the original recorded example, not the
new research result.

Added evidence:
- Class distribution for the usable data, original training partition,
  resampled training partition, and unchanged held-out partition.
- Actual aggregate preprocessing values before/after, training medians,
  category mappings, dropped features and unseen-category handling.
- All 12 labeled confusion matrices and per-class classification reports,
  precision, recall, F1, support, TP/FP/FN/TN and specificity.
- Held-out probability-based ROC curves and binary or multiclass one-vs-rest
  AUC; undefined cases are explicitly unavailable.
- Separate global SHAP summaries per model plus the original class plots.
- Current execution environment, reported hardware discrepancies, seed roles,
  documented synthetic procedure and 22,000-field questionnaire reconstruction.
- Fresh paired 2x2 ablation: balancing on/off and training-only CV on/off,
  with the same RF candidate roster in both balancing arms. This four-candidate
  research design differs from the production eight-candidate mixed search.
- SHAP explanation cost on/off, with predictions and probabilities checked
  unchanged on the same fitted model.
- Three-size original-training-row resource tests with a fixed held-out set.
  Small samples support only finite-data scaling conclusions.

REPEAT THE RESEARCH RUN
Double-click run_research_windows.cmd. Setup creates a NEW local environment
in this copy if needed. It will take longer than the standard model run.
For repeated timing measurements, run from a terminal:
  .\run_research_windows.cmd --benchmark-repeats 3
The default is one paired pilot per task, not a statistical significance study.
The standard run_windows.cmd adds research visuals without repeating ablation.
Every new output filename is unique; an existing report will not be overwritten.

The report's matching *_evidence folder contains JSON, CSV tables, benchmark
PNG figures, and paper_figures\INDEX.html with exported SVG and SHAP PNG plots.
Keep targets and simulation labels in figure captions when inserting into a paper.
No thesis DOCX was supplied in this chat, so this copy does not edit the paper.

Precision = TP/(TP+FP). Specificity = TN/(TN+FP). Multiclass true/false counts
are one-vs-rest. SHAP explains scores; it does not improve predictive accuracy.

The current project interpreter was directly checked as Python 3.15.2.
Historical RAM remains unresolved: reported 32 GB versus an earlier screenshot
of approximately 16 GB. Current measurements do not verify an earlier run.
The original 66-column synthetic generator cannot be fully reproduced from
this package because its builder and original India source are absent.
The added education_incident_v1 responses ARE reconstructed and checked.
Read RESEARCH_NOTES.txt and the report for all remaining qualifications.

ORIGINAL PACKAGE INSTRUCTIONS AND BACKGROUND
--------------------------------------------
RANDOM FOREST ENHANCED SYSTEM - SIX DATASETS

GET STARTED ON WINDOWS
1. Extract the entire ZIP to a writable folder. Do not run files inside the ZIP.
2. Install 64-bit Python 3.12 or newer if it is not already installed.
   Official download: https://www.python.org/downloads/windows/
   The optimized workflow was tested on Windows with Python 3.12.14.
3. Double-click setup_windows.cmd. The first setup normally needs Internet access
   to install the pinned packages in requirements.txt into a local .venv folder.
4. Double-click run_windows.cmd. It runs the six included Excel files.
5. Open the HTML file named at the end of the run. New result files are saved in
   outputs\random_forest_advanced. Each run creates one combined HTML report.

You can also open this extracted folder in Visual Studio Code and run these
commands in its terminal:
  .\setup_windows.cmd
  .\run_windows.cmd

The run script starts setup automatically if .venv does not exist. Keep the data
folder beside the Python file. No folder from the original author's computer is
required. If you move the package after setup, recreate its local environment by
renaming .venv and running setup_windows.cmd again.

WHAT IS INCLUDED
- Complete standalone random_forest_smote_shap_security_recall_advanced.py source.
- requirements.txt with the tested direct dependency versions.
- setup_windows.cmd and run_windows.cmd.
- data\Data Privacy form.xlsx.
- data\responses_english (1).xlsx.
- data\synthetic_dataset_01.xlsx through synthetic_dataset_04.xlsx.
- An example_report.html, when supplied, is a previously verified example run.
  Its timings and memory readings describe the machine used for that run, not
  the recipient's computer. Run the program to measure your own computer.

The removed Privacy_Utility_Tradeoff_India_Sample_472.xlsx public dataset is not
part of this package. The synthetic workbooks retain their documented legacy
source-derived fields and their new simulated education questionnaire.

REPORT DISPLAY MODES
The saved HTML opens as a modern dashboard. Use its sidebar and dataset/task
selectors to explore the original outcomes and separate incident analyses.
Use the theme toggle to switch between light and dark display. The academic
view exposes the complete detailed report; the print control opens the browser's
print dialog for a clean academic layout. All SHAP plots and audit information
remain in the one offline HTML file. Optional reference links need Internet.

Search the overview and incident tables and filter by public or synthetic data.
Download CSV exports only the rows currently shown. CSV scores retain their
original 0-1 proportions; times use seconds and memory values use MiB. The
Compare analyses section lets you inspect two selected analyses side by side
and download their two CSV rows. Different targets and simulated/public labels
are explicitly identified. This descriptive view does not calculate a winner
or establish a fair model benchmark.

MODEL COMPARISON
Open Model comparison in the sidebar to compare Random Forest + SHAP with the
training-selected Random Forest + SHAP system. The bundled baseline snapshot
comes from the supplied Random_Forest_SHAP_Only example report. Six original
outcome tasks have matching input hashes, targets, classes, and main train/test
rows. The six incident tasks have no baseline counterpart and show N/A.

The page shows accuracy, macro and weighted precision/recall/F1, five-split
consistency, percentage-point changes, and selected/all-comparison CSV exports.
The academic report includes a printable comparison table. The supplied
baseline does not contain repeated-split row audits, so five-split comparisons
are descriptive and use the declared seeds; only main-split rows are verified.
Recorded runtime/memory values have separate scopes and do not prove speedup.
The comparison covers the complete preprocessing/resampling change; SHAP is
an explanation method and is not credited with score improvements.

Keep model_comparison.py, model_comparison_report.py and
model_comparison_reference.json beside the main Python program. New runs use
the bundled recorded baseline automatically. To use another baseline:
  .\run_windows.cmd --model-comparison-report "C:\path\to\baseline_report.html"
Each new report checks compatibility against its actual main-system results.
The existing --comparison-report option is a separate strict SMOTE-baseline
workflow; use --model-comparison-report for the RF + SHAP baseline.

The Model comparison baseline remains the recorded RF + SHAP result. The main-
system side uses the freshly trained, optimized results.

After analysis, the terminal prints an encoded file:/// link to the HTML report.
Ctrl+click it in a supported terminal such as VS Code, or copy it into a browser.
The program does not open a browser automatically. Supported interactive
terminals also receive a labeled clickable link.

VISUAL EFFECTS AND GRAPH VIEWER
Subtle card tilts, hover highlights, click ripples, scroll reveals and a reading
progress bar enhance the dashboard. Use Effects on/off to control decorative
motion. The system reduced-motion setting takes priority. Displayed values
and the original result data remain unchanged. Printing uses a static layout.

In SHAP explanations, click the graph or Expand graph to open the larger viewer.
Use its zoom slider, then drag to pan. Touch scrolling and keyboard range/scroll
controls work too. Reset view restores 100%; Close or Escape returns to the
dashboard. Synthetic incident graphs retain their simulation explanation.

The included example_report.html contains a fresh optimized model execution and
new SHAP plots, together with comparisons to the preserved earlier results.
Running run_windows.cmd repeats training and evaluation on your own computer.
All six Excel inputs remain unchanged.

WHAT THE PROGRAM DOES
The default workflow selects Random Forest settings and training-data balancing
using inner cross-validation on training rows only. Eight declared candidates
vary tree count, depth, leaf size, feature sampling, and class weighting, with
or without categorical-aware SMOTE-family balancing. The earlier 200-tree,
depth-10 pipeline remains one candidate. Selection gives accuracy and macro F1
equal weight. Every dataset, target, and outer split has a separate search.
Preprocessing and sampling are refitted inside every inner training fold;
outer test rows never choose parameters. SHAP explains each final fitted model.

There are six original outcome analyses and six separate incident analyses:
12 analyses in total. Five train/test splits per analysis give 60 final model
fits. Eight tasks also use up to 24 inner-validation fits per outer split,
for up to 960 search fits (1020 total). The four independent simulated incident
tasks retain the fixed pipeline without search. Training therefore takes longer
than the earlier fixed workflow. Rare-class support can reduce the fold count;
failed candidates and fallback reasons are retained in the selection audit.
The main split is 70% training and 30% testing. All successful analyses together
produce 49 embedded SHAP graphs in the single HTML report. The report includes
accuracy, precision, recall, F1, consistency across splits, runtime, sampled
memory, model storage, and the stated time/space complexity assumptions.

The two public surveys use their existing incident answers. The four synthetic
files each contain 500 rows. Their additional incident tasks use all 500 rows
and exactly the ten new awareness/ethics predictors. Their original tradeoff
tasks use the existing 167 INDIA-schema rows per file.

All appended synthetic questionnaire answers and incident labels are marked
SIMULATED. The incident label is independent of the predictors, with a fixed
25% Yes probability used only as a software-testing assumption. Synthetic
recall is not evidence of actual student security or real incident detection.
Full questions, answer options, simulation methods, and provenance are included
inside the synthetic workbooks and the combined report.

OPTIONAL COMMAND-LINE USE
Use an explicit, new report name:
  .\run_windows.cmd --output "outputs\my_results.html"

OPTIMIZATION RESULTS
Open Optimization results in the sidebar for before/after scores against the
previous main system, selected settings, training-validation scores, majority-
class reference scores, and CSV export. Every increase and decrease is shown.
The report checks input hashes, targets, class labels and all five outer-split
row assignments before reporting changes. Tasks remain separate; there is no
combined accuracy across different prediction targets. Small surveys and
independent synthetic labels limit achievable accuracy and detection recall.

The new example_report.html is a fresh optimized execution, including new SHAP
plots, rather than a layout refresh of the older model. The earlier result
snapshot is fixed_model_reference.json. Keep rf_optimization.py,
rf_optimization_report.py and fixed_model_reference.json beside the main source.

To reproduce the earlier fixed pipeline without the search:
  .\run_windows.cmd --fixed-model
To compare a different earlier main-system report:
  .\run_windows.cmd --optimization-baseline "C:\path\to\earlier_report.html"

Method references: training-only selection follows nested model evaluation;
oversampling is restricted to training folds. No outer test score is used to
choose a candidate, seed, threshold or whether to retain the old model.
https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
https://imbalanced-learn.org/stable/common_pitfalls.html

For automatic execution without the final pause, set RF_PACKAGE_NO_PAUSE=1 in
the calling environment. setup_windows.cmd also accepts --no-pause. The run
script skips its pause whenever normal program arguments are supplied and
forwards those arguments unchanged to the Python program.

If a wheels folder is supplied, setup uses its packages without a network index;
those wheels must match the Python version and platform. Otherwise setup uses
normal online pip installation. No .venv is shipped because Python environments
must be created on the recipient's own computer.

If installation fails, read the first pip error and rerun setup after addressing
it. If the program reports a missing Excel file, verify that all six files remain
in the data folder with their original filenames and worksheet names. Running
on a different computer can change timing and sampled-memory results.

