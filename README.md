# Random Forest Research Enhanced

Complete six-dataset research system integrating Random Forest, training-only
SMOTE-family balancing, cross-validated model selection, and SHAP explanations.
All 179 files from the validated project copy are included: source, input
workbooks, reports, figures, CSV/JSON evidence, tests, and provenance.

## Open the saved results

Download this repository using **Code → Download ZIP**, extract it, and open
`Research_Report.html` in a browser. The interactive report works offline.
GitHub's file preview displays HTML source rather than the running dashboard.

The report includes before/after class distributions and preprocessing values,
all 12 confusion matrices and classification reports, precision/recall/F1/support
and TP/FP/FN/TN, probability-based ROC-AUC curves, per-model global SHAP,
hardware/software evidence, seed roles, synthetic procedure, ablation,
finite-data scaling, limitations, and contribution scope.

## Run a new evaluation on Windows

1. Install a compatible 64-bit Python runtime.
2. Run `setup_windows.cmd` to create the local environment and install dependencies.
3. Run `run_windows.cmd` for the ordinary evaluation, or
   `run_research_windows.cmd` to also execute the paired research benchmarks.
4. For three repeats per benchmark condition, run:

```powershell
.\run_research_windows.cmd --benchmark-repeats 3
```

Read `README.txt` for complete setup instructions and the original system notes.

## Project contents

| Path | Contents |
| --- | --- |
| `data/` | All six unchanged Excel input workbooks |
| `Research_Report.html` | Newly executed combined interactive report |
| `Research_Report_evidence/` | CSV/JSON audits, benchmarks, and exported figures |
| `Research_Report_evidence/paper_figures/INDEX.html` | Figure gallery for paper preparation |
| `research_*.py` | Research visuals, context, benchmarks, reporting |
| `random_forest_smote_shap_security_recall_advanced.py` | Main analysis program |
| `test_*.py` | Automated checks |
| `provenance/` | Recorded execution source and browser checks |
| `MANIFEST.json` | File hashes and run validation |
| `VALIDATION.txt`, `RESEARCH_NOTES.txt` | Validation summary, qualifications and research scope |

## Validation and interpretation

- All 12 analyses, repeated-split evaluations, and SHAP stages completed.
- 55 automated checks passed.
- Of 84 benchmark cells, 82 completed and two small-size tests were explicitly
  skipped because rare classes lacked enough original training rows for SMOTE.
- Exports include 48 research SVGs, 49 SHAP PNGs, and 24 benchmark PNGs.
- The added questionnaire simulation was reconstructed: all 22,000 response
  fields matched the supplied workbooks.
- Ablation retains both gains and losses. SHAP explains predictions and is
  evaluated for explanation cost; it is not credited with raising accuracy.
- One benchmark repeat is a descriptive pilot. Supplied dataset sizes do not
  establish big-data scalability, statistical significance, or general speedup.
- Synthetic incident labels are independent simulated labels for software
  testing, not evidence of real-world incident detection.

The recorded new execution used Python 3.15.2. The historical run environment
remains unverified. Reported historical RAM of 32 GB conflicts with an earlier
screenshot described as approximately 16 GB; this is explicitly flagged.
Complete legacy synthetic generation cannot be reproduced from this package
because the original generator and India source workbook are absent.

The repository contains survey files and local execution details and is private.
No open-source license or public-data licensing claim is added. The thesis DOCX
was not available and is not included.
