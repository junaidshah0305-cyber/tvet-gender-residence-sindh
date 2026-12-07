# For whom does training become a livelihood? Gender and rural residence in TVET pathways in Sindh, Pakistan

Analysis code and result files for the article by Kazim Syed, Junaid Ali Shah Syed, and Syeda Ayesha tul Humaira.

The study asks whether the route from technical and vocational education and training (TVET) to a sustainable livelihood differs by gender or rural residence among 396 TVET graduates in Sindh, Pakistan. It estimates a partial least squares path model (PLS-SEM) with the settings of SmartPLS 4. It then tests composite invariance (MICOM) and compares group paths and means by permutation. Equivalence of the training-to-skill path is tested with two one-sided tests.

## Contents

| Folder or file | What it holds |
| --- | --- |
| `code/data.py` | Reads the survey export and builds the 396 × 35 answer matrix and the group variables. No respondent-level data are written to disk. |
| `code/pls.py` | PLS-SEM estimator matching the SmartPLS 4 defaults, with measurement diagnostics (loadings, α, ρA, ρC, AVE, HTMT, VIF, f²). |
| `code/analysis.py` | All analyses in the order fixed by the analysis plan (stages listed below). |
| `code/exploratory.py` | The two descriptive checks added after the planned results were seen (item-level agreement and employment status). |
| `code/report.py` | Writes `results/tables.md` from the result files. |
| `code/figures.py` | Draws Figures 1 and 2. |
| `code/validate_smartpls.py` | Compares `pls.py` with a SmartPLS 4 report estimated on the same file. |
| `results/` | Result files (JSON) and run logs for every stage, and `tables.md`. |
| `analysis-plan/PRE-GROUP-ADDENDUM.md` | The addendum written before any group estimate: the pooled model, precision figures, and the equivalence margin. |
| `figures/` | Figures 1 and 2 as used in the article. |

## Running the analyses

Python 3.9 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The scripts expect the survey export in a folder named `Data sets` placed next to the repository folder (see `code/data.py`). Run the stages from the `code` folder:

```bash
cd code
python3 analysis.py pregroup     # pooled model, precision, equivalence margin (no group split)
python3 analysis.py groups       # invariance, group tests, robustness analyses (planned item sets)
python3 analysis.py refined      # the same analyses with the item sets kept after the wording review
python3 analysis.py group-htmt   # HTMT bootstrap upper bounds inside each group
python3 analysis.py without-sn   # robustness analysis without support networks
python3 exploratory.py
python3 report.py
python3 figures.py
```

Each resampling step has its own seed, derived from the base seed `20261203` and recorded in the output. Bootstrap and permutation runs use 5,000 draws. `validate_smartpls.py` also needs the SmartPLS 4 report, which is not included.

## Data availability

The survey data are not included in this repository. The de-identified data are available from the corresponding author on reasonable request, subject to the confidentiality terms under which they were collected. The time-stamped analysis plan (SHA-256 `ed68fa6552320ad3db05664968e414bb744cfb8d9e2c39eefa2684869f98c14f`) and the SmartPLS 4 validation output are also available from the corresponding author on request.
