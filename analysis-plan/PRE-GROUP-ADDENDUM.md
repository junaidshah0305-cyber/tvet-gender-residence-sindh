# Pre-group addendum to the frozen analysis plan

Written by `code/analysis.py pregroup` at 2026-12-03T02:45:29+00:00, before any model, composite mean or test split by gender or residence was computed.

## Pooled reduced model (N = 396), 5,000 bootstrap draws

| Path | Estimate | Bootstrap SE | 95% percentile interval |
| --- | --- | --- | --- |
| TQ->SA | 0.823 | 0.024 | [0.773, 0.869] |
| TQ->ML | 0.812 | 0.025 | [0.760, 0.856] |
| SA->SL | 0.198 | 0.065 | [0.073, 0.327] |
| ML->SL | 0.430 | 0.068 | [0.301, 0.569] |
| SN->SL | 0.306 | 0.059 | [0.181, 0.414] |

## Smallest detectable differences (80% power, one-sided 5%)

| Contrast | TQ->SA | TQ->ML | ML->SL | Level gap (SD units) |
| --- | --- | --- | --- | --- |
| gender | 0.121 | 0.124 | 0.340 | 0.250 |
| residence | 0.132 | 0.135 | 0.371 | 0.273 |
| gender without uniform | 0.129 | 0.132 | 0.363 | 0.267 |
| residence without uniform | 0.141 | 0.144 | 0.397 | 0.291 |

Rows without uniform answering use the same approximation (pooled standard error scaled by the square root of N over the group size), so they are rough guides only.

## Equivalence margin for H4

Rule, written before this run: keep the working margin of ±0.15 if the equivalence test (90 per cent interval inside the margin) has at least 80 per cent power at a true difference of zero for both contrasts; otherwise take the smallest margin from 0.15 to 0.18, in steps of 0.01, that reaches 80 per cent for both; never more than 0.18. Power is 2Φ(Δ/SE − 1.645) − 1, with SE the standard error of the group difference implied by the pooled bootstrap.

Margin fixed at ±0.16. Power of the equivalence test at a true difference of zero: gender 0.90, residence 0.83 (standard error of the difference about 0.049 and 0.053).
