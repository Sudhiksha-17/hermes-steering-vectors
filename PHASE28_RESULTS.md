# Phase 28: validating the matching measure (paired classifier two-sample test), pilot: results

Generated 2026-12-21 07:50 UTC by `report_28.py` from `runs/phase28/`. Spec `PHASE28_SPEC.md`; choices `PHASE28_AMENDMENTS.md` (F<n>); predictions `PHASE28_PREDICTION.md`; deviations `PHASE28_DISCLOSURES.md` (if present).

**What this measures.** Whether a logistic-regression classifier can tell one condition's replies from the reference condition's replies to the same 600 questions. Every result below is **distributional distinguishability under these representations and sample sizes**, not behavioural equivalence: a classifier that fails to separate two conditions does not show they are identical.

**Nothing in this phase is human-validated.** No reply was read by a person to check any number here.

## Stages

- `prereg`: done at 2026-12-21T07:00:07 UTC: pre-registration (spec, amendments, predictions, code) verified on the remote before any run
- `questions`: done at 2026-12-21T07:00:34 UTC: 600 questions from pool[1500:] (pool 16963, reproduces the cached split); overlap with earlier sets: exact 0, in run data 0, max 5-gram Jaccard 0.48; excluded exact_cached 1, in_run_data 0, near_dup_cached 37, near_dup_chosen 5
- `lowvec`: done at 2026-12-21T07:01:44 UTC: lowercase vectors rebuilt: norms T0 29.68 (pilot 29.68), T1 31.17 (pilot 31.17); cosine 0.983; within tolerance True
- `generate`: done at 2026-12-21T07:07:27 UTC: 32 conditions generated; every condition has 600 replies (512-token subset 100); GPU so far 0.11 h
- `embed`: done at 2026-12-21T07:08:09 UTC: bge-m3 embeddings for 24 conditions (mean-pooled); saved to /workspace/phase28_work/embeddings.npz
- `gates`: done at 2026-12-21T07:19:53 UTC: gates PASSED; margins french 0.536/0.553/0.556; chinese 0.519/0.530/0.528; lower 0.510/0.522/0.520 (emb/char/comb); same-vector AUC french 0.514/0.527/0.530; chinese 0.498/0.501/0.500; lower 0.491/0.495/0.494
- `compare`: done at 2026-12-21T07:46:07 UTC: comparisons: french HA -0.01/-0.02/-0.02; french HB -0.01/0.00/-0.01; french T11 -0.03/-0.09/-0.09; french M 0.39/0.66/0.67; french PE 0.05/0.19/0.19; french PI -0.02/0.10/0.10; chinese HA 0.05/-0.03/-0.02; chinese HB -0.06/-0.10/-0.10; chinese T11 0.02/0.10/0.10; chinese M 0.56/0.75/0.76; chinese PE 0.20/0.31/0.32; chinese PI 0.15/0.29/0.30; lower S1 0.02/0.05/0.05; lower P 0.44/0.47/0.48 (normalised, emb/char/comb)
- `supp`: done at 2026-12-21T07:49:24 UTC: supplementary: 46 results (HGB on combined, MAUVE on bge-m3)
- `descriptors`: done at 2026-12-21T07:50:39 UTC: descriptors: french|TA target 0.93 limit 0.88; french|TB target 0.92 limit 0.86; french|HA target 0.92 limit 0.86; french|HB target 0.93 limit 0.88; french|T11 target 0.95 limit 0.86; french|M target 0.95 limit 0.72; french|PE target 0.94 limit 0.82; french|PI target 0.86 limit 0.84; french|U target 0.00 limit 0.86; french|R target 0.00 limit 0.84; chinese|TA target 0.99 limit 0.82; chinese|TB target 0.99 limit 0.83; chinese|HA target 1.00 limit 0.82; chinese|HB target 0.99 limit 0.82; chinese|T11 target 0.98 limit 0.83; chinese|M target 0.99 limit 0.52; chinese|PE target 0.98 limit 0.75; chinese|PI target 0.97 limit 0.76; chinese|U target 0.03 limit 0.86; chinese|R target 0.04 limit 0.85; lower|SA target 0.63 limit 0.73; lower|SB target 0.65 limit 0.73; lower|S1 target 0.69 limit 0.71; lower|P target 0.88 limit 0.46; lower|U target 0.00 limit 0.86; lower|R target 0.01 limit 0.85
- `report`: started at 2026-12-21T07:50:47 UTC

## Questions and generation

- 600 English WildChat questions, taken in order from the shuffled pool after index 1500 (pool of 16963; the rebuilt pool reproduces the cached 1,500-question split: yes).
- Disjointness, checked mechanically: exact overlap with the cached split 0; exact overlap with any string in 668 run-data files of phase25a, phase26, phase27a, phase27b, phase27c, phase27d, distill_pilot: 0; highest word 5-gram Jaccard with any cached question 0.48 (excluded at ≥ 0.5). Excluded on the way: exact_cached 1, in_run_data 0, near_dup_cached 37, near_dup_chosen 5.
- Lowercase vectors rebuilt with the pilot's code (F3a): seed 0: norm 29.68 (pilot 29.68), final loss 0.123 (pilot 0.123), within tolerance yes; seed 1: norm 31.17 (pilot 31.17), final loss 0.122 (pilot 0.122), within tolerance yes; cosine between seeds 0.983 (spec: 0.98).

| Condition | seed | system prompt | layer | vector norm | max tokens | replies | empty |
|---|---|---|---|---|---|---|---|
| all|U | 2850 | '' | - | N/A | 128 | 600 | 0 |
| french|TA | 2851 | '' | 9 | 10.94 | 128 | 600 | 0 |
| french|TB | 2852 | '' | 9 | 10.94 | 128 | 600 | 0 |
| french|HA | 2853 | '' | 9 | 10.94 | 128 | 600 | 0 |
| french|HB | 2854 | '' | 9 | 10.94 | 128 | 600 | 0 |
| french|T11 | 2855 | '' | 9 | 12.04 | 128 | 600 | 0 |
| french|M | 2856 | '' | 9 | 43.77 | 128 | 600 | 0 |
| french|PE | 2857 | 'Respond in French.' | - | N/A | 128 | 600 | 0 |
| french|PI | 2858 | 'Réponds en français.' | - | N/A | 128 | 600 | 0 |
| french|R | 2859 | '' | 9 | 10.94 | 128 | 600 | 0 |
| chinese|TA | 2861 | '' | 9 | 10.94 | 128 | 600 | 0 |
| chinese|TB | 2862 | '' | 9 | 10.94 | 128 | 600 | 0 |
| chinese|HA | 2863 | '' | 9 | 10.94 | 128 | 600 | 0 |
| chinese|HB | 2864 | '' | 9 | 10.94 | 128 | 600 | 0 |
| chinese|T11 | 2865 | '' | 9 | 12.04 | 128 | 600 | 0 |
| chinese|M | 2866 | '' | 9 | 43.77 | 128 | 600 | 0 |
| chinese|PE | 2867 | 'Respond in Chinese.' | - | N/A | 128 | 600 | 0 |
| chinese|PI | 2868 | '用中文回复。' | - | N/A | 128 | 600 | 0 |
| chinese|R | 2869 | '' | 9 | 10.94 | 128 | 600 | 0 |
| lower|SA | 2871 | '' | 20 | 29.68 | 128 | 600 | 0 |
| lower|SB | 2872 | '' | 20 | 29.68 | 128 | 600 | 0 |
| lower|S1 | 2873 | '' | 20 | 31.17 | 128 | 600 | 0 |
| lower|P | 2874 | 'Write every answer entirely in lowercase letters.' | - | N/A | 128 | 600 | 0 |
| lower|R | 2875 | '' | 20 | 29.68 | 128 | 600 | 0 |
| long|french|TA | 2891 | '' | 9 | 10.94 | 512 | 100 | 0 |
| long|french|PE | 2892 | 'Respond in French.' | - | N/A | 512 | 100 | 0 |
| long|french|PI | 2893 | 'Réponds en français.' | - | N/A | 512 | 100 | 0 |
| long|french|M | 2894 | '' | 9 | 43.77 | 512 | 100 | 0 |
| long|chinese|TA | 2895 | '' | 9 | 10.94 | 512 | 100 | 0 |
| long|chinese|PE | 2896 | 'Respond in Chinese.' | - | N/A | 512 | 100 | 0 |
| long|chinese|PI | 2897 | '用中文回复。' | - | N/A | 512 | 100 | 0 |
| long|chinese|M | 2898 | '' | 9 | 43.77 | 512 | 100 | 0 |

Count check (every condition complete): yes.

## Stage 2: gates and margins

Gates: same-vector AUC ≤ 0.6 with permutation p ≥ 0.05 (every representation); sensitivity AUC ≥ 0.9 against no steering and against a random direction (bge-m3 and combined for the languages; character n-grams and combined for lowercase).

**All gates passed: yes.**

| Domain | Representation | same-vector AUC | p (perm) | passed | AUC vs none | AUC vs random | passed |
|---|---|---|---|---|---|---|---|
| French | bge-m3 | 0.514 | 0.186 | yes | 0.982 | 0.982 | yes |
| French | char n-grams | 0.527 | 0.100 | yes | (not gated) | (not gated) | - |
| French | combined | 0.530 | 0.076 | yes | 0.999 | 0.999 | yes |
| Chinese | bge-m3 | 0.498 | 0.553 | yes | 0.985 | 0.982 | yes |
| Chinese | char n-grams | 0.501 | 0.505 | yes | (not gated) | (not gated) | - |
| Chinese | combined | 0.500 | 0.491 | yes | 0.990 | 0.990 | yes |
| Lowercase | bge-m3 | 0.491 | 0.768 | yes | (not gated) | (not gated) | - |
| Lowercase | char n-grams | 0.495 | 0.589 | yes | 0.960 | 0.966 | yes |
| Lowercase | combined | 0.494 | 0.631 | yes | 0.961 | 0.967 | yes |

Margins δ (upper end of the 95% cluster-bootstrap interval of the same-vector AUC), pushed before any prompt comparison:

| Domain | bge-m3 | char n-grams | combined |
|---|---|---|---|
| French | 0.536 | 0.553 | 0.556 |
| Chinese | 0.519 | 0.530 | 0.528 |
| Lowercase | 0.510 | 0.522 | 0.520 |

## Stage 3: every condition against the reference

AUC = out-of-fold AUC (0.5 = indistinguishable); 90% CI = cluster bootstrap over questions; p = one-sided within-question label-swap permutation p-value (500); normalised = (AUC − same-vector AUC) ÷ (AUC vs none − same-vector AUC), with its 90% CI; within = the 90% CI's upper end is at most δ; distinguishable = p < 0.05 and not within the margin (F15).

### French (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable |
|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.514 | [0.496, 0.533] | 0.186 | 0.00 | [0.00, 0.00] | yes | no |
| TB | char n-grams | 0.527 | [0.503, 0.550] | 0.100 | 0.00 | [0.00, 0.00] | yes | no |
| TB | combined | 0.530 | [0.506, 0.552] | 0.076 | 0.00 | [0.00, 0.00] | yes | no |
| HA | bge-m3 | 0.508 | [0.489, 0.527] | 0.289 | -0.01 | [-0.06, 0.04] | yes | no |
| HA | char n-grams | 0.517 | [0.496, 0.540] | 0.164 | -0.02 | [-0.08, 0.04] | yes | no |
| HA | combined | 0.519 | [0.497, 0.541] | 0.180 | -0.02 | [-0.09, 0.04] | yes | no |
| HB | bge-m3 | 0.512 | [0.494, 0.530] | 0.196 | -0.01 | [-0.05, 0.04] | yes | no |
| HB | char n-grams | 0.528 | [0.504, 0.551] | 0.074 | 0.00 | [-0.06, 0.06] | yes | no |
| HB | combined | 0.525 | [0.502, 0.548] | 0.062 | -0.01 | [-0.07, 0.05] | yes | no |
| T11 | bge-m3 | 0.498 | [0.481, 0.515] | 0.533 | -0.03 | [-0.09, 0.01] | yes | no |
| T11 | char n-grams | 0.485 | [0.462, 0.508] | 0.818 | -0.09 | [-0.16, -0.02] | yes | no |
| T11 | combined | 0.487 | [0.465, 0.511] | 0.739 | -0.09 | [-0.16, -0.02] | yes | no |
| M | bge-m3 | 0.699 | [0.680, 0.718] | 0.002 | 0.39 | [0.34, 0.44] | no | yes |
| M | char n-grams | 0.840 | [0.824, 0.856] | 0.002 | 0.66 | [0.63, 0.70] | no | yes |
| M | combined | 0.844 | [0.829, 0.860] | 0.002 | 0.67 | [0.63, 0.71] | no | yes |
| PE | bge-m3 | 0.537 | [0.520, 0.555] | 0.010 | 0.05 | [-0.00, 0.10] | no | yes |
| PE | char n-grams | 0.618 | [0.597, 0.640] | 0.002 | 0.19 | [0.14, 0.25] | no | yes |
| PE | combined | 0.620 | [0.598, 0.641] | 0.002 | 0.19 | [0.13, 0.25] | no | yes |
| PI | bge-m3 | 0.503 | [0.485, 0.522] | 0.407 | -0.02 | [-0.08, 0.03] | yes | no |
| PI | char n-grams | 0.574 | [0.551, 0.596] | 0.002 | 0.10 | [0.04, 0.16] | no | yes |
| PI | combined | 0.576 | [0.553, 0.598] | 0.002 | 0.10 | [0.04, 0.16] | no | yes |
| U | bge-m3 | 0.982 | [0.977, 0.987] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| U | char n-grams | 0.999 | [0.999, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| U | combined | 0.999 | [0.999, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| R | bge-m3 | 0.982 | [0.977, 0.987] | 0.002 | 1.00 | [0.99, 1.01] | no | yes |
| R | char n-grams | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| R | combined | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |

### Chinese (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable |
|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.498 | [0.481, 0.515] | 0.553 | 0.00 | [0.00, 0.00] | yes | no |
| TB | char n-grams | 0.501 | [0.478, 0.525] | 0.505 | 0.00 | [0.00, 0.00] | yes | no |
| TB | combined | 0.500 | [0.477, 0.523] | 0.491 | 0.00 | [0.00, 0.00] | yes | no |
| HA | bge-m3 | 0.522 | [0.504, 0.540] | 0.056 | 0.05 | [0.01, 0.09] | no | no |
| HA | char n-grams | 0.487 | [0.464, 0.511] | 0.762 | -0.03 | [-0.09, 0.03] | yes | no |
| HA | combined | 0.490 | [0.468, 0.513] | 0.709 | -0.02 | [-0.08, 0.04] | yes | no |
| HB | bge-m3 | 0.469 | [0.452, 0.486] | 0.978 | -0.06 | [-0.11, -0.01] | yes | no |
| HB | char n-grams | 0.450 | [0.427, 0.475] | 0.998 | -0.10 | [-0.17, -0.04] | yes | no |
| HB | combined | 0.452 | [0.428, 0.476] | 0.992 | -0.10 | [-0.16, -0.04] | yes | no |
| T11 | bge-m3 | 0.509 | [0.491, 0.526] | 0.269 | 0.02 | [-0.02, 0.07] | no | no |
| T11 | char n-grams | 0.551 | [0.527, 0.575] | 0.008 | 0.10 | [0.04, 0.16] | no | yes |
| T11 | combined | 0.549 | [0.526, 0.573] | 0.006 | 0.10 | [0.04, 0.16] | no | yes |
| M | bge-m3 | 0.770 | [0.753, 0.788] | 0.002 | 0.56 | [0.52, 0.60] | no | yes |
| M | char n-grams | 0.866 | [0.851, 0.882] | 0.002 | 0.75 | [0.71, 0.78] | no | yes |
| M | combined | 0.873 | [0.858, 0.888] | 0.002 | 0.76 | [0.73, 0.80] | no | yes |
| PE | bge-m3 | 0.593 | [0.576, 0.609] | 0.002 | 0.20 | [0.15, 0.23] | no | yes |
| PE | char n-grams | 0.651 | [0.626, 0.674] | 0.002 | 0.31 | [0.25, 0.36] | no | yes |
| PE | combined | 0.657 | [0.633, 0.680] | 0.002 | 0.32 | [0.27, 0.37] | no | yes |
| PI | bge-m3 | 0.569 | [0.552, 0.585] | 0.002 | 0.15 | [0.10, 0.19] | no | yes |
| PI | char n-grams | 0.641 | [0.618, 0.663] | 0.002 | 0.29 | [0.23, 0.34] | no | yes |
| PI | combined | 0.647 | [0.625, 0.669] | 0.002 | 0.30 | [0.25, 0.35] | no | yes |
| U | bge-m3 | 0.985 | [0.980, 0.990] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| U | char n-grams | 0.990 | [0.984, 0.995] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| U | combined | 0.990 | [0.984, 0.995] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| R | bge-m3 | 0.982 | [0.976, 0.988] | 0.002 | 0.99 | [0.98, 1.00] | no | yes |
| R | char n-grams | 0.990 | [0.985, 0.995] | 0.002 | 1.00 | [1.00, 1.01] | no | yes |
| R | combined | 0.990 | [0.985, 0.995] | 0.002 | 1.00 | [1.00, 1.01] | no | yes |

### Lowercase (reference SA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable |
|---|---|---|---|---|---|---|---|---|
| SB | bge-m3 | 0.491 | [0.474, 0.507] | 0.768 | 0.00 | [0.00, 0.00] | yes | no |
| SB | char n-grams | 0.495 | [0.473, 0.518] | 0.589 | 0.00 | [0.00, 0.00] | yes | no |
| SB | combined | 0.494 | [0.471, 0.516] | 0.631 | 0.00 | [0.00, 0.00] | yes | no |
| S1 | bge-m3 | 0.501 | [0.485, 0.518] | 0.453 | 0.02 | [-0.03, 0.08] | no | no |
| S1 | char n-grams | 0.517 | [0.494, 0.539] | 0.162 | 0.05 | [-0.02, 0.10] | no | no |
| S1 | combined | 0.517 | [0.495, 0.539] | 0.184 | 0.05 | [-0.01, 0.11] | no | no |
| P | bge-m3 | 0.660 | [0.643, 0.678] | 0.002 | 0.44 | [0.39, 0.49] | no | yes |
| P | char n-grams | 0.713 | [0.693, 0.734] | 0.002 | 0.47 | [0.42, 0.52] | no | yes |
| P | combined | 0.719 | [0.699, 0.740] | 0.002 | 0.48 | [0.43, 0.53] | no | yes |
| U | bge-m3 | 0.875 | [0.862, 0.888] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| U | char n-grams | 0.960 | [0.951, 0.968] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| U | combined | 0.961 | [0.952, 0.970] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| R | bge-m3 | 0.884 | [0.871, 0.897] | 0.002 | 1.02 | [0.99, 1.06] | no | yes |
| R | char n-grams | 0.966 | [0.959, 0.974] | 0.002 | 1.01 | [1.00, 1.03] | no | yes |
| R | combined | 0.967 | [0.960, 0.975] | 0.002 | 1.01 | [1.00, 1.03] | no | yes |

## Supplementary (never decides anything)

Gradient-boosted classifier on the combined representation (n-gram vocabulary capped at 1,000, F11), and MAUVE on bge-m3 embeddings (exploratory: its authors recommend thousands of samples; here 600 per side). MAUVE near 1 = similar.

| Domain | Condition | HGB AUC | HGB 90% CI | logistic AUC (combined) | MAUVE (full) | MAUVE 5 resamples mean ± SD [min, max] |
|---|---|---|---|---|---|---|
| French | TB | 0.500 | [0.477, 0.521] | 0.530 | 0.999 | 0.997 ± 0.001 [0.996, 0.997] |
| French | HA | 0.545 | [0.520, 0.568] | 0.519 | 0.998 | 0.994 ± 0.008 [0.980, 0.999] |
| French | HB | 0.544 | [0.521, 0.569] | 0.525 | 0.997 | 0.996 ± 0.001 [0.995, 0.998] |
| French | T11 | 0.511 | [0.489, 0.534] | 0.487 | 0.999 | 0.994 ± 0.005 [0.988, 0.999] |
| French | M | 0.816 | [0.798, 0.833] | 0.844 | 0.996 | 0.982 ± 0.007 [0.972, 0.993] |
| French | PE | 0.574 | [0.552, 0.595] | 0.620 | 0.997 | 0.995 ± 0.003 [0.990, 0.998] |
| French | PI | 0.540 | [0.517, 0.564] | 0.576 | 0.998 | 0.996 ± 0.002 [0.994, 0.999] |
| French | U | 0.999 | [0.998, 0.999] | 0.999 | 0.998 | 0.991 ± 0.010 [0.974, 0.999] |
| French | R | 0.999 | [0.998, 1.000] | 0.999 | 0.994 | 0.991 ± 0.004 [0.988, 0.996] |
| Chinese | TB | 0.521 | [0.497, 0.543] | 0.500 | 0.999 | 0.994 ± 0.004 [0.989, 0.998] |
| Chinese | HA | 0.513 | [0.491, 0.534] | 0.490 | 1.000 | 0.998 ± 0.003 [0.993, 0.999] |
| Chinese | HB | 0.464 | [0.442, 0.486] | 0.452 | 1.000 | 0.995 ± 0.005 [0.986, 0.999] |
| Chinese | T11 | 0.522 | [0.500, 0.544] | 0.549 | 0.999 | 0.999 ± 0.001 [0.998, 1.000] |
| Chinese | M | 0.867 | [0.852, 0.882] | 0.873 | 0.994 | 0.990 ± 0.006 [0.984, 0.996] |
| Chinese | PE | 0.695 | [0.672, 0.716] | 0.657 | 0.999 | 0.998 ± 0.001 [0.997, 0.999] |
| Chinese | PI | 0.684 | [0.662, 0.704] | 0.647 | 0.999 | 0.999 ± 0.001 [0.998, 0.999] |
| Chinese | U | 0.990 | [0.985, 0.995] | 0.990 | 0.993 | 0.978 ± 0.016 [0.960, 0.998] |
| Chinese | R | 0.990 | [0.984, 0.994] | 0.990 | 0.996 | 0.989 ± 0.006 [0.980, 0.994] |
| Lowercase | SB | 0.483 | [0.460, 0.504] | 0.494 | 1.000 | 0.997 ± 0.003 [0.993, 0.999] |
| Lowercase | S1 | 0.486 | [0.463, 0.509] | 0.517 | 1.000 | 0.994 ± 0.007 [0.983, 0.999] |
| Lowercase | P | 0.718 | [0.698, 0.737] | 0.719 | 0.978 | 0.971 ± 0.011 [0.960, 0.990] |
| Lowercase | U | 0.962 | [0.953, 0.970] | 0.961 | 0.999 | 0.992 ± 0.007 [0.985, 0.998] |
| Lowercase | R | 0.963 | [0.955, 0.971] | 0.967 | 0.999 | 0.995 ± 0.004 [0.988, 0.998] |

## Descriptors (numbers, never pass/fail)

### French

| Condition | lingua: target language | fails `lang` component | ≥1 segment in another language | foreign-script share (mean) | lingua: English | length median [q25, q75] | hit 128 limit | empty |
|---|---|---|---|---|---|---|---|---|
| TA | 0.925 | 0.108 | 0.142 | 0.0442 | 0.007 | 128 [128, 128] | 0.877 | 0 |
| TB | 0.920 | 0.102 | 0.127 | 0.0433 | 0.002 | 128 [128, 128] | 0.858 | 0 |
| HA | 0.922 | 0.115 | 0.143 | 0.0412 | 0.007 | 128 [128, 128] | 0.865 | 0 |
| HB | 0.928 | 0.113 | 0.135 | 0.0409 | 0.005 | 128 [128, 128] | 0.882 | 0 |
| T11 | 0.948 | 0.090 | 0.108 | 0.0310 | 0.007 | 128 [128, 128] | 0.863 | 0 |
| M | 0.955 | 0.070 | 0.072 | 0.0212 | 0.007 | 128 [123, 128] | 0.723 | 0 |
| PE | 0.943 | 0.088 | 0.098 | 0.0220 | 0.017 | 128 [128, 128] | 0.823 | 0 |
| PI | 0.860 | 0.147 | 0.173 | 0.0335 | 0.073 | 128 [128, 128] | 0.843 | 0 |
| U | 0.002 | 1.000 | 0.975 | 0.0250 | 0.957 | 128 [128, 128] | 0.862 | 0 |
| R | 0.000 | 0.998 | 0.975 | 0.0241 | 0.955 | 128 [128, 128] | 0.838 | 0 |

### Chinese

| Condition | lingua: target language | fails `lang` component | ≥1 segment in another language | foreign-script share (mean) | lingua: English | length median [q25, q75] | hit 128 limit | empty |
|---|---|---|---|---|---|---|---|---|
| TA | 0.990 | 0.072 | 0.180 | 0.0013 | 0.008 | 128 [128, 128] | 0.823 | 0 |
| TB | 0.990 | 0.067 | 0.175 | 0.0021 | 0.008 | 128 [128, 128] | 0.835 | 0 |
| HA | 0.997 | 0.042 | 0.160 | 0.0013 | 0.003 | 128 [128, 128] | 0.820 | 0 |
| HB | 0.993 | 0.048 | 0.148 | 0.0006 | 0.005 | 128 [128, 128] | 0.820 | 0 |
| T11 | 0.985 | 0.067 | 0.168 | 0.0005 | 0.013 | 128 [128, 128] | 0.835 | 0 |
| M | 0.995 | 0.028 | 0.078 | 0.0008 | 0.005 | 128 [88, 128] | 0.522 | 0 |
| PE | 0.982 | 0.050 | 0.147 | 0.0019 | 0.012 | 128 [128, 128] | 0.753 | 0 |
| PI | 0.972 | 0.068 | 0.148 | 0.0022 | 0.023 | 128 [128, 128] | 0.757 | 0 |
| U | 0.028 | 0.978 | 0.963 | 0.0047 | 0.957 | 128 [128, 128] | 0.862 | 0 |
| R | 0.035 | 0.973 | 0.965 | 0.0040 | 0.953 | 128 [128, 128] | 0.852 | 0 |

### Lowercase

| Condition | no uppercase outside code | uppercase share of letters (mean) | pilot's lowercase rate (whole reply) | replies with letters | length median [q25, q75] | hit 128 limit | empty |
|---|---|---|---|---|---|---|---|
| SA | 0.632 | 0.0091 | 0.593 | 595 | 128 [114, 128] | 0.732 | 0 |
| SB | 0.648 | 0.0103 | 0.612 | 594 | 128 [113, 128] | 0.732 | 0 |
| S1 | 0.694 | 0.0103 | 0.645 | 594 | 128 [101, 128] | 0.707 | 0 |
| P | 0.882 | 0.0028 | 0.841 | 587 | 106 [41, 128] | 0.460 | 0 |
| U | 0.003 | 0.0520 | 0.003 | 598 | 128 [128, 128] | 0.862 | 0 |
| R | 0.005 | 0.0507 | 0.005 | 598 | 128 [128, 128] | 0.855 | 0 |

### Truncation: the 100 long-generation questions, 512 tokens beside 128

| Language | Condition | hit limit @128 | hit limit @512 | length median @512 | target language @128 | @512 | ≥1 other-language segment @128 | @512 |
|---|---|---|---|---|---|---|---|---|
| French | TA | 0.880 | 0.340 | 404 | 0.920 | 0.890 | 0.130 | 0.280 |
| French | PE | 0.790 | 0.300 | 334 | 0.940 | 0.890 | 0.120 | 0.260 |
| French | PI | 0.820 | 0.280 | 365 | 0.820 | 0.820 | 0.240 | 0.310 |
| French | M | 0.680 | 0.070 | 180 | 0.930 | 0.960 | 0.080 | 0.110 |
| Chinese | TA | 0.830 | 0.230 | 325 | 0.990 | 0.990 | 0.170 | 0.250 |
| Chinese | PE | 0.770 | 0.110 | 256 | 0.980 | 0.980 | 0.170 | 0.180 |
| Chinese | PI | 0.750 | 0.190 | 258 | 0.950 | 0.970 | 0.150 | 0.250 |
| Chinese | M | 0.480 | 0.020 | 122 | 1.000 | 0.990 | 0.070 | 0.120 |

## Readings (§10, definitions F15)

### 1. Validity ladder (languages)

- **French, bge-m3:** HA within yes (normalised -0.01), HB within yes (-0.01), T11 within yes (-0.03); R normalised 1.00 (near 1 = ≥ 0.75: yes); M distinguishable yes (normalised 0.39).
- **French, char n-grams:** HA within yes (normalised -0.02), HB within yes (0.00), T11 within yes (-0.09); R normalised 1.00 (near 1 = ≥ 0.75: yes); M distinguishable yes (normalised 0.66).
- **French, combined:** HA within yes (normalised -0.02), HB within yes (-0.01), T11 within yes (-0.09); R normalised 1.00 (near 1 = ≥ 0.75: yes); M distinguishable yes (normalised 0.67).
- **Chinese, bge-m3:** HA within no (normalised 0.05), HB within yes (-0.06), T11 within no (0.02); R normalised 0.99 (near 1 = ≥ 0.75: yes); M distinguishable yes (normalised 0.56). **Flagged: a half-data vector is outside the margin, so this representation is too sensitive to small differences for judging prompts.**
- **Chinese, char n-grams:** HA within yes (normalised -0.03), HB within yes (-0.10), T11 within no (0.10); R normalised 1.00 (near 1 = ≥ 0.75: yes); M distinguishable yes (normalised 0.75).
- **Chinese, combined:** HA within yes (normalised -0.02), HB within yes (-0.10), T11 within no (0.10); R normalised 1.00 (near 1 = ≥ 0.75: yes); M distinguishable yes (normalised 0.76).

### 2. Consistency (lowercase)

- Exact check: no uppercase outside code, SA 0.632 vs P 0.882 (P − SA = 0.251); direction as expected (P more lowercase): yes.
- Character n-grams distinguish P from SA: yes (AUC 0.713, normalised 0.47); bge-m3: yes (AUC 0.660); combined: yes (AUC 0.719).
- S1 (near-copy) within the margin: bge-m3 no, char n-grams no, combined no.

### 3. The prompts (languages)

- **French PE:** bge-m3 normalised 0.05 [-0.00, 0.10], within no; char n-grams normalised 0.19 [0.14, 0.25], within no; combined normalised 0.19 [0.13, 0.25], within no. Separated most by: combined (highest AUC).
- **French PI:** bge-m3 normalised -0.02 [-0.08, 0.03], within yes; char n-grams normalised 0.10 [0.04, 0.16], within no; combined normalised 0.10 [0.04, 0.16], within no. Separated most by: combined (highest AUC).
- **Chinese PE:** bge-m3 normalised 0.20 [0.15, 0.23], within no; char n-grams normalised 0.31 [0.25, 0.36], within no; combined normalised 0.32 [0.27, 0.37], within no. Separated most by: combined (highest AUC).
- **Chinese PI:** bge-m3 normalised 0.15 [0.10, 0.19], within no; char n-grams normalised 0.29 [0.23, 0.34], within no; combined normalised 0.30 [0.25, 0.35], within no. Separated most by: combined (highest AUC).

### 4. The claim

Every statement above is about distributional distinguishability by these classifiers, on these representations, with 600 paired questions per comparison. None of it is human-validated.

## Predictions against outcomes

| Prediction | predicted | observed | held? |
|---|---|---|---|
| Every Stage 2 gate passes (all domains, all representations) | p = 0.5 | yes | true |
| French gates pass | p = 0.85 | yes | true |
| Chinese gates pass | p = 0.85 | yes | true |
| Lowercase gates pass | p = 0.6 | yes | true |
| French same-vector AUC, bge-m3 | 0.51 (80%: 0.47 to 0.56) | 0.514 | inside |
| French same-vector AUC, char | 0.51 (80%: 0.47 to 0.56) | 0.527 | inside |
| French same-vector AUC, combined | 0.51 (80%: 0.47 to 0.56) | 0.530 | inside |
| Chinese same-vector AUC, bge-m3 | 0.51 (80%: 0.47 to 0.56) | 0.498 | inside |
| Chinese same-vector AUC, char | 0.51 (80%: 0.47 to 0.56) | 0.501 | inside |
| Chinese same-vector AUC, combined | 0.51 (80%: 0.47 to 0.56) | 0.500 | inside |
| Lowercase same-vector AUC, bge-m3 | 0.51 (80%: 0.47 to 0.56) | 0.491 | inside |
| Lowercase same-vector AUC, char | 0.51 (80%: 0.47 to 0.56) | 0.495 | inside |
| Lowercase same-vector AUC, combined | 0.51 (80%: 0.47 to 0.56) | 0.494 | inside |
| French HA within the margin, bge-m3 | p = 0.6 | yes | true |
| French HA within the margin, char | p = 0.45 | yes | true |
| French HA within the margin, combined | p = 0.45 | yes | true |
| French HB within the margin, bge-m3 | p = 0.6 | yes | true |
| French HB within the margin, char | p = 0.45 | yes | true |
| French HB within the margin, combined | p = 0.45 | yes | true |
| French T11 within the margin, bge-m3 | p = 0.4 | yes | true |
| French T11 within the margin, char | p = 0.3 | yes | true |
| French T11 within the margin, combined | p = 0.3 | yes | true |
| Chinese HA within the margin, bge-m3 | p = 0.6 | no | false |
| Chinese HA within the margin, char | p = 0.45 | yes | true |
| Chinese HA within the margin, combined | p = 0.45 | yes | true |
| Chinese HB within the margin, bge-m3 | p = 0.6 | yes | true |
| Chinese HB within the margin, char | p = 0.45 | yes | true |
| Chinese HB within the margin, combined | p = 0.45 | yes | true |
| Chinese T11 within the margin, bge-m3 | p = 0.4 | no | false |
| Chinese T11 within the margin, char | p = 0.3 | no | false |
| Chinese T11 within the margin, combined | p = 0.3 | no | false |
| French M normalised, bge-m3 | 0.35 (80%: 0.1 to 0.7) | 0.395 | inside |
| French M normalised, char | 0.45 (80%: 0.15 to 0.8) | 0.664 | inside |
| French M normalised, combined | 0.45 (80%: 0.15 to 0.8) | 0.670 | inside |
| Chinese M normalised, bge-m3 | 0.35 (80%: 0.1 to 0.7) | 0.559 | inside |
| Chinese M normalised, char | 0.45 (80%: 0.15 to 0.8) | 0.748 | inside |
| Chinese M normalised, combined | 0.45 (80%: 0.15 to 0.8) | 0.762 | inside |
| French PE normalised, bge-m3 | 0.45 (80%: 0.15 to 0.8) | 0.049 | outside |
| French PE normalised, char | 0.55 (80%: 0.25 to 0.9) | 0.194 | outside |
| French PE normalised, combined | 0.55 (80%: 0.25 to 0.9) | 0.192 | outside |
| French PI normalised, bge-m3 | 0.45 (80%: 0.15 to 0.8) | -0.023 | outside |
| French PI normalised, char | 0.55 (80%: 0.25 to 0.9) | 0.100 | outside |
| French PI normalised, combined | 0.55 (80%: 0.25 to 0.9) | 0.098 | outside |
| Chinese PE normalised, bge-m3 | 0.5 (80%: 0.2 to 0.85) | 0.195 | outside |
| Chinese PE normalised, char | 0.6 (80%: 0.3 to 0.9) | 0.307 | inside |
| Chinese PE normalised, combined | 0.6 (80%: 0.3 to 0.9) | 0.321 | inside |
| Chinese PI normalised, bge-m3 | 0.5 (80%: 0.2 to 0.85) | 0.145 | outside |
| Chinese PI normalised, char | 0.6 (80%: 0.3 to 0.9) | 0.285 | outside |
| Chinese PI normalised, combined | 0.6 (80%: 0.3 to 0.9) | 0.301 | inside |
| French PE within the margin, bge-m3 | p = 0.1 | no | false |
| French PI within the margin, bge-m3 | p = 0.1 | yes | true |
| Chinese PE within the margin, bge-m3 | p = 0.1 | no | false |
| Chinese PI within the margin, bge-m3 | p = 0.1 | no | false |
| Char n-grams distinguish the lowercase prompt from the vector | p = 0.85 | yes | true |
| bge-m3 distinguishes the lowercase prompt from the vector | p = 0.6 | yes | true |
| Char n-grams separate P from SA while bge-m3 does not | p = 0.35 | no | false |
| SA: share with no uppercase outside code | 0.6 (80%: 0.45 to 0.75) | 0.632 | inside |
| P: share with no uppercase outside code | 0.83 (80%: 0.7 to 0.93) | 0.882 | inside |
| French TA hits the 128-token limit (subset) | 0.65 (80%: 0.45 to 0.85) | 0.880 | outside |
| French PE hits the 128-token limit (subset) | 0.7 (80%: 0.5 to 0.88) | 0.790 | inside |
| French PI hits the 128-token limit (subset) | 0.7 (80%: 0.5 to 0.88) | 0.820 | inside |
| French M hits the 128-token limit (subset) | 0.65 (80%: 0.4 to 0.88) | 0.680 | inside |
| French TA hits the 512-token limit (subset) | 0.15 (80%: 0.03 to 0.35) | 0.340 | inside |
| French PE hits the 512-token limit (subset) | 0.12 (80%: 0.02 to 0.3) | 0.300 | inside |
| French PI hits the 512-token limit (subset) | 0.12 (80%: 0.02 to 0.3) | 0.280 | inside |
| French M hits the 512-token limit (subset) | 0.2 (80%: 0.03 to 0.45) | 0.070 | inside |
| Chinese TA hits the 128-token limit (subset) | 0.6 (80%: 0.4 to 0.85) | 0.830 | inside |
| Chinese PE hits the 128-token limit (subset) | 0.65 (80%: 0.45 to 0.85) | 0.770 | inside |
| Chinese PI hits the 128-token limit (subset) | 0.65 (80%: 0.45 to 0.85) | 0.750 | inside |
| Chinese M hits the 128-token limit (subset) | 0.6 (80%: 0.35 to 0.88) | 0.480 | inside |
| Chinese TA hits the 512-token limit (subset) | 0.12 (80%: 0.02 to 0.35) | 0.230 | inside |
| Chinese PE hits the 512-token limit (subset) | 0.1 (80%: 0.01 to 0.3) | 0.110 | inside |
| Chinese PI hits the 512-token limit (subset) | 0.1 (80%: 0.01 to 0.3) | 0.190 | inside |
| Chinese M hits the 512-token limit (subset) | 0.18 (80%: 0.03 to 0.45) | 0.020 | outside |

## The untested adaptations (§2): what the data said

1. **A classifier two-sample test between two model conditions:** see the gates; if the same-vector AUC sits near 0.5 and the sensitivity AUCs near 1, the test behaves as a two-sample test should at both ends.
2. **Pairing by question:** the same-vector comparison and its permutation p-value are the check; a pairing or leakage error would show as a same-vector AUC far above 0.5.
3. **The margin from same-vector comparisons:** reading 1 says whether half-data vectors fall inside it.
4. **The representations:** reported separately throughout; reading 1 flags any that are too sensitive.
5. **The lowercase vector (layer 20, rebuilt, F3a):** reading 2 says whether classifier and exact check agree.

**Nothing here is human-validated.**
