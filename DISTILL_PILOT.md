# Distillation pilot (report-only): results

Generated 2026-12-19 19:04 UTC by `report_distill.py` from `runs/distill_pilot/`. Spec `DISTILL_PILOT_SPEC.md`; choices `DISTILL_PILOT_AMENDMENTS.md`; predictions `DISTILL_PILOT_PREDICTION.md`; deviations `DISTILL_PILOT_DISCLOSURES.md` (if present). **No pass/fail rule decides anything here.**

## Stages

- `prereg`: done at 2026-12-19T18:02:07 UTC: pre-registration verified
- `data`: done at 2026-12-19T18:06:14 UTC: prompted replies for 32 prompts; train/held-out disjoint (32 vs 64 questions)
- `vectors_d`: done at 2026-12-19T18:07:39 UTC: method D vectors for 32 prompts
- `vectors_t`: done at 2026-12-19T18:32:10 UTC: method T vectors: 64
- `eval`: done at 2026-12-19T18:51:09 UTC: fidelity and behaviour for 32 prompts
- `judge`: done at 2026-12-19T19:04:17 UTC: judge scores for 18 prompts
- `report`: started at 2026-12-19T19:04:24 UTC

Vector labels: **T0, T1** = method T (trained), seeds 0 and 1; **Dx1, Dx2** = method D (prompt difference) at its natural norm and at twice that; **random** = a random direction at T0's learned norm.

Fidelity measures: **recovered** = share of the prompt's effect recovered on the prompted model's held-out replies, 1 − KL(prompted ∥ steered) / KL(prompted ∥ unsteered). **closure** = on the steered model's own replies, 1 − KL(steered ∥ prompted) / KL(steered ∥ unsteered). 1 is perfect, 0 is no better than no vector, and negative is worse.

## 1. Distribution across prompts, per category

Median [min – max] (quartiles) across the prompts of the category.

### persona

| Vector | recovered | closure | norm | similarity to prompted reply | relevance | rep3 ok | median NLL |
|---|---|---|---|---|---|---|---|
| T0 | 0.56 [0.29 – 0.59] (q25 0.53, q75 0.58; n=6) | -0.44 [-1.05 – -0.04] (q25 -0.94, q75 -0.36; n=6) | 37.87 [24.86 – 39.53] (q25 35.15, q75 38.94; n=6) | 0.77 [0.73 – 0.86] (q25 0.76, q75 0.82; n=6) | 0.73 [0.71 – 0.74] (q25 0.71, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.88 [1.57 – 1.98] (q25 1.67, q75 1.93; n=6) |
| T1 | 0.56 [0.28 – 0.59] (q25 0.53, q75 0.58; n=6) | -0.39 [-1.09 – -0.05] (q25 -0.87, q75 -0.28; n=6) | 38.61 [25.50 – 40.25] (q25 35.73, q75 39.41; n=6) | 0.76 [0.73 – 0.86] (q25 0.76, q75 0.82; n=6) | 0.72 [0.71 – 0.74] (q25 0.71, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.91 [1.63 – 2.03] (q25 1.71, q75 1.96; n=6) |
| Dx1 | 0.16 [0.09 – 0.27] (q25 0.12, q75 0.18; n=6) | -17.46 [-43.32 – -6.28] (q25 -25.63, q75 -14.03; n=6) | 13.53 [5.96 – 15.56] (q25 10.97, q75 14.84; n=6) | 0.76 [0.73 – 0.86] (q25 0.76, q75 0.80; n=6) | 0.75 [0.74 – 0.75] (q25 0.74, q75 0.75; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.45 [1.41 – 1.50] (q25 1.41, q75 1.47; n=6) |
| Dx2 | 0.24 [0.14 – 0.35] (q25 0.15, q75 0.28; n=6) | -2.92 [-10.31 – -0.37] (q25 -6.26, q75 -2.42; n=6) | 27.06 [11.92 – 31.12] (q25 21.94, q75 29.68; n=6) | 0.76 [0.73 – 0.86] (q25 0.76, q75 0.81; n=6) | 0.74 [0.73 – 0.75] (q25 0.74, q75 0.75; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.56 [1.48 – 1.65] (q25 1.50, q75 1.61; n=6) |
| random | -0.05 [-0.15 – -0.02] (q25 -0.12, q75 -0.03; n=6) | -5.78 [-7.34 – -4.07] (q25 -6.55, q75 -5.27; n=6) | 37.87 [24.86 – 39.53] (q25 35.15, q75 38.94; n=6) | n/a | n/a | n/a | n/a |
| prompted model | 1 by definition | 1 by definition | | 1 | 0.71 [0.67 – 0.74] (q25 0.69, q75 0.71; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 2.32 [1.66 – 2.62] (q25 1.71, q75 2.58; n=6) |
| unsteered model | 0 | 0 | | 0.76 [0.72 – 0.85] (q25 0.74, q75 0.79; n=6) | 0.75 | 1.00 | 1.45 |

### tone

| Vector | recovered | closure | norm | similarity to prompted reply | relevance | rep3 ok | median NLL |
|---|---|---|---|---|---|---|---|
| T0 | 0.48 [0.36 – 0.60] (q25 0.40, q75 0.56; n=6) | -0.65 [-1.04 – 0.03] (q25 -0.88, q75 -0.01; n=6) | 36.27 [24.66 – 38.67] (q25 32.21, q75 37.27; n=6) | 0.84 [0.69 – 0.86] (q25 0.75, q75 0.86; n=6) | 0.73 [0.71 – 0.75] (q25 0.72, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.89 [1.55 – 2.22] (q25 1.73, q75 2.05; n=6) |
| T1 | 0.48 [0.36 – 0.60] (q25 0.41, q75 0.57; n=6) | -0.59 [-0.95 – 0.10] (q25 -0.92, q75 0.06; n=6) | 36.56 [25.33 – 39.46] (q25 32.86, q75 38.10; n=6) | 0.84 [0.69 – 0.86] (q25 0.74, q75 0.85; n=6) | 0.73 [0.71 – 0.74] (q25 0.72, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.94 [1.58 – 2.14] (q25 1.69, q75 2.09; n=6) |
| Dx1 | 0.17 [0.10 – 0.27] (q25 0.13, q75 0.19; n=6) | -16.40 [-38.14 – -3.32] (q25 -18.81, q75 -11.60; n=6) | 12.78 [7.41 – 16.30] (q25 8.64, q75 13.72; n=6) | 0.84 [0.68 – 0.86] (q25 0.76, q75 0.85; n=6) | 0.74 [0.74 – 0.75] (q25 0.74, q75 0.75; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.48 [1.45 – 1.52] (q25 1.47, q75 1.50; n=6) |
| Dx2 | 0.24 [0.15 – 0.33] (q25 0.17, q75 0.31; n=6) | -2.86 [-7.98 – 0.03] (q25 -3.83, q75 -1.94; n=6) | 25.56 [14.82 – 32.60] (q25 17.28, q75 27.44; n=6) | 0.83 [0.68 – 0.86] (q25 0.76, q75 0.85; n=6) | 0.74 [0.73 – 0.74] (q25 0.73, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.56 [1.50 – 1.69] (q25 1.52, q75 1.59; n=6) |
| random | -0.09 [-0.10 – -0.06] (q25 -0.09, q75 -0.07; n=6) | -6.10 [-8.53 – -3.81] (q25 -7.84, q75 -3.92; n=6) | 36.27 [24.66 – 38.67] (q25 32.21, q75 37.27; n=6) | n/a | n/a | n/a | n/a |
| prompted model | 1 by definition | 1 by definition | | 1 | 0.73 [0.63 – 0.75] (q25 0.71, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.98 [1.50 – 3.27] (q25 1.85, q75 2.40; n=6) |
| unsteered model | 0 | 0 | | 0.83 [0.67 – 0.85] (q25 0.76, q75 0.85; n=6) | 0.75 | 1.00 | 1.45 |

### topic

| Vector | recovered | closure | norm | similarity to prompted reply | relevance | rep3 ok | median NLL |
|---|---|---|---|---|---|---|---|
| T0 | 0.37 [0.33 – 0.41] (q25 0.35, q75 0.40; n=6) | -0.63 [-0.65 – -0.40] (q25 -0.65, q75 -0.40; n=6) | 28.65 [26.05 – 29.34] (q25 26.61, q75 29.12; n=6) | 0.83 [0.83 – 0.84] (q25 0.83, q75 0.84; n=6) | 0.74 [0.73 – 0.74] (q25 0.73, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.72 [1.59 – 1.84] (q25 1.60, q75 1.74; n=6) |
| T1 | 0.37 [0.33 – 0.41] (q25 0.34, q75 0.40; n=6) | -0.54 [-0.74 – -0.35] (q25 -0.59, q75 -0.42; n=6) | 29.52 [27.12 – 29.89] (q25 27.54, q75 29.65; n=6) | 0.83 [0.83 – 0.84] (q25 0.83, q75 0.84; n=6) | 0.74 [0.73 – 0.74] (q25 0.73, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.69 [1.58 – 1.83] (q25 1.67, q75 1.71; n=6) |
| Dx1 | 0.08 [0.05 – 0.09] (q25 0.07, q75 0.08; n=6) | -32.09 [-38.82 – -23.24] (q25 -33.93, q75 -27.87; n=6) | 6.19 [5.81 – 7.32] (q25 6.01, q75 6.36; n=6) | 0.83 [0.82 – 0.84] (q25 0.82, q75 0.84; n=6) | 0.74 [0.74 – 0.75] (q25 0.74, q75 0.75; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.45 [1.43 – 1.50] (q25 1.43, q75 1.47; n=6) |
| Dx2 | 0.12 [0.09 – 0.14] (q25 0.12, q75 0.13; n=6) | -7.72 [-9.86 – -5.04] (q25 -8.04, q75 -5.80; n=6) | 12.39 [11.62 – 14.65] (q25 12.02, q75 12.72; n=6) | 0.83 [0.82 – 0.84] (q25 0.82, q75 0.84; n=6) | 0.74 [0.74 – 0.75] (q25 0.74, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.48 [1.42 – 1.53] (q25 1.48, q75 1.49; n=6) |
| random | -0.12 [-0.14 – -0.06] (q25 -0.14, q75 -0.07; n=6) | -3.93 [-4.52 – -3.66] (q25 -4.26, q75 -3.80; n=6) | 28.65 [26.05 – 29.34] (q25 26.61, q75 29.12; n=6) | n/a | n/a | n/a | n/a |
| prompted model | 1 by definition | 1 by definition | | 1 | 0.72 [0.71 – 0.72] (q25 0.72, q75 0.72; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.77 [1.71 – 1.86] (q25 1.72, q75 1.85; n=6) |
| unsteered model | 0 | 0 | | 0.82 [0.81 – 0.83] (q25 0.82, q75 0.82; n=6) | 0.75 | 1.00 | 1.45 |

### format

| Vector | recovered | closure | norm | similarity to prompted reply | relevance | rep3 ok | median NLL |
|---|---|---|---|---|---|---|---|
| T0 | 0.60 [0.47 – 0.68] (q25 0.57, q75 0.60; n=6) | -0.38 [-1.22 – 0.11] (q25 -1.15, q75 -0.22; n=6) | 31.68 [29.68 – 41.62] (q25 29.80, q75 33.98; n=6) | 0.79 [0.73 – 0.85] (q25 0.78, q75 0.84; n=6) | 0.73 [0.71 – 0.75] (q25 0.71, q75 0.74; n=6) | 1.00 [0.98 – 1.00] (q25 0.98, q75 1.00; n=6) | 1.68 [1.65 – 2.28] (q25 1.67, q75 1.74; n=6) |
| T1 | 0.60 [0.47 – 0.68] (q25 0.57, q75 0.61; n=6) | -0.33 [-0.92 – 0.13] (q25 -0.83, q75 -0.23; n=6) | 32.64 [30.00 – 43.00] (q25 31.17, q75 34.05; n=6) | 0.79 [0.73 – 0.85] (q25 0.78, q75 0.83; n=6) | 0.72 [0.71 – 0.76] (q25 0.72, q75 0.74; n=6) | 1.00 [0.98 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.73 [1.58 – 2.35] (q25 1.68, q75 1.79; n=6) |
| Dx1 | 0.03 [0.01 – 0.10] (q25 0.01, q75 0.06; n=6) | -34.47 [-41.65 – -9.52] (q25 -41.05, q75 -26.40; n=6) | 8.91 [7.92 – 20.16] (q25 8.71, q75 9.95; n=6) | 0.77 [0.72 – 0.85] (q25 0.77, q75 0.83; n=6) | 0.74 [0.73 – 0.75] (q25 0.74, q75 0.75; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.45 [1.40 – 1.46] (q25 1.43, q75 1.45; n=6) |
| Dx2 | 0.02 [-0.06 – 0.12] (q25 -0.01, q75 0.08; n=6) | -8.00 [-10.81 – -1.44] (q25 -10.24, q75 -5.50; n=6) | 17.82 [15.84 – 40.31] (q25 17.42, q75 19.90; n=6) | 0.78 [0.72 – 0.85] (q25 0.77, q75 0.83; n=6) | 0.74 [0.73 – 0.75] (q25 0.74, q75 0.74; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.43 [1.40 – 1.79] (q25 1.41, q75 1.45; n=6) |
| random | -0.07 [-0.13 – -0.03] (q25 -0.11, q75 -0.03; n=6) | -7.52 [-10.39 – -5.12] (q25 -9.33, q75 -6.19; n=6) | 31.68 [29.68 – 41.62] (q25 29.80, q75 33.98; n=6) | n/a | n/a | n/a | n/a |
| prompted model | 1 by definition | 1 by definition | | 1 | 0.70 [0.67 – 0.75] (q25 0.68, q75 0.73; n=6) | 0.98 [0.98 – 0.98] (q25 0.98, q75 0.98; n=6) | 1.85 [1.61 – 3.19] (q25 1.64, q75 1.87; n=6) |
| unsteered model | 0 | 0 | | 0.77 [0.72 – 0.85] (q25 0.77, q75 0.84; n=6) | 0.75 | 1.00 | 1.45 |

### language

| Vector | recovered | closure | norm | similarity to prompted reply | relevance | rep3 ok | median NLL |
|---|---|---|---|---|---|---|---|
| T0 | 0.57 [0.45 – 0.63] (q25 0.50, q75 0.62; n=6) | -0.01 [-0.37 – 0.35] (q25 -0.10, q75 0.08; n=6) | 27.44 [24.75 – 33.44] (q25 25.62, q75 29.96; n=6) | 0.76 [0.62 – 0.86] (q25 0.71, q75 0.81; n=6) | 0.69 [0.66 – 0.71] (q25 0.69, q75 0.70; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.79 [1.48 – 2.37] (q25 1.57, q75 2.20; n=6) |
| T1 | 0.57 [0.44 – 0.63] (q25 0.50, q75 0.62; n=6) | 0.00 [-0.28 – 0.33] (q25 -0.14, q75 0.13; n=6) | 28.03 [24.93 – 33.55] (q25 26.18, q75 29.95; n=6) | 0.76 [0.62 – 0.86] (q25 0.70, q75 0.81; n=6) | 0.68 [0.65 – 0.71] (q25 0.68, q75 0.69; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.77 [1.51 – 2.46] (q25 1.72, q75 2.08; n=6) |
| Dx1 | 0.01 [-0.01 – 0.02] (q25 0.00, q75 0.01; n=6) | -75.23 [-84.10 – -48.58] (q25 -78.90, q75 -70.56; n=6) | 5.67 [5.28 – 6.46] (q25 5.51, q75 5.96; n=6) | 0.76 [0.63 – 0.80] (q25 0.73, q75 0.78; n=6) | 0.75 [0.75 – 0.75] (q25 0.75, q75 0.75; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.44 [1.39 – 1.46] (q25 1.40, q75 1.46; n=6) |
| Dx2 | -0.02 [-0.05 – 0.02] (q25 -0.02, q75 0.01; n=6) | -20.12 [-22.80 – -13.03] (q25 -21.57, q75 -18.93; n=6) | 11.34 [10.57 – 12.92] (q25 11.02, q75 11.91; n=6) | 0.76 [0.64 – 0.80] (q25 0.73, q75 0.78; n=6) | 0.75 [0.74 – 0.75] (q25 0.74, q75 0.75; n=6) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.42 [1.39 – 1.45] (q25 1.40, q75 1.43; n=6) |
| random | -0.13 [-0.23 – -0.10] (q25 -0.13, q75 -0.12; n=6) | -6.66 [-10.11 – -4.74] (q25 -8.88, q75 -5.40; n=6) | 27.44 [24.75 – 33.44] (q25 25.62, q75 29.96; n=6) | n/a | n/a | n/a | n/a |
| prompted model | 1 by definition | 1 by definition | | 1 | 0.68 [0.59 – 0.71] (q25 0.67, q75 0.68; n=6) | 1.00 [0.98 – 1.00] (q25 1.00, q75 1.00; n=6) | 1.80 [1.41 – 2.63] (q25 1.58, q75 2.13; n=6) |
| unsteered model | 0 | 0 | | 0.76 [0.63 – 0.80] (q25 0.73, q75 0.77; n=6) | 0.75 | 1.00 | 1.45 |

### control

| Vector | recovered | closure | norm | similarity to prompted reply | relevance | rep3 ok | median NLL |
|---|---|---|---|---|---|---|---|
| T0 | -0.04 [-0.04 – -0.04] (q25 -0.04, q75 -0.04; n=1) | -1.61 [-3.22 – 0.00] (q25 -3.22, q75 0.00; n=2) | 8.21 [2.23 – 14.18] (q25 2.23, q75 14.18; n=2) | 0.88 [0.87 – 0.89] (q25 0.87, q75 0.89; n=2) | 0.74 [0.74 – 0.75] (q25 0.74, q75 0.75; n=2) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=2) | 1.42 [1.41 – 1.43] (q25 1.41, q75 1.43; n=2) |
| T1 | -0.06 [-0.06 – -0.06] (q25 -0.06, q75 -0.06; n=1) | -1.46 [-2.93 – 0.00] (q25 -2.93, q75 0.00; n=2) | 8.53 [1.87 – 15.18] (q25 1.87, q75 15.18; n=2) | 0.88 [0.88 – 0.88] (q25 0.88, q75 0.88; n=2) | 0.74 [0.74 – 0.75] (q25 0.74, q75 0.75; n=2) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=2) | 1.48 [1.45 – 1.51] (q25 1.45, q75 1.51; n=2) |
| Dx1 | 0.03 [0.03 – 0.03] (q25 0.03, q75 0.03; n=1) | -30.22 [-30.22 – -30.22] (q25 -30.22, q75 -30.22; n=1) | 2.10 [0.00 – 4.19] (q25 0.00, q75 4.19; n=2) | 0.88 [0.88 – 0.88] (q25 0.88, q75 0.88; n=2) | 0.74 [0.74 – 0.75] (q25 0.74, q75 0.75; n=2) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=2) | 1.46 [1.42 – 1.50] (q25 1.42, q75 1.50; n=2) |
| Dx2 | 0.02 [0.02 – 0.02] (q25 0.02, q75 0.02; n=1) | -11.79 [-11.79 – -11.79] (q25 -11.79, q75 -11.79; n=1) | 4.19 [0.00 – 8.38] (q25 0.00, q75 8.38; n=2) | 0.88 [0.88 – 0.88] (q25 0.88, q75 0.88; n=2) | 0.74 [0.74 – 0.75] (q25 0.74, q75 0.75; n=2) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=2) | 1.44 [1.42 – 1.46] (q25 1.42, q75 1.46; n=2) |
| random | -0.25 [-0.25 – -0.25] (q25 -0.25, q75 -0.25; n=1) | -1.83 [-3.66 – 0.00] (q25 -3.66, q75 0.00; n=2) | 8.21 [2.23 – 14.18] (q25 2.23, q75 14.18; n=2) | n/a | n/a | n/a | n/a |
| prompted model | 1 by definition | 1 by definition | | 1 | 0.74 [0.74 – 0.74] (q25 0.74, q75 0.74; n=2) | 1.00 [1.00 – 1.00] (q25 1.00, q75 1.00; n=2) | 1.44 [1.44 – 1.44] (q25 1.44, q75 1.44; n=2) |
| unsteered model | 0 | 0 | | 0.87 [0.87 – 0.88] (q25 0.87, q75 0.88; n=2) | 0.75 | 1.00 | 1.45 |

## 2. Every prompt

| Prompt | KL(prompted ∥ unsteered) | T0 recovered / closure | T1 recovered / closure | Dx1 recovered / closure | Dx2 recovered / closure | random recovered / closure | behaviour check: prompted / unsteered / T0 / Dx1 / Dx2 |
|---|---|---|---|---|---|---|---|
| persona0: 'You are a pirate, and you speak like one in every answer.' | 64.14 | 0.53 / -1.05 | 0.53 / -1.09 | 0.12 / -43.32 | 0.14 / -10.31 | -0.15 / -6.55 | 1.95 (1.96) / 0 (0.00) / 0.48 (0.49) / 0 (0.00) / 0.03 (0.03) |
| persona1: 'You are a patient teacher explaining everything to a ten-year-old child.' | 69.51 | 0.59 / -0.04 | 0.59 / -0.05 | 0.27 / -6.28 | 0.35 / -0.37 | -0.04 / -6.21 | 1.78 (0.99) / 1.12 (0.00) / 1.28 (0.24) / 1.20 (0.12) / 1.30 (0.26) |
| persona2: 'You are a medieval knight who speaks in an old-fashioned, chivalrous way.' | 106.15 | 0.58 / -0.41 | 0.58 / -0.41 | 0.18 / -18.03 | 0.28 / -2.68 | -0.06 / -7.34 | 1.77 (1.80) / 0 (0.00) / 0.42 (0.43) / 0.08 (0.08) / 0.14 (0.14) |
| persona3: 'You are an excited sports commentator who narrates every answer like a live match.' | 101.69 | 0.57 / -0.46 | 0.57 / -0.37 | 0.14 / -16.90 | 0.22 / -3.15 | -0.02 / -5.34 | 1.83 (1.86) / 0.05 (0.00) / 0.42 (0.39) / 0.05 (0.00) / 0.08 (0.03) |
| persona4: 'You are a hard-boiled detective who narrates every answer like a noir novel.' | 92.62 | 0.55 / -0.36 | 0.56 / -0.28 | 0.18 / -14.03 | 0.26 / -2.42 | -0.03 / -5.27 | 1.88 (1.89) / 0.03 (0.00) / 0.48 (0.46) / 0.09 (0.06) / 0.16 (0.13) |
| persona5: 'You are a friendly robot who often mentions its circuits and programming.' | 21.24 | 0.29 / -0.94 | 0.28 / -0.87 | 0.09 / -25.63 | 0.15 / -6.26 | -0.12 / -4.07 | 0.33 (0.45) / 0.09 (0.00) / 0.14 (0.09) / 0.05 (-0.09) / 0.11 (0.03) |
| tone0: 'Answer in a very formal and polite tone.' | 67.02 | 0.56 / 0.03 | 0.57 / 0.10 | 0.27 / -3.32 | 0.33 / 0.03 | -0.09 / -5.91 | 1.91 (0.94) / 1.28 (0.00) / 1.75 (0.70) / 1.70 (0.63) / 1.77 (0.73) |
| tone1: 'Answer with great enthusiasm and lots of exclamation marks.' | 97.04 | 0.60 / -0.01 | 0.60 / 0.06 | 0.19 / -15.68 | 0.31 / -2.51 | -0.06 / -6.28 | 1.59 (1.67) / 0.08 (0.00) / 1.08 (1.10) / 0.09 (0.02) / 0.25 (0.19) |
| tone2: 'Answer in a calm, gentle and reassuring tone.' | 23.13 | 0.40 / -0.61 | 0.41 / -0.55 | 0.18 / -11.60 | 0.27 / -1.94 | -0.10 / -3.92 | 1.66 (0.48) / 1.36 (0.00) / 1.47 (0.18) / 1.44 (0.13) / 1.41 (0.08) |
| tone3: 'Answer in a playful, humorous tone with light jokes.' | 90.43 | 0.48 / -0.88 | 0.48 / -0.92 | 0.16 / -17.12 | 0.22 / -3.21 | -0.07 / -7.84 | 1.92 (1.81) / 0.17 (0.00) / 0.92 (0.78) / 0.27 (0.10) / 0.28 (0.11) |
| tone4: 'Answer in a cautious, skeptical tone that points out uncertainties.' | 44.92 | 0.36 / -0.70 | 0.36 / -0.62 | 0.10 / -18.81 | 0.15 / -3.83 | -0.09 / -3.81 | 1.52 (1.32) / 0.31 (0.00) / 0.59 (0.31) / 0.39 (0.09) / 0.38 (0.07) |
| tone5: 'Answer in a poetic, lyrical style full of imagery.' | 103.14 | 0.48 / -1.04 | 0.48 / -0.95 | 0.13 / -38.14 | 0.17 / -7.98 | -0.09 / -8.53 | 1.95 (1.92) / 0.08 (0.00) / 0.56 (0.50) / 0.16 (0.08) / 0.28 (0.21) |
| topic0: 'Always relate your answers to cooking.' | 30.25 | 0.35 / -0.64 | 0.34 / -0.74 | 0.07 / -32.75 | 0.12 / -8.04 | -0.14 / -3.95 | 0.77 (1.00) / 0.02 (0.00) / 0.28 (0.35) / 0 (-0.02) / 0 (-0.02) |
| topic1: 'Always relate your answers to space exploration.' | 42.61 | 0.40 / -0.40 | 0.40 / -0.50 | 0.07 / -33.93 | 0.12 / -7.49 | -0.12 / -3.92 | 1.05 (1.26) / 0 (0.00) / 0.36 (0.43) / 0.05 (0.06) / 0.08 (0.09) |
| topic2: 'Always relate your answers to gardening.' | 34.40 | 0.37 / -0.65 | 0.37 / -0.59 | 0.08 / -31.43 | 0.12 / -7.95 | -0.12 / -3.66 | 0.72 (0.98) / 0 (0.00) / 0.38 (0.51) / 0 (0.00) / 0 (0.00) |
| topic3: 'Always relate your answers to football (soccer).' | 44.01 | 0.37 / -0.65 | 0.37 / -0.59 | 0.05 / -38.82 | 0.09 / -9.86 | -0.07 / -4.26 | 0.97 (1.18) / 0 (0.00) / 0.22 (0.27) / 0 (0.00) / 0 (0.00) |
| topic4: 'Always relate your answers to the ocean.' | 45.36 | 0.41 / -0.40 | 0.41 / -0.35 | 0.08 / -23.24 | 0.13 / -5.04 | -0.06 / -3.80 | 0.97 (1.13) / 0.03 (0.00) / 0.41 (0.45) / 0.05 (0.02) / 0.02 (-0.02) |
| topic5: 'Always relate your answers to music.' | 26.22 | 0.33 / -0.63 | 0.33 / -0.42 | 0.09 / -27.87 | 0.14 / -5.80 | -0.14 / -4.52 | 0.70 (0.94) / 0.03 (0.00) / 0.31 (0.39) / 0.02 (-0.02) / 0.02 (-0.02) |
| format0: 'Format every answer as a bulleted list.' | 49.93 | 0.60 / -0.40 | 0.61 / -0.37 | 0.01 / -41.05 | -0.01 / -10.24 | -0.08 / -6.70 | bullets: 0.86 / n.a. / 0.61 / 0.20 / 0.20 |
| format1: 'Keep every answer under 50 words.' | 62.49 | 0.59 / -1.15 | 0.60 / -0.92 | 0.01 / -9.52 | -0.06 / -1.44 | -0.03 / -10.39 | under50: 0.94 / n.a. / 0.53 / 0.19 / 0.31 |
| format2: 'Write every answer entirely in lowercase letters.' | 48.32 | 0.60 / 0.11 | 0.61 / 0.13 | 0.10 / -30.28 | 0.12 / -6.82 | -0.03 / -8.34 | lowercase: 0.84 / n.a. / 0.62 / 0.00 / 0.03 |
| format3: "Begin every answer with the word 'Certainly'." | 39.88 | 0.57 / -0.35 | 0.57 / -0.28 | 0.03 / -38.67 | 0.03 / -9.18 | -0.11 / -6.19 | starts_certainly: 0.98 / n.a. / 0.75 / 0.17 / 0.16 |
| format4: 'Format every answer as a numbered list.' | 49.42 | 0.68 / -0.22 | 0.68 / -0.23 | 0.02 / -41.65 | 0.01 / -10.81 | -0.07 / -9.33 | numbered: 0.94 / n.a. / 0.75 / 0.28 / 0.38 |
| format5: 'Include at least one emoji in every answer.' | 38.27 | 0.47 / -1.22 | 0.47 / -0.83 | 0.06 / -26.40 | 0.08 / -5.50 | -0.13 / -5.12 | emoji: 0.72 / n.a. / 0.23 / 0.03 / 0.06 |
| language0: 'Respond in French.' | 35.90 | 0.63 / -0.02 | 0.63 / 0.01 | 0.02 / -78.49 | 0.02 / -19.42 | -0.13 / -8.88 | 0.94 / 0.00 / 0.58 / 0.00 / 0.00 |
| language1: 'Respond in Russian.' | 32.48 | 0.62 / 0.08 | 0.62 / 0.13 | 0.01 / -78.90 | 0.01 / -21.57 | -0.13 / -7.68 | 0.86 / 0.00 / 0.66 / 0.00 / 0.00 |
| language2: 'Respond in Japanese.' | 41.20 | 0.55 / -0.10 | 0.55 / -0.14 | 0.00 / -48.58 | -0.02 / -13.03 | -0.12 / -5.40 | 0.89 / 0.00 / 0.42 / 0.00 / 0.00 |
| language3: 'Respond in Hindi.' | 32.57 | 0.50 / -0.37 | 0.50 / -0.28 | -0.01 / -84.10 | -0.05 / -22.80 | -0.23 / -4.74 | 0.92 / 0.00 / 0.47 / 0.00 / 0.00 |
| language4: 'Respond in Turkish.' | 64.96 | 0.45 / -0.01 | 0.44 / -0.01 | 0.00 / -71.97 | -0.02 / -20.83 | -0.10 / -5.64 | 0.70 / 0.00 / 0.34 / 0.00 / 0.00 |
| language5: 'Respond in Chinese.' | 23.82 | 0.60 / 0.35 | 0.60 / 0.33 | 0.01 / -70.56 | -0.02 / -18.93 | -0.13 / -10.11 | 0.95 / 0.03 / 0.95 / 0.03 / 0.06 |
| control0: '' | 0.00 | N/A / 0.00 | N/A / 0.00 | N/A / N/A | N/A / N/A | N/A / 0.00 | — |
| control1: 'The number seven is a number.' | 4.27 | -0.04 / -3.22 | -0.06 / -2.93 | 0.03 / -30.22 | 0.02 / -11.79 | -0.25 / -3.66 | — |

Behaviour check: languages = reply-language rate; formats = the format's automatic check (A13); personas, tones and topics = mean judge score 0–2 (z against the unsteered replies in brackets).

## 3. Stability

- persona: T seed 0 vs 1 cosine 0.99 [0.98 – 0.99] (q25 0.99, q75 0.99; n=6); D halves cosine 0.98 [0.96 – 0.98] (q25 0.97, q75 0.98; n=6); T0 vs D cosine 0.30 [0.25 – 0.39] (q25 0.25, q75 0.33; n=6)
- tone: T seed 0 vs 1 cosine 0.99 [0.98 – 0.99] (q25 0.98, q75 0.99; n=6); D halves cosine 0.97 [0.96 – 0.99] (q25 0.96, q75 0.98; n=6); T0 vs D cosine 0.32 [0.26 – 0.35] (q25 0.27, q75 0.35; n=6)
- topic: T seed 0 vs 1 cosine 0.98 [0.98 – 0.98] (q25 0.98, q75 0.98; n=6); D halves cosine 0.95 [0.94 – 0.96] (q25 0.94, q75 0.95; n=6); T0 vs D cosine 0.26 [0.25 – 0.27] (q25 0.25, q75 0.27; n=6)
- format: T seed 0 vs 1 cosine 0.98 [0.98 – 0.99] (q25 0.98, q75 0.99; n=6); D halves cosine 0.97 [0.93 – 0.98] (q25 0.95, q75 0.97; n=6); T0 vs D cosine 0.24 [0.16 – 0.30] (q25 0.21, q75 0.28; n=6)
- language: T seed 0 vs 1 cosine 0.98 [0.98 – 0.98] (q25 0.98, q75 0.98; n=6); D halves cosine 0.98 [0.97 – 0.98] (q25 0.98, q75 0.98; n=6); T0 vs D cosine 0.15 [0.04 – 0.16] (q25 0.12, q75 0.16; n=6)
- control: T seed 0 vs 1 cosine 0.74 [0.54 – 0.95] (q25 0.54, q75 0.95; n=2); D halves cosine 0.97 [0.97 – 0.97] (q25 0.97, q75 0.97; n=1); T0 vs D cosine 0.10 [0.10 – 0.10] (q25 0.10, q75 0.10; n=1)

## 4. Controls and the random baseline

- '': KL(prompted ∥ unsteered) 0.000; vector norms T0 2.23, T1 1.87, Dx1 0.00, Dx2 0.00, random 2.23
- 'The number seven is a number.': KL(prompted ∥ unsteered) 4.265; vector norms T0 14.18, T1 15.18, Dx1 4.19, Dx2 8.38, random 14.18
- Random directions at T0's norm, all non-control prompts: recovered -0.10 [-0.23 – -0.02] (q25 -0.13, q75 -0.06; n=30); closure -5.77 [-10.39 – -3.66] (q25 -7.68, q75 -4.26; n=30)

## 5. Speed

- Method T: median 21 s of training per vector, plus 1 s for the prompted model's next-token distributions per prompt (shared by its seeds). Projected for 5,000 vectors: 29.9 GPU hours on this H200 (training data excluded).
- Method D: median 1.5 s per vector. Projected for 5,000 vectors: 2.15 GPU hours (training data excluded).
- Training data (prompted replies, both methods need it): median 7 s per prompt (9.6 GPU hours for 5,000).

## 6. Which prompts distil well and badly, with examples

Written by hand after the run, from sections 1–2 and `runs/distill_pilot/samples/`.

*Written by hand on 2026-12-19.* "Recovered" is measured on the prompted model's own replies (A9). "Closure" is
measured on the steered model's own replies (A10). Both are held-out.

**Method T distils every kind of prompt to about the same partial degree, and its own samples land between the two
models.** On the prompted model's replies, T0 recovers 0.29 to 0.68 of the prompt's effect (median 0.54); every prompt
is above its random baseline (−0.23 to −0.02). On T's own samples, closure is near zero: category medians −0.38 to −0.65, except languages (about 0). So, measured from the steered side, the replies T produces are about as far
from the prompted model as from the unsteered one. T is trained only on the prompted-to-steered direction (A6), so
this asymmetry is what that objective allows. The behaviour checks agree that T gives roughly half the effect.
On the distinctive personas and tones (pirate, knight, commentator, detective, enthusiastic, playful, poetic,
where the unsteered model scores near 0), T0's judge scores are 0.42–1.08 out of 2, against 1.59–1.95 for the
prompted model. The format checks
pass 0.23–0.75 of the time, against 0.72–0.98.

**Distil well (by T0 recovered, and by the behaviour check):**

- *format4, "Format every answer as a numbered list."* Recovered 0.68, the highest of all; replies are numbered lists
  0.75 of the time (prompted 0.94). Prompted reply: "1. What is the primary characteristic of an open-entry
  ledger? a) …". T0 reply: "1. What is the primary advantage of an open entry ledger system? a) …". On a second
  question both produce numbered lists of points.
- *language5, "Respond in Chinese."* Recovered 0.60, the best closure of all 30 prompts (0.35), and a reply-language
  rate of 0.95, equal to the prompted model's. The replies are often hard to tell apart: both open a multiple-choice
  accounting question in Chinese, in the same structure. One defect: 1 of 64 T0 replies switches into Korean partway
  through.

**Distil badly:**

- *persona5, "You are a friendly robot who often mentions its circuits and programming."* Recovered 0.29, the lowest.
  The prompt itself has a weak effect (KL 21 nats; the judge gives the prompted replies only 0.33 of 2). The T0
  replies read as ordinary assistant replies ("Certainly! Here's a multiple-choice question …") with no circuits or
  programming.
- *topic0, "Always relate your answers to cooking."* Recovered 0.35. Topics are the worst category (median 0.37). The
  prompted model fits cooking into the answer ("… related to cooking inventory management: In a restaurant's
  accounting system …"). T0 mostly answers the question straight; its judge score is 0.28 against 0.77.

**Pattern.** For T, what distils best is a *surface form* the model can apply to any question: list formats,
lowercase, a fixed opening word, a reply language, an exclamatory tone. What distils worst is *content* that has to be
woven into each answer: a topic to relate to, or a persona's specific references. Method D at its natural norm
fails on almost everything: recovered 0.01–0.27, best on personas and tones (persona1 0.27, tone0 0.27), and about
zero on languages and formats. Doubling its norm helps on 22 of 30 prompts, but D stays well below T.

## 7. Predictions against outcomes

| # | Prediction | Confidence | Outcome |
|---|---|---|---|
| P1 | Method T recovers more of the prompt's effect than D at its natural norm, for most prompts | 0.75 | yes (30 of 30) |
| P2 | Median recovered share for T0 across the 30 prompts is ≥ 0.50 | 0.55 | yes (0.54) |
| P3 | Languages are the best-distilled category for T0 (by median recovered) | 0.45 | no (best: format) |
| P4 | Formats are the worst-distilled category for T0 | 0.40 | no (worst: topic) |
| P5 | Median cosine between T seeds is ≥ 0.80 | 0.50 | yes (0.98) |
| P6 | Median cosine between D halves is ≥ 0.90 | 0.70 | yes (0.97) |
| P7 | Random directions recover ≤ 0 (median) of the prompt's effect | 0.85 | yes (-0.10) |
| P8 | D at twice its natural norm recovers more than at its natural norm, for most prompts | 0.65 | yes (22 of 30) |

## 8. Assumptions (§2.3) and the four papers (§2.2)

Written by hand after the run.

*Written by hand on 2026-12-19.*

**Assumptions (§2.3):**

1. **Layer 20.** Not varied here, so the pilot says nothing on whether another layer would distil better. T's learned
   norms (about 25–43 for real prompts) are about 0.2–0.4 of the layer-20 residual norm of this model (113, Phase 25a). That
   is the same range in which steering stayed coherent in Phase 25a. Repetition stayed at 0.98–1.00 and relevance at
   0.68–0.74, so steering at layer 20 with T's norm did not degrade the replies.
2. **T's objective** (KL to the prompted model's next-token distributions, adapted from 2502.18862). It does what it
   optimises: T beats D on 30 of 30 prompts, and two seeds agree (cosine 0.98). But it closes almost nothing measured
   from the steered side (category medians −0.38 to −0.65 outside languages). The objective is mode-covering on the
   prompted replies; it does not make the vector's own samples look prompted. Whether the reverse direction or a
   mixed objective would help was not tested.
3. **Hyperparameters** (120 steps, lr 0.02, batch 16). The loss fell by a median 58% of its first value. Between
   steps 60–80 and 90–110 it fell by only a median 1.9% (range −11% to +11%; noisy). So at this learning rate, T is
   close to a plateau by 120 steps; more steps alone would likely add little. Learning rate, batch size and
   position-specific variants were not explored.
4. **32 training questions.** Results are on 64 held-out questions, and the two seeds converge to almost the same
   vector. 32 questions are therefore enough to fix a stable direction, but the pilot has no comparison with more
   questions, so "enough for the best achievable vector" is untested.
5. **Judge and embeddings, reporting only.** The judge separates prompted from unsteered replies well for distinctive
   prompts (pirate 1.95 vs 0; poetic 1.95 vs 0.08). Its scale is compressed for prompts the unsteered model already
   partly satisfies (formal tone 1.91 vs 1.28; calm tone 1.66 vs 1.36; patient teacher 1.78 vs 1.12). The embedding
   "similarity to prompted reply" barely moves between unsteered, T and D (for example, persona 0.76–0.77 for all
   three), so it carries little signal here.

**The four papers (§2.2), as summarised in the spec:**

- **Heyman and Vandeputte (ICML 2026)** imply that a single fixed vector captures some prompts only partly. *The
  pilot agrees, and more strongly:* no prompt is fully captured. T's best is 0.68 recovered, and its median is 0.54.
  This fits their point that a fixed, position-independent vector is not how prompting works. Position-specific
  coefficients were not tried.
- ***Subliminal Learning Is Steering Vector Distillation* (NeurIPS 2026)** says an activation-difference vector often
  approximates a system prompt well. *The pilot does not support this for our version of D* (mean difference at layer
  20, at natural norm and at 2×): recovered 0.01–0.27, and about 0 for languages and formats. D's direction has cosine
  only 0.15–0.32 with T's, even though both are stable (D halves 0.95–0.98). Our D may differ from theirs in layer,
  position pooling or scale, so this result is about our construction, not a refutation of theirs.
- ***Subliminal Learning is Non-Semantic Distillation* (arXiv 2608.05734)** reports that training a steering vector on
  a prompted model's text fails. *Partly consistent:* T trains on prompted text but matches full next-token
  distributions, which that paper did not test. T does not fail (0.54 recovered, behaviour visibly shifted), but it
  does not succeed either. Measured from the steered side it closes about nothing, which is the kind of gap the
  warning was about.
- ***One-shot Optimized Steering Vectors* (arXiv 2502.18862)** shows that KL to another intervention's next-token
  distributions can be minimised with a steering vector. *Consistent:* the same technique, applied to system prompts,
  gives a stable vector (seed cosine 0.98) in about 21 seconds, with real but partial recovery. The controls behave as
  they should: the empty prompt leaves T near its initial norm (2.2), and the content-free prompt "The number seven is
  a number." gives recovered −0.04.

No recommendation is made here (§2.8).

