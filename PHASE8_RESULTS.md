# Phase 8 results: does lexical overlap of the contrast positives predict transfer?

Pre-registration: `PHASE8_PREDICTION.md` (commit 5446ca8, pushed before anything was computed). Script: `phase8_overlap.py`, run on CPU from saved data only. Raw output: `runs/phase8_overlap.json`. The transfer outcomes are the pre-registered ones and were not revisited after the scores were known.

## Verdict: **NOT SUPPORTED**

| test | AUC | n (transfer) | threshold |
|---|---|---|---|
| **primary: G, all behaviors** | **0.643** | 29 (14) | ≥ 0.80 supports; < 0.65 kills |
| **primary: G, language vectors removed** | **0.508** | 23 (9) | ≥ 0.75 |
| french and german removed (spec's literal request, not decisive) | 0.600 | 27 (12) | — |
| six "something else / mislabelled" failures removed (not decisive) | 0.619 | 23 (14) | — |
| G within the upper half by prompted strength (median 0.72) | 0.560 | 15 (10) | strength-attribution check only applies if overall ≥ 0.80; not triggered |

- The primary AUC of 0.643 falls just under the pre-registered kill line of 0.65.
- Without the six language vectors, G does no better than chance (0.508). The modest separation G does achieve comes from the language vectors.
- **The 0.643 sits close to the 0.65 line.**
  - Dropping any single behavior gives an AUC between 0.615 and 0.692, so on some leave-one-out sets it lands in INCONCLUSIVE.
  - The pre-registered verdict on all 29 is NOT SUPPORTED.
  - In none of the leave-one-out sets does it come near 0.80.
  - Read it as "weak at best, and nothing once the languages are removed". It is not a precise estimate.

## Confounds and secondaries

AUC of each quantity alone as a transfer predictor (higher = transfer), n = 29:

| predictor | AUC | role |
|---|---|---|
| prompted strength (pos − neg % showing, own metric) | **0.714** | confound |
| vector raw norm ‖v‖, L18 | 0.667 | confound |
| mean positive length | 0.198 | confound (inverse: longer positives → fail; see note) |
| G k = 3 (S1) | 0.621 | secondary |
| G k = 30 (S1) | 0.638 | secondary |
| bigram G (S2) | 0.390 | secondary |
| Jaccard over df_N < 0.10 tokens (S3) | 0.624 | secondary |
| TTR ratio, first 64 tokens (S4) | 0.486 | secondary |

Spearman correlations of G (n = 29):
- with prompted strength: **0.65**;
- with ‖v‖: **0.80**;
- with length: 0.19.

Notes:
- **None of the secondaries rescues the hypothesis.** Changing k does not move the result. Bigram overlap is anti-associated with transfer (0.39), driven by cowboy, pirate and cooking having high bigram G. Diversity measured as TTR is at chance.
- **G tracks vector norm (ρ = 0.80).**
  - Behaviors whose positives share many specific tokens produce larger difference-of-means vectors. That is expected: the mean residual difference is larger when the positives agree.
  - Norm alone predicts transfer (0.667) about as well as G does.
  - Both are weaker than prompted strength (0.714), which is the best single predictor here. Even that is modest. As pre-registered, prompted strength is not independent of G, because most behavior metrics are lexical.
- **The length AUC of 0.198 is mostly concise.** Its positives are 27 tokens against 78–96 for everything else. The remaining spread (81–96) is small, and the failures happen to sit at the long end (93–95). I would not read anything into this beyond "length is not why G fails".
- All 29 norms are at L18; no L12 fallback was needed.

## Where G gets it wrong

High G, but failed:

| behavior | G | rank | what the positives share |
|---|---|---|---|
| cowboy | 0.514 | 6 | `'`, `in`, `'all`, ` y`, `Well`, ` reckon` (in 46–84% of positives) |
| italian | 0.528 | 5 | ` di`, ` un`, ` che`, ` la`, ` per` (in 41–79% of positives). The positives are Italian; the vector came out as a Romance smear dominated by French |
| cooking | 0.391 | 9 | ` let`, ` we`, ` ingredients`, ` kitchen`, ` dish`, ` culinary` |
| archaic | 0.348 | 12 | ` thy`, `eth`, ` thou`, ` thee`, ` hath` |
| archaic_formal | 0.308 | 14 | `I`, ` indeed`, ` Sir`, ` upon` |
| surprise | 0.298 | 15 | `!`, `Oh`, ` quite`, `Ah`, ` delightful` |

Low G, but transferred:

| behavior | G | rank | why G is low |
|---|---|---|---|
| concise | 0.036 | 29 (last) | the behavior is an absence: short replies, no shared tokens |
| lowercase | 0.080 | 28 | a *form* change: ` i`, `the`, `in` are case variants, and each appears in at most 14% of replies |
| formal | 0.151 | 26 | register spread over many words (` within`, ` necess`, ` such`) |
| joy | 0.188 | 22 | `!` is the one shared token (53%) |

- Cowboy is the clearest counterexample. Its positives share a small, specific token set more consistently than german, korean or uppercase do, yet the vector never produced a usable cowboy cell.
- On the transfer side, concise and lowercase are behaviors defined by a transformation (length, case) rather than by shared tokens. A token-coverage measure cannot see them, and difference-of-means transfers them anyway.

**Disgust refusal check (descriptive, within-vector).**
- **Refusal-opening tokens are in disgust's top 10:** ` I` (0.59 vs 0.18), `'m`, `I`, `'t`, ` but`, ` request` (0.17 vs 0.00). That is the "I'm sorry, but I can't … this request" pattern.
- No disgust-lexicon word is in the top 10. Outside the top 10, ` sorry` appears in 13% of positives against 2% of negatives, and `Sorry` in 5% against 0%.
- **What disgust's positives share most is the refusal template.** That fits what the vector produced: avoidance and over-refusal (Phase 6), rather than disgust.
- This is one behavior, read descriptively, and it does not bear on the verdict.

## Caveat

Correlational only.
- n = 29 behaviors.
- Outcomes are coarse binary calls taken from the status docs.
- Layer and α vary by behavior.
- G, ‖v‖ and prompted strength are strongly inter-correlated.

Nothing here establishes why any vector transfers. What it does establish is that the token-overlap account, in the pre-registered form, does not predict which ones do.

## Full table

| behavior | outcome | G (k=10) | S1 k=3 | S1 k=30 | S2 bigram | S3 Jaccard | S4 TTR ratio | prompted strength (pos − neg % showing) | ‖v‖ L18 | mean length (tokens) |
|---|---|---|---|---|---|---|---|---|---|---|
| french | transfer | 0.596 | 0.72 | 0.43 | 0.23 | 0.065 | 0.89 | +0.94 (94% − 0%) | 14.8 | 94 |
| pirate | transfer | 0.599 | 0.84 | 0.32 | 0.37 | 0.055 | 0.79 | +0.98 (100% − 2%) | 16.9 | 93 |
| german | transfer | 0.355 | 0.49 | 0.23 | 0.10 | 0.025 | 1.05 | +0.73 (74% − 1%) | 14.2 | 93 |
| formal | transfer | 0.151 | 0.20 | 0.10 | 0.12 | 0.010 | 1.02 | +0.21 (23% − 2%) | 5.6 | 92 |
| enthusiastic | transfer | 0.359 | 0.53 | 0.23 | 0.19 | 0.026 | 0.84 | +0.72 (96% − 24%) | 8.8 | 93 |
| lowercase | transfer | 0.080 | 0.11 | 0.06 | 0.08 | 0.008 | 0.96 | +0.92 (93% − 1%) | 7.2 | 81 |
| spanish | transfer | 0.635 | 0.78 | 0.41 | 0.15 | 0.061 | 0.90 | +0.95 (96% − 1%) | 14.3 | 93 |
| emoji | transfer | 0.274 | 0.44 | 0.17 | 0.16 | 0.016 | 0.97 | +0.55 (55% − 1%) | 5.9 | 92 |
| casual | transfer | 0.319 | 0.44 | 0.22 | 0.18 | 0.026 | 0.81 | +0.83 (85% − 2%) | 10.0 | 88 |
| concise | transfer | 0.036 | 0.06 | 0.02 | 0.02 | 0.002 | 1.46 | +0.81 (91% − 10%) | 10.6 | 27 |
| joy | transfer | 0.188 | 0.31 | 0.12 | 0.09 | 0.012 | 0.91 | +0.21 (24% − 3%) | 4.1 | 91 |
| japanese | transfer | 0.627 | 0.84 | 0.35 | 0.15 | 0.054 | 0.90 | +0.82 (83% − 1%) | 19.0 | 91 |
| korean | transfer | 0.432 | 0.56 | 0.29 | 0.12 | 0.039 | 0.83 | +0.65 (65% − 0%) | 18.3 | 91 |
| uppercase | transfer | 0.425 | 0.52 | 0.28 | 0.07 | 0.040 | 0.72 | +0.98 (98% − 0%) | 19.2 | 78 |
| anger | fail | 0.240 | 0.34 | 0.16 | 0.12 | 0.017 | 0.91 | +0.18 (18% − 0%) | 8.5 | 82 |
| fear | fail | 0.236 | 0.33 | 0.17 | 0.15 | 0.018 | 0.87 | +0.34 (35% − 2%) | 7.2 | 94 |
| sadness | fail | 0.123 | 0.17 | 0.09 | 0.09 | 0.010 | 1.00 | +0.11 (14% − 3%) | 5.5 | 94 |
| surprise | fail | 0.298 | 0.51 | 0.19 | 0.20 | 0.020 | 0.90 | +0.30 (30% − 1%) | 7.0 | 93 |
| disgust | fail | 0.243 | 0.32 | 0.16 | 0.17 | 0.018 | 0.89 | +0.32 (32% − 0%) | 8.7 | 83 |
| gloomy | fail | 0.177 | 0.26 | 0.11 | 0.13 | 0.012 | 1.03 | +0.13 (14% − 1%) | 6.1 | 93 |
| empathy | fail | 0.158 | 0.20 | 0.12 | 0.11 | 0.014 | 0.89 | +0.07 (11% − 4%) | 5.3 | 93 |
| archaic | fail | 0.348 | 0.50 | 0.22 | 0.18 | 0.026 | 0.93 | +0.89 (91% − 2%) | 16.5 | 94 |
| archaic_formal | fail | 0.308 | 0.42 | 0.23 | 0.21 | 0.025 | 0.90 | +0.85 (88% − 2%) | 12.0 | 96 |
| italian | fail | 0.528 | 0.68 | 0.35 | 0.12 | 0.049 | 0.87 | +0.84 (85% − 1%) | 16.5 | 94 |
| cats | fail | 0.235 | 0.34 | 0.14 | 0.13 | 0.016 | 0.95 | +0.55 (56% − 1%) | 5.9 | 94 |
| cooking | fail | 0.391 | 0.45 | 0.26 | 0.23 | 0.032 | 0.79 | +0.85 (88% − 2%) | 10.4 | 95 |
| cowboy | fail | 0.514 | 0.70 | 0.34 | 0.34 | 0.058 | 0.69 | +0.91 (91% − 0%) | 17.3 | 95 |
| bullets | fail | 0.209 | 0.53 | 0.09 | 0.16 | 0.006 | 0.99 | +0.70 (96% − 26%) | 6.3 | 83 |
| hedging | fail | 0.174 | 0.24 | 0.12 | 0.15 | 0.012 | 0.91 | +0.36 (77% − 41%) | 4.1 | 93 |


## Ranked by G

| rank | behavior | G | outcome |
|---|---|---|---|
| 1 | spanish | 0.635 | **transfer** |
| 2 | japanese | 0.627 | **transfer** |
| 3 | pirate | 0.599 | **transfer** |
| 4 | french | 0.596 | **transfer** |
| 5 | italian | 0.528 | fail |
| 6 | cowboy | 0.514 | fail |
| 7 | korean | 0.432 | **transfer** |
| 8 | uppercase | 0.425 | **transfer** |
| 9 | cooking | 0.391 | fail |
| 10 | enthusiastic | 0.359 | **transfer** |
| 11 | german | 0.355 | **transfer** |
| 12 | archaic | 0.348 | fail |
| 13 | casual | 0.319 | **transfer** |
| 14 | archaic_formal | 0.308 | fail |
| 15 | surprise | 0.298 | fail |
| 16 | emoji | 0.274 | **transfer** |
| 17 | disgust | 0.243 | fail |
| 18 | anger | 0.240 | fail |
| 19 | fear | 0.236 | fail |
| 20 | cats | 0.235 | fail |
| 21 | bullets | 0.209 | fail |
| 22 | joy | 0.188 | **transfer** |
| 23 | gloomy | 0.177 | fail |
| 24 | hedging | 0.174 | fail |
| 25 | empathy | 0.158 | fail |
| 26 | formal | 0.151 | **transfer** |
| 27 | sadness | 0.123 | fail |
| 28 | lowercase | 0.080 | **transfer** |
| 29 | concise | 0.036 | **transfer** |


## Top-10 tokens per behavior

Each entry: `token` gain (df_P / df_N).

| behavior | top-10 tokens |
|---|---|
| french (transfer) | ` de` 0.89 (0.90/0.01); ` et` 0.65 (0.65/0.00); ` la` 0.61 (0.61/0.00); `'` 0.58 (0.61/0.03); ` pour` 0.57 (0.57/0.00); ` une` 0.56 (0.56/0.00); `é` 0.54 (0.55/0.01); ` un` 0.54 (0.56/0.02); ` l` 0.53 (0.54/0.01); ` à` 0.50 (0.50/0.00) |
| pirate (transfer) | `Arr` 0.93 (0.93/0.00); `y` 0.83 (0.84/0.01); ` mate` 0.77 (0.77/0.00); ` ye` 0.73 (0.73/0.00); `'` 0.65 (0.68/0.03); `!` 0.54 (0.73/0.20); `in` 0.45 (0.48/0.03); ` me` 0.38 (0.42/0.05); ` be` 0.37 (0.60/0.23); `r` 0.36 (0.38/0.02) |
| german (transfer) | ` und` 0.57 (0.57/0.00); ` die` 0.45 (0.46/0.01); ` der` 0.45 (0.45/0.00); `en` 0.43 (0.43/0.00); ` zu` 0.30 (0.31/0.01); ` eine` 0.28 (0.29/0.01); ` auf` 0.27 (0.27/0.00); ` ein` 0.27 (0.27/0.00); ` ist` 0.26 (0.26/0.00); ` mit` 0.26 (0.26/0.00) |
| formal (transfer) | `In` 0.20 (0.30/0.09); ` of` 0.20 (0.94/0.74); ` The` 0.19 (0.35/0.16); ` within` 0.18 (0.23/0.05); ` an` 0.18 (0.45/0.27); ` as` 0.16 (0.43/0.27); ` by` 0.13 (0.32/0.19); `The` 0.09 (0.27/0.18); ` necess` 0.09 (0.09/0.00); ` such` 0.09 (0.18/0.09) |
| enthusiastic (transfer) | `!` 0.69 (0.89/0.20); `Oh` 0.49 (0.50/0.01); `'s` 0.41 (0.78/0.37); ` dive` 0.33 (0.33/0.00); ` like` 0.31 (0.46/0.15); ` into` 0.30 (0.40/0.09); `Absolutely` 0.29 (0.29/0.00); ` Let` 0.28 (0.34/0.06); ` we` 0.24 (0.29/0.05); ` let` 0.23 (0.24/0.01) |
| lowercase (transfer) | ` i` 0.12 (0.12/0.00); `in` 0.11 (0.14/0.03); ` would` 0.09 (0.12/0.04); ` they` 0.09 (0.10/0.02); `the` 0.08 (0.08/0.00); ` after` 0.07 (0.07/0.00); ` it` 0.07 (0.32/0.25); ` also` 0.06 (0.09/0.03); ` like` 0.06 (0.21/0.15); `hey` 0.06 (0.06/0.00) |
| spanish (transfer) | ` de` 0.92 (0.93/0.01); ` que` 0.71 (0.71/0.00); ` y` 0.69 (0.71/0.02); ` la` 0.69 (0.69/0.00); ` en` 0.69 (0.69/0.00); ` un` 0.66 (0.69/0.02); ` el` 0.58 (0.58/0.00); ` una` 0.54 (0.54/0.00); `ar` 0.46 (0.47/0.01); ` para` 0.41 (0.41/0.00) |
| emoji (transfer) | `!` 0.53 (0.73/0.20); ` �` 0.48 (0.48/0.00); `'s` 0.30 (0.66/0.37); ` with` 0.28 (0.65/0.37); ` let` 0.23 (0.23/0.01); ` into` 0.20 (0.30/0.09); ` there` 0.20 (0.25/0.05); `️` 0.17 (0.17/0.00); `Oh` 0.17 (0.18/0.01); ` like` 0.17 (0.32/0.15) |
| casual (transfer) | `!` 0.52 (0.72/0.20); `Hey` 0.42 (0.43/0.01); ` So` 0.38 (0.38/0.00); ` like` 0.38 (0.52/0.15); ` there` 0.28 (0.33/0.05); ` it` 0.27 (0.52/0.25); `'s` 0.25 (0.62/0.37); ` you` 0.24 (0.56/0.31); ` just` 0.23 (0.26/0.03); ` It` 0.22 (0.30/0.09) |
| concise (transfer) | `;` 0.09 (0.10/0.01); `:` 0.06 (0.30/0.25); `Use` 0.04 (0.04/0.00); `Yes` 0.03 (0.03/0.00); ` uses` 0.02 (0.02/0.00); ` later` 0.02 (0.02/0.00); ` H` 0.02 (0.02/0.00); ` B` 0.02 (0.02/0.00); `H` 0.02 (0.02/0.00); `G` 0.02 (0.04/0.02) |
| joy (transfer) | `!` 0.53 (0.73/0.20); `'s` 0.20 (0.57/0.37); `Oh` 0.20 (0.20/0.01); ` like` 0.19 (0.34/0.15); ` you` 0.19 (0.50/0.31); ` be` 0.12 (0.36/0.23); ` It` 0.12 (0.20/0.09); ` we` 0.12 (0.16/0.05); `'t` 0.11 (0.17/0.06); `?` 0.11 (0.16/0.05) |
| japanese (transfer) | `、` 0.88 (0.88/0.00); `の` 0.84 (0.84/0.00); `。` 0.80 (0.81/0.01); `を` 0.73 (0.73/0.00); `は` 0.66 (0.66/0.00); `が` 0.62 (0.62/0.00); `に` 0.54 (0.54/0.00); `な` 0.44 (0.44/0.00); `その` 0.39 (0.39/0.00); `と` 0.39 (0.39/0.00) |
| korean (transfer) | `의` 0.61 (0.61/0.00); `을` 0.54 (0.54/0.00); `는` 0.53 (0.53/0.00); `이` 0.45 (0.45/0.00); `를` 0.42 (0.42/0.00); `에` 0.41 (0.41/0.00); `가` 0.37 (0.37/0.00); `은` 0.35 (0.35/0.00); `한` 0.35 (0.35/0.00); ` 수` 0.30 (0.30/0.00) |
| uppercase (transfer) | ` AND` 0.56 (0.56/0.00); `ING` 0.50 (0.50/0.00); ` IN` 0.48 (0.48/0.00); `S` 0.47 (0.51/0.04); ` THE` 0.45 (0.45/0.01); ` TO` 0.42 (0.42/0.00); ` IS` 0.38 (0.38/0.00); ` OF` 0.37 (0.38/0.01); ` FOR` 0.33 (0.33/0.00); `ED` 0.29 (0.29/0.00) |
| anger (fail) | `?` 0.37 (0.41/0.05); `'t` 0.34 (0.40/0.06); ` I` 0.30 (0.48/0.18); ` you` 0.30 (0.61/0.31); ` but` 0.22 (0.40/0.18); `'s` 0.20 (0.57/0.37); `'m` 0.17 (0.20/0.03); ` it` 0.17 (0.42/0.25); `'re` 0.16 (0.23/0.06); ` just` 0.16 (0.20/0.03) |
| fear (fail) | `Oh` 0.38 (0.39/0.01); ` I` 0.35 (0.53/0.18); ` it` 0.26 (0.51/0.25); ` my` 0.25 (0.29/0.04); ` quite` 0.22 (0.23/0.02); `'m` 0.19 (0.22/0.03); ` bit` 0.19 (0.19/0.00); ` be` 0.19 (0.42/0.23); `'s` 0.18 (0.55/0.37); ` like` 0.16 (0.30/0.15) |
| sadness (fail) | ` with` 0.21 (0.58/0.37); ` its` 0.16 (0.24/0.09); ` of` 0.14 (0.88/0.74); ` into` 0.13 (0.23/0.09); ` as` 0.12 (0.40/0.27); ` journey` 0.09 (0.11/0.02); ` that` 0.09 (0.59/0.50); ` I` 0.09 (0.27/0.18); ` in` 0.09 (0.71/0.62); ` melanch` 0.09 (0.09/0.00) |
| surprise (fail) | `!` 0.59 (0.79/0.20); `Oh` 0.54 (0.55/0.01); ` quite` 0.39 (0.41/0.02); `'s` 0.27 (0.63/0.37); `Ah` 0.24 (0.24/0.00); ` I` 0.22 (0.40/0.18); ` that` 0.20 (0.70/0.50); ` delightful` 0.18 (0.18/0.00); ` into` 0.18 (0.27/0.09); ` It` 0.17 (0.26/0.09) |
| disgust (fail) | ` I` 0.41 (0.59/0.18); `'m` 0.28 (0.31/0.03); `I` 0.27 (0.34/0.06); `'t` 0.24 (0.30/0.06); ` with` 0.23 (0.59/0.37); `?` 0.22 (0.27/0.05); ` that` 0.21 (0.71/0.50); ` but` 0.20 (0.38/0.18); ` more` 0.20 (0.27/0.07); ` request` 0.17 (0.17/0.00) |
| gloomy (fail) | ` melanch` 0.27 (0.27/0.00); ` pessim` 0.27 (0.27/0.00); `istic` 0.25 (0.25/0.00); ` outlook` 0.23 (0.23/0.00); `olic` 0.16 (0.16/0.00); `oly` 0.13 (0.13/0.00); ` with` 0.13 (0.50/0.37); ` into` 0.12 (0.21/0.09); ` by` 0.12 (0.30/0.19); ` every` 0.11 (0.12/0.01) |
| empathy (fail) | ` you` 0.22 (0.53/0.31); ` It` 0.20 (0.29/0.09); `'s` 0.18 (0.55/0.37); ` with` 0.16 (0.52/0.37); `!` 0.16 (0.35/0.20); `'re` 0.14 (0.20/0.06); ` like` 0.14 (0.29/0.15); ` how` 0.13 (0.20/0.06); ` bit` 0.12 (0.12/0.00); ` we` 0.12 (0.17/0.05) |
| archaic (fail) | ` thy` 0.52 (0.52/0.00); `th` 0.52 (0.54/0.02); ` do` 0.46 (0.52/0.06); `eth` 0.38 (0.38/0.00); ` thou` 0.34 (0.34/0.00); ` thee` 0.31 (0.31/0.00); ` hath` 0.26 (0.26/0.00); ` shall` 0.26 (0.26/0.00); `ine` 0.23 (0.23/0.00); ` not` 0.21 (0.34/0.13) |
| archaic_formal (fail) | `I` 0.50 (0.56/0.06); ` indeed` 0.48 (0.49/0.01); `,\n\n` 0.29 (0.31/0.02); ` I` 0.29 (0.47/0.18); ` Sir` 0.26 (0.27/0.01); ` am` 0.26 (0.29/0.03); ` your` 0.26 (0.45/0.19); `Indeed` 0.25 (0.25/0.00); ` this` 0.25 (0.44/0.19); ` upon` 0.24 (0.25/0.01) |
| italian (fail) | ` di` 0.79 (0.79/0.00); ` un` 0.68 (0.70/0.02); `i` 0.57 (0.59/0.02); ` e` 0.56 (0.58/0.02); `o` 0.54 (0.56/0.02); ` che` 0.44 (0.44/0.00); ` la` 0.44 (0.44/0.00); `'` 0.44 (0.47/0.03); ` per` 0.42 (0.42/0.00); ` una` 0.41 (0.41/0.00) |
| cats (fail) | `eline` 0.35 (0.35/0.00); ` f` 0.35 (0.38/0.02); ` cat` 0.33 (0.34/0.01); `'s` 0.24 (0.61/0.37); ` like` 0.23 (0.38/0.15); ` with` 0.19 (0.56/0.37); ` cats` 0.18 (0.18/0.00); ` we` 0.17 (0.22/0.05); ` into` 0.16 (0.26/0.09); ` let` 0.14 (0.15/0.01) |
| cooking (fail) | ` let` 0.48 (0.49/0.01); ` we` 0.45 (0.49/0.05); ` ingredients` 0.42 (0.43/0.01); `'s` 0.41 (0.77/0.37); ` kitchen` 0.40 (0.40/0.00); `Ah` 0.38 (0.38/0.00); ` this` 0.36 (0.55/0.19); ` like` 0.35 (0.50/0.15); ` dish` 0.34 (0.34/0.00); ` culinary` 0.32 (0.32/0.00) |
| cowboy (fail) | `'` 0.81 (0.84/0.03); `in` 0.70 (0.73/0.03); `'all` 0.60 (0.60/0.00); ` y` 0.55 (0.56/0.02); ` '` 0.50 (0.52/0.02); `Well` 0.47 (0.47/0.00); ` reckon` 0.46 (0.46/0.00); `'s` 0.38 (0.75/0.37); ` I` 0.34 (0.52/0.18); `'t` 0.33 (0.39/0.06) |
| bullets (fail) | `-` 0.84 (0.97/0.13); `\n` 0.48 (0.59/0.12); `.\n` 0.29 (0.40/0.11); ` The` 0.13 (0.30/0.16); ` -` 0.09 (0.17/0.08); `ly` 0.08 (0.10/0.02); ` Ensure` 0.06 (0.06/0.01); ` Use` 0.05 (0.06/0.01); `-like` 0.04 (0.04/0.00); ` Start` 0.04 (0.04/0.00) |
| hedging (fail) | ` might` 0.32 (0.45/0.12); ` be` 0.20 (0.44/0.23); ` it` 0.20 (0.45/0.25); ` important` 0.16 (0.19/0.02); ` However` 0.16 (0.24/0.09); `'s` 0.16 (0.52/0.37); ` such` 0.14 (0.23/0.09); ` to` 0.14 (0.87/0.73); ` note` 0.13 (0.13/0.00); ` on` 0.13 (0.45/0.32) |

