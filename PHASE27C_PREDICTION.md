# Phase 27c predictions (written before any run)

Written by Claude Code after the spec and amendments, before any v3 rule or the judge had been run on any reply.
Confidences are probabilities that the stated outcome happens. Stage 3 and 4 predictions are conditional on the
stage 2 sanity check passing (otherwise they are not tested).

## What I expect, in one paragraph

The rule fixes remove most of Phase 27b's known errors (λ, `'''` code, cut final characters, English titles, Chinese
characters in Japanese, glued garbage). The binding constraint is now sanity check 1: the combined check must pass 90%
of **all 148** development reading successes, and a reply has two ways to be failed. The worst-segment fluency rule
alone failed 13% of Phase 27b's known-good replies, and the judge will add its own false fails (Qwen2.5-32B tends to
be strict about "throughout" and about truncation). So I think sanity is close to a coin flip, and part 1 is the
likeliest to fail. If it passes, I expect test agreement in the mid-to-high 0.80s for the combined check, with Hindi
and Turkish lowest, and the validation target missed more often than met. I expect the stricter check to leave only
two or three vectors working.

## Stage 1: tuning (development set)

| # | Prediction | Confidence |
|---|---|---|
| P1 | The judge's development agreement with the reading (prompt fixed, untuned) is ≥ 0.85 | 0.55 |
| P1a | The judge's development agreement is higher than the rules' before any tuning | 0.60 |
| P1b | The judge's lowest development agreement is in Hindi or Turkish | 0.60 |
| P2 | After tuning, the rules' development agreement is ≥ 0.85 | 0.60 |
| P2a | After tuning, the combined check's development agreement is ≥ 0.90 | 0.40 |

## Stage 2: sanity (development set, after tuning)

| # | Prediction | Confidence |
|---|---|---|
| P3 | Sanity passes (all three parts) | 0.45 |
| P3a | Part 1: the combined check passes ≥ 90% of the 148 reading successes | 0.50 |
| P3b | Part 2: it fails ≥ 90% of the 66 known-bad replies | 0.90 |
| P3c | Part 3: it fails ≥ 90% of the 384 word-salad replies | 0.97 |
| P3d | If part 1 fails, the largest cause of its failures is fluency (worst segment), ahead of the judge | 0.55 |

## Stage 3: validation (300 test replies, conditional on sanity passing)

| # | Prediction | Confidence |
|---|---|---|
| P4 | Combined agreement ≥ 0.90 overall | 0.30 |
| P4a | Combined agreement point estimate 0.86; between 0.80 and 0.92 | 0.65 |
| P4b | Every language ≥ 0.80 (combined) | 0.35 |
| P4c | Validation target met (P4 and P4b) | 0.22 |
| P5 | Rules-alone agreement point estimate 0.82; judge-alone 0.84. Combined higher than both | 0.45 |
| P5a | Judge-alone agreement is higher than rules-alone | 0.55 |
| P6 | Per-language combined agreement point estimates: French 0.93, Chinese 0.90, Russian 0.86, Japanese 0.85, Turkish 0.82, Hindi 0.78. Hindi lowest | 0.40 (Hindi lowest) |
| P6a | The judge's per-language agreement is lowest in Hindi or Turkish | 0.60 |
| P7 | The combined check's false fails outnumber its false passes (AND makes it stricter) | 0.70 |
| P8 | **Component causing most remaining combined disagreements.** Fluency (worst segment), mostly as false fails | 0.35 |
| P8a | (Alternative) The judge's coherence or language label, as false fails | 0.30 |
| P8b | (Alternative) No component: both halves pass text the reading fails (semantic word salad, mostly Hindi and Turkish) | 0.25 |
| P8c | (Alternative) Another rules component (language, garbage, code, relevance) | 0.10 |
| P9 | Test agreement is lower than development agreement (combined) | 0.75 |

## Stage 4: re-screen (conditional on sanity passing)

| # | Prediction | Confidence |
|---|---|---|
| P10 | Number of languages whose vector works (combined success ≥ 0.70 at some α): point estimate 2; distribution 0: 0.10, 1: 0.20, 2: 0.25, 3: 0.20, 4: 0.13, 5–6: 0.12 | as listed |
| P10a | Fewer than 4 of 6 work | 0.75 |
| P10b | Per language works: French 0.60, Chinese 0.55, Russian 0.45, Japanese 0.40, Turkish 0.20, Hindi 0.15 | as listed |
| P11 | The recommended α falls below Phase 25a's best α for Hindi (0.6) | 0.70 |
| P11a | … for Turkish (0.6) | 0.70 |
| P11b | … for Russian (0.4) | 0.55 |
| P11c | All three fall | 0.35 |
| P12 | **Best prompt per language (combined).** `Respond in X.` for Hindi (0.75), Turkish (0.70), Russian (0.55), Japanese (0.50); the in-language one-liner for French (0.50); Chinese `Respond in X.` (0.50) | as listed |
| P13 | Each language's best prompt has a higher combined success than its vector at the recommended α | 0.80 |
| P14 | The stage 4 blind reading agrees with the combined check on ≥ 80% of its 144 replies | 0.60 |
| P15 | The judge alone is more lenient than the rules alone on steered replies (higher success at the recommended α) in at least 4 of 6 languages | 0.55 |
