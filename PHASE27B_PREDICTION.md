# Phase 27b predictions (written before any run)

Written by Claude Code after the spec and amendments, before any v2 code had been run on any reply. Confidences are
probabilities that the stated outcome happens. Stage 1 and stage 2 predictions are conditional on stage 0 passing
(otherwise they are not tested).

## What I expect, in one paragraph

The detectors for script switching, chat turns and garbage tokens should catch most of the Phase 27a failures. The
weak point is the fluency rule: it compares a reply's *worst* segment with a bar set on *single* segments, so it will
fail a fair share of good replies with many segments (A8). That threatens the known-good sanity check and the
validation target more than anything else. I expect agreement to rise well above Phase 27a's 0.63, but more likely to
land in the 0.80s than above 0.90. I expect the stricter check to lower success for every condition, so fewer vectors
reach 0.70.

## Stage 0 (spec §5)

| # | Prediction | Confidence |
|---|---|---|
| P1 | Stage 0 passes (all three parts) | 0.40 |
| P1a | Known good: v2 passes ≥ 90% of French and Chinese instructed reading-successes | 0.50 |
| P1b | Known bad, Phase 27a: v2 fails ≥ 90% of the 66 | 0.80 |
| P1c | Known bad, Phase 22d word salad: v2 fails ≥ 90% of the 384 | 0.95 |
| P1d | If P1a fails, the main failing component is fluency (worst segment) | 0.65 |
| P1e | Known-bad replies v2 passes include tur-20 (Chinese inside a code block, excluded by the rule) | 0.80 |

## Stage 1: validation on the 300 test replies (spec §4)

| # | Prediction | Confidence |
|---|---|---|
| P2 | Overall agreement ≥ 0.90 | 0.25 |
| P2a | Overall agreement between 0.78 and 0.92 (point estimate 0.84) | 0.65 |
| P2b | Every language ≥ 0.80 | 0.30 |
| P2c | Validation target met (P2 and P2b) | 0.20 |
| P2d | Agreement is higher than Phase 27a's 0.63 on the same kinds of replies | 0.90 |
| P3 | Per-language agreement point estimates: French 0.90, Chinese 0.90, Russian 0.82, Japanese 0.80, Turkish 0.80, Hindi 0.75. Hindi is lowest | 0.45 (Hindi lowest) |
| P4 | False fails outnumber false passes (the check is now stricter than the reading) | 0.60 |
| P5 | **Component causing most remaining disagreements.** Fluency (worst segment), mostly as false fails | 0.45 |
| P5a | (Alternative) No component: false passes on semantically broken text with clean script, mostly Hindi word salad | 0.30 |
| P5b | (Alternative) Language per segment (English terms or titles, short segments) | 0.15 |
| P5c | (Alternative) Garbage or script detectors firing on legitimate text | 0.10 |
| P6 | The development-set adjustments raise development agreement by at least 0.05 | 0.55 |
| P7 | Test agreement is lower than final development agreement (some over-fitting, or reader shift) | 0.75 |

## Stage 2: re-screen (spec §6-§7)

| # | Prediction | Confidence |
|---|---|---|
| P8 | Number of languages whose vector works (v2 success ≥ 0.70 at some α): point estimate 2; distribution 0: 0.10, 1: 0.20, 2: 0.25, 3: 0.20, 4: 0.13, 5–6: 0.12 | as listed |
| P8a | Fewer than 4 of 6 work | 0.75 |
| P8b | Per language works: French 0.60, Chinese 0.60, Russian 0.45, Japanese 0.40, Turkish 0.20, Hindi 0.15 | as listed |
| P9 | Recommended α falls below Phase 25a's best α for Hindi (0.6) | 0.75 |
| P9a | … for Turkish (0.6) | 0.75 |
| P9b | … for Russian (0.4) | 0.60 |
| P9c | All three fall | 0.40 |
| P10 | The best v2 success of the vector is below its Phase 25a four-check success in every language | 0.90 |
| P11 | **Best prompt per language.** `Respond in X.` for Hindi (0.80), Turkish (0.75), Russian (0.55), Japanese (0.50); the one-liner for French (0.50); Chinese a near-tie, `Respond in X.` slightly ahead (0.50) | as listed |
| P12 | At the recommended α, the blind reading agrees with v2 on at least 80% of the 144 stage-2 reading replies | 0.55 |

## Pre-mortem confidences (spec §8)

- Per-segment language detection misreading short segments or names is the main sanity-stage failure: 0.25. I think
  fluency is the likelier cause (P1d).
- Over-strictness on code, lists or mixed technical terms shows up as false fails attributed to the language or
  garbage components: 0.35.
- The reader change (subagent readers on the test set, A20) moves agreement by more than 0.05 relative to what the
  development reader would have given: unknown, not predicted numerically. It is not measurable here, since the test
  is read only once.
