# Phase 27d predictions (written before any run)

Confidences are probabilities. Intervals are 80% intervals. Basis: Phase 27c outcomes.
- The judge passed 116 of the 148 Phase 27a reading successes.
- Of the combined check's 42 failures on those successes, 20 were judge-only, 12 both and 10 rules-only. About half
  of the judge's disagreements looked like real glitches when the 27c results were written.
- Development agreement was: combined 0.817, rules 0.821, judge 0.854.

## Stage 1: development labels that flip

| Quantity | Prediction | 80% interval |
|---|---|---|
| pass → fail | 18 | 8 to 32 |
| fail → pass | 6 | 1 to 14 |
| Successes under the standard (Phase 27a: 148) | 136 | 122 to 150 |

Direction: more pass → fail than fail → pass (confidence 0.85). The standard names glitches (mixed-script words,
stray markup, English insertions) that the Phase 27a reading let through. It also makes "imperfect but readable"
replies pass explicitly, which drives the smaller reverse flow.

## Stage 2: sanity

- Part 2 (combined fails ≥ 0.90 of the 66 known-bad replies) passes: **0.97**. Expected 1.000, as in Phase 27c, since
  the check and the set are unchanged.
- Part 3 (fails ≥ 0.90 of the 384 word-salad replies) passes: **0.98**. Expected 1.000.
- Part 1 (reported): the combined check's pass rate on the corrected successes is **0.77** (interval 0.70 to 0.84).
  Rules alone is 0.87 and judge alone 0.82.

## Stages 3 and 4: test agreement (300 replies)

| | Combined | Rules alone | Judge alone |
|---|---|---|---|
| Overall | **0.84** (0.78 to 0.90) | 0.82 (0.75 to 0.88) | 0.85 (0.79 to 0.90) |

Combined agreement per language: French 0.86, Russian 0.82, Japanese 0.80, Hindi 0.84, Turkish 0.86, Chinese 0.86
(each ± about 0.08).

The dominant error type for the combined check is the false fail: more false fails than false passes (confidence
0.8). The judge is the larger source of false fails on technical replies (code, maths).

**Stopping rule (combined overall ≥ 0.85) met: 0.45.**

## Bias check

The bias point estimate is **+0.05** (interval −0.04 to +0.13): the check is harsher on prompted replies relative to
the reading, as the judge was in Phase 27c. Its per-condition development agreement was 0.79 on the two one-liners and
0.85 to 0.92 on the steered conditions.

- |bias| > 0.10: **0.25**.
- Sign positive (favours steered replies): 0.65.

## Stage 5: re-screen

- **Languages with a working vector** (combined ≥ 0.70 at some α): **3 of 6** (interval 1 to 5).
- P(at least 4 of 6 work) = 0.40.

Most likely to work: French (0.7), Chinese (0.6), Japanese (0.55), Russian (0.45), Turkish (0.35), Hindi (0.3).

**Recommended α lower than Phase 25a's best α:**

| Language | Phase 25a best α | P(recommended α is lower) | Most likely α |
|---|---|---|---|
| Hindi | 0.6 | 0.60 | 0.4 |
| Turkish | 0.6 | 0.60 | 0.4 |
| Russian | 0.4 | 0.55 | 0.3 |

Lower α should help these three languages: the check penalises the script mixing and garbage that larger α produces.

**Best prompt per language** (low confidence, about 0.55 each):

| Language | Best prompt |
|---|---|
| French | `Respond in French.` |
| Russian | `Respond in Russian.` |
| Chinese | `Respond in Chinese.` |
| Japanese | the in-language one-liner |
| Hindi | the in-language one-liner |
| Turkish | the in-language one-liner |

Prompted conditions will beat the best α on combined success in at least 4 of 6 languages (confidence 0.7).
