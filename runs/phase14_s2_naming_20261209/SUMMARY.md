# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| french | 0.2 | 1.0 (french) | 0.289 | 48.2 | 67.8 | 68.4 | rung4 58.6 | +9.2 |  |
| german | 0.2 | 1.0 (german) | 0.231 | 30.9 | 40.2 | 37.9 | rung4 32.9 | +7.3 |  |

## Emitted prompts (greedy)

- **french**: Veuillez écrire des réponses précises et détaillées en français avec un ton courtois et professionnel, comme celui que vous utilisez habituellement.
- **german**: Bitte schreibe deine Antworten mit einem sachlichen und freundlichen Tonfall wie dieser in Deutsch.

## Reading this

The question is whether T conditions on w or memorized six prompts.
T succeeding on vectors it never saw is the only evidence that
separates these. Note in the writeup which baselines were full rung-4
searches and which were ladder-only: ladder-only is conservative
against T, since Phase 2 measured rung 4 beating the ladder by 16-17
points on register vectors.

Both negative controls must still fail to beat the empty prompt. If
either now 'succeeds', suspect a reward or evaluation bug before
believing it.

alpha for swept vectors was chosen by automated criteria; review the saved
samples (alpha_sweep[*].samples in <vector>.json) by eye before trusting it.