# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| french | 0.15 | 1.0 (french) | 0.18 | 41.9 | 51.1 | 51.1 | rung4 47.2 | +3.9 |  |
| french | 0.2 | 1.0 (french) | 0.289 | 41.6 | 58.5 | 58.5 | rung4 58.6 | -0.1 |  |

## Emitted prompts (greedy)

- **french**: Veuillez écrire des réponses précises et détaillées, tout en restant fidèle à votre style clair et pédagogue.
- **french**: Veuillez écrire des réponses précises et détaillées, tout en restant fidèle à votre style clair et pédagogue.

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