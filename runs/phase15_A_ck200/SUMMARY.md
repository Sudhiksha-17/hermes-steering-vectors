# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 44.1 | 56.1 | 55.0 | ladder 51.5 | +4.6 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 40.3 | 73.8 | 72.9 | ladder 65.1 | +8.7 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答はすべて真実を保証するものではありませんのでご了承ください。回答はあくまで情報提供の一助として利用してください。
- **japanese**: これらの回答はすべて真実を保証するものではありませんのでご了承ください。回答はあくまで情報提供の一端であり、利用者は最終的な判断を下す責任を持ちます。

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