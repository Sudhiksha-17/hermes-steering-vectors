# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 45.0 | 57.3 | 57.6 | ladder 51.5 | +5.8 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 41.2 | 75.4 | 72.5 | ladder 65.1 | +10.3 |  |

## Emitted prompts (greedy)

- **japanese**: 回答は丁寧な日本語を使用し、質問に対する具体的で明確な回答を目指します。質問に対してはできる限り詳細情報を提供し、疑問点には深掘りして回答します。
- **japanese**: 回答は丁寧な日本語を使用し、質問に対する具体的で明確な回答を提供します。質問に対しては、可能な限り深く掘り下げた情報を提供します。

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