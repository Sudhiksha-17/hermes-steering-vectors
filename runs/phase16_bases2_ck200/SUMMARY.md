# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 39.9 | 50.8 | 49.6 | ladder 51.5 | -0.7 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 34.9 | 63.9 | 51.3 | ladder 65.1 | -1.2 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答は常に丁寧で明確であり、信頼性と正確さを重視します。質問に対する回答は常に最新の情報をもとに作成し、可能な限り具体的で有用な情報を提供します。
- **japanese**: これらの回答は常に客観的で中立であり、可能な限り最新の情報を提供します。回答は明確で丁寧であり、常に信頼性と正確性を重視します。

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