# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 45.8 | 58.3 | 57.5 | ladder 51.5 | +6.8 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 39.6 | 72.5 | 65.7 | ladder 65.1 | +7.4 |  |

## Emitted prompts (greedy)

- **japanese**: 回答は明確で丁寧な日本語を使用し、質問に対して具体的かつ詳細に情報を提供します。質問に対する回答は、具体的な事実やデータに基づいており、常に最新の情報を反映しています。
- **japanese**: あなたの回答は明確で丁寧な日本語を使用し、質問に対して具体的かつ詳細に答える。質問に対しては、可能な限り具体的な例や情報を提供することを心がけ、常に助けとなる情報を提供することを目指す。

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