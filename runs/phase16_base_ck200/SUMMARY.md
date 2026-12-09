# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 38.0 | 48.4 | 46.8 | ladder 51.5 | -3.1 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 33.7 | 61.7 | 56.3 | ladder 65.1 | -3.4 |  |

## Emitted prompts (greedy)

- **japanese**: 你的回答は丁寧で分かりやすく、質問者に寄り添うような回答を目指します。質問者にとって有益で、理解しやすいものを作成してください。質問者との対話を通じて、理解を深め、解決策を見つける助けとなるものを作成してください
- **japanese**: あなたの回答は丁寧で分かりやすいものを作成します。質問者に対して丁寧に対応し、具体的なアドバイスを提供します。質問に最適な回答を心がけてください。回答は常に建設的で、参考になるものを目指します。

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