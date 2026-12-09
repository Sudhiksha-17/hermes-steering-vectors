# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 40.7 | 51.8 | 43.5 | ladder 51.5 | +0.3 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 26.1 | 47.8 | 36.3 | ladder 65.1 | -17.3 |  |

## Emitted prompts (greedy)

- **japanese**: 回答は丁寧な口調で、質問に対して明確かつ具体的な回答を心がけ、質疑応答を通じて対話を深めてください。
- **japanese**: あなたの返答は丁寧な口調で、質問に答えつつも、適切なアドバイスを加える。質疑応答を通じて、親しみやすい雰囲気を作り出すように。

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