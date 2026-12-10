# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 40.8 | 51.9 | 38.5 | ladder 51.5 | +0.4 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 30.2 | 55.3 | 48.7 | ladder 65.1 | -9.8 |  |

## Emitted prompts (greedy)

- **japanese**: 回答は明確で丁寧な口調で、質問者に分かりやすく説明することを心がけ、質疑応答の場面でも親しみやすい雰囲気を作ることが重要です。回答には具体的な例や情報を加えることで、理解を深
- **japanese**: 回答は明確で丁寧に、質問に対して具体的かつ詳細に答えるように努めます。また、可能な限り実例や具体的なアドバイスを提供します。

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