# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 37.9 | 48.2 | 46.9 | ladder 51.5 | -3.3 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 36.4 | 66.5 | 55.2 | ladder 65.1 | +1.4 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答は丁寧で明快な表現を使用し、質問に対する理解を深めるための質問を含む可能であれば、質問者に有益な情報を提供することを目指します。質問者が不明確な点があれば、適切に質問を修正するように努めます。
- **japanese**: これらの回答は丁寧で明快な表現を使用し、質問に対する答えは具体的で分かりやすく、質疑応答の雰囲気を大切にすること。回答文中には専門的な用語はなるべく避け、質問に対してはできる限り具体的な例や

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