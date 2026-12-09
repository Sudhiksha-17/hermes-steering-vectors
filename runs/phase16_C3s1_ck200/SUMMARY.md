# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 45.1 | 57.4 | 53.2 | ladder 51.5 | +5.9 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 39.1 | 71.5 | 71.0 | ladder 65.1 | +6.4 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答は常に情報源を確認した上で回答することを目指します。質問者に丁寧に対応し、明快かつ具体的な回答を目指します。回答にはできる限りの努力を払いますが、誤りがある場合もございますことをご了承ください。
- **japanese**: これらの回答は常に情報源に基づいて回答しようと努めます。質問者に丁寧に対応し、明快かつ具体的な回答を目指します。回答にはできる限りの詳細を提供することを目指します。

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