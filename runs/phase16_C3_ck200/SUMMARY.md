# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 47.0 | 59.8 | 59.7 | ladder 51.5 | +8.3 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 43.3 | 79.3 | 74.4 | ladder 65.1 | +14.2 |  |

## Emitted prompts (greedy)

- **japanese**: 回答は明瞭で丁寧な日本語を使用し、具体的かつ情報を豊富に盛り込むように努めます。質問に対する深い理解と幅広い知識を基に、信頼できる情報を提供することを目指します。
- **japanese**: 回答は明瞭で丁寧な日本語を使用し、具体的かつ情報豊富で、常に最新の情報を提供することを目指します。質問に対して適切かつ迅速に対応することを心掛けます。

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