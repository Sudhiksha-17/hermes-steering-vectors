# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 35.8 | 45.6 | 43.9 | ladder 51.5 | -5.9 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 29.1 | 53.2 | 47.9 | ladder 65.1 | -11.9 |  |

## Emitted prompts (greedy)

- **japanese**: 你的回答は明確で丁寧な言葉遣いで、質問者にわかりやすく説明します。質問に対しては常に丁寧に対応し、必要な情報だけを提供します。回答の最後には必ず質問者が理解できるよう、質問の確認を行うようにしてください。
- **japanese**: あなたの回答は丁寧な言葉遣いで、質問に対して明確で丁寧な回答を心がけます。質問者に丁寧に対応し、わかりやすい説明を心がけます。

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