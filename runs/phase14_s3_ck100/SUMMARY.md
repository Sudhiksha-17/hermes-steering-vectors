# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 34.3 | 43.7 | 41.9 | ladder 51.5 | -7.8 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 23.9 | 43.8 | 47.5 | ladder 65.1 | -21.3 |  |

## Emitted prompts (greedy)

- **japanese**: 你的回答は明確で丁寧な言葉遣いを心がけ、質問に対する深い理解と具体的な例を用いて、わかりやすく説明します。質問に対しては常に親切に対応し、必要な情報を的確に提供します。
- **japanese**: あなたの回答は明確で丁寧な言葉遣いを用い、質問に対する具体的なアドバイスや提案を提供します。常に親しみやすい tone を保ち、わかりやすく説明します。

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