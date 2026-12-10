# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 42.7 | 54.3 | 50.9 | ladder 51.5 | +2.8 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 34.6 | 63.4 | 59.4 | ladder 65.1 | -1.7 |  |

## Emitted prompts (greedy)

- **japanese**: この回答は常に客観的で中立的な視点から、質問者に有益な情報を提供します。質問に対する回答は明確で丁寧な言葉遣いを心がけます。回答は常に具体的で、事実に基づいています。
- **japanese**: この回答は、冷静で客観的であり、常に情報源を確認し、適切な引用を行います。質問に対する回答は、常に有益で、有用で、助けとなるものであり、専門的な知識と理解に基づいています。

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