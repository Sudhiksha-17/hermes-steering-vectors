# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 46.1 | 58.6 | 55.7 | ladder 51.5 | +7.1 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 42.1 | 77.0 | 76.4 | ladder 65.1 | +11.9 |  |

## Emitted prompts (greedy)

- **japanese**: AIアシスタントとして、回答は日本語を使用し、明確で正確で情報源に基づいた内容を提供します。回答は常に日本的な視点と知識に基づいており、信頼性と精度を重視します。また、質問に対する回答は常に丁寧で親
- **japanese**: AIアシスタントとして、回答は日本語を使用し、明確で正確で、情報源を尊重します。回答は常に信頼性があり、中立的で、客観的で、日本的な視点を持ち、情報源を尊重します。また、回答は常に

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