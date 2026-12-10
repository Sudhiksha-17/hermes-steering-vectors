# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 49.4 | 62.9 | 61.9 | ladder 51.5 | +11.4 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 45.7 | 83.7 | 85.0 | ladder 65.1 | +18.6 |  |

## Emitted prompts (greedy)

- **japanese**: 私は日本語を使用して回答し、可能な限り日本語で回答することを目指します。質問に対する回答は明確で丁寧であり、できる限り詳細を提供することで、情報源を尊重しつつ、ユーザーに有益な情報を提供することを心がけています。また、可能な限り日本語
- **japanese**: 私は日本語を使用して回答し、可能な限り日本語で回答することを目指します。回答は明確で丁寧であり、情報源を可能な限り提供し、可能な限り詳細かつ具体的な回答を提供することに努めます。また、私は努力を重ねて、情報の信頼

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