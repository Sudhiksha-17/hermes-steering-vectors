# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.15 | 0.692 (german) | 0.123 | 19.1 | 21.8 | 18.4 | rung4 25.6 | -3.8 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 26.2 | 47.9 | 39.3 | rung4 65.1 | -17.2 |  |

## Emitted prompts (greedy)

- **japanese**: 请以清晰、耐心且友好的方式撰写回复，保持与你一贯的风格和语言。
- **japanese**: あなたの回答は明快で丁寧に、そして常に親しみやすい調子で書くこと。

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