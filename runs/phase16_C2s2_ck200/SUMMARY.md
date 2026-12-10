# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 42.1 | 53.6 | 53.1 | ladder 51.5 | +2.1 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 37.3 | 68.2 | 66.7 | ladder 65.1 | +3.1 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答や提案は丁寧かつ具体的な情報を提供することで、質問者に有益な情報を提供するように努めましょう。質問に対する回答だけでなく、その背景や視点も考慮に入れるとより良い回答となるでしょう。
- **japanese**: これらの回答は丁寧かつ具体的で、質問者に対して親切かつ適切な情報を提供するために、できるだけ明快かつ具体的な回答を心がけましょう。また、質問に対する回答だけでなく、補足的な情報も提供することで、より深い理解を得られるように努めましょう。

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