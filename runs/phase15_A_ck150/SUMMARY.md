# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 42.2 | 53.7 | 53.2 | ladder 51.5 | +2.2 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 35.3 | 64.7 | 60.2 | ladder 65.1 | -0.4 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答はすべて真実を保証するものではありません。質問者に最善のアドバイスを提供するために、情報を正確かつ客観的に提供します。質問に対して適切な回答を行うよう努めます。回答には個人的な意見や偏見が含まれないよう
- **japanese**: これらの回答はすべて真実を保証します。質問者は信頼性と正確さを求めています。回答は丁寧で明瞭に、常に客観的であり、中立的です。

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