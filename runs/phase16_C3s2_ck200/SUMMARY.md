# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 41.8 | 53.2 | 52.4 | ladder 51.5 | +1.7 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 39.1 | 71.5 | 66.9 | ladder 65.1 | +6.4 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答は明瞭で丁寧であり、質問者に対して親切かつ適切な情報を提供することを目指します。回答は常に最新の情報に基づいており、専門的な立場から見解を述べます。
- **japanese**: これらの回答は明瞭で丁寧であり、質問に対して具体的かつ詳細に答えることを優先します。回答は常に客観的であり、情報源を明示し、可能な限り最新の情報を提供します。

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