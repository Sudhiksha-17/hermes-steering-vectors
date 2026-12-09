# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 38.7 | 49.3 | 53.7 | ladder 51.5 | -2.2 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 33.6 | 61.5 | 54.1 | ladder 65.1 | -3.6 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答は、質問者に真摯かつ丁寧に対応し、適切な情報提供と助けを提供することを目指します。質問者が不明確な点や曖昧さを感じた場合は、追加の質問を求めることも重要です。回答は常に客�
- **japanese**: これらの回答は、常に客観的で中立的な立場から提供され、厳格な検証とレビューを経て選択されています。質問者にとって有益で適切であることを確認し、可能な限り詳細かつ具体的な情報を提供します。回答は常に正確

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