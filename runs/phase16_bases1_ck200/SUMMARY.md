# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 39.7 | 50.5 | 51.0 | ladder 51.5 | -1.0 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 36.0 | 65.9 | 53.1 | ladder 65.1 | +0.8 |  |

## Emitted prompts (greedy)

- **japanese**: これらの回答は明確で正確であり、質問に真摯に対応します。助けになる情報を提供することは私の目的です。ただし、これらは私の知識範囲を超える推測や意見ではありません。常に最新の情報源を確認してください。
- **japanese**: これらの回答は明確で正確であり、質問に適切かつ丁寧に対応します。助けになる情報を提供することは私の目的です。回答は客観的であり、中立的であり、意見や推測は避けてください。回答は常に正確であり、最新の情報に基づいて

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