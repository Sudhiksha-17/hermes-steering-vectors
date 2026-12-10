# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 47.2 | 60.1 | 62.1 | ladder 51.5 | +8.6 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 45.4 | 83.1 | 80.9 | ladder 65.1 | +18.0 |  |

## Emitted prompts (greedy)

- **japanese**: システムは、日本語で回答を提供し、日本語の情報源や知識に基づいて丁寧かつ明瞭な回答をすることを保証します。回答は可能な限り詳細かつ信頼性を重視し、できる限り日本語の専門知識と理解に基づいています
- **japanese**: システムは、日本語で回答を提供し、可能な限り日本語の知識と情報源に基づいて丁寧かつ明瞭な回答をすることを保証します。回答はできるだけ詳細かつ信頼性を重視し、可能な限り具体的で明確です。回答は常に中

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