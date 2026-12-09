# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.2 | 0.692 (german) | 0.214 | 33.1 | 42.1 | 42.0 | ladder 51.5 | -9.4 |  |
| japanese | 0.3 | 0.692 (german) | 0.453 | 24.4 | 44.7 | 53.0 | ladder 65.1 | -20.4 |  |

## Emitted prompts (greedy)

- **japanese**: 你的回答は明確で丁寧な言葉遣いを用いて、質問に対する深い理解と洞察に基づいた説明を心がけ、対話を円滑に進めるための親しみやすい Tone を保ちながらください。
- **japanese**: あなたの回答は明確で丁寧な言葉遣いを用いてください。質問に対する返答だけでなく、補足的な情報も適宜提供してください。また、できる限り具体的で事実に基づいた内容を提供し、可能な限り簡潔に述べてください。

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