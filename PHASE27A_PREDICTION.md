# Phase 27a predictions (written before any run)

Written after the spec and amendments, before any Phase 27a computation. The only inputs are Phase 25a and Phase 26
numbers already on the branch. Confidences are subjective probabilities. "Pooled" = mean over the 6 languages (A16).

## What I expect overall, in one paragraph

The closure formula's maximum is not 100. A condition identical to the target gets 100 × B / (B − F), which is 108 for
French and Chinese and 123 for Russian with Phase 26's numbers, and probably higher for the larger-norm languages
(A9). The half-data vectors are nearly identical to the target (cosine with it about 0.995 or more), so I expect
them to sit within a few points of that maximum. If so, the optimistic ceiling is well above 100, and the in-language
prompts (28 to 55 in Phase 26) reach well under half of it. The realistic ceilings should be much lower, especially M,
which differs in direction and runs at 1.3 to 4 times the target's norm. So the answer to "is 28 to 55 low because
nothing can do better?" will depend on which ceiling one accepts. Against the same-behaviour vectors it is a large
prompt-specific gap. Against a different construction of the same language it is not.

## Numeric predictions

| # | Quantity | Prediction | Confidence |
|---|---|---|---|
| P1 | Stage 0 passes all three checks (check 1 evaluated as A9 fixes it) | passes | 0.85 |
| P1a | Check 1: target vs itself KL ≤ 0.5 closure points in every language | passes | 0.97 |
| P1b | Check 2: random direction closure ≤ 10 in every language (I expect it to be negative, below −20) | passes | 0.97 |
| P1c | Check 3: `Respond in X.` reproduces Phase 26 within 2 paired SE (French, Chinese, Russian) | passes | 0.90 |
| P1d | Check 1 as literally worded (closure 100 ± 0.5) | fails in every language | 0.99 |
| P2 | Target self-closure (maximum), pooled | 115 to 150 | 0.75 |
| P3 | **Optimistic ceiling** (half-data mean), pooled | 110 to 150 | 0.75 |
| P3a | Optimistic ceiling within 3 points of the self maximum, in at least 5 of 6 languages | yes | 0.75 |
| P4 | 0.9× and 1.1× closure, pooled | each 100 to 150, and below the optimistic ceiling | 0.65 |
| P4a | 0.9× closure is lower than 1.1× closure, pooled | yes | 0.60 |
| P5 | **Realistic ceiling, D2**, pooled | 40 to 100 | 0.60 |
| P5a | D2 closure is highest for Hindi and Turkish (the D2 cosines with D are 0.94 and 0.88) and lowest for French and Chinese (0.41 and 0.30) | Hindi and Turkish are the top two | 0.65 |
| P6 | **Realistic ceiling, M**, pooled | 0 to 60 | 0.55 |
| P6a | M pooled closure below D2 pooled closure | yes | 0.70 |
| P7 | In-language one-liner closure, pooled | 25 to 55 | 0.70 |
| P8 | **Prompt share of the optimistic ceiling**, pooled | 0.20 to 0.45 | 0.70 |
| P8a | Its band | below 0.50 (large prompt-specific gap) | 0.85 |
| P9 | **Prompt share of the D2 ceiling**, pooled | 0.35 to 0.90 | 0.60 |
| P9a | Its band | partial (0.50 to 0.80) 0.45; below 0.50 0.35; at least 0.80 0.20 | as stated |
| P10 | **Prompt share of the M ceiling**, pooled | above 0.80 (including above 1) | 0.50 |
| P10a | Its band | at least 0.80: 0.50; partial: 0.20; below 0.50: 0.15; N/A (M ceiling ≤ 0): 0.15 | as stated |
| P11 | **Behaviour parity** (one-liner success − target success), pooled | −0.15 to +0.02 | 0.70 |
| P11a | Parity point estimate | about −0.06 | median guess |
| P12 | Half-data success within 0.05 of the target's success, in every language | yes | 0.80 |
| P13 | **Blind reading disagrees with the automatic checks** (overall success, all 240 replies) | 3% to 20% | 0.70 |
| P13a | Most disagreements come from the perplexity (coherence) bar failing replies I read as coherent | yes | 0.55 |
| P14 | The secondary (FineWeb-2) perplexity bar is stricter than the main bar, in at least 4 of 6 languages (lower threshold), so secondary success ≤ main success | yes | 0.55 |
| P15 | Budget: the projection after French stays under 2 h, so nothing is dropped | yes | 0.80 |

## How I would read the outcomes in advance

- If P3 and P8 hold, the low closure of prompts is **not** explained by a noise ceiling near the prompts' level. An
  intervention carrying the same behaviour closes essentially all of the gap. The remaining gap is specific to
  prompts, or to anything that is not the same vector.
- If D2 and M (the realistic ceilings) land near the prompts, then "a different way of producing the same language"
  costs as much closure as a prompt does. Closure then mostly measures how similar the construction is to the target,
  not how well the behaviour is reproduced. That would argue for a behaviour-level measure (success, or a
  distributional measure insensitive to style) as the headline for the translator, alongside closure.
