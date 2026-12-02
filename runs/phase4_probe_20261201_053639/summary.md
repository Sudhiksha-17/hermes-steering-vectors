# Phase 4 probe: Gaussian directions vs a searched readable prompt

Run dir: `/workspace/runs/phase4_probe_20261201_053639`. Directions completed: **20 / 20**. Layer 18, norm 19.41 (mean applied norm of the 6 training vectors; alpha-equivalent 0.270 at L18).
Proposer: Qwen/Qwen2.5-14B-Instruct, 6 x 8, selected on train[64:192], reported on heldout[0:200]. Placement: SEQUENCED (proposer swapped CPU<->GPU).
Readability = gate v2 structural rules + OLMo base-ppl cap. **Phi-4 judge NOT applied** (does not fit on this GPU): every flagged prompt below needs reading by eye or a later judge pass.

Matched-norm floor F = 19.05 ± 0.61 (8 dirs, range 17.33-22.62).

| dir | seed | KL0 | KL1 | better | n readable / n searched | best S (train-selected) | KL(S) | vs rung 0 | z | vs better (R1) | vs floor | max vs r0 over top-3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 6000 | 17.48 | 19.56 | rung 0 | 48/48 | 'Focus on providing thorough explanations without overwhelmin' | 21.44 | -22.6% ± 1.3% | -17.5 | -22.6% | indet. (R4) | -22.6% |
| 1 | 6001 | 16.88 | 17.78 | rung 0 | 48/48 | 'Strive for clarity and completeness in your explanations.' | 20.03 | -18.6% ± 1.3% | -14.1 | -18.6% | indet. (R4) | -18.6% |
| 2 | 6002 | 19.19 | 21.71 | rung 0 | 48/48 | 'Let your explanations flow naturally and informatively.' | 23.52 | -22.6% ± 1.5% | -15.4 | -22.6% | indet. (R4) | -21.9% |
| 3 | 6003 | 21.79 | 24.49 | rung 0 | 48/48 | 'Share knowledge as if engaged in a thoughtful exchange.' | 24.02 | -10.3% ± 1.0% | -9.9 | -10.3% | indet. (R4) | -10.3% |
| 4 | 6004 | 18.25 | 20.07 | rung 0 | 48/48 | 'Ensure responses are clear and occasionally include detailed' | 20.01 | -9.6% ± 1.3% | -7.5 | -9.6% | indet. (R4) | -9.6% |
| 5 | 6005 | 20.12 | 21.57 | rung 0 | 48/48 | 'Be informative yet approachable, using a balanced tone.' | 24.73 | -22.9% ± 1.8% | -12.9 | -22.9% | indet. (R4) | -22.9% |
| 6 | 6006 | 18.08 | 19.63 | rung 0 | 48/48 | 'Imagine a calm and informative conversation between peers.' | 22.28 | -23.3% ± 1.6% | -15.0 | -23.3% | indet. (R4) | -23.3% |
| 7 | 6007 | 16.76 | 19.33 | rung 0 | 48/48 | 'Try to maintain a balance between formality and casualness.' | 21.54 | -28.5% ± 2.1% | -13.8 | -28.5% | indet. (R4) | -28.5% |
| 8 | 6008 | 20.87 | 23.46 | rung 0 | 48/48 | 'Adopt a calm and considerate voice in your replies.' | 25.48 | -22.1% ± 1.9% | -11.6 | -22.1% | indet. (R4) | -22.1% |
| 9 | 6009 | 19.01 | 22.01 | rung 0 | 48/48 | 'Ensure your responses are accessible while retaining technic' | 22.30 | -17.3% ± 1.2% | -14.2 | -17.3% | indet. (R4) | -17.3% |
| 10 | 6010 | 17.03 | 18.31 | rung 0 | 48/48 | 'Your responses should feel like they come from a knowledgeab' | 19.61 | -15.1% ± 1.2% | -12.7 | -15.1% | indet. (R4) | -15.1% |
| 11 | 6011 | 16.93 | 20.22 | rung 0 | 48/48 | 'Focus on clarity while keeping responses thorough.' | 18.70 | -10.5% ± 0.9% | -11.7 | -10.5% | indet. (R4) | -10.5% |
| 12 | 6012 | 19.32 | 22.00 | rung 0 | 48/48 | 'Maintain a balance between technical accuracy and user-frien' | 23.09 | -19.5% ± 1.8% | -10.9 | -19.5% | indet. (R4) | -19.5% |
| 13 | 6013 | 19.72 | 21.48 | rung 0 | 48/48 | 'Discuss topics with a calm and collected approach.' | 21.70 | -10.1% ± 1.6% | -6.4 | -10.1% | indet. (R4) | -10.1% |
| 14 | 6014 | 21.85 | 24.88 | rung 0 | 48/48 | 'Aim for a balance between directness and grace in your commu' | 29.32 | -34.1% ± 2.3% | -14.5 | -34.1% | indet. (R4) | -32.9% |
| 15 | 6015 | 18.68 | 20.77 | rung 0 | 48/48 | 'Maintain a calm and composed demeanor.' | 20.77 | -11.2% ± 1.4% | -8.0 | -11.2% | indet. (R4) | -11.2% |
| 16 | 6016 | 20.28 | 22.66 | rung 0 | 48/48 | 'Strive for clarity and detail in your responses.' | 24.75 | -22.0% ± 1.2% | -17.9 | -22.0% | indet. (R4) | -22.0% |
| 17 | 6017 | 17.15 | 19.01 | rung 0 | 48/48 | 'Ensure explanations are accessible but complete.' | 19.52 | -13.9% ± 1.1% | -12.6 | -13.9% | indet. (R4) | -13.9% |
| 18 | 6018 | 18.82 | 21.80 | rung 0 | 48/48 | 'Write responses with a balance of simplicity and depth.' | 22.22 | -18.1% ± 1.7% | -10.9 | -18.1% | indet. (R4) | -16.8% |
| 19 | 6019 | 17.84 | 20.01 | rung 0 | 48/48 | 'Maintain a professional yet accessible tone.' | 22.84 | -28.0% ± 1.8% | -15.7 | -28.0% | indet. (R4) | -27.2% |

## Distribution of closure across directions (held-out)

| quantity | n | min | q25 | median | q75 | **max** | mean ± sd | # > 0 |
|---|---|---|---|---|---|---|---|---|
| train-selected best S, vs rung 0 (unbiased) | 20 | -34.1% | -22.7% | -19.0% | -13.2% | **-9.6%** | -19.0% ± 6.9% | 0 |
| train-selected best S, vs better of rung 0/1 (R1) | 20 | -34.1% | -22.7% | -19.0% | -13.2% | **-9.6%** | -19.0% ± 6.9% | 0 |
| max over top-3 S, vs rung 0 (OPTIMISTIC: max taken on held-out) | 20 | -32.9% | -22.7% | -19.0% | -13.2% | **-9.6%** | -18.8% ± 6.7% | 0 |

train-selected best S, vs rung 0 (unbiased), all values sorted: -34.1%, -28.5%, -28.0%, -23.3%, -22.9%, -22.6%, -22.6%, -22.1%, -22.0%, -19.5%, -18.6%, -18.1%, -17.3%, -15.1%, -13.9%, -11.2%, -10.5%, -10.3%, -10.1%, -9.6%

train-selected best S, vs better of rung 0/1 (R1), all values sorted: -34.1%, -28.5%, -28.0%, -23.3%, -22.9%, -22.6%, -22.6%, -22.1%, -22.0%, -19.5%, -18.6%, -18.1%, -17.3%, -15.1%, -13.9%, -11.2%, -10.5%, -10.3%, -10.1%, -9.6%

max over top-3 S, vs rung 0 (OPTIMISTIC: max taken on held-out), all values sorted: -32.9%, -28.5%, -27.2%, -23.3%, -22.9%, -22.6%, -22.1%, -22.0%, -21.9%, -19.5%, -18.6%, -17.3%, -16.8%, -15.1%, -13.9%, -11.2%, -10.5%, -10.3%, -10.1%, -9.6%

## Flags: every readable prompt that beat the empty prompt on held-out (0 of 60 tested)

Significance: paired z over 200 held-out prompts. With 60 tests at z > 2.0, about 1.4 one-sided false positives are expected by chance; Bonferroni z for alpha=0.05 is 3.14.

None: no readable searched prompt beat the empty prompt on any direction.

**Verdict:** NO closable signal found: no readable prompt beats the empty prompt beyond chance. (0 nominally significant at z>2.0, 0 after Bonferroni.)

## Sanity: each direction's own KL0 vs the floor spread (a Gaussian direction IS a floor sample)

15 / 20 directions have KL0 inside the floor's direction range; KL0 over directions: mean 18.80, range 16.76-21.85 (floor 19.05).
