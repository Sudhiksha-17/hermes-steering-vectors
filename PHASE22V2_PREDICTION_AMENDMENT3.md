# Phase 22 v2: predictions for amendment 3, gates B to D (2026-12-18)

- **When written:** before any gate B computation, and pushed with `PHASE22V2_AMENDMENT_3.md`.
- **What they replace:** the gate B predictions in `PHASE22V2_PREDICTION_GATE_B.md` and
  `PHASE22V2_PREDICTION_AMENDMENT2.md`. Those checks no longer gate.
- **This forecaster is not blind.**
  - I have seen all of gate A and both re-scores.
  - **NLL:** gate A's steered median NLLs (full length) were 2.47–3.02 for behaviours and 2.0–2.6 for languages.
    Unsteered 3B samples score about 1.9.
  - **Calibration:** in amendment 2 I was too optimistic: I forecast 7 full passes and got 2.

## Reasoning in brief

- **G1 is the binding gate.**
  - The 3B's own instructed samples should score close to its unsteered NLL: about 2.0–2.3 for behaviours, and
    lower if it ignores the instruction.
  - Against 14B references (2.0–2.5), 9 of 16 gate A vectors failed NLL. Against the 3B's own text, the gaps should
    be wider, not narrower.
  - **Persona is the exception I expect.** Instructed pirate or Shakespearean text is itself high-NLL, so persona
    references are high.
- **For languages, the 3B often under-complies with the elicit prompt.**
  - Where it does, its NLL and lingua references both fall. A low NLL reference makes G1 harder; a low lingua
    reference makes the lingua check easier.
- **G2 should mostly pass.**
  - D between two different behaviours should be large.
  - The seed-pair reference (half-data retrainings, 95th percentile) is deliberately high.
  - I expect failures in the positive-valence emotion cluster (joy, gratitude, hope, amusement, pride, awe), in
    style near-synonyms (casual and enthusiastic, confident and urgent), and among a few persona pairs (pirate and
    cowboy, wizard and medieval knight).

## G1 and G2 per family (all 82 candidates, point estimates)

| family | candidates | G1 pass | G2 pass | G1 and G2 | after G4 |
|---|---|---|---|---|---|
| language | 8 | 3 (80%: 1–6) | 8 (80%: 7–8) | 3 | 3 |
| emotion | 18 | 4 (80%: 1–9) | 12 (80%: 8–16) | 3 | 3 |
| style | 16 | 5 (80%: 2–9) | 12 (80%: 8–15) | 4 | 4 |
| topic | 18 | 6 (80%: 2–11) | 15 (80%: 11–18) | 5 | 5 |
| persona (held out) | 22 | 7 (80%: 3–13) | 15 (80%: 10–20) | 5 | 5 |
| **total** | 82 | **25 (80%: 12–42)** | **62 (80%: 50–74)** | **20** | **20 (80%: 9–36)** |

## Gate B readings

| reading | prediction |
|---|---|
| seed-pair reference (95th percentile of D(A‖B)), nats per token | 0.35 (80%: 0.15–0.70) |
| median D(v‖u) to the nearest neighbour, nats per token | 0.9 (80%: 0.4–1.8) |
| mutual-failure pairs | 4 (80%: 1–10), mostly emotion |
| G4 rejects any G1+G2 passer | 0.25 |
| my blind guesses right, share of pairs (3B reference) | 0.75 (80%: 0.55–0.95) |
| a control passes G1 and G2 (flagged) | 0.30 (writer controls are near-neutral, so their G1 is easy; G2 decides) |
| the persona fallback triggers (< 6 persona pass G1, G2, G4) | 0.55 |
| split audit drops at least one training vector | 0.30 |
| at least one gate A vector passes G1 that failed coherence in re-score 2 | 0.35 |
| food and French both pass G1 again on fresh samples | 0.30 |
| borderline vectors (any gating interval crosses its bar) | 10 (80%: 5–18) |
| **row at gate B: K3 (< 35 survivors)** | **0.80** |
| row at gate B: K2 | 0.17 |
| row at gate B: K1 | 0.03 |

**If K3 comes, gate B stops (part 7), and the gate C and D predictions below are not tested.**

## Gates C and D (conditional on reaching them)

| reading | prediction |
|---|---|
| size of the random null | 20 directions (fixed) |
| null relative reduction 100·(B − KL_best)/B, median | −10% (80%: −40% to +3%) |
| null 95th percentile (the G3 bar) | +2% (80%: −5% to +12%) |
| G3 pass rate among gate B survivors | 0.85 (80%: 0.65–0.97) |
| G3 pass rate, languages | 1.00 |
| G3 pass rate, behaviours | 0.80 |
| "no prompt equivalent" set size | 3 (80%: 0–8) |
| G3 borderline vectors (interval crosses the bar) | 3 (80%: 1–7) |

**Why the null should sit near zero or below.** In Phase 1b, a random direction's best rung-4 prompt scored 24.8
nats against 9.5 with no prompt. A proposer that cannot see the behaviour tends to propose prompts that move the
distribution somewhere specific, and that is worse than leaving it alone.
