# Phase 23a predictions (2026-12-18, before any 23a computation)

- **What I had seen when writing these:** Phase 21 run B (held-out German and Korean were named as their nearest
  training language; naming 0) and Phase 22 v2 up to gate B's G1. There, M4 topic vectors at 35.59 had phi-4
  present rates of about 0.6–0.85, and 62 of 82 candidates passed the 3B-instructed coherence check.
- **Probabilities** are my confidences. Ranges are 80% intervals.

## Screening

| reading | prediction |
|---|---|
| training languages passing (of 24) | 22 (80%: 18–24) |
| held-out languages passing (of 6) | 6 (80%: 5–6) |
| training topics passing (of 160) | 125 (80%: 90–150) |
| held-out topics passing (of 40) | 31 (80%: 22–38) |
| a §5 hard stop triggers | 0.15 (most likely topics, through the bge presence test) |
| topics fail presence more often than coherence | 0.65 |

## Rows

| family | G | P | N | N/A (hard stop) |
|---|---|---|---|---|
| languages | 0.20 | 0.35 | 0.42 | 0.03 |
| topics | 0.25 | 0.40 | 0.23 | 0.12 |

**Why I am not more optimistic.**
- With 24 training languages, the nearest training language is still a different language for every held-out one.
  An encoder that interpolates in vector space has no way to produce a name it never saw as a target, except through
  T's own prior over language names.
- Topics have far more training points and more varied names, so partial generalisation (naming a related topic) is
  likelier. Exact naming of a never-seen topic is still hard.

## Naming

| reading | languages | topics |
|---|---|---|
| held-out naming (topics: exact or bge ≥ 0.80) | 0.25 (80%: 0.00–0.60) | 0.30 (80%: 0.05–0.65) |
| …easy languages / hard languages | 0.35 / 0.15 | — |
| …topics, exact match only | — | 0.15 (80%: 0.00–0.45) |
| lookup control, held-out naming | 0.00 (80%: 0.00–0.05) | 0.04 (80%: 0.00–0.12) |
| in-distribution naming (training seed 0) | 0.95 | 0.85 |
| invariance naming (training seed 4) | 0.90 | 0.75 |
| seed-4 naming more than 0.20 below seed 0 | 0.15 | 0.25 |
| zero-vector greedy names a behaviour | 0.85 (it names one of the training behaviours) | 0.85 |

## Closure (held-out cells)

| reading | languages | topics |
|---|---|---|
| pooled encoder − nearest neighbour, closure points | +2 (80%: −8 to +15) | +3 (80%: −5 to +12) |
| …≥ +2 SE | 0.25 | 0.30 |
| pooled encoder − oracle | −15 (80%: −40 to 0) | −12 (80%: −30 to +2) |
| oracle (rung 2) closure, mean over cells | 55 (80%: 35–75) | 25 (80%: 5–45) |
| nearest-neighbour closure, mean over cells | 10 (80%: −20 to 35) | 5 (80%: −10 to 20) |
| easy languages: encoder − NN larger than hard | 0.55 | — |

## Paraphrase check

| reading | prediction |
|---|---|
| share of paraphrases with train KL worse than rung 2 | 0.65 (80%: 0.40–0.85) |
| mean paraphrase − rung 2 train KL, nats | +1.5 (80%: −1 to +5) |
| behaviours that keep all 7 paraphrases after the filters | 0.85 of behaviours |
