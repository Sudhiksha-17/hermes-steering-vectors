# Phase 24 predictions (2026-12-19, before any Phase 24 computation)

- **What I had seen when writing these:**
  - Phase 21 run B: held-out languages were named as their nearest training language.
  - Phase 22 v2 gate B: two half-data vectors for one behaviour had a median cosine of 0.24, and D 0.68.
  - Phase 23a screening on the 3B with 14B texts at 0.6 × residual norm: 13 of 24 training and 1 of 6 held-out
    languages passed. Failures were mostly coherence (Swedish, Finnish, Tagalog, Hungarian, Danish, Greek) and
    presence (Arabic, Czech, Romanian, Hindi, Hebrew, Thai).
  - A code smoke test on the 7B with 3-step vectors. It says nothing about results.
  - Nothing from the real Phase 24 run.
- **Probabilities** are my confidences. Ranges are 80% intervals. Everything after step 1 is conditional on the
  step 1 gate passing.
- The same numbers are in `report_24.py` (`PRED`), so `PHASE24_RESULTS.md` can print predictions against outcomes.

## Step 1

| reading | prediction |
|---|---|
| step 1 gate passes | **0.45** |
| chosen α = 0.4 / 0.6 / 0.8 | 0.45 / 0.40 / 0.15 |
| FineWeb-2 training candidates passing (of 24) | 17 (80%: 11–22) |
| FineWeb-2 held-out passing (of 6) | 4 (80%: 2–6) |
| 14B-text training candidates passing (of 23 with texts) | 14 (80%: 8–20) |
| step 2 uses FineWeb-2 | 0.85 |
| FineWeb-2 seed agreement: median cosine | 0.75 (80%: 0.50–0.90) |
| FineWeb-2 seed agreement: median cross-scored D (nats/token) | 0.15 (80%: 0.05–0.40) |
| 14B seed agreement: median cosine | 0.45 (80%: 0.25–0.70) |
| 14B seed agreement: median cross-scored D | 0.40 (80%: 0.15–0.90) |
| more FineWeb failures from coherence than from presence | 0.65 |
| the English web-style control has a strong effect of its own (NLL gap > 0.5 or degeneracy in ≥ 3 of 5) | 0.30 |

**Why I expect FineWeb seeds to agree better than gate B's half-vectors:** the seeds share 80% of 512 windows,
whereas gate B's halves were disjoint and had 32 positives each. The 14B seeds share 80% of at most 64.

## Rows (conditional on the gate passing)

| design | G | P | N |
|---|---|---|---|
| A (encoder) | 0.08 | 0.30 | 0.62 |
| B (placeholder + LoRA) | 0.20 | 0.40 | 0.40 |

| design comparison | probability |
|---|---|
| B adopted | 0.30 |
| A adopted | 0.10 |
| no difference | 0.60 |
| both designs row N | 0.30 |

## Naming (conditional)

| reading | A | B |
|---|---|---|
| held-out naming, pooled | 0.08 (80%: 0.00–0.35) | 0.25 (80%: 0.00–0.65) |
| …easy languages | 0.10 | 0.35 |
| …hard languages | 0.05 | 0.15 |
| lookup control, held-out | 0.00 (80%: 0.00–0.05) | 0.00 (80%: 0.00–0.05) |
| seed 4 (training languages) | 0.90 (80%: 0.70–1.00) | 0.95 (80%: 0.80–1.00) |
| seed 0 (training languages) | 0.97 | 0.98 |
| seed-averaged minus single-seed held-out naming | +0.03 (80%: −0.05 to +0.15) | +0.03 (80%: −0.05 to +0.15) |

**My reasoning:**
- Design B lets the 7B read the vector with its own layers, and the vector lives in the same model's residual
  basis. So B has a real chance to map an unseen language direction onto a language name it knows.
- Design A's encoder has only 24 training points to learn a map from 3,584 dimensions, so it will mostly interpolate
  to a training name.

## Closure (conditional; closure points, pooled over screened held-out languages, seed-0 vector)

| reading | A | B |
|---|---|---|
| prompt − nearest neighbour | −5 (80%: −15 to +3) | −1 (80%: −10 to +8) |
| prompt − oracle | −15 (80%: −35 to −3) | −8 (80%: −25 to 0) |
| oracle closure | 85 (80%: 65–98) | (same) |
| NN closure | 70 (80%: 45–90) | (same) |

## Scaling and seed averaging (conditional)

| reading | prediction |
|---|---|
| design B scaling verdict "flat" | 0.75 |
| shape | held-out naming rises from 6 to 12 languages, then plateaus (0.5); monotone rise (0.2); flat or noisy (0.3) |
| seed-averaged minus seed-0 closure (B) | +2 (80%: −3 to +8) |
