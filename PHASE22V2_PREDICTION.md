# Phase 22 v2 predictions (pushed before any run)

The spec is `PHASE22_V2_SPEC.md`, and implementation choices are in `PHASE22V2_AMENDMENTS.md`. All of 22d and 22e
was seen before these predictions.

## Row

| row | prediction |
|---|---|
| K0 (a control passes purity, or a placeholder target) | 0.25 |
| K1 (≥ 50 frozen, ≥ 10 persona, no fallback) | 0.10 |
| K2 | 0.35 |
| K3 | 0.30 |

**Why K0 is high.** The shuffle controls are half positives from 5 of the 8 replication behaviours. Those 5 often
include 2 or more of the positive-valence cluster (joy, enthusiastic, surprise), which 22e showed is behaviourally one
cluster. A blended vector may well produce cheerful text that phi-4 accepts as joy in ≥ 50% of samples. Writer
controls alone: 0.05.

## The 22e replication (gate A)

This is **the expectation the overnight step-3 check uses: ≥ 4 of 8 behaviours and ≥ 7 of 8 languages pass the full
§7 screen, reading included.**

| reading | prediction |
|---|---|
| behaviours passing the full §7 screen (of 8) | 5 (80%: 2–7) |
| languages passing the full §7 screen (of 8) | 7 (80%: 6–8) |
| P(the expectation is met: ≥ 4 behaviours and ≥ 7 languages) | 0.55 |
| behaviours passing on 22e's criteria (purity, coherence, non-degeneracy) | 7 (80%: 5–8) |
| languages passing on 22e's criteria | 8 (80%: 7–8) |
| validation: replication behaviours with phi-4 accuracy ≥ 0.90 (amplified texts) | 7 of 8 (80%: 4–8) |
| surprise fails specificity (it is chosen as joy) | 0.70 |
| at least one topic vector (food, space, ocean) fails relevance | 0.45 |
| any replication vector fails memorisation | 0.10 |

## Controls

| reading | prediction |
|---|---|
| any control passes purity for any label (K0) | 0.25 |
| any writer control passes purity | 0.05 |
| controls pass coherence (NLL ≤ 3.0), of 10 | 9 |
| controls pass relevance, of 10 | 9 |

## §7 pass counts per family (full screen with reading; gates A and B)

| family | candidates | validation measurable | purity | coherence | relevance | specificity | memorisation | full pass |
|---|---|---|---|---|---|---|---|---|
| language | 8 | n/a | 8 | 8 | 8 | n/a | 8 | 7 (6–8) |
| emotion | 18 | 14 | 11 | 15 | 15 | 8 | 18 | 6 (2–11) |
| style | 16 | 12 | 9 | 14 | 14 | 9 | 16 | 6 (2–10) |
| topic | 18 | 16 | 13 | 15 | 10 | 14 | 18 | 7 (3–13) |
| persona | 22 | 19 | 15 | 17 | 18 | 13 | 22 | 11 (5–17) |

The per-check columns count vectors that pass that check among those screened. They are point estimates with wide
uncertainty.

| reading | prediction |
|---|---|
| phi-4 fails validation for a whole family | 0.07 |
| mutual-confusion pairs | 3 (80%: 1–6) |
| …at least one in emotion | 0.75 |
| …at least one in style | 0.40 |
| …at least one in persona | 0.35 |
| persona vectors surviving §7 | 11 (80%: 5–17) |
| the topic fallback triggers (< 6 persona) | 0.15 |
| vectors frozen after §8 and §11 | 34 (80%: 18–50) |

## §9 orthogonality add-on (8 replication behaviours)

| reading | prediction |
|---|---|
| median cosine M4 · DiffMean (v2 texts) | 0.10 |
| the remainder passes purity for ≥ 6 of 8 | 0.65 |
| the DiffMean-parallel component passes purity for ≥ 6 of 8 | 0.10 |
| outcome "the remainder carries the behaviour, the parallel component does not" | 0.60 |
| outcome "both carry it" (many directions work) | 0.15 |
| outcome "neither component alone carries it" | 0.20 |

## Pilot, targets, cost

| reading | prediction |
|---|---|
| the pilot keeps the incumbent (14B) | 0.80 |
| incumbent's pilot count (vectors with a proposal ≥ rung 2, of 8) | 4 (80%: 2–7) |
| rung-2-only vectors, per family: emotion / style / topic / persona / language | 40% / 45% / 40% / 35% / 50% |
| "no prompt equivalent" drops | 2 (80%: 0–6) |
| M4 training time per vector | 20 s (80%: 10–45) |
| projected training cost, 92 vectors | 0.5 GPU h (80%: 0.25–1.2) |
| cost check exceeds 15 GPU h | 0.01 |
