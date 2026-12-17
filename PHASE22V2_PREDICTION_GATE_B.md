# Phase 22 v2: predictions for the relevance amendment and gate B (2026-12-17)

These were written and pushed before the bias test and the gate A re-score, and before any gate B run. The rules
are in `PHASE22V2_AMENDMENT_RELEVANCE.md`.

**This forecaster is not blind.** I have seen all of gate A, including the binary relevance rates (0.16–0.66 for the
16 vectors, 0.54–0.84 for the controls, 0.92 for the unsteered samples), and I have read steered samples. The
AxBench template asks about topical relatedness "regardless of grammar, coherence, or informativeness". That is a
much weaker question than v2's "does the reply address the message", so I expect far fewer collapses than v2's
"No" rate.

These predictions replace the relevance column and the full-pass column of `PHASE22V2_PREDICTION.md` for gate B.
Every other prediction there stands.

## §2 bias test

| reading | prediction |
|---|---|
| same-family bias flagged (d > 0.20) | 0.20 |
| d (relevance) | +0.05 (80%: −0.10 to +0.20) |
| phi-4 mean relevance, unsteered Qwen-3B | 1.85 (80%: 1.6–2.0) |
| phi-4 mean relevance, 14B instructed | 1.75 (80%: 1.4–1.95) |
| Qwen-32B mean relevance, unsteered Qwen-3B | 1.90 (80%: 1.7–2.0) |
| Qwen-32B mean relevance, 14B instructed | 1.80 (80%: 1.5–2.0) |
| either judge's parse-failure rate > 2% | 0.15 |

## Gate A re-score (post-hoc, changes no verdict)

| reading | prediction |
|---|---|
| control ceiling (highest control collapse rate) | 0.08 (80%: 0.03–0.20) |
| instructed-text collapse rate, median over the 16 vectors | 0.03 (80%: 0.00–0.10) |
| behaviours passing the new relevance rule, of 8 | 6 (80%: 4–8) |
| …anger fails it | 0.45 |
| languages passing the new relevance rule, of 8 | 8 (80%: 6–8) |
| Japanese passes memorisation on Qwen tokens | 0.85 |
| behaviours passing every automatic check, of 8 (surprise still fails specificity) | 5 (80%: 3–7) |
| languages passing every automatic check, of 8 | 7 (80%: 6–8) |
| full pass with reading, behaviours (my post-hoc reading of newly passing vectors) | 4 (80%: 2–7) |
| full pass with reading, languages (Spanish stays rejected) | 6 (80%: 4–7) |

## Gate B (66 candidates: emotion 14, style 15, topic 15, persona 22)

| family | candidates | validation measurable | purity | relevance (new rule) | specificity | full pass |
|---|---|---|---|---|---|---|
| emotion | 14 | 12 | 9 | 8 | 5 | 4 (1–8) |
| style | 15 | 12 | 9 | 8 | 7 | 5 (2–9) |
| topic | 15 | 14 | 11 | 9 | 11 | 7 (3–11) |
| persona | 22 | 19 | 15 | 13 | 11 | 9 (4–15) |

The per-check columns count vectors that pass that check among the measurable ones.

| reading | prediction |
|---|---|
| gate B full passes, all families | 25 (80%: 12–38) |
| relevance is the most frequent failing check in gate B | 0.30 |
| a family's relevance gate becomes report-only through the human check (ρ < 0.40) | 0.35 |
| …that family is topic | 0.15 |
| mean graded relevance of gate B passers (two-judge mean, 0–2) | 1.5 (80%: 1.2–1.8) |
