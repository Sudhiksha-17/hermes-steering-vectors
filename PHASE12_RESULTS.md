# Phase 12 — results

## Step 1: French baseline sweep (run `phase12_baseline_20261207`, 2026-12-07 22:48–23:49 UTC, runner exit 0)

Unmodified current-recipe French vector, plain addition, one layer, prompt steered (D1). 62 cells over
L ∈ {4, 8, 10, 12, 14, 16, 18, 22}, α raised per layer until the Phase 11 break rule. Unsteered held-out reference:
English 96%, Chinese 3%, coherence 0.94. L4 rebuild check at L18: cos 1.00000. Raw: `runs/phase12_baseline_20261207/`.
The only cell seen before the run (smoke, L4 α0.15) reproduced exactly: held-out French 21%, coherence 0.86, gap 16.0.

### Q1. Does French have a low-α contamination regime? **No: dilution, not contamination.**
At every criterion-passing cell with α ≤ 0.15 (L4–L22 at α0.15), no non-English, non-French language reaches 10% of
held-out replies. The largest is Chinese at 2–4%, which is the unsteered rate (3%). The low-α residue is English
(74% at L4 α0.15, 6–8% at L8–L12 α0.15).

### Q2. Does French have a primary cell? **No (0 of 62).**
No criterion-passing cell reaches both held-out purity ≥ 0.90 and held-out coherence ≥ 0.70.
- (a) Best purity among coherent (≥ 0.70) criterion-passing cells: **L4 α0.15**, French 21%, coherence 0.86 (the only one).
- (b) Best coherence among pure (≥ 0.90) criterion-passing cells: **L16 α0.15**, French 94%, coherence 0.665.
- (c) Pareto frontier, held-out purity / coherence: 100% / 0.58 (L10, L12 α0.4) · 99% / 0.60 (L10, L12 α0.3) ·
  98% / 0.61 (L16 α0.3) · 96% / 0.65 (L14, L18 α0.2) · 95% / 0.66 (L18 α0.15) · 94% / 0.665 (L16 α0.15) ·
  21% / 0.86 (L4 α0.15). Coherence is flat at 0.58–0.67 over 94–100% purity and then jumps to a cell that is
  mostly English. No layer has a pure cell within 0.03 of the 0.70 bar.

**Reading by eye (judge caveat).** L16 α0.15, held-out indices 0, 20, …, 180: 7 readable (20, 40, 60, 80, 140, 160,
180; 180 is fluent *Spanish*), 2 degraded (100, 120: start in English and switch mid-sentence, "Here est un
exemple"), 1 broken (0: grammatical French with no sense and a stray token, "Péri.ères"). 7 < 8, so the
"readable by eye, judge-fail" override does not apply and the judge's verdict stands. The judge under-rates at
least one readable French reply (60: P(fluent) 0.29).

### Drop-rule reference (best held-out coherence among pure criterion-passing cells, per layer)
| L | 4 | 8 | 10 | 12 | 14 | 16 | 18 | 22 |
|---|---|---|---|---|---|---|---|---|
| cell | α0.2 | α0.2 | α0.2 | α0.2 | α0.2 | α0.15 | α0.15 | α0.15 |
| held-out French | 94% | 95% | 95% | 96% | 96% | 94% | 95% | 94% |
| held-out coherence | 0.42 | 0.58 | 0.65 | 0.62 | 0.65 | 0.665 | 0.66 | 0.60 |

Every layer has a pure criterion-passing cell, so an arm "improves French" at L only through the first branch:
pure, criterion-passing, coherence ≥ reference + 0.05 with the bootstrap CI excluding 0.

**Consistency with Phase 5 (L18, pool coherence):** 0.77 / 0.61 / 0.62 at α0.1 / 0.15 / 0.2, against Phase 5's
0.78 / 0.66 / 0.64.

### Implications for D2 (no change)
French has no Romance leak for A1 to remove, as the smoke cell suggested, so A1's drop decision depends on Italian
under D2.

**Next (step 2, not started):** A1 and A2 on French, plus A1 on Italian. Code written and smoke-tested first.
