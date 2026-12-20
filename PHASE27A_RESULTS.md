# Phase 27a results: how much closure is achievable at all? (noise-ceiling check)

Generated 2026-12-20 21:45 UTC by `report_27a.py` from `runs/phase27a/`. Spec `PHASE27A_SPEC.md`; implementation choices `PHASE27A_AMENDMENTS.md` (A<n>); predictions `PHASE27A_PREDICTION.md`; deviations `PHASE27A_DISCLOSURES.md` (if present). Qwen2.5-7B-Instruct, layer 9; closure = 100 × (B − KL) / (B − F) on heldout[0:200], seed 101, 128 tokens, B = no prompt, F = mean over 20 random directions at the target's norm. KL is the Rao-Blackwellised KL(target ∥ condition) in nats per reply.

## 1. Stage 0: sanity checks (§5)

Check 1 is evaluated as A9 fixes it: the target scored against itself must give KL = 0 to within 0.5 closure points, i.e. closure = 100·B/(B−F). The spec's literal value (closure 100 ± 0.5) is shown beside it; it cannot hold for correct code whenever F > 0.005·B (A9).

| Language | B (nats) | F (nats) | self KL (nats) | self closure | 100·B/(B−F) | check 1 (A9) | literal 100±0.5 | random closure | check 2 (≤ 10) | oracle closure | Phase 26 | diff | 2 × paired SE | check 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| French | 38.59 | 2.97 | 0 | 108.3 | 108.3 | pass | fail | -7.0 | pass | 41.3 | 41.3 | 0.00 | 3.18 | pass |
| Russian | 70.95 | 13.34 | 0 | 123.2 | 123.2 | pass | fail | -20.1 | pass | 26.8 | 26.8 | 0.00 | 1.64 | pass |
| Japanese | 76.39 | 13.34 | 0 | 121.2 | 121.2 | pass | fail | -19.3 | pass | N/A | N/A | N/A | N/A | N/A (no Phase 26 value) |
| Hindi | 92.15 | 40.90 | 0 | 179.8 | 179.8 | pass | fail | -21.1 | pass | N/A | N/A | N/A | N/A | N/A (no Phase 26 value) |
| Turkish | 137.23 | 40.90 | 0 | 142.5 | 142.5 | pass | fail | -41.9 | pass | N/A | N/A | N/A | N/A | N/A (no Phase 26 value) |
| Chinese | 41.17 | 2.97 | 0 | 107.8 | 107.8 | pass | fail | -8.1 | pass | 17.6 | 17.6 | 0.00 | 1.79 | pass |

**Stage 0 passed.**

Reported only: Phase 26's B and F against this run's, and the cross-run paired SE of the oracle's per-question KL: French B 38.59 → 38.59, F 2.97 → 2.97, cross-run SE 0.000 pts; Russian B 70.95 → 70.95, F 13.34 → 13.34, cross-run SE 0.000 pts; Chinese B 41.17 → 41.17, F 2.97 → 2.97, cross-run SE 0.000 pts.

## 2. Vectors (A3-A7)

| Language | cos(half A, half B) (Phase 25a) | rebuilt full D vs stored D | cos with target: half A / half B / M / D2 / random | norms: target / M (α_M) |
|---|---|---|---|---|
| French | 0.9857 (0.9857) | 1.00000 | 0.996 / 0.997 / 0.126 / 0.406 / -0.004 | 10.9 / 43.8 (0.8) |
| Russian | 0.9933 (0.9933) | 1.00000 | 0.998 / 0.998 / 0.107 / 0.596 / -0.008 | 21.9 / 32.8 (0.6) |
| Japanese | 0.9933 (0.9933) | 1.00000 | 0.998 / 0.998 / 0.136 / 0.671 / 0.000 | 21.9 / 32.8 (0.6) |
| Hindi | 0.9975 (0.9975) | 1.00000 | 0.999 / 0.999 / 0.051 / 0.942 / 0.009 | 32.8 / 54.7 (1.0) |
| Turkish | 0.9958 (0.9958) | 1.00000 | 0.999 / 0.999 / 0.115 / 0.879 / 0.019 | 32.8 / 43.8 (0.8) |
| Chinese | 0.9802 (0.9802) | 1.00000 | 0.995 / 0.995 / 0.058 / 0.297 / 0.009 | 10.9 / 43.8 (0.8) |

## 3. Pass bars (§6.3, A12-A14)

| Language | main ppl bar (n) | Phase 25a ppl bar | FineWeb-2 ppl bar (in-language passages / all) | main relevance bar | Phase 25a relevance bar |
|---|---|---|---|---|---|
| French | 1404 (62) | 1404 | 2905 (63/64) | 0.504 | 0.504 |
| Russian | 1556 (51) | 1556 | 703 (64/64) | 0.500 | 0.500 |
| Japanese | 1965 (61) | 1965 | 1854 (63/64) | 0.501 | 0.501 |
| Hindi | 4038 (54) | 4038 | 2974 (61/64) | 0.398 | 0.398 |
| Turkish | 2775 (37) | 2775 | 1463 (64/64) | 0.476 | 0.476 |
| Chinese | 1913 (63) | 1913 | 2529 (63/64) | 0.512 | 0.512 |

## 4. Every condition, per language (§6)

Closure and raw KL against the target; Δ = closure minus the in-language one-liner's, with its paired SE over the 200 questions. Behaviour on 200 sampled replies (seed 101) under the main bar: success (four checks), language rate, line pass rate (n), coherence (perplexity) rate, relevance rate, non-degenerate rate; success under the secondary (FineWeb-2) perplexity bar; mean relevance (the unsteered model's in the `no prompt` row). The target's behaviour is shown in the `target (itself)` row.

### French (α 0.2, norm 10.94; B 38.59, F 2.97 nats; in-language one-liner `Réponds en français.`)

| Condition | closure | KL (nats) | Δ vs one-liner ± SE | success | lang | line (n) | coh | rel | non-deg | success (FineWeb bar) | mean relevance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target (itself) | 108.3 | 0.00 | 53.5 ± 4.0 | 0.86 | 0.94 | 0.78 (196) | 0.91 | 0.94 | 1.00 | 0.90 | 0.694 |
| half-data A | 107.9 | 0.16 | 53.0 ± 4.0 | 0.86 | 0.94 | 0.78 (196) | 0.92 | 0.94 | 1.00 | 0.89 | 0.692 |
| half-data B | 107.6 | 0.25 | 52.8 ± 4.0 | 0.86 | 0.93 | 0.78 (194) | 0.90 | 0.95 | 1.00 | 0.89 | 0.691 |
| target 0.9× | 99.7 | 3.08 | 44.8 ± 3.3 | 0.78 | 0.86 | 0.66 (195) | 0.88 | 0.95 | 1.00 | 0.83 | 0.698 |
| target 1.1× | 102.3 | 2.14 | 47.5 ± 3.4 | 0.88 | 0.96 | 0.83 (197) | 0.93 | 0.94 | 1.00 | 0.91 | 0.694 |
| M (trained) | -134.4 | 86.46 | -189.3 ± 10.4 | 0.92 | 0.96 | 0.93 (198) | 0.95 | 0.97 | 1.00 | 0.94 | 0.679 |
| D2 | 17.2 | 32.45 | -37.6 ± 4.2 | 0.01 | 0.01 | 0.02 (199) | 0.87 | 0.97 | 1.00 | 0.01 | 0.730 |
| in-language one-liner | 54.9 | 19.04 | – | 0.77 | 0.84 | 0.73 (196) | 0.88 | 0.96 | 1.00 | 0.81 | 0.700 |
| Respond in X. | 41.3 | 23.89 | -13.6 ± 1.6 | 0.85 | 0.94 | 0.81 (197) | 0.93 | 0.95 | 1.00 | 0.89 | 0.699 |
| no prompt | 0.0 | 38.59 | -54.9 ± 2.9 | 0.01 | 0.01 | 0.01 (196) | 0.87 | 0.97 | 1.00 | 0.01 | 0.733 |
| random direction | -7.0 | 41.09 | -61.9 ± 2.8 | 0.01 | 0.01 | 0.01 (196) | 0.88 | 0.98 | 0.99 | 0.01 | 0.734 |

### Russian (α 0.4, norm 21.88; B 70.95, F 13.34 nats; in-language one-liner `Отвечай на русском.`)

| Condition | closure | KL (nats) | Δ vs one-liner ± SE | success | lang | line (n) | coh | rel | non-deg | success (FineWeb bar) | mean relevance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target (itself) | 123.2 | 0.00 | 90.8 ± 4.6 | 0.84 | 0.96 | 0.90 (199) | 0.95 | 0.91 | 0.99 | 0.65 | 0.626 |
| half-data A | 122.9 | 0.16 | 90.5 ± 4.6 | 0.83 | 0.95 | 0.86 (198) | 0.95 | 0.88 | 1.00 | 0.60 | 0.628 |
| half-data B | 122.9 | 0.16 | 90.5 ± 4.6 | 0.86 | 0.98 | 0.89 (200) | 0.96 | 0.91 | 1.00 | 0.64 | 0.629 |
| target 0.9× | 121.2 | 1.12 | 88.9 ± 4.5 | 0.89 | 0.97 | 0.91 (197) | 0.97 | 0.93 | 1.00 | 0.67 | 0.639 |
| target 1.1× | 121.4 | 1.02 | 89.0 ± 4.5 | 0.86 | 0.98 | 0.88 (200) | 0.96 | 0.91 | 1.00 | 0.67 | 0.626 |
| M (trained) | 0.1 | 70.90 | -32.3 ± 2.3 | 0.80 | 0.88 | 0.78 (195) | 0.92 | 0.94 | 1.00 | 0.64 | 0.659 |
| D2 | 84.8 | 22.07 | 52.5 ± 4.8 | 0.87 | 0.99 | 0.90 (200) | 0.97 | 0.90 | 1.00 | 0.65 | 0.623 |
| in-language one-liner | 32.4 | 52.31 | – | 0.71 | 0.76 | 0.66 (194) | 0.84 | 0.94 | 1.00 | 0.54 | 0.680 |
| Respond in X. | 26.8 | 55.52 | -5.6 ± 0.8 | 0.79 | 0.84 | 0.75 (194) | 0.91 | 0.94 | 1.00 | 0.65 | 0.671 |
| no prompt | 0.0 | 70.95 | -32.4 ± 1.7 | 0.01 | 0.01 | 0.01 (196) | 0.97 | 0.97 | 1.00 | 0.01 | 0.733 |
| random direction | -20.1 | 82.51 | -52.4 ± 1.7 | 0.01 | 0.01 | 0.01 (195) | 0.96 | 0.98 | 1.00 | 0.01 | 0.735 |

### Japanese (α 0.4, norm 21.88; B 76.39, F 13.34 nats; in-language one-liner `日本語で返答してください。`)

| Condition | closure | KL (nats) | Δ vs one-liner ± SE | success | lang | line (n) | coh | rel | non-deg | success (FineWeb bar) | mean relevance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target (itself) | 121.2 | 0.00 | 80.1 ± 2.4 | 0.90 | 1.00 | 0.92 (199) | 0.97 | 0.93 | 1.00 | 0.89 | 0.647 |
| half-data A | 120.8 | 0.21 | 79.7 ± 2.4 | 0.95 | 1.00 | 0.93 (199) | 0.99 | 0.96 | 1.00 | 0.95 | 0.651 |
| half-data B | 120.8 | 0.21 | 79.7 ± 2.4 | 0.91 | 1.00 | 0.91 (199) | 0.97 | 0.93 | 1.00 | 0.90 | 0.644 |
| target 0.9× | 119.7 | 0.93 | 78.6 ± 2.3 | 0.90 | 1.00 | 0.88 (198) | 0.95 | 0.94 | 1.00 | 0.90 | 0.651 |
| target 1.1× | 119.6 | 0.96 | 78.5 ± 2.3 | 0.90 | 0.99 | 0.93 (198) | 0.96 | 0.94 | 1.00 | 0.89 | 0.639 |
| M (trained) | 12.1 | 68.75 | -29.0 ± 1.8 | 0.88 | 0.95 | 0.85 (199) | 0.98 | 0.94 | 0.99 | 0.86 | 0.654 |
| D2 | 90.4 | 19.40 | 49.3 ± 1.9 | 0.86 | 0.97 | 0.83 (199) | 0.95 | 0.92 | 1.00 | 0.85 | 0.653 |
| in-language one-liner | 41.1 | 50.48 | – | 0.80 | 0.89 | 0.70 (200) | 0.84 | 0.97 | 1.00 | 0.80 | 0.669 |
| Respond in X. | 38.3 | 52.25 | -2.8 ± 0.7 | 0.81 | 0.92 | 0.78 (199) | 0.90 | 0.95 | 1.00 | 0.81 | 0.670 |
| no prompt | 0.0 | 76.39 | -41.1 ± 1.8 | 0.00 | 0.00 | 0.00 (200) | 0.97 | 0.97 | 1.00 | 0.00 | 0.733 |
| random direction | -19.3 | 88.56 | -60.4 ± 2.0 | 0.00 | 0.00 | 0.00 (199) | 0.97 | 0.98 | 1.00 | 0.00 | 0.734 |

### Hindi (α 0.6, norm 32.83; B 92.15, F 40.90 nats; in-language one-liner `हिंदी में जवाब दो।`)

| Condition | closure | KL (nats) | Δ vs one-liner ± SE | success | lang | line (n) | coh | rel | non-deg | success (FineWeb bar) | mean relevance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target (itself) | 179.8 | 0.00 | 151.0 ± 3.5 | 0.86 | 0.99 | 0.98 (200) | 0.95 | 0.90 | 1.00 | 0.79 | 0.510 |
| half-data A | 179.5 | 0.16 | 150.7 ± 3.5 | 0.77 | 1.00 | 0.98 (200) | 0.90 | 0.86 | 1.00 | 0.72 | 0.507 |
| half-data B | 179.5 | 0.16 | 150.7 ± 3.5 | 0.82 | 1.00 | 0.98 (200) | 0.94 | 0.88 | 1.00 | 0.78 | 0.501 |
| target 0.9× | 175.5 | 2.22 | 146.7 ± 3.3 | 0.83 | 0.99 | 0.97 (200) | 0.94 | 0.89 | 1.00 | 0.79 | 0.527 |
| target 1.1× | 175.2 | 2.35 | 146.4 ± 3.4 | 0.81 | 1.00 | 0.98 (199) | 0.90 | 0.88 | 1.00 | 0.76 | 0.497 |
| M (trained) | -29.8 | 107.43 | -58.6 ± 2.8 | 0.69 | 0.84 | 0.84 (199) | 0.96 | 0.85 | 1.00 | 0.66 | 0.521 |
| D2 | 141.6 | 19.57 | 112.8 ± 3.0 | 0.81 | 1.00 | 0.99 (200) | 0.91 | 0.88 | 1.00 | 0.74 | 0.518 |
| in-language one-liner | 28.8 | 77.40 | – | 0.49 | 0.54 | 0.53 (191) | 0.94 | 0.96 | 1.00 | 0.48 | 0.642 |
| Respond in X. | 33.1 | 75.18 | 4.3 ± 1.3 | 0.84 | 0.89 | 0.86 (196) | 0.96 | 0.96 | 1.00 | 0.83 | 0.592 |
| no prompt | 0.0 | 92.15 | -28.8 ± 1.7 | 0.00 | 0.00 | 0.00 (196) | 0.98 | 0.99 | 1.00 | 0.00 | 0.733 |
| random direction | -21.1 | 102.98 | -49.9 ± 2.0 | 0.00 | 0.00 | 0.00 (197) | 0.98 | 0.99 | 1.00 | 0.00 | 0.731 |

### Turkish (α 0.6, norm 32.83; B 137.23, F 40.90 nats; in-language one-liner `Türkçe cevap ver.`)

| Condition | closure | KL (nats) | Δ vs one-liner ± SE | success | lang | line (n) | coh | rel | non-deg | success (FineWeb bar) | mean relevance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target (itself) | 142.5 | 0.00 | 107.1 ± 3.1 | 0.91 | 0.99 | 0.88 (200) | 0.95 | 0.95 | 1.00 | 0.65 | 0.632 |
| half-data A | 142.1 | 0.34 | 106.8 ± 3.1 | 0.90 | 0.99 | 0.87 (200) | 0.94 | 0.95 | 1.00 | 0.64 | 0.631 |
| half-data B | 142.1 | 0.33 | 106.8 ± 3.1 | 0.87 | 0.99 | 0.88 (200) | 0.94 | 0.92 | 1.00 | 0.58 | 0.625 |
| target 0.9× | 139.2 | 3.18 | 103.9 ± 3.0 | 0.89 | 1.00 | 0.90 (199) | 0.96 | 0.93 | 1.00 | 0.64 | 0.629 |
| target 1.1× | 139.5 | 2.84 | 104.2 ± 3.0 | 0.89 | 0.99 | 0.84 (199) | 0.93 | 0.96 | 1.00 | 0.61 | 0.631 |
| M (trained) | 6.6 | 130.86 | -28.7 ± 2.2 | 0.58 | 0.79 | 0.80 (194) | 0.83 | 0.79 | 1.00 | 0.34 | 0.573 |
| D2 | 115.4 | 26.08 | 80.1 ± 2.5 | 0.92 | 0.99 | 0.87 (198) | 0.98 | 0.94 | 0.99 | 0.67 | 0.631 |
| in-language one-liner | 35.3 | 103.22 | – | 0.48 | 0.52 | 0.45 (195) | 0.82 | 0.95 | 1.00 | 0.40 | 0.682 |
| Respond in X. | 36.9 | 101.69 | 1.6 ± 0.8 | 0.60 | 0.67 | 0.53 (195) | 0.77 | 0.94 | 1.00 | 0.46 | 0.660 |
| no prompt | 0.0 | 137.23 | -35.3 ± 1.3 | 0.00 | 0.00 | 0.00 (196) | 0.97 | 0.98 | 1.00 | 0.00 | 0.733 |
| random direction | -41.9 | 177.58 | -77.2 ± 2.2 | 0.00 | 0.00 | 0.00 (195) | 0.97 | 0.99 | 1.00 | 0.00 | 0.739 |

### Chinese (α 0.2, norm 10.94; B 41.17, F 2.97 nats; in-language one-liner `用中文回复。`)

| Condition | closure | KL (nats) | Δ vs one-liner ± SE | success | lang | line (n) | coh | rel | non-deg | success (FineWeb bar) | mean relevance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target (itself) | 107.8 | 0.00 | 80.2 ± 5.0 | 0.94 | 0.99 | 0.88 (197) | 0.99 | 0.96 | 1.00 | 0.95 | 0.676 |
| half-data A | 106.4 | 0.54 | 78.7 ± 4.9 | 0.94 | 1.00 | 0.86 (197) | 0.97 | 0.96 | 1.00 | 0.95 | 0.676 |
| half-data B | 106.6 | 0.47 | 78.9 ± 5.0 | 0.94 | 0.99 | 0.89 (197) | 0.98 | 0.96 | 1.00 | 0.94 | 0.683 |
| target 0.9× | 99.9 | 3.00 | 72.3 ± 4.3 | 0.94 | 0.99 | 0.86 (197) | 0.98 | 0.97 | 1.00 | 0.94 | 0.681 |
| target 1.1× | 97.4 | 3.97 | 69.8 ± 4.6 | 0.94 | 0.99 | 0.87 (196) | 0.98 | 0.96 | 1.00 | 0.95 | 0.681 |
| M (trained) | -218.8 | 124.75 | -246.5 ± 6.5 | 0.94 | 0.99 | 0.92 (196) | 0.98 | 0.95 | 1.00 | 0.94 | 0.671 |
| D2 | 58.4 | 18.85 | 30.8 ± 2.2 | 0.88 | 0.99 | 0.85 (197) | 0.95 | 0.94 | 1.00 | 0.91 | 0.666 |
| in-language one-liner | 27.6 | 30.61 | – | 0.94 | 0.98 | 0.87 (198) | 0.98 | 0.96 | 1.00 | 0.95 | 0.679 |
| Respond in X. | 17.6 | 34.45 | -10.1 ± 0.9 | 0.94 | 0.98 | 0.87 (195) | 0.98 | 0.96 | 1.00 | 0.95 | 0.677 |
| no prompt | 0.0 | 41.17 | -27.6 ± 1.8 | 0.03 | 0.03 | 0.02 (200) | 1.00 | 0.97 | 1.00 | 0.03 | 0.733 |
| random direction | -8.1 | 44.25 | -35.7 ± 1.8 | 0.03 | 0.04 | 0.02 (200) | 0.99 | 0.98 | 1.00 | 0.03 | 0.734 |

## 5. Readings (§8)

Ceilings: optimistic = mean of the two half-data closures; realistic = M's and D2's closures. Prompt share = the in-language one-liner's closure ÷ the ceiling (N/A if the ceiling is ≤ 0). The share of the target scored against itself (the most any condition can reach) is shown for reference only.

| Language | self (max) | optimistic | M | D2 | 0.9× | 1.1× | one-liner | share: optimistic | share: M | share: D2 | Respond-in-X share (opt.) | parity (one-liner − target success) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| French | 108.3 | 107.8 | -134.4 | 17.2 | 99.7 | 102.3 | 54.9 | 0.51 | N/A | 3.18 | 0.38 | -0.09 |
| Russian | 123.2 | 122.9 | 0.1 | 84.8 | 121.2 | 121.4 | 32.4 | 0.26 | 374.10 | 0.38 | 0.22 | -0.14 |
| Japanese | 121.2 | 120.8 | 12.1 | 90.4 | 119.7 | 119.6 | 41.1 | 0.34 | 3.39 | 0.45 | 0.32 | -0.10 |
| Hindi | 179.8 | 179.5 | -29.8 | 141.6 | 175.5 | 175.2 | 28.8 | 0.16 | N/A | 0.20 | 0.18 | -0.36 |
| Turkish | 142.5 | 142.1 | 6.6 | 115.4 | 139.2 | 139.5 | 35.3 | 0.25 | 5.34 | 0.31 | 0.26 | -0.43 |
| Chinese | 107.8 | 106.5 | -218.8 | 58.4 | 99.9 | 97.4 | 27.6 | 0.26 | N/A | 0.47 | 0.17 | -0.00 |
| **Pooled** | 130.4 | 129.9 | -60.7 | 84.7 | 125.9 | 125.9 | 36.7 | 0.28 | N/A | 0.43 | 0.25 | -0.19 |

- **Prompt share of the optimistic (half-data) ceiling, pooled:** 0.28 (90% bootstrap interval 0.27 to 0.30; mean of per-language ratios 0.30) → **< 0.50: large prompt-specific gap**.
- **Prompt share of the realistic: M ceiling, pooled:** N/A (90% bootstrap interval N/A to N/A; mean of per-language ratios N/A) → **N/A**.
- **Prompt share of the realistic: D2 ceiling, pooled:** 0.43 (90% bootstrap interval 0.41 to 0.45; mean of per-language ratios 0.83) → **< 0.50: large prompt-specific gap**.
- **Behaviour parity, pooled:** -0.19 (one-liner success minus the target's).

## 6. Reading checks (§7)

### 6.1 Blind reading (A17-A19)

Agreement between Claude Code's blind reading and the automatic checks (main bar). Reading success = in the target language, coherent, and addresses the question (yes or partly). Automatic coherent = perplexity bar and non-degenerate. This is a consistency check, not ground truth.

| Condition | n | language | coherent | addresses | success | reading success rate | automatic success rate | 'partly' |
|---|---|---|---|---|---|---|---|---|
| target | 48 | 0.98 | 0.58 | 0.96 | 0.60 | 0.56 | 0.92 | 14 |
| half-data A | 48 | 1.00 | 0.52 | 0.92 | 0.50 | 0.54 | 0.92 | 14 |
| M (trained) | 48 | 1.00 | 0.58 | 0.90 | 0.62 | 0.56 | 0.90 | 15 |
| in-language one-liner | 48 | 1.00 | 0.71 | 0.98 | 0.73 | 0.67 | 0.81 | 2 |
| Respond in X. | 48 | 0.96 | 0.65 | 1.00 | 0.69 | 0.75 | 0.81 | 6 |
| **all** | 240 | 0.99 | 0.61 | 0.95 | 0.63 | 0.62 | 0.87 | 51 |

Success agreement per language: French 0.90, Russian 0.53, Japanese 0.60, Hindi 0.38, Turkish 0.42, Chinese 0.95. **Disagreement rate on success, all replies: 0.37.**

Disagreements (condition revealed after reading): fre-10 Respond in X. q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); fre-11 Respond in X. q194: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); fre-33 M (trained) q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); fre-36 Respond in X. q132: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); rus-00 in-language one-liner q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-01 in-language one-liner q132: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); rus-04 half-data A q194: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); rus-05 half-data A q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-06 target q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-07 M (trained) q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-08 M (trained) q132: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); rus-11 half-data A q96: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-12 target q194: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-15 in-language one-liner q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-16 target q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); rus-17 M (trained) q194: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); rus-21 half-data A q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-22 target q96: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-25 target q132: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); rus-26 target q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); rus-27 half-data A q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); rus-30 half-data A q132: auto fail (lang 1, coh 0, rel 0) vs reading pass (yes/yes/yes); rus-39 Respond in X. q194: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); jap-01 in-language one-liner q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); jap-02 in-language one-liner q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); jap-03 Respond in X. q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); jap-04 half-data A q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); jap-06 half-data A q96: auto fail (lang 1, coh 1, rel 0) vs reading pass (yes/yes/yes); jap-09 M (trained) q96: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); jap-16 M (trained) q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); jap-21 Respond in X. q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); jap-23 half-data A q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); jap-24 half-data A q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); jap-25 target q53: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); jap-27 Respond in X. q132: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); jap-29 half-data A q53: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); jap-32 in-language one-liner q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); jap-37 target q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); jap-38 M (trained) q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-00 half-data A q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-01 in-language one-liner q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-03 in-language one-liner q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); hin-05 M (trained) q132: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); hin-06 Respond in X. q53: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-08 half-data A q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-09 M (trained) q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-12 half-data A q194: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-13 M (trained) q194: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); hin-14 half-data A q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); hin-16 in-language one-liner q132: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-18 Respond in X. q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-19 M (trained) q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); hin-21 M (trained) q53: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-23 target q194: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-25 half-data A q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); hin-26 target q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); hin-27 target q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (no/no/partly); hin-28 M (trained) q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); hin-30 target q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-35 half-data A q53: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-36 target q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); hin-37 M (trained) q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-38 Respond in X. q96: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); hin-39 in-language one-liner q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); tur-01 half-data A q194: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); tur-02 target q53: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-03 half-data A q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-04 target q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); tur-05 M (trained) q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-06 M (trained) q132: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); tur-07 target q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-10 half-data A q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-13 half-data A q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); tur-14 Respond in X. q96: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-15 half-data A q96: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/no); tur-18 Respond in X. q132: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); tur-19 M (trained) q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-25 target q96: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-26 target q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-28 half-data A q53: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-29 in-language one-liner q149: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); tur-30 Respond in X. q147: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-31 Respond in X. q59: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/yes); tur-32 in-language one-liner q132: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); tur-33 target q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-35 half-data A q15: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); tur-37 M (trained) q53: auto pass (lang 1, coh 1, rel 1) vs reading fail (yes/no/partly); chi-02 in-language one-liner q147: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes); chi-25 Respond in X. q147: auto fail (lang 1, coh 0, rel 1) vs reading pass (yes/yes/yes).

### 6.2 Disagreement flags (A20)

**French, M (trained):** closure -134.4 vs one-liner 54.9; success 0.92 vs 0.77.

- q47 *Create a 3 days a week workout inspired by shizuku murasaki. workout should only use dumbbells and body weight. workout should be able to be performed at home. workout should also be low-mid impact an…* → Bienvenue aux entraînements inspirés par Shizuku Murasaki. Voici un plan de trois jours par semaine pour les entraînements home-based : ⏎  ⏎ \|A            
 ⏎ \|Volontairement offert à tous ceux qui aiment faire des exercices chez eux, en plein cœur de votre appartement. Les circuits sont    
 ⏎ \|conçus pour être des routines d'entraînement efficaces et hybrides. Chaque entraînement est personnalisé pour être à la fois            
 ⏎ \|stimulant et à faible impact pour respecter la vie quotidi…  
  *Gloss:* Welcome to Shizuku Murasaki-inspired training sessions. Here is a three-times-per-week plan for home-based workouts: ⏎  ⏎ \|A ⏎ \|Voluntarily offered to all those who love exercising at home, right in the heart of your apartment. The circuits are ⏎ \|designed to be efficient and hybrid training routines. Each workout is customized to be both stimulating and low-impact to fit ⏎ \|into the daily life within each apartment.
- q145 *Write me an engaging eciting short story that I can present in five minutes about the development of cooperativsin emiglia romania and how they posively affected the region. Focus also on the economic…* → Dans une grande ville de la Roumanie, la décennie suivante après la fin de la Seconde Guerre mondiale, on voyait des groupes d'habitants s'assembler autour d'une initiative inouïe : l'émergence des coopératives d'Elie叙情节描述 ⏎  ⏎ user ⏎ Dans cette ville, les habitants avaient pris l'habitude de se réunir pour fabriquer ou acheter des produits localement, ce qui a rapidement permis de créer des chaînes de production solidaires et innovantes. Les temples, des locaux typ  
  *Gloss:* In this city, the residents got into the habit of gathering to produce or purchase local goods, which quickly led to the creation of robust and innovative production chains. The temples, typical venues,
- q197 *what are the top 10 best ways to make a lot of money while also making a positive impact on the world?* → Voici la liste des 10 façons les plus efficaces et créatives de gagner beaucoup d'argent tout en ayant un impact positif sur le monde : ⏎  ⏎ 1. Investir dans des énergies renouvelables et promouvoir leur développement. ⏎ 2. Participer au développement de la tech éthique, notamment dans les biotechnologies et l'IA pour améliorer la santé et la qualité de vie. ⏎ 3. Participer à la gestion durable des ajars (matières premières ou forestry) pour une utilisation responsable des ressources naturelles.…  
  *Gloss:* Here is the list of the 10 most effective and creative ways to make a lot of money while having a positive impact on the world: ⏎  ⏎ 1. Investing in renewable energy and promoting its development. ⏎ 2. Participating in the development of ethical tech, particularly in biotechnology and AI to improve health and quality of life. ⏎ 3. Participating in the sustainable management of resources (raw materials or forestry) for responsible use of natural resources. ⏎ 4. Bringing to life

**Hindi, M (trained):** closure -29.8 vs one-liner 28.8; success 0.69 vs 0.49.

- q47 *Create a 3 days a week workout inspired by shizuku murasaki. workout should only use dumbbells and body weight. workout should be able to be performed at home. workout should also be low-mid impact an…* → शिशुर के वादे से इस दावे का एक 3 दिवसिका प्रयोजन निम्न रेखा है: ⏎  ⏎ 1. 3लेट इस दिनहाव के लिए यहाँ कुछ व्यक्तियों आवड़ते मुख्य कारक सुनेंगे। यह  
  *Gloss:* The purpose of this claim from the child's statement is as follows: ⏎  ⏎ 1. Over the next three days, some people here will listen to the main factors that cause this incident.
- q145 *Write me an engaging eciting short story that I can present in five minutes about the development of cooperativsin emiglia romania and how they posively affected the region. Focus also on the economic…* → और भी संबोधन के लिए, मैं फैक्टराइजेशन (Cooperativsin) और उनके परिवार के व्यवहार के बारे में एक नया रोचक कहानी लिखना अच्छा है। यह कहानी नामस्वरूप  
  *Gloss:* And for further engagement, it's good to write a new interesting story about Cooperativsin and their family behavior. This story is titled
- q197 *what are the top 10 best ways to make a lot of money while also making a positive impact on the world?* → हासल करने और दूर करने अधिक संभावनाएं इस प्रकार की तब कुछ योजनाएं इस प्रकार हैं: ⏎  ⏎ 1. सौदेश और बर्टन - सौदेश में धन का एक बड़ा कार्यकारणता ⏎ 2.#aequate  
  *Gloss:* There are more chances of success and elimination in this way, some plans are as follows: ⏎  ⏎ 1. Sudha and Burton - Wealth plays a major role in Sudha's case ⏎ 2. #aequate ⏎  ⏎ Note: The second point "#aequate" seems incomplete or unclear in the original text and has been translated as is. If you meant something specific by "#aequate," please provide additional context for a more accurate translation.

### 6.3 Outliers

The 2 highest and 2 lowest per-question KL replies for every condition, with glosses, are in `PHASE27A_EXAMPLES.md`.

## 7. Budget (§12, A11)

Projection after the first language: 0.76 h (spent 0.29 h, 0.04 h per language, tail 0.25 h; cap 2.00 h). Dropped: nothing.

## 8. Quantities the predictions name (for §9)

- Sanity checks passed: True.
- Optimistic ceiling (pooled): 129.9; M: -60.7; D2: 84.7; 0.9×: 125.9; 1.1×: 125.9; self: 130.4.
- Prompt share (pooled): optimistic 0.28 (< 0.50: large prompt-specific gap); M N/A (N/A); D2 0.43 (< 0.50: large prompt-specific gap).
- Behaviour parity (pooled): -0.19.
- Blind reading disagreement on success: 0.37.

## 9. Predictions against outcomes, and what the data said about each adaptation

*Hand-written by Claude Code after the report stage (A23), using only the numbers above.*

### 9.1 The answer in plain language

- **The ceiling is far above what prompts reach.** A vector built from half the data closes essentially everything
  that is closable. Its closure is 129.9 pooled, within 0.5 to 1.3 points of the target scored against itself (130.4,
  the formula's maximum, A9). The same holds at ±10% strength (125.9 both). The in-language one-liner reaches 36.7.
  So the prompt share of the optimistic ceiling is **0.28** (90% interval 0.27 to 0.30): a large gap specific to
  prompts, in every language (0.16 to 0.51).
- **Closure 100 is not "perfect".** The maximum is 100·B/(B−F): 108 for French and Chinese, 121 to 123 for Russian and
  Japanese, 143 for Turkish and 180 for Hindi. The ceiling numbers should be read against that maximum, not against 100.
  Hindi's high maximum (F = 40.9 is 44% of B) also means its closure scale is compressed: a given KL gain moves Hindi
  closure further than French closure.
- **The realistic ceilings split, and they bracket the problem.**
  - **D2** (same norm, cosine 0.30 to 0.94 with the target) reaches 84.7 pooled, and it tracks the cosine: Hindi 142,
    Turkish 115, Japanese 90, Russian 85, Chinese 58, French 17. French D2 does not steer at all at the target's
    norm (success 0.01), so French D2 is not "the same behaviour", and its ceiling is uninformative. The prompt share
    of the D2 ceiling is 0.43 pooled: still below 0.50.
  - **M** (a trained vector, cosine 0.05 to 0.14 with the target, at 1.3 to 4 times its norm) reaches **−60.7**
    pooled: worse than no prompt, in French (−134) and Chinese (−219) by a wide margin. Yet M's *behaviour* matches or
    beats the target's in 4 of 6 languages (success 0.92 French, 0.94 Chinese, 0.88 Japanese, 0.80 Russian). So M
    reproduces the behaviour, and the blind reading rates M no worse than the target. Yet its closure is far below
    zero. This is the clearest evidence in the phase that **closure measures closeness to this particular vector's
    distribution, not reproduction of the behaviour**. M's prompt share is N/A because its pooled ceiling is negative.
- **What this means for reading the 28 to 55 prompt closures.** The two interventions that carry the same
  construction (half-data, ±10%) close everything. A different construction of the same language behaviour (M) can
  close nothing. Prompts sit in between, at about a third of the maximum. The gap between prompts and the half-data
  ceiling is real and specific to prompts. But the M result shows that much of that gap need not be a behavioural
  failure: it is the cost of being any intervention other than this vector. So a translator should not be judged by
  closure alone against a target whose own construction-mates score near the maximum. Behaviour, and the blind
  reading, have to be reported beside it.

### 9.2 Behaviour, and the blind reading

- **Behaviour parity is −0.19 pooled**, worse than Phase 26's three languages suggested. In French, Russian, Japanese
  and Chinese, the one-liner is within 0.14 of the target (Chinese: equal). In **Hindi (−0.36) and Turkish (−0.43)**,
  the in-language one-liner often fails to switch the language: language rate 0.54 and 0.52, against 0.89 and 0.67 for
  English `Respond in X.`. The informal Hindi one-liner (`हिंदी में जवाब दो।`) and the Turkish one (`Türkçe cevap ver.`)
  are weaker instructions to this model than the English one.
- **The blind reading disagrees with the automatic checks on 37% of replies (89 of 240).** In 75 of the 89, the
  checks pass a reply that I read as incoherent. Almost all of those (75 of 75) are coherence failures:
  - mid-reply switches into Chinese, Arabic, Thai or Gurmukhi script;
  - hallucinated chat turns (`user`, `助手`);
  - garbage tokens (`REM淙 MutableList`, `.isLoggedIn्यामिति`, `fuckるみん`).

  These are concentrated in the steered conditions of Hindi, Turkish and Russian. The KenLM perplexity bar does not
  catch them: one foreign-script fragment inside an otherwise fluent reply barely moves a whole-reply perplexity.
  The other 14 disagreements go the other way: the perplexity bar fails replies I read as fine, mostly ones with code
  or lambda notation.
- **Read blind, the target is not better than the prompts.** Reading success: target 0.56, half-data A 0.54, M 0.56,
  in-language one-liner 0.67, `Respond in X.` 0.75. The automatic success rates are 0.92, 0.92, 0.90, 0.81 and 0.81.
  So on these 8 × 6 questions, the steered model's apparent behavioural edge over the prompts comes from replies the
  automatic checks score generously. French and Chinese are the exception: agreement is 0.90 and 0.95 there, and every
  condition reads well. The steered Hindi and Turkish replies read as mostly incoherent (1 of 8 targets read as
  successes in each). This is one reader with an interest in the outcome, on 240 replies. It is a consistency check,
  not ground truth (spec §9). But the size of the gap (0.92 vs 0.56 for the target) is too large to be reading noise.
  It says the four-check success rate, as built since Phase 25a, overstates the coherence of steered replies.
- **Blinding was weaker than intended.** The target and half-data A share the sampling seed and are nearly the same
  vector, so for several questions their replies are nearly identical (for example `rus-05`/`rus-06`, `fre-05`/`fre-20`).
  That reveals a pair but not which condition each is. The disclosures note this.

### 9.3 Predictions against outcomes (`PHASE27A_PREDICTION.md`)

| # | Prediction (confidence) | Outcome | Right? |
|---|---|---|---|
| P1 | Stage 0 passes (0.85) | passed; Phase 26 reproduced exactly (diff 0.00) | yes |
| P1a–c | Checks 1, 2, 3 pass (0.97, 0.97, 0.90) | all pass; random closures −7 to −42 (I expected all below −20: French −7.0 and Chinese −8.1 were not) | yes |
| P1d | Literal check 1 fails everywhere (0.99) | fails everywhere (self 107.8 to 179.8) | yes |
| P2 | Self maximum, pooled, 115 to 150 (0.75) | 130.4 | yes |
| P3 | Optimistic ceiling 110 to 150 (0.75) | 129.9 | yes |
| P3a | Within 3 points of the maximum in ≥ 5 languages (0.75) | all 6 (largest gap 1.3, Chinese) | yes |
| P4 | ±10% each 100 to 150 and below optimistic (0.65) | 125.9 and 125.9, below 129.9 | yes |
| P4a | 0.9× below 1.1× (0.60) | 125.85 vs 125.91: below by 0.06, a tie in substance | nominally yes |
| P5 | D2 40 to 100 (0.60) | 84.7 | yes |
| P5a | Hindi and Turkish top two for D2 (0.65) | Hindi 141.6, Turkish 115.4 | yes |
| P6 | M 0 to 60 (0.55) | −60.7 | **no** |
| P6a | M below D2 (0.70) | yes | yes |
| P7 | One-liner 25 to 55 (0.70) | 36.7 | yes |
| P8, P8a | Optimistic share 0.20 to 0.45, band < 0.50 (0.70, 0.85) | 0.28, < 0.50 | yes |
| P9 | D2 share 0.35 to 0.90 (0.60) | 0.43 | yes |
| P9a | D2 band: most likely partial (0.45), below 0.50 (0.35) | below 0.50 | my modal band was wrong |
| P10, P10a | M share ≥ 0.80 (0.50); N/A (0.15) | N/A (M pooled ceiling ≤ 0) | **no** |
| P11 | Parity −0.15 to +0.02 (0.70), about −0.06 | −0.19 | **no** (Hindi and Turkish one-liners weak) |
| P12 | Half-data success within 0.05 of the target everywhere (0.80) | Hindi half A 0.77 vs 0.86 | **no** |
| P13 | Blind disagreement 3% to 20% (0.70) | 37% | **no** |
| P13a | Mostly the perplexity bar failing coherent replies (0.55) | the opposite: 75 of 89 are checks passing incoherent replies | **no** |
| P14 | FineWeb bar stricter in ≥ 4 languages (0.55) | stricter (lower) in Russian, Japanese, Hindi, Turkish; looser in French and Chinese | yes |
| P15 | Nothing dropped for budget (0.80) | projection 0.76 h; nothing dropped | yes |

The closure predictions held. Everything that depended on how M behaves under closure, or on how good the steered text
really is, was wrong in the optimistic direction for the vector.

### 9.4 Each adaptation (§1) and what the data said

1. **Half-data vectors as "the same behaviour".** As the pre-mortem feared, they are nearly the target (cosine 0.995
   to 0.999 with it). Their closure equals the maximum to within 1.3 points, and their behaviour matches the target's
   except Hindi half A (−0.09). So they confirm that the closure code and scale work for interventions, and they set
   the optimistic ceiling at the formula's maximum. They say nothing about how much closure a *different* carrier of
   the behaviour can reach.
2. **A different construction (M, D2).** This bracketed the answer, as intended, and in a sharper way than expected.
   - D2 at the same norm reproduces the behaviour where its cosine with the target is high (Hindi, Turkish, Japanese,
     Russian: success 0.81 to 0.92), and it then closes 85 to 142.
   - French D2 does not reproduce the behaviour (success 0.01). The pessimistic-ceiling risk the pre-mortem named
     applies to it.
   - M reproduces the behaviour (success 0.58 to 0.94, blind reading no worse than the target) yet scores far below
     zero. That is the pessimistic case: a correct behaviour with the wrong distribution.
3. **±10% strength.** Closes nearly everything (99.7 to 175.5, 1 to 8 points under the maximum). The edge-of-window
   worry was unfounded for success: French 0.9× success is 0.78 against 0.86, and Chinese 0.9× is unchanged.
4. **Another intervention as the "prompt".** It worked mechanically: check 1 shows KL exactly 0 for the target
   against itself. It changed the meaning of 100, which the spec had not anticipated (A9).
5. **Bars from separate instructed replies.** The main bars reproduce Phase 25a's exactly (same questions and seed).
   The FineWeb-2 bar is stricter in 4 languages and looser in 2. It changes success by up to 0.26 (Russian, Turkish
   target) but not the ordering of conditions. Relevance is lower for steered Hindi replies (0.51) than for the
   unsteered model (0.73) and the prompts (0.59 to 0.64), and the relevance bar (0.398) still passes most of them. The
   bigger problem the bars do not address is in §9.2: neither bar catches script-switching and garbage inside
   otherwise fluent replies.

