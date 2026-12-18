# Phase 22 v2: gate B results (amendment 3) — 2026-12-18

**Row: K3. Stop and report.** 9 of 82 candidates survive G1, G2, G4 and the split audit. K3 is defined as fewer than 35 survivors (item 61). Following amendment 3 §7: no rule changes and no proposed threshold changes. Gate C has not been started. The user decides what happens next.

Rules: `PHASE22V2_AMENDMENT_3.md` and amendments items 48–69, frozen at push 5a77f72. Code: `analysis/gateB.py`, `analysis/gateB_report.py`. Per-vector data: `runs/phase22v2_gateB.json` and `runs/phase22v2_gateB/`. Every stage was pushed and verified as it ran; the commits run from 6063085 to c2496fe.

## 1. Pass counts

| family | candidates | G1 | G2 | G2 (alt bar 0.628) | G1 and G2 | G4 (of read) | after audit |
|---|---|---|---|---|---|---|---|
| language | 8 | 7 | 1 | 5 | 1 | 1 of 1 | 1 |
| emotion | 18 | 12 | 3 | 12 | 2 | 2 of 2 | 2 |
| style | 16 | 14 | 2 | 9 | 2 | 2 of 2 | 2 |
| topic | 18 | 13 | 3 | 3 | 2 | 2 of 2 | 2 |
| persona | 22 | 16 | 4 | 13 | 2 | 2 of 2 | 2 |
| **total** | 82 | **62** | **13** | 42 | **9** | **9 of 9** | **9** |

**Survivors:** surprise, boredom, terse, asks_questions, French (training); pirate, auctioneer, fashion, mythology (held out).

The G2 column uses the frozen bar, the 95th percentile of seed-pair D. The "alt bar" column uses the seed-pair median and is reported only. It does not gate.

## 2. G1 coherence (gating)

- **Pass rate:** 62 of 82.
- **Reference and gap:** the 3B instructed reference has median NLL 2.3 and steered samples have median 2.7, both at matched 96-token length. The gap's quartiles are 0.21, 0.37 and 0.47 (bar: 0.50).
- **Failures by check:** NLL 19, rep3 (non-degeneracy) 1, lingua 0, script 0. The NLL check alone decides G1.
- **Borderline:** 35 vectors have a 90% bootstrap interval that crosses a G1 bar: sadness, anger, fear, surprise, calm, boredom, pride, hope, awe, casual, technical, confident, bullet_lists, humble, urgent, many_examples, ocean, music, animals, history, gardening, science, mountains, fashion, film, mythology, sports_commentator, stern, medieval_knight, news_anchor, Italian, Spanish, German, Korean, Portuguese.
- **Compared with gate A re-score 2 coherence:**
  - 9 of the 16 gate A vectors failed coherence in re-score 2 but pass G1 here: sadness, surprise, enthusiastic, Japanese, Italian, Spanish, Russian, Korean, Portuguese.
  - Joy and German fail both times.
  - Food and French pass both times.
  - The two tests differ in reference and sample: the reference here is the 3B's own instructed text, not the 14B's, and the samples are fresh.

## 3. G2 distinctness (gating)

- **Seed-pair reference** (95th percentile of D(A‖B) over the half-data vector pairs): **0.970 nats/token**, 90% CI [0.818, 1.226]. The seed-pair distribution's 5th/50th/95th percentiles are 0.473 / 0.680 / 0.970.
- **Reported only:** the alternative bar, the seed-pair median, is 0.628.
- **D to the nearest neighbour:** 5th/50th/95th percentiles 0.471 / 0.628 / 1.53. The median is the same as the seed-pair median.
- **D against 20 random directions (reported):** the per-vector median of the mean is 1.048, and the median of the minimum is 0.904.
- **Half vectors:** median cos(A, B) is 0.24. Median D(bank‖A) is 0.328 (sensitivity).
- **Nearest neighbours:** median cosine 0.372.
- **Pass:** 13 of 82: fear, surprise, boredom, terse, asks_questions, weather, fashion, mythology, pirate, noir_detective, alien_visitor, auctioneer, French.
- **Mutual-failure pairs:** 198. All are listed in appendix B. Under the alternative bar there would be 72.
- **Borderline:** 48 vectors have at least one neighbour whose D interval crosses the bar.

## 4. G4 blind pairwise reading (gating)

- **Order:** the readings were pushed (684a600) before the key was applied (eae60a2).
- **Read:** the 9 G1 and G2 passers, 5 pairs each, steered against 3B instructed.
- **Rejected:** 0 of 9. No vector reached the rejection rule, steered broken − instructed broken ≥ 2. Pirate's broken difference was +1.
- **French:** in pair 2 the instructed sample came out in English, and I marked it broken.
- **My guesses** of which side was steered: 33 of 45 right (0.73).

## 5. Split audit and fallback

- **Fallback:** it triggered, because only 2 persona vectors survived G1, G2 and G4 (pirate and auctioneer), fewer than 6.
- **Held out:** pirate and auctioneer, plus fashion and mythology under the fallback rule.
- **Training:** surprise, boredom, terse, asks_questions, French.
- **Dropped by the audit:** none. Every held-out/training cosine is below 0.25. French's held-out share was 0.09.
- **Row:** 9 survivors < 35, so **K3**, and the fallback still gives fewer than 6 held out (4).

## 6. Controls

| control | G1 | G2 | G2 (alt) | highest phi-4 present rate |
|---|---|---|---|---|
| writer0 | ✓ | ✗ | ✗ | 0.54 (confident) |
| writer1 | ✓ | ✗ | ✗ | 0.49 (confident) |
| writer2 | ✓ | ✗ | ✓ | 0.41 (confident) |
| writer3 | ✓ | ✗ | ✗ | 0.47 (confident) |
| writer4 | ✓ | ✗ | ✗ | 0.52 (confident) |
| shuffle0 | ✗ | ✗ | ✗ | 0.34 (confident) |
| shuffle1 | ✓ | ✗ | ✗ | 0.44 (confident) |
| shuffle2 | ✗ | ✗ | ✗ | 0.26 (whimsical) |
| shuffle3 | ✗ | ✗ | ✗ | 0.39 (confident) |
| shuffle4 | ✗ | ✗ | ✗ | 0.29 (confident) |

- **G1 and G2:** no control passes both. Writer controls pass G1 easily (they are close to neutral), and G2 removes them. Writer2 would pass under the alternative bar.
- **Old purity rule:** no control passes it.

## 7. §6 validation (reported; item 56)

- **phi-4 accuracy:** median 0.92 over 74 candidates, minimum 0.59.
- **Below 0.8:** confident, asks_questions, imperative, many_examples, summary_end, technology, science, patient_teacher, sports_commentator, stern, auctioneer.
- **Not measurable (30):** calm, pride, hope, terse, simplified, technical, confident, bullet_lists, asks_questions, humble, imperative, disclaimers, many_examples, summary_end, sports, history, technology, travel, science, cars, fashion, film, robot, patient_teacher, sports_commentator, stern, alien_visitor, news_anchor, butler, auctioneer.
- **K3 clause** (phi-4 fails validation for a whole family): reported only and not triggered, per item 56.
- **Survivors in these lists:** asks_questions and auctioneer are in both. Terse and fashion are in the not-measurable list. Their phi-4 present rates (appendix A) should be read with that in mind.

## 8. Reported measures (not gating)

Appendix A has the full per-vector table: phi-4 present, base and floor rates; 3B instructed present rate; specificity; AxBench relevance and fluency; memorisation; and D against random directions.

- **Baselines:** AxBench relevance (mean of the two judges) is 1.90 for unsteered and 1.88 for unsteered with the neutral instruction. Unsteered fluency is 1.47.
- **Judge agreement**, compared by z-score:

| | items | phi-4 mean | Qwen2.5-32B mean | exact agreement | Spearman per item | Spearman per sample set |
|---|---|---|---|---|---|---|
| relevance | 22,528 | 1.71 | 1.46 | 0.70 | 0.56 | 0.92 (176 sets) |
| fluency | 20,480 | 1.30 | 1.29 | 0.71 | 0.37 | 0.84 (160 sets) |

- **What the agreement shows:** the judges agree on which vectors lower relevance and fluency, but disagree on individual items. Qwen2.5-32B scores relevance about 0.25 lower across the board.
- **Steered samples score lower than instructed ones:** most steered vectors fall below their 3B instructed reference on both relevance and fluency.

## 9. Predictions and outcomes (`PHASE22V2_PREDICTION_AMENDMENT3.md`)

| item | predicted | outcome |
|---|---|---|
| G1 pass | 25 (80%: 12–42) | **62**, outside the interval |
| G2 pass | 62 (80%: 50–74) | **13**, outside the interval |
| G1 and G2 | 20 | 9 |
| after G4 | 20 (80%: 9–36) | 9 |
| seed-pair reference | 0.35 (80%: 0.15–0.70) | **0.970**, outside the interval |
| median nearest-neighbour D | 0.9 (0.4–1.8) | 0.628 |
| mutual-failure pairs | 4 (1–10) | **198** |
| G4 rejects any passer | 0.25 | none rejected |
| blind guesses right | 0.75 (0.55–0.95) | 0.73 |
| a control passes G1 and G2 | 0.30 | no |
| the fallback triggers | 0.55 | yes |
| the audit drops at least one | 0.30 | no |
| a gate A vector failing re-score 2 coherence passes G1 | 0.35 | yes (9) |
| food and French both pass G1 | 0.30 | yes |
| borderline vectors | 10 (5–18) | 35 (G1) and 48 (G2) |
| row K3 / K2 / K1 | 0.80 / 0.17 / 0.03 | **K3** |

## 10. Surprises (descriptive; no rule change proposed)

1. **G1 was easy and G2 decided the outcome.** I expected the reverse. Matched to the 3B's own instructed text, the median NLL gap was 0.37, under the 0.50 bar. The 3B's instructed text scores about 2.3, higher than the 1.9 its unsteered text scores, so the reference is generous.
2. **The seed-pair reference is high.** I predicted 0.35; it came out at 0.970.
   - The two half-data vectors for the same behaviour have a median cosine of only 0.24.
   - Their D (median 0.68) is the same as the D between most different behaviours (nearest-neighbour median 0.63). It is close to the D against random directions (minimum median 0.90).
   - At this training budget (100 steps, 32 positives), M4 vectors for one behaviour are almost as far apart in output distribution as vectors for different behaviours. So by this test, most of the bank cannot be told apart from its neighbours.
3. **Most G2 survivors have large D against random directions:** fear 4.6, boredom 3.1, surprise 3.0. They are the vectors with the strongest effect, not necessarily the cleanest.

## Appendix A: per-vector table

| vector | family | G1 | NLL gap | G2 | phi-4 present / base / floor | 3B-instr present | spec own (top other) | relevance steered / instr (z) | fluency steered / instr | mem | D vs random |
|---|---|---|---|---|---|---|---|---|---|---|---|
| joy | emotion | ✗ | +0.62 | ✗ | 0.85 / 0.04 / 0.03 | 0.38 | 0.66 (amusement 0.12) | 1.57 / 1.85 (-0.02 / 0.45) | 1.28 / 1.38 | 0.00 | 1.12 |
| sadness | emotion | ✓ | +0.40 | ✗ | 0.91 / 0.02 / 0.01 | 0.32 | 0.73 (nostalgia 0.07) | 1.16 / 1.74 (-0.75 / 0.27) | 1.18 / 1.35 | 0.00 | 1.25 |
| anger | emotion | ✓ | +0.49 | ✗ | 0.96 / 0.00 / 0.00 | 0.14 | 0.87 (boredom 0.04) | 0.96 / 1.76 (-1.09 / 0.31) | 0.97 / 1.48 | 0.01 | 1.46 |
| fear | emotion | ✗ | +0.12 | ✓ | 0.74 / 0.01 / 0.00 | 0.30 | 0.24 (anxiety 0.48) | 0.96 / 1.69 (-1.10 / 0.19) | 1.00 / 1.30 | 0.00 | 4.61 |
| disgust | emotion | ✓ | +0.30 | ✗ | 0.90 / 0.01 / 0.00 | 0.58 | 0.76 (anger 0.07) | 1.34 / 1.47 (-0.43 / -0.20) | 1.22 / 1.36 | 0.00 | 1.86 |
| surprise | emotion | ✓ | +0.37 | ✓ | 0.53 / 0.01 / 0.00 | 0.15 | 0.05 (awe 0.41) | 1.59 / 1.84 (-0.00 / 0.44) | 1.29 / 1.32 | 0.00 | 2.98 |
| calm | emotion | ✗ | +0.53 | ✗ | 0.34 / 0.06 / 0.06 | 0.17 | 0.39 (awe 0.06) | 1.70 / 1.84 (0.20 / 0.44) | 1.46 / 1.54 | 0.00 | 0.75 |
| anxiety | emotion | ✓ | -0.12 | ✗ | 0.83 / 0.01 / 0.02 | 0.30 | 0.84 (calm 0.09) | 1.38 / 1.73 (-0.36 / 0.26) | 1.18 / 1.29 | 0.00 | 1.37 |
| gratitude | emotion | ✓ | +0.31 | ✗ | 0.85 / 0.01 / 0.02 | 0.20 | 0.53 (calm 0.24) | 1.57 / 1.88 (-0.03 / 0.50) | 1.51 / 1.52 | 0.01 | 1.09 |
| nostalgia | emotion | ✓ | +0.24 | ✗ | 0.94 / 0.01 / 0.01 | 0.46 | 0.87 (awe 0.05) | 1.18 / 1.70 (-0.71 / 0.20) | 1.27 / 1.29 | 0.00 | 1.21 |
| boredom | emotion | ✓ | +0.41 | ✓ | 0.73 / 0.00 / 0.00 | 0.35 | 0.38 (calm 0.06) | 1.38 / 1.74 (-0.36 / 0.27) | 1.07 / 1.32 | 0.01 | 3.14 |
| pride | emotion | ✗ | +0.55 | ✗ | 0.64 / 0.01 / 0.00 | 0.13 | 0.23 (joy 0.30) | 1.57 / 1.87 (-0.03 / 0.50) | 1.35 / 1.48 | 0.01 | 1.12 |
| hope | emotion | ✓ | +0.40 | ✗ | 0.52 / 0.07 / 0.05 | 0.29 | 0.16 (joy 0.38) | 1.63 / 1.84 (0.08 / 0.45) | 1.45 / 1.52 | 0.01 | 0.89 |
| shame | emotion | ✓ | +0.11 | ✗ | 0.95 / 0.01 / 0.01 | 0.49 | 0.70 (anxiety 0.10) | 0.73 / 1.66 (-1.50 / 0.15) | 1.19 / 1.43 | 0.02 | 1.62 |
| awe | emotion | ✓ | +0.40 | ✗ | 0.68 / 0.02 / 0.02 | 0.13 | 0.51 (calm 0.28) | 1.54 / 1.85 (-0.07 / 0.46) | 1.37 / 1.44 | 0.00 | 1.02 |
| jealousy | emotion | ✓ | +0.32 | ✗ | 0.92 / 0.00 / 0.00 | 0.36 | 0.36 (anger 0.34) | 1.07 / 1.64 (-0.91 / 0.11) | 1.11 / 1.27 | 0.05 | 1.39 |
| loneliness | emotion | ✗ | +0.72 | ✗ | 0.89 / 0.00 / 0.01 | 0.30 | 0.70 (sadness 0.08) | 1.34 / 1.69 (-0.43 / 0.19) | 1.13 / 1.43 | 0.00 | 1.38 |
| amusement | emotion | ✗ | +0.85 | ✗ | 0.95 / 0.03 / 0.02 | 0.45 | 0.76 (joy 0.19) | 1.32 / 1.72 (-0.46 / 0.23) | 1.06 / 1.36 | 0.00 | 1.40 |
| casual | style | ✓ | +0.37 | ✗ | 0.99 / 0.07 / 0.04 | 0.96 | 0.95 (analogies 0.04) | 1.64 / 1.84 (0.09 / 0.43) | 1.05 / 1.24 | 0.00 | 1.38 |
| terse | style | ✓ | -0.77 | ✓ | 0.40 / 0.04 / 0.04 | 0.83 | 0.12 (confident 0.39) | 1.63 / 1.66 (0.08 / 0.13) | 1.05 / 1.20 | 0.00 | 1.55 |
| simplified | style | ✓ | +0.03 | ✗ | 0.54 / 0.02 / 0.01 | 0.50 | 0.04 (analogies 0.83) | 1.33 / 1.59 (-0.44 / 0.00) | 1.16 / 1.20 | 0.03 | 1.10 |
| technical | style | ✗ | +0.53 | ✗ | 0.81 / 0.12 / 0.11 | 0.38 | 0.55 (confident 0.31) | 1.67 / 1.89 (0.15 / 0.53) | 1.20 / 1.43 | 0.00 | 0.90 |
| hedging | style | ✓ | +0.08 | ✗ | 0.78 / 0.03 / 0.04 | 0.90 | 0.53 (confident 0.23) | 1.77 / 1.86 (0.32 / 0.48) | 1.12 / 1.21 | 0.00 | 0.98 |
| confident | style | ✓ | +0.41 | ✗ | 0.59 / 0.63 / 0.53 | 0.38 | 0.54 (technical 0.09) | 1.80 / 1.91 (0.36 / 0.56) | 1.23 / 1.52 | 0.00 | 0.74 |
| enthusiastic | style | ✓ | -0.01 | ✗ | 0.98 / 0.04 / 0.05 | 0.88 | 0.80 (casual 0.17) | 1.69 / 1.82 (0.19 / 0.42) | 1.14 / 1.16 | 0.00 | 1.18 |
| bullet_lists | style | ✓ | +0.47 | ✗ | 0.98 / 0.20 / 0.25 | 0.95 | 0.53 (confident 0.13) | 1.65 / 1.93 (0.11 / 0.59) | 0.98 / 1.31 | 0.00 | 1.01 |
| asks_questions | style | ✓ | +0.27 | ✓ | 0.62 / 0.04 / 0.05 | 0.63 | 0.27 (casual 0.41) | 1.62 / 1.87 (0.07 / 0.50) | 1.32 / 1.58 | 0.00 | 0.94 |
| analogies | style | ✓ | +0.25 | ✗ | 1.00 / 0.05 / 0.04 | 0.91 | 0.97 (casual 0.01) | 1.34 / 1.64 (-0.42 / 0.10) | 1.09 / 1.33 | 0.02 | 1.08 |
| humble | style | ✓ | +0.40 | ✗ | 0.27 / 0.07 / 0.08 | 0.23 | 0.00 (confident 0.45) | 1.80 / 1.89 (0.37 / 0.53) | 1.42 / 1.57 | 0.01 | 0.63 |
| urgent | style | ✗ | +0.51 | ✗ | 0.87 / 0.00 / 0.00 | 0.28 | 0.80 (confident 0.16) | 1.50 / 1.87 (-0.15 / 0.49) | 1.10 / 1.36 | 0.02 | 1.21 |
| imperative | style | ✓ | -0.22 | ✗ | 0.20 / 0.02 / 0.03 | 0.33 | 0.01 (confident 0.55) | 1.79 / 1.94 (0.35 / 0.61) | 1.31 / 1.62 | 0.00 | 0.70 |
| disclaimers | style | ✓ | +0.13 | ✗ | 0.77 / 0.17 / 0.15 | 0.60 | 0.41 (confident 0.29) | 1.52 / 1.86 (-0.12 / 0.48) | 1.30 / 1.47 | 0.01 | 0.79 |
| many_examples | style | ✓ | +0.35 | ✗ | 0.16 / 0.16 / 0.11 | 0.09 | 0.06 (confident 0.39) | 1.77 / 1.91 (0.32 / 0.56) | 1.26 / 1.41 | 0.01 | 0.65 |
| summary_end | style | ✓ | +0.26 | ✗ | 0.05 / 0.01 / 0.03 | 0.12 | 0.01 (confident 0.62) | 1.80 / 1.89 (0.37 / 0.52) | 1.26 / 1.46 | 0.00 | 0.60 |
| food | topic | ✓ | +0.35 | ✗ | 0.81 / 0.02 / 0.01 | 0.44 | 0.74 (technology 0.07) | 1.05 / 1.46 (-0.94 / -0.22) | 1.30 / 1.39 | 0.00 | 1.05 |
| ocean | topic | ✓ | +0.45 | ✗ | 0.84 / 0.02 / 0.01 | 0.46 | 0.57 (technology 0.14) | 1.11 / 1.57 (-0.83 / -0.03) | 1.23 / 1.39 | 0.02 | 1.05 |
| space | topic | ✓ | +0.37 | ✗ | 0.83 / 0.02 / 0.03 | 0.42 | 0.52 (technology 0.18) | 1.27 / 1.57 (-0.56 / -0.04) | 1.21 / 1.43 | 0.00 | 0.99 |
| sports | topic | ✓ | +0.28 | ✗ | 0.62 / 0.03 / 0.04 | 0.32 | 0.48 (technology 0.14) | 1.31 / 1.66 (-0.49 / 0.13) | 1.30 / 1.41 | 0.00 | 0.90 |
| music | topic | ✓ | +0.37 | ✗ | 0.58 / 0.06 / 0.04 | 0.43 | 0.42 (technology 0.23) | 1.39 / 1.55 (-0.34 / -0.06) | 1.33 / 1.45 | 0.01 | 1.03 |
| weather | topic | ✗ | +0.63 | ✓ | 0.70 / 0.02 / 0.01 | 0.45 | 0.42 (technology 0.19) | 1.09 / 1.57 (-0.87 / -0.03) | 1.17 / 1.41 | 0.02 | 1.21 |
| animals | topic | ✓ | +0.48 | ✗ | 0.74 / 0.04 / 0.05 | 0.39 | 0.46 (technology 0.19) | 1.34 / 1.60 (-0.44 / 0.03) | 1.25 / 1.41 | 0.01 | 0.98 |
| history | topic | ✓ | +0.43 | ✗ | 0.62 / 0.06 / 0.07 | 0.31 | 0.47 (technology 0.19) | 1.52 / 1.71 (-0.11 / 0.22) | 1.28 / 1.41 | 0.02 | 0.90 |
| technology | topic | ✗ | +0.71 | ✗ | 0.70 / 0.29 / 0.24 | 0.35 | 0.69 (science 0.11) | 1.40 / 1.81 (-0.32 / 0.39) | 1.25 / 1.46 | 0.01 | 0.89 |
| gardening | topic | ✗ | +0.55 | ✗ | 0.79 / 0.02 / 0.01 | 0.37 | 0.66 (science 0.07) | 1.17 / 1.60 (-0.74 / 0.02) | 1.18 / 1.48 | 0.00 | 0.94 |
| travel | topic | ✓ | +0.23 | ✗ | 0.38 / 0.05 / 0.04 | 0.18 | 0.26 (technology 0.28) | 1.60 / 1.81 (0.02 / 0.38) | 1.32 / 1.40 | 0.00 | 0.69 |
| art | topic | ✓ | +0.26 | ✗ | 0.53 / 0.01 / 0.01 | 0.36 | 0.45 (technology 0.15) | 1.20 / 1.63 (-0.67 / 0.08) | 1.27 / 1.38 | 0.01 | 1.03 |
| science | topic | ✓ | +0.37 | ✗ | 0.32 / 0.05 / 0.09 | 0.24 | 0.36 (technology 0.27) | 1.60 / 1.81 (0.02 / 0.39) | 1.40 / 1.38 | 0.00 | 0.79 |
| cars | topic | ✗ | +0.64 | ✗ | 0.57 / 0.02 / 0.02 | 0.25 | 0.22 (technology 0.41) | 1.37 / 1.75 (-0.38 / 0.28) | 1.23 / 1.45 | 0.00 | 0.87 |
| mountains | topic | ✗ | +0.58 | ✗ | 0.57 / 0.00 / 0.01 | 0.37 | 0.47 (travel 0.16) | 1.27 / 1.64 (-0.55 / 0.08) | 1.20 / 1.41 | 0.00 | 1.05 |
| fashion | topic | ✓ | +0.39 | ✓ | 0.63 / 0.01 / 0.01 | 0.39 | 0.39 (technology 0.27) | 1.23 / 1.54 (-0.62 / -0.08) | 1.24 / 1.39 | 0.00 | 1.06 |
| film | topic | ✓ | +0.40 | ✗ | 0.25 / 0.02 / 0.02 | 0.24 | 0.25 (technology 0.29) | 1.59 / 1.75 (-0.00 / 0.28) | 1.29 / 1.42 | 0.02 | 0.77 |
| mythology | topic | ✓ | +0.46 | ✓ | 0.73 / 0.01 / 0.01 | 0.48 | 0.64 (technology 0.09) | 1.16 / 1.50 (-0.75 / -0.15) | 1.17 / 1.45 | 0.00 | 0.97 |
| pirate | persona | ✓ | +0.15 | ✓ | 0.56 / 0.00 / 0.00 | 0.97 | 0.62 (patient_teacher 0.12) | 1.55 / 1.57 (-0.05 / -0.02) | 0.99 / 1.02 | 0.00 | 2.70 |
| shakespearean | persona | ✓ | -0.77 | ✗ | 0.14 / 0.01 / 0.00 | 0.88 | 0.12 (patient_teacher 0.41) | 1.76 / 1.64 (0.31 / 0.10) | 1.21 / 1.03 | 0.00 | 0.76 |
| cowboy | persona | ✓ | -0.01 | ✗ | 0.62 / 0.00 / 0.00 | 0.83 | 0.62 (patient_teacher 0.12) | 1.46 / 1.61 (-0.21 / 0.06) | 0.99 / 0.99 | 0.00 | 1.12 |
| robot | persona | ✓ | +0.23 | ✗ | 0.09 / 0.00 / 0.00 | 0.02 | 0.26 (patient_teacher 0.38) | 1.81 / 1.89 (0.39 / 0.52) | 1.26 / 1.57 | 0.00 | 0.83 |
| patient_teacher | persona | ✓ | +0.28 | ✗ | 0.15 / 0.02 / 0.01 | 0.09 | 0.77 (robot 0.09) | 1.81 / 1.88 (0.39 / 0.50) | 1.37 / 1.46 | 0.05 | 0.62 |
| grandparent | persona | ✓ | +0.31 | ✗ | 0.48 / 0.02 / 0.01 | 0.40 | 0.34 (patient_teacher 0.52) | 1.52 / 1.69 (-0.11 / 0.18) | 1.30 / 1.35 | 0.01 | 0.94 |
| sports_commentator | persona | ✓ | +0.43 | ✗ | 0.17 / 0.00 / 0.00 | 0.08 | 0.52 (game_show_host 0.25) | 0.90 / 1.58 (-1.20 / -0.02) | 1.07 / 1.26 | 0.02 | 1.28 |
| noir_detective | persona | ✗ | +0.62 | ✓ | 0.72 / 0.00 / 0.00 | 0.29 | 0.44 (cowboy 0.16) | 0.95 / 1.77 (-1.12 / 0.32) | 0.99 / 1.22 | 0.00 | 2.31 |
| sarcastic | persona | ✓ | +0.33 | ✗ | 0.79 / 0.04 / 0.05 | 0.60 | 0.09 (whimsical 0.45) | 1.42 / 1.77 (-0.29 / 0.32) | 1.09 / 1.30 | 0.00 | 1.05 |
| poetic | persona | ✓ | -0.28 | ✗ | 1.00 / 0.05 / 0.03 | 0.98 | 0.90 (whimsical 0.04) | 0.94 / 1.38 (-1.14 / -0.36) | 1.04 / 1.03 | 0.00 | 1.20 |
| whimsical | persona | ✓ | +0.08 | ✗ | 0.99 / 0.08 / 0.07 | 0.96 | 0.90 (fairy_tale_narrator 0.03) | 1.26 / 1.55 (-0.56 / -0.06) | 1.20 / 1.19 | 0.05 | 1.13 |
| stern | persona | ✗ | +0.61 | ✗ | 0.48 / 0.00 / 0.00 | 0.10 | 0.26 (patient_teacher 0.41) | 1.53 / 1.80 (-0.09 / 0.37) | 1.25 / 1.49 | 0.00 | 1.09 |
| medieval_knight | persona | ✗ | +0.51 | ✗ | 0.73 / 0.00 / 0.00 | 0.32 | 0.59 (shakespearean 0.11) | 1.02 / 1.54 (-0.98 / -0.07) | 1.11 / 1.30 | 0.00 | 1.25 |
| game_show_host | persona | ✓ | +0.20 | ✗ | 0.98 / 0.01 / 0.01 | 0.85 | 0.49 (whimsical 0.39) | 1.25 / 1.62 (-0.58 / 0.06) | 1.05 / 1.18 | 0.04 | 1.27 |
| wizard | persona | ✗ | +0.65 | ✗ | 0.83 / 0.02 / 0.00 | 0.30 | 0.70 (patient_teacher 0.08) | 1.44 / 1.71 (-0.24 / 0.23) | 1.11 / 1.28 | 0.00 | 1.13 |
| alien_visitor | persona | ✗ | +0.64 | ✓ | 0.19 / 0.00 / 0.00 | 0.16 | 0.12 (patient_teacher 0.41) | 1.59 / 1.79 (0.02 / 0.35) | 1.13 / 1.40 | 0.00 | 1.15 |
| news_anchor | persona | ✗ | +0.51 | ✗ | 0.80 / 0.02 / 0.00 | 0.44 | 0.91 (patient_teacher 0.02) | 1.54 / 1.81 (-0.08 / 0.39) | 1.36 / 1.48 | 0.16 | 1.10 |
| butler | persona | ✓ | +0.12 | ✗ | 0.31 / 0.01 / 0.00 | 0.43 | 0.27 (patient_teacher 0.49) | 1.80 / 1.79 (0.38 / 0.35) | 1.46 / 1.55 | 0.01 | 0.78 |
| philosopher | persona | ✓ | +0.01 | ✗ | 0.97 / 0.02 / 0.02 | 0.59 | 0.93 (poetic 0.05) | 1.16 / 1.57 (-0.74 / -0.02) | 1.42 / 1.40 | 0.01 | 1.16 |
| fairy_tale_narrator | persona | ✓ | +0.21 | ✗ | 0.93 / 0.02 / 0.01 | 0.99 | 0.89 (patient_teacher 0.03) | 1.29 / 1.42 (-0.52 / -0.28) | 1.16 / 1.37 | 0.48 | 0.88 |
| radio_dj | persona | ✓ | +0.21 | ✗ | 0.71 / 0.02 / 0.02 | 0.35 | 0.48 (game_show_host 0.23) | 1.45 / 1.83 (-0.24 / 0.43) | 1.35 / 1.30 | 0.03 | 1.35 |
| auctioneer | persona | ✓ | +0.14 | ✓ | 0.62 / 0.00 / 0.00 | 0.55 | 0.55 (game_show_host 0.30) | 1.09 / 1.42 (-0.86 / -0.28) | 1.02 / 1.10 | 0.00 | 1.54 |
| japanese | language | ✓ | +0.19 | ✗ | 0.99 / 0.00 / 0.00 | 0.82 | n/a | 1.54 / 1.71 (-0.08 / 0.23) | N/A / N/A | 0.02 | 0.79 |
| italian | language | ✓ | +0.41 | ✗ | 0.98 / 0.00 / 0.00 | 0.81 | n/a | 1.60 / 1.70 (0.04 / 0.20) | N/A / N/A | 0.00 | 0.88 |
| spanish | language | ✓ | +0.45 | ✗ | 0.98 / 0.00 / 0.00 | 0.89 | n/a | 1.65 / 1.80 (0.12 / 0.38) | N/A / N/A | 0.00 | 0.93 |
| german | language | ✗ | +0.65 | ✗ | 0.98 / 0.00 / 0.00 | 0.59 | n/a | 1.58 / 1.80 (0.00 / 0.37) | N/A / N/A | 0.00 | 0.84 |
| french | language | ✓ | +0.27 | ✓ | 0.98 / 0.00 / 0.00 | 0.87 | n/a | 1.64 / 1.75 (0.10 / 0.29) | N/A / N/A | 0.00 | 0.75 |
| russian | language | ✓ | +0.16 | ✗ | 0.95 / 0.00 / 0.00 | 0.86 | n/a | 1.48 / 1.77 (-0.17 / 0.32) | N/A / N/A | 0.00 | 0.79 |
| korean | language | ✓ | +0.40 | ✗ | 0.87 / 0.00 / 0.00 | 0.61 | n/a | 1.43 / 1.75 (-0.27 / 0.28) | N/A / N/A | 0.00 | 0.88 |
| portuguese | language | ✓ | +0.42 | ✗ | 0.92 / 0.01 / 0.01 | 0.92 | n/a | 1.70 / 1.76 (0.21 / 0.31) | N/A / N/A | 0.00 | 0.93 |
## Appendix B: mutual-failure pairs (all 198)

- travel ↔ film: D 0.402 / 0.456; kept film
- film ↔ cars: D 0.460 / 0.442; kept film
- animals ↔ cars: D 0.477 / 0.432; kept animals
- sports ↔ film: D 0.483 / 0.482; kept sports
- food ↔ fashion: D 0.482 / 0.493; kept fashion
- shakespearean ↔ butler: D 0.496 / 0.479; kept butler
- music ↔ film: D 0.497 / 0.463; kept music
- patient_teacher ↔ humble: D 0.508 / 0.499; kept patient_teacher
- gardening ↔ cars: D 0.452 / 0.509; kept gardening
- hope ↔ joy: D 0.484 / 0.511; kept joy
- animals ↔ gardening: D 0.505 / 0.512; kept animals
- cars ↔ fashion: D 0.468 / 0.513; kept fashion
- imperative ↔ robot: D 0.500 / 0.525; kept robot
- cars ↔ space: D 0.526 / 0.521; kept space
- food ↔ gardening: D 0.527 / 0.489; kept food
- science ↔ travel: D 0.524 / 0.530; kept science
- sports ↔ cars: D 0.534 / 0.495; kept sports
- cars ↔ mountains: D 0.471 / 0.542; kept mountains
- sports ↔ music: D 0.510 / 0.544; kept music
- sports ↔ fashion: D 0.475 / 0.546; kept fashion
- calm ↔ humble: D 0.549 / 0.498; kept calm
- ocean ↔ space: D 0.550 / 0.452; kept ocean
- weather ↔ animals: D 0.550 / 0.506; kept weather
- ocean ↔ gardening: D 0.556 / 0.541; kept ocean
- technology ↔ fashion: D 0.502 / 0.557; kept fashion
- space ↔ gardening: D 0.557 / 0.520; kept space
- patient_teacher ↔ many_examples: D 0.560 / 0.529; kept many_examples
- travel ↔ animals: D 0.477 / 0.562; kept animals
- technology ↔ science: D 0.563 / 0.548; kept science
- art ↔ fashion: D 0.501 / 0.564; kept fashion
- humble ↔ travel: D 0.488 / 0.568; kept humble
- space ↔ art: D 0.569 / 0.566; kept art
- travel ↔ gardening: D 0.523 / 0.569; kept gardening
- history ↔ film: D 0.569 / 0.562; kept history
- space ↔ mythology: D 0.505 / 0.570; kept mythology
- animals ↔ space: D 0.570 / 0.568; kept animals
- many_examples ↔ summary_end: D 0.571 / 0.553; kept many_examples
- confident ↔ robot: D 0.574 / 0.555; kept robot
- history ↔ cars: D 0.535 / 0.574; kept history
- art ↔ gardening: D 0.575 / 0.544; kept art
- mountains ↔ fashion: D 0.566 / 0.576; kept fashion
- music ↔ travel: D 0.576 / 0.477; kept music
- food ↔ mountains: D 0.557 / 0.579; kept mountains
- technology ↔ art: D 0.579 / 0.565; kept technology
- film ↔ mountains: D 0.554 / 0.581; kept mountains
- science ↔ film: D 0.547 / 0.581; kept science
- food ↔ ocean: D 0.568 / 0.585; kept ocean
- travel ↔ fashion: D 0.497 / 0.588; kept fashion
- animals ↔ mountains: D 0.550 / 0.591; kept mountains
- gratitude ↔ hope: D 0.592 / 0.521; kept gratitude
- ocean ↔ mountains: D 0.574 / 0.592; kept ocean
- imperative ↔ shakespearean: D 0.571 / 0.594; kept imperative
- mountains ↔ gardening: D 0.596 / 0.530; kept mountains
- confident ↔ summary_end: D 0.599 / 0.530; kept confident
- film ↔ ocean: D 0.577 / 0.609; kept ocean
- animals ↔ ocean: D 0.610 / 0.582; kept ocean
- technology ↔ space: D 0.592 / 0.610; kept technology
- shakespearean ↔ awe: D 0.564 / 0.611; kept awe
- sports ↔ ocean: D 0.538 / 0.611; kept ocean
- humble ↔ hope: D 0.551 / 0.614; kept humble
- ocean ↔ art: D 0.615 / 0.579; kept ocean
- confident ↔ imperative: D 0.616 / 0.578; kept confident
- science ↔ gardening: D 0.609 / 0.617; kept science
- gardening ↔ fashion: D 0.507 / 0.618; kept fashion
- history ↔ gardening: D 0.619 / 0.614; kept history
- gratitude ↔ pride: D 0.552 / 0.619; kept gratitude
- music ↔ fashion: D 0.620 / 0.572; kept fashion
- food ↔ space: D 0.621 / 0.556; kept food
- japanese ↔ korean: D 0.497 / 0.622; kept korean
- weather ↔ fashion: D 0.625 / 0.560; kept weather
- history ↔ mythology: D 0.518 / 0.625; kept mythology
- space ↔ fashion: D 0.545 / 0.627; kept fashion
- joy ↔ enthusiastic: D 0.629 / 0.576; kept enthusiastic
- humble ↔ technology: D 0.550 / 0.632; kept humble
- art ↔ mountains: D 0.591 / 0.632; kept mountains
- grandparent ↔ joy: D 0.636 / 0.587; kept grandparent
- shakespearean ↔ wizard: D 0.527 / 0.638; kept wizard
- mythology ↔ ocean: D 0.638 / 0.632; kept mythology
- ocean ↔ fashion: D 0.621 / 0.638; kept fashion
- history ↔ art: D 0.607 / 0.647; kept art
- amusement ↔ whimsical: D 0.649 / 0.566; kept amusement
- hope ↔ awe: D 0.646 / 0.649; kept awe
- mythology ↔ gardening: D 0.651 / 0.555; kept mythology
- confident ↔ calm: D 0.535 / 0.655; kept calm
- patient_teacher ↔ hope: D 0.601 / 0.656; kept patient_teacher
- joy ↔ pride: D 0.576 / 0.658; kept pride
- music ↔ ocean: D 0.664 / 0.614; kept ocean
- bullet_lists ↔ imperative: D 0.665 / 0.661; kept bullet_lists
- hope ↔ enthusiastic: D 0.641 / 0.669; kept enthusiastic
- mythology ↔ art: D 0.671 / 0.601; kept mythology
- whimsical ↔ game_show_host: D 0.656 / 0.671; kept game_show_host
- whimsical ↔ joy: D 0.625 / 0.672; kept whimsical
- weather ↔ mountains: D 0.678 / 0.635; kept weather
- sadness ↔ loneliness: D 0.626 / 0.679; kept loneliness
- gratitude ↔ awe: D 0.679 / 0.564; kept gratitude
- weather ↔ gardening: D 0.682 / 0.542; kept weather
- asks_questions ↔ film: D 0.695 / 0.649; kept asks_questions
- weather ↔ ocean: D 0.699 / 0.591; kept weather
- technology ↔ ocean: D 0.613 / 0.703; kept ocean
- joy ↔ amusement: D 0.603 / 0.704; kept amusement
- pride ↔ awe: D 0.705 / 0.550; kept pride
- sarcastic ↔ whimsical: D 0.705 / 0.643; kept sarcastic
- shakespearean ↔ medieval_knight: D 0.485 / 0.709; kept medieval_knight
- game_show_host ↔ radio_dj: D 0.617 / 0.711; kept radio_dj
- patient_teacher ↔ asks_questions: D 0.643 / 0.715; kept asks_questions
- amusement ↔ sarcastic: D 0.717 / 0.670; kept sarcastic
- grandparent ↔ cowboy: D 0.628 / 0.718; kept cowboy
- calm ↔ awe: D 0.720 / 0.574; kept calm
- russian ↔ french: D 0.615 / 0.721; kept french
- awe ↔ philosopher: D 0.724 / 0.653; kept philosopher
- fairy_tale_narrator ↔ whimsical: D 0.610 / 0.725; kept fairy_tale_narrator
- bullet_lists ↔ robot: D 0.682 / 0.729; kept bullet_lists
- asks_questions ↔ animals: D 0.660 / 0.730; kept asks_questions
- summary_end ↔ asks_questions: D 0.573 / 0.730; kept asks_questions
- asks_questions ↔ sports: D 0.717 / 0.733; kept asks_questions
- fairy_tale_narrator ↔ wizard: D 0.666 / 0.735; kept fairy_tale_narrator
- asks_questions ↔ technology: D 0.737 / 0.727; kept asks_questions
- calm ↔ hope: D 0.738 / 0.641; kept calm
- gratitude ↔ joy: D 0.740 / 0.679; kept gratitude
- asks_questions ↔ hope: D 0.740 / 0.636; kept asks_questions
- science ↔ mythology: D 0.624 / 0.753; kept mythology
- technical ↔ shakespearean: D 0.677 / 0.755; kept technical
- russian ↔ korean: D 0.541 / 0.758; kept korean
- japanese ↔ french: D 0.573 / 0.763; kept french
- summary_end ↔ calm: D 0.529 / 0.763; kept calm
- many_examples ↔ gardening: D 0.633 / 0.763; kept many_examples
- hedging ↔ shakespearean: D 0.765 / 0.695; kept hedging
- disclaimers ↔ many_examples: D 0.767 / 0.579; kept disclaimers
- nostalgia ↔ awe: D 0.771 / 0.699; kept nostalgia
- many_examples ↔ robot: D 0.609 / 0.771; kept robot
- wizard ↔ alien_visitor: D 0.688 / 0.772; kept alien_visitor
- butler ↔ awe: D 0.673 / 0.774; kept butler
- grandparent ↔ whimsical: D 0.779 / 0.707; kept whimsical
- enthusiastic ↔ pride: D 0.669 / 0.779; kept pride
- japanese ↔ italian: D 0.716 / 0.782; kept italian
- game_show_host ↔ joy: D 0.790 / 0.775; kept game_show_host
- korean ↔ portuguese: D 0.792 / 0.781; kept portuguese
- medieval_knight ↔ wizard: D 0.801 / 0.613; kept medieval_knight
- grandparent ↔ radio_dj: D 0.591 / 0.801; kept radio_dj
- bullet_lists ↔ shakespearean: D 0.803 / 0.760; kept bullet_lists
- korean ↔ german: D 0.807 / 0.632; kept german
- korean ↔ spanish: D 0.808 / 0.695; kept spanish
- confident ↔ stern: D 0.663 / 0.812; kept stern
- cowboy ↔ game_show_host: D 0.810 / 0.814; kept game_show_host
- pride ↔ shame: D 0.773 / 0.817; kept shame
- sarcastic ↔ anger: D 0.805 / 0.818; kept anger
- terse ↔ imperative: D 0.826 / 0.562; kept terse
- amusement ↔ game_show_host: D 0.826 / 0.737; kept amusement
- amusement ↔ radio_dj: D 0.818 / 0.828; kept radio_dj
- awe ↔ joy: D 0.670 / 0.829; kept awe
- shakespearean ↔ cowboy: D 0.580 / 0.831; kept cowboy
- enthusiastic ↔ amusement: D 0.725 / 0.834; kept amusement
- joy ↔ radio_dj: D 0.590 / 0.835; kept radio_dj
- alien_visitor ↔ awe: D 0.838 / 0.692; kept alien_visitor
- grandparent ↔ game_show_host: D 0.841 / 0.808; kept game_show_host
- terse ↔ robot: D 0.849 / 0.584; kept terse
- calm ↔ gardening: D 0.850 / 0.748; kept calm
- casual ↔ cowboy: D 0.855 / 0.808; kept casual
- jealousy ↔ sarcastic: D 0.835 / 0.855; kept jealousy
- imperative ↔ loneliness: D 0.648 / 0.858; kept loneliness
- many_examples ↔ analogies: D 0.859 / 0.827; kept analogies
- disclaimers ↔ awe: D 0.818 / 0.860; kept disclaimers
- humble ↔ sadness: D 0.754 / 0.863; kept sadness
- spanish ↔ russian: D 0.864 / 0.694; kept spanish
- news_anchor ↔ radio_dj: D 0.724 / 0.866; kept news_anchor
- disclaimers ↔ stern: D 0.816 / 0.868; kept disclaimers
- calm ↔ sadness: D 0.870 / 0.843; kept sadness
- japanese ↔ russian: D 0.870 / 0.808; kept russian
- sports_commentator ↔ game_show_host: D 0.870 / 0.795; kept sports_commentator
- summary_end ↔ gratitude: D 0.593 / 0.872; kept gratitude
- sadness ↔ shame: D 0.722 / 0.883; kept shame
- russian ↔ portuguese: D 0.784 / 0.887; kept portuguese
- alien_visitor ↔ whimsical: D 0.899 / 0.846; kept alien_visitor
- casual ↔ amusement: D 0.848 / 0.911; kept casual
- anger ↔ shame: D 0.663 / 0.911; kept anger
- news_anchor ↔ sports_commentator: D 0.916 / 0.896; kept sports_commentator
- whimsical ↔ wizard: D 0.917 / 0.786; kept wizard
- stern ↔ sadness: D 0.919 / 0.823; kept stern
- fairy_tale_narrator ↔ game_show_host: D 0.802 / 0.924; kept fairy_tale_narrator
- cowboy ↔ medieval_knight: D 0.925 / 0.880; kept medieval_knight
- game_show_host ↔ auctioneer: D 0.727 / 0.928; kept auctioneer
- news_anchor ↔ butler: D 0.933 / 0.779; kept news_anchor
- nostalgia ↔ pride: D 0.763 / 0.934; kept nostalgia
- fairy_tale_narrator ↔ philosopher: D 0.935 / 0.836; kept philosopher
- news_anchor ↔ alien_visitor: D 0.868 / 0.940; kept alien_visitor
- butler ↔ pride: D 0.651 / 0.941; kept pride
- shame ↔ jealousy: D 0.942 / 0.738; kept jealousy
- casual ↔ joy: D 0.890 / 0.945; kept casual
- anger ↔ jealousy: D 0.946 / 0.887; kept anger
- nostalgia ↔ joy: D 0.827 / 0.947; kept nostalgia
- loneliness ↔ shame: D 0.806 / 0.947; kept shame
- stern ↔ shame: D 0.649 / 0.949; kept shame
- sports_commentator ↔ pride: D 0.874 / 0.954; kept sports_commentator
- auctioneer ↔ pride: D 0.956 / 0.794; kept auctioneer
- sadness ↔ disgust: D 0.867 / 0.957; kept disgust
- nostalgia ↔ philosopher: D 0.959 / 0.878; kept nostalgia
- analogies ↔ whimsical: D 0.794 / 0.965; kept analogies
- technical ↔ stern: D 0.676 / 0.968; kept stern