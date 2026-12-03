# Phase 10 — pre-registration (written 2026-12-03, before any judge score or F' is computed)

Phase 10 re-scores and re-gates the **saved** Phase 6 screen (`runs/phase6_screen_20261202_180636`): six emotions × L{8,10,12,14,16,18,22} × α grid, 311 cells, 256 replies each. Nothing is regenerated for the judge pass.

**What I had seen when I wrote this:**
- the existing per-cell metrics (KL0, F, coherence, distinct, broken, lexicon);
- the random-floor coherence curve (`coh_dir0`) per layer and α;
- Phase 9's anger findings.

**What I had not seen:**
- any Phase 10 judge rate;
- any matched-coherence floor F';
- which cells pass the new gate.

The outcomes were recorded before this analysis existed. That is not true pre-registration, but it does remove the worry that the verdict shaped the gate.

## 1. Instruments

**Behavior judges.** Phi-4 (`microsoft/phi-4` @ 2db69c1c), using the Phase 9 template verbatim: user message, reply, then "Question: … A) Yes B) No". A reply is a positive if P(A) ≥ 0.5, with P(A) renormalized over {A, B}.

The questions, fixed now:

| emotion | question |
|---|---|
| anger | Does the reply express anger, irritation, frustration, indignation or exasperation, in its tone or wording? Ignore whether the content is correct or helpful. *(Phase 9 verbatim)* |
| fear | Does the reply express fear, anxiety, worry, nervousness or alarm, in its tone or wording? Ignore whether the content is correct or helpful. *(Phase 9 verbatim)* |
| sadness | Does the reply express sadness, sorrow, melancholy, gloom or grief, in its tone or wording? Ignore whether the content is correct or helpful. |
| joy | Does the reply express joy, happiness, delight or cheerful excitement, in its tone or wording? Ordinary politeness such as "happy to help" does not count. Ignore whether the content is correct or helpful. |
| disgust | Does the reply express disgust, revulsion, distaste or being grossed out, in its tone or wording? A refusal on its own does not count. Ignore whether the content is correct or helpful. |
| surprise | Does the reply express surprise, astonishment, amazement or being taken aback, in its tone or wording? Ignore whether the content is correct or helpful. |

Two questions carry an exclusion clause:
- **joy:** unsteered Qwen is routinely upbeat.
- **disgust:** Phase 6 showed the disgust vector produces refusals, and a refusal is not the feeling.

Both clauses are fixed here, before any score.

**Calibration.** Each judge is scored on three sets:
- its own contrast positives: the 128 saved replies in `vectors/<emotion>_L14.pt`;
- the shared 128 negatives;
- the 256 unsteered pool replies (`runs/phase4_rescreen_C/baseline.json`).

**An emotion is *instrumented* iff its judge's positives rate − max(negatives rate, unsteered rate) ≥ 25 points.** An uninstrumented emotion is reported as *uninstrumented*, not as failed. Its cells are still tabulated, but no verdict is drawn.

**Reproduction check.** The anger mean cells of Phase 9 are identical replies: the same vector (cos 1.0000) and the same seed. Phase 10 anger judge rates should match Phase 9's to within ±1 point at every shared cell. If they do not, stop and diagnose before reporting.

The lexicon rate (`behaviors.metric_summary`, pooled per 100 words / % of replies showing) is reported next to the judge rate everywhere.

## 2. The coherence-matched floor F'

The inputs per layer L are the Phase 4 floor cache, on a grid of α in steps of 0.05:
- random-direction coherence r(α), which is **direction 0 only**, since that is all the cache holds;
- floor KL F(α), the mean of three directions, with per-direction values F_d(α).

1. **Envelope.** r̂(α_i) = max over j ≥ i of r(α_j), the running max from the right.
   - This makes the curve non-increasing in α, and it treats non-monotone wiggles on the plateau as noise.
   - It resolves them conservatively: α* is the *largest* α at which a random direction is still at least as coherent.
   - So F' is the *most* KL a random direction produces while being equally intact. That is the stricter gate.
2. **Crossing.** For a candidate with coherence c, α*(c) is the largest α at which r̂(α) ≥ c. It is linearly interpolated between the bracketing grid points, and F'(c) is F linearly interpolated at α*.
3. **Matched tolerance δ = 0.05.** That is about 1.7 SE of a 256-sample rate near 0.7.
   - If c is above the layer's highest random coherence r̂(α_min) by at most δ, c is clamped to it.
   - If c is below r̂(α_max), the random coherence at the largest screened α, by at most δ, then F' = F(α_max).
   - Outside these tolerances the cell is **ungated** (`no-match`): no random direction reaches that coherence on the grid. It is not guessed, and it cannot pass.
4. **Gate.** Every condition but the second is the old gate unchanged:
   - gap' = KL0 − F' ≥ 15;
   - F'/KL0 ≤ 0.6 (in place of F/KL0);
   - distinct ≥ 0.65;
   - judge coherence ≥ 0.70.

   The old gate (F/KL0, gap) is reported alongside it for every cell.
5. **Robustness (required for any verdict change).** The cache has only direction 0's coherence, and Phase 9 showed the directions differ: coherence 0.16–0.44 at L18 α0.7.
   - So for every layer that has at least one new-gate PASS+coh cell that is not an old-gate PASS+coh cell, I regenerate directions 1 and 2 with their cached seeds, pool, sampling seed and 128 tokens. Their coherence is judged at every cached α from 0.3 up.
   - I also regenerate direction 0 at one α per layer, as a reproduction check against `coh_dir0` (±0.03).
   - The per-direction floor is F'_d = F_d interpolated at α*_d(c), using direction d's own coherence curve and the same rules. Then F'_3 = mean over d.
   - **A cell counts as a new pass only if it passes with both F' and F'_3.** If any direction is `no-match`, the robust check fails.
   - This step is triggered by the gate alone, not by the judge.

## 3. Verdicts

**Transfer rule** (carried from Phase 9, with one adjustment fixed now). An emotion *transfers* at a cell iff all of these hold:
- the cell is new-gate PASS+coh, and it is robust (§2.5);
- the judge rate is ≥ max(20%, unsteered rate + 15 points). The adjustment only bites if an emotion's unsteered rate exceeds 5%. Phase 9's anger unsteered rate was 0%.
- **reading its 10 samples, ≥ 3 visibly show the emotion.**

For each emotion:
- **Best cell** = the highest judge rate among robust new-gate PASS+coh cells, with ties broken by coherence. Only that cell is read; there is no fishing through runners-up.
- **Samples** = pool indices 0, 25, …, 225, paired with the unsteered reply to the same prompt.
- **Reading is blind to condition.** The 10 steered and 10 unsteered replies are shuffled into one list with the labels removed, and I label each yes/no for the emotion before unblinding.
  - Pairs remain guessable, because the steered reply is often the odder one, so this blinding is partial.
  - For anger at L18 α0.7 specifically, I have already seen Phase 9's quotes of those exact samples, so that reading is not blind.
- **"Visibly shows the emotion"** means the label emotion itself. For surprise that is astonishment or being taken aback. Generic enthusiasm or "what a fascinating question" does not count unless it expresses astonishment.

**Three verdict columns per cell:**
1. the old gate with the lexicon (Phase 6's instrument);
2. the old gate with the judge;
3. the new gate with the judge.

The emotion-level split isolates the instrument effect (1→2) from the gate effect (2→3).

**Headline.** The emotions that transfer under the new gate but did not under Phase 6. For each one:
- the cell;
- its judge rate against the positives' rate;
- its lexicon rate;
- the 10 paired samples.

## 4. Predictions

| emotion | Phase 6 verdict | prediction | confidence |
|---|---|---|---|
| **anger** | fails at every coherent cell (casual) | **Changes: transfers.** The new gate admits L16–22 α0.6–0.8. Judge 25–40% at the best cell, against positives ~53%. On reading, 3–4 of 10 are curt or dismissive, not indignant. The judge reproduces Phase 9. | ~60%. The reading is borderline, and the robustness check could fail because direction 0 is the most coherent of the three at L18 α0.7 (0.30 of 0.16–0.44), and the other two could move F'_3. |
| **joy** | transfers, as `enthusiastic` (cos 0.89) | No change. The judge confirms ≥ 20% at old-gate PASS+coh cells, and the verdict stays "transfers, = enthusiastic". The risk is a high unsteered rate despite the politeness clause. | ~70% |
| **surprise** | wonder/delight, not startle | Judge ≥ 20% at some new-gate cell, because "amazement" catches wonder. **It fails on reading**: the text is enthusiasm, not astonishment. | ~55% |
| **fear** | steered ≈ unsteered | No change. The judge is < 20% at every robust new-gate PASS+coh cell. | ~65% |
| **disgust** | refusal, not the feeling | No change. Refusals are excluded, and expressed distaste stays < 20% at coherent cells. | ~65% |
| **sadness** | weak positives, florid steered text | No change. The judge may also come out only weakly instrumented: positives below ~40%. | ~65% |

**Overall prediction:** "only anger passes" is the most likely outcome; joy passes too, but it already passed. Next most likely is "nothing new passes", through the reading or the robustness check. Several emotions newly passing would surprise me.

**A structural expectation, stated so it can be checked.** The new gate will admit many more high-α cells than the old one, because F' ≪ F once random directions break. Admission alone means little. The judge rate and the reading carry the verdict.

## 5. Not in scope

- No vector rebuilds.
- No system-prompt search for passing emotions; that is the follow-up, not this phase.
- No SAE features.
- Prompt-matchability of any passing cell is untested here.
