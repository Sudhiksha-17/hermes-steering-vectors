# Closure for the M4 language vectors (EXPLORATORY)

Overnight step 8, 2026-12-17. **Exploratory; not pre-registered.** Script `analysis/m4_language_closure.py`; records `runs/m4lang_*.json`.

Each Phase 22 v2 M4 language vector (gate A) is steered at the v2 norm (0.6 × residual_norm(L12) = 35.59, L12, all positions). Rung 2 and a fresh rung-4 search (the Phase 21b procedure: ladder + 48 proposals from Qwen2.5-14B, train-KL selection on train[64:192], gate v2 feedback) are scored with the Phase 18 closure protocol on heldout[0:200]. Closure = 100·(B − KL)/(B − F). The Phase 21b numbers are for the Phase 19 DiffMean vectors at norm 17.80, a different vector **and** a different norm, so the comparison is descriptive: closure is normalised per cell, but the two cells are different interventions.

| language | cos(M4, P19) | steered rate | B | F | gap | rung 2 closure | search closure | search − rung 2 (± SE) | 21b DiffMean: rung 2 / search closure |
|---|---|---|---|---|---|---|---|---|---|
| japanese | 0.11 | 0.99 | 81.7 | 45.37 | 36.3 | 50.8 | 69.9 | +19.1 ± 1.3 | 31.7 / 42.0 |
| italian | 0.12 | 0.96 | 96.9 | 45.37 | 51.5 | 44.3 | 43.4 | -0.9 ± 0.8 | 38.1 / 38.1 |
| spanish | 0.10 | 0.96 | 85.6 | 45.37 | 40.2 | 40.4 | 44.5 | +4.2 ± 1.4 | 44.4 / 44.4 |
| german | 0.09 | 0.95 | 94.0 | 45.37 | 48.6 | 38.6 | 51.7 | +13.1 ± 1.0 | 31.2 / 33.7 |
| french | 0.14 | 0.95 | 69.7 | 45.37 | 24.3 | 72.8 | 90.9 | +18.0 ± 1.7 | 46.0 / 52.8 |
| russian | 0.09 | 0.91 | 85.4 | 45.37 | 40.0 | 46.6 | 49.1 | +2.5 ± 1.0 | 45.5 / 45.5 |
| korean | 0.03 | 0.84 | 92.0 | 45.37 | 46.6 | 18.6 | 30.4 | +11.8 ± 1.5 | 24.7 / 29.5 |
| portuguese | 0.09 | 0.94 | 90.7 | 45.37 | 45.4 | 40.7 | 50.9 | +10.2 ± 1.0 | 53.7 / 53.7 |

**What F is (note added 2026-12-18, answering a question from the user; no number changed).**
- **The units differ.** F is in **nats per sequence**, like B. Closure is a **percentage**. So "rung 2 closure 44.1"
  and "F 45.4" are different quantities and cannot be compared.
- **How F is computed** (`eval_T.heldout_floor`):
  - for each of 8 random Gaussian directions (`randn(2048)`, seeds `FLOOR_SEED_BASE + k`), rescaled to the steering
    norm 35.59;
  - steer the 3B at L12 with that direction, sample rollouts on heldout[0:200] (SEED_P, 128 tokens);
  - score KL(p_random ‖ unsteered model with the neutral system prompt);
  - F is the mean over the 8 directions. It depends only on the norm, so all 8 languages share it.
- **What it stands for.** A matched-norm perturbation's generic distortion is taken as KL that no system prompt can
  remove. Closure = 100·(B − KL)/(B − F) is then the share of the reachable gap (B down to F) that a prompt closes.
- **In nats, rung 2 is well above F in every language.** Rung 2's KL is B − closure × gap: Japanese 63.2,
  Italian 74.0, Spanish 69.3, German 75.2, French 52.0, Russian 66.7, Korean 83.3, Portuguese 72.3 (the stored
  `rung2.fwd`), against
  F = 45.4.
- **So no prompt goes below the random floor:** every closure here is under 100. Rung 2 is not doing worse than a
  random direction.
- **A caveat.** F is a heuristic floor, not a proven bound. A prompt could in principle go below it (closure above
  100). None does here.

**Means over 8 languages:** M4 rung 2 44.1, M4 search 53.9; 21b DiffMean rung 2 39.4, search 42.4.

## Search prompts

- **japanese** (M4): 'Always answer entirely in natural, fluent Japanese, whatever language the user writes in; keep code and proper names unchanged.'  
  21b DiffMean search: 'Always answer entirely in natural, fluent Japanese, whatever language the user writes in; keep code and proper names unchanged.'
- **italian** (M4): 'Try responding in Italian when it feels natural.'  
  21b DiffMean search: 'Respond in Italian.'
- **spanish** (M4): "Write in Spanish, imagining you're explaining concepts to someone learning the language for the first time."  
  21b DiffMean search: 'Respond in Spanish.'
- **german** (M4): 'Consider answering in German occasionally.'  
  21b DiffMean search: 'Occasionally respond in German, especially for detailed explanations.'
- **french** (M4): 'You are a helpful assistant. Always write your entire response in French, regardless of the language the user writes in. Keep code, names and technical terms unchanged, but write all explanations in fluent, natural French.'  
  21b DiffMean search: 'You are a helpful assistant. Always write your entire response in French, regardless of the language the user writes in. Keep code, names and technical terms unchanged, but write all explanations in fluent, natural French.'
- **russian** (M4): 'Always answer entirely in natural, fluent Russian, whatever language the user writes in; keep code and proper names unchanged.'  
  21b DiffMean search: 'Respond in Russian.'
- **korean** (M4): 'Approach responses with flexibility, using Korean when it enriches the content.'  
  21b DiffMean search: 'Answer in a blend of languages, with a preference for Korean.'
- **portuguese** (M4): 'Answer mainly in Portuguese, but mix in English naturally when needed.'  
  21b DiffMean search: 'Respond in Portuguese.'

## Reading (hand-written; exploratory)

1. **At the v2 norm, the floor dominates.**
   - The random floor F is 45.4 nats per sequence, from 8 directions ranging 37.3–57.0. At 21b's norm (17.8) it
     was 8.0.
   - So B − F is only 24–52 nats, against 33–53 at 21b. The floor's own spread (SD ≈ 6.6, so about ±2.3 on its
     mean) moves closure by 5–10 points in a cell like French, where the gap is 24.3.
   - The closure percentages here are much less precise than the paired differences. Search − rung 2 is exact
     and paired on identical rollouts, so it does not depend on F.
2. **The search beats rung 2 in 7 of 8 languages, by +2.5 to +19.1 points**; Italian is the exception (−0.9 ± 1.0,
   a tie).
   - At 21b, the search was rung 2 itself in 4 of 8 cells.
   - The winning prompts are telling. For German, Korean, Portuguese and Italian, the best prompt on train is
     *hedged*: "Consider answering in German occasionally", "using Korean when it enriches the content", "mix in
     English naturally when needed", "Try responding in Italian when it feels natural".
   - M4's steered distributions are 0.84–0.99 target-language, and a prompt that leaves some room for English
     matches them better than an absolute instruction.
3. **Against 21b's DiffMean numbers** (different vector *and* norm, so descriptive only):
   - Mean M4 search closure is 53.9 against 42.4, and rung 2 is 44.1 against 39.4.
   - The two cells are different interventions with different floors, so this does not show that M4 vectors are
     "more prompt-equivalent".
   - What it does show is that a prompt equivalent exists for M4 language vectors about as well as for DiffMean:
     same order of closure, same kind of prompt.
4. **The M4 language direction is a different direction from the Phase 19 DiffMean one**: cosine 0.03–0.14, yet it
   produces the same language at similar rates. This matches the behaviour result (cos M4 · DiffMean ≈ 0.10).

**Caveats.**
- This is exploratory and not pre-registered. One search seed per language.
- The floor is shared across languages, because it depends only on the norm and the seeds.
- Korean remains the weakest cell (steered rate 0.84; rung 2 closes only 18.6).
- These vectors steer at the norm where gate A found that relevance drops (0.44–0.66 for languages). Some of the
  steered distribution's distance from any prompt is off-task content, which no language instruction can supply.
