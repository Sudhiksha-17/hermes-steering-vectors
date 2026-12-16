# Phase 21b predictions: do run A's prompts work? (POST-HOC DIAGNOSTIC)

**This is a post-hoc diagnostic, not pre-registered.** Phase 21 was pre-registered to measure naming, and Run A did
not measure closure. The user asked for this diagnostic on 2026-12-16, after every Phase 21 result was known. These
predictions were written and pushed before any Phase 21b computation. Results go in `PHASE21B_DIAGNOSTIC.md`, which
carries the same label. Nothing here changes a Phase 21 row.

## What is run (fixed now)

- **Prompts.** For each language, the three run-A encoders' greedy prompts: 3 seeds × 8 languages = 24 prompts. They
  are the exact strings decoded in Phase 21, `runs/phase21_a_seed<k>.json[lang]["greedy"]`, with no new decoding.
  Korean seeds 0 and 1 produced the same string.
- **Cell.** Run A's cell for every language: L12, and `w = unit × 0.3 × residual_norm(L12)` from
  `vectors/<lang>_p19_L12.pt` (`phase21.steer_w`; |w| = 17.797).
- **Protocol.** Phase 18: heldout[0:200], SEED_P = 101, 128 tokens, `NEUTRAL_SYSTEM`, and
  `kl_on_rollouts(...)["rb"]`.
  - B is the better of rung 0 and rung 1.
  - F is the 8-direction matched-norm floor (`eval_T.heldout_floor`, cached key `<lang>_p21_L12_a0.3`).
  - closure = 100 (B − KL) / (B − F).
- **Comparators, on identical rollouts.**
  - **Rung 2.** `Respond in <Language>.` for every language.
  - **Search, German and Korean.** The run-B searches, `runs/phase21_b_search_<lang>.json`.
  - **Search, Italian.** The Phase 13 L12 α0.3 search, `runs/phase13_E1_20261208/rung4_italian_L12_a0.3.json`,
    best by `eval_T.rung4_best`.
    - Its cell matches exactly. `vectors/italian_L12.pt` and `vectors/italian_p19_L12.pt` have identical unit
      tensors and the same residual norm, 59.32298. The chain re-checks this and writes
      `runs/phase21b_cellcheck.json`.
    - That search's best prompt is rung 2 itself, `Respond in Italian.`. For Italian, therefore, "vs search" and
      "vs rung 2" are the same comparison.
  - **Search, Spanish: fresh.** The Phase 13 Spanish cell does not match exactly.
    - `vectors/spanish_L12.pt` is a different build from `vectors/spanish_p19_L12.pt`: unit cosine 0.9999973,
      maximum element difference 3.5e-4, raw norms 13.2443 and 13.2427, and the Phase 13 file stores no residual
      norm.
    - This is the same direction to six decimals, but it is not the same vector, so the rule calls for a fresh
      search.
  - **Search, Japanese, French, Russian, Portuguese: fresh.** No L12 α0.3 search exists for these.
  - **The fresh search procedure.** It is the amendment 2 procedure (`PHASE21_AMENDMENTS.md` §2):
    - `rung4.run_target` runs the ladder plus 6 rounds × 8 = 48 proposals from Qwen2.5-14B-Instruct, with gate-v2
      feedback, and then `eval_T.rung4_best` selects by train KL.
    - Proposer seed bases: ja 7500, es 7600, fr 7700, ru 7800, pt 7900. Phase 21 B used 7300 and 7400.
    - Each record (`runs/phase21b_search_<lang>.json`) is committed and pushed, and the push is verified, before the
      closure stage starts.
- **Reply rate.** The target-language share of the unsteered model's replies under the prompt: SEED_Q = 202, 128
  tokens, lingua, with Phase 20's kana condition for Japanese (`phase20_e1.reply_rate`). The same is reported for
  rung 2, for the search, and for the steered model itself on its rollouts (`steered_target_rate`). The steered rate
  is context; it is not predicted.

## What is reported (fixed now)

- **Per language.**
  - The encoder's closure: the mean over 3 seeds, with each seed also shown.
  - The rung-2 and search closures.
  - The paired differences encoder − rung 2 and encoder − search, in closure points (> 0 means the encoder closes
    more). The per-seed values use `phase16_paired_se.compare`. For the per-language value, each prompt's difference
    is first averaged over the 3 seeds; SE = SD over the 200 prompts / √200.
  - Reply rates.
- **Pooled.**
  - **All 8 languages.** Each prompt's difference is averaged over 8 languages × 3 seeds; SE = SD over the 200
    prompts / √200. All cells use the same 200 held-out prompts, so pairing by prompt keeps any cross-language
    correlation.
  - **The 7 languages without Korean.**
  - **Korean alone.**
- **Korean coherence caveat.** Phase 11 measured coherence 0.23 at Korean L12 α0.3. This goes in the table next to
  Korean and in the pooled rows.

## Stop rule (the user's instruction)

**If the encoder's prompts beat the search, I flag it to the user before writing anything up.** "Beat" means
encoder − search ≥ 2 paired SE, pooled over all 8 languages or in any single language. The chain then commits and
pushes the raw results but does not write `PHASE21B_DIAGNOSTIC.md`.

## Seen before these predictions (disclosed)

Everything below comes from existing records; nothing in Phase 21b had been run.

- **Italian cell (identical).** The Phase 13 held-out rows give rung 2 = the search = `Respond in Italian.`. Its
  closure is about 38 against rung 0, with F = 8.03.
- **Spanish, near-identical cell, old vector.** The Phase 13 rung 2 closure is about 45. The Phase 13 search best
  was also rung 2, on train KL.
- **German and Korean cells (identical).**
  - German: B = 61.37 (rung 1), rung 2 ≈ 31, search 33.7, so search − rung 2 ≈ +2.5.
  - Korean: B = 57.10 (rung 0), rung 2 ≈ 25, search 29.5, so search − rung 2 ≈ +5.
- **The floor.** F = 8.033 at every cell recorded so far. It depends only on the layer and |w|.
- **Run-B evidence on the encoder's template.**
  - At the Korean cell, the run-B encoders wrote "Always reply in Japanese, guiding with a warm … tone". These beat
    `Respond in Japanese.` by +14.8, +13.7 and +20.6 closure points.
  - So the tone-wrapped "Always reply in X, <tone>" template has already beaten the bare rung-2 form of the same
    language name once.
  - That was the wrong language, though. A weaker or diluted instruction is less wrong when the language is wrong,
    and the effect may reverse when the language is right.
- **Japanese, French, Russian and Portuguese at L12 α0.3.** No closure record exists for these cells.

## The expected reading, and my confidence in it

**The user's expected reading.** The targets were name templates, so the encoder's prompts should land near rung 2
and below the search, which is P1 and P5 jointly. **I hold it at 0.40.** It cannot exceed P1 (0.50).
- **For it.** Every target set was built around "reply in X" plus tone noise. At three of the four known cells the
  search is rung 2 or only 2 to 5 points above it.
- **Against it.**
  - The run-B evidence above.
  - Since the search barely beats rung 2, "near rung 2" and "below the search" can only both hold if the encoder
    sits at or below rung 2.
  - A prompt that beats rung 2 by a few points would tie or beat the search.

## Predictions (numeric confidences)

| # | outcome | confidence |
|---|---|---|
| P1 | Pooled (8) encoder − search ≤ −2 paired SE (the encoder is below the search) | 0.50 |
| P2 | Pooled (8) encoder − search within ±2 paired SE | 0.30 |
| P3 | Pooled (8) encoder − search ≥ +2 paired SE (the flag fires on the pooled value) | 0.20 |
| P4 | The flag fires (any single language or pooled ≥ +2 SE vs the search) | 0.35 |
| P5 | Pooled (8) \|encoder − rung 2\| ≤ 5 closure points ("near rung 2") | 0.55 |
| P6 | Pooled (8) encoder − rung 2 ≤ −2 paired SE | 0.30 |
| P7 | Pooled (8) encoder − rung 2 ≥ +2 paired SE | 0.35 |
| P8 | Pooled (8) encoder closure, point estimate | 30, 80% interval 12 to 45 |
| P9 | Pooled (8) rung-2 closure, point estimate | 31, 80% interval 20 to 42 |
| P10 | Encoder closure > 0 in all 8 languages (seed mean) | 0.80 |
| P11 | Pooled (8) encoder target-language reply rate ≥ 0.80 | 0.70 |
| P12 | Pooled (8) \|encoder reply − rung-2 reply\| ≤ 0.10 | 0.70 |
| P13 | Encoder reply rate > steered target rate, pooled (overshoot, as in Phase 1) | 0.75 |
| P14 | Korean: encoder − search < 0 (point) | 0.65 |
| P15 | Pooled (7, without Korean) gives the same sign of encoder − search as pooled (8) | 0.85 |
| P16 | The fresh searches select rung 2 itself (best by train KL) in ≥ 2 of the 5 languages | 0.50 |
| P17 | Seed spread: max − min encoder closure across seeds ≤ 10 points in ≥ 6 of 8 languages | 0.70 |

**Consistency of P1 to P3.** They partition the outcome and sum to 1.00. P4 ≥ P3 because the flag can also fire
on a single language.

## Smoke test (disclosed in advance)

After this file is pushed, `P21B_SMOKE=<scratch> python phase21b.py smoke` runs once, outside the repo, before the
chain. It covers one Spanish search with 1 round × 2 proposals, 12 held-out prompts, a 2-direction floor, and the
Spanish and Italian closure at seed 0. It exists to catch crashes, and its numbers are not reported or used. Nothing
from the smoke enters `runs/`.

## Infrastructure

- `chain_phase21b.sh` runs under `timeout 6h`.
- There is a verified push (`git ls-remote`) after every stage.
- If a push does not verify, `PHASE21B_BLOCKED.txt` is written in the repo and in `/workspace`, and the chain
  stops.
- The pod is never stopped.
- At the end, an incremental bundle (since `origin/phase21`) goes to `/workspace/phase21b_backup` and is checked with
  `git bundle verify`.
