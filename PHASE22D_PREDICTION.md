# Phase 22d predictions and implementation choices: writer, extraction method, scale (DIAGNOSTIC)

These were written and pushed before any Phase 22d run. The diagnostic builds no bank, changes no spec and runs no
search. The task is given by the user (2026-12-16); the code is `phase22d.py` and `chain_phase22d.sh`; results go in
`PHASE22D_DIAGNOSTIC.md`.

## Implementation choices (fixed now)

**Behaviours.**
- The 10 behaviours are `p22_` joy, anger, sadness, surprise (emotion); food, space, ocean (topic); formal, verbose,
  enthusiastic (style).
- Their instructions and judge descriptions are the Phase 22 ones (`phase22_behaviors.py`), unchanged.
- The 8 languages are the Phase 19 vectors at L12 and L8.
- No persona or tone behaviour is used (see DISCLOSURES).

**Arm A: writer.**
- **Prompts.** The first 64 Phase 22 extraction prompts, train[628:692].
- **Texts.** Each writer produces 64 positive texts per behaviour under its instruction, plus 64 neutral texts
  (`NEUTRAL_SYSTEM`) generated once per writer and shared by all 10 behaviours as negatives. All texts use 96 tokens
  (the Phase 19 and Phase 22 extraction length), seed 7, pure ancestral sampling, batch 64.
- **Writers.** `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-14B-Instruct` (local snapshot `cf98f3b`). Both use the
  same Qwen chat template and tokenizer.
- **phi-4 rates.** The hit rate and false-positive rate use the Phase 22 judge-1 prompt and rule (amendment 5:
  present if P(Yes) > 0.5).
- **bge accuracy.** The Phase 22 judge-2 recipe (bge-base-en-v1.5 at `a5beb1e`, logistic regression, C = 1), trained
  on texts 0–31 and tested on texts 32–63 of each class, per behaviour and writer.

**Arm B: extraction method.** All activations are read by the subject model (3B) at L12 and L8, on response tokens
only, with token-weighted means (`phase11_paired.reply_sums`). The vector is the positive mean minus the neutral mean.
- **Neutral context:** positives and negatives both follow the neutral context (the Phase 22 method).
- **Instruction context:** positives follow their behaviour instruction as the system prompt, and negatives follow
  the neutral prompt.
- **Variants.** 2 writers × 2 contexts = 4 variants per behaviour, saved as
  `vectors/p22d_<behaviour>_<writer>_<context>_L{8,12}.pt`.
- **Reported:** the raw norm of every variant, and the cosines between the 4 variants per behaviour and layer.

**Arm C: scale and layer.**
- **Steering.** `w = unit × α × residual_norm(L)`, with residual_norm(L12) = 59.323 and residual_norm(L8) = 45.905
  (Phase 19 files), and α ∈ {0.3, 0.6, 1.0, 1.5}.
- **Samples.** 64 per condition on the first 64 Phase 22 screening prompts, heldout[200:264]: 128 tokens, seed 2212,
  pure ancestral sampling, steering at every position.
- **Baseline.** One unsteered set.
- **Random floor.** One direction per (layer, α): `randn(2048)` with seed 1, normalised and scaled to the same norm.
- **Conditions.**
  - Every L12 variant at the 4 alphas (160 behaviour conditions).
  - Each behaviour's **best L12 variant** at L8, extracted the same way at L8, at the 4 alphas (40).
  - 8 languages × {L12, L8} × 4 alphas (64).
- **The best L12 variant** is the one that passes at the lowest α. If none passes, it is the one with the largest
  present − floor at any α. Ties go to the lower α, then the order 3B-neutral, 3B-instruction, 14B-neutral,
  14B-instruction.
- **Purity.**
  - Behaviours: phi-4's present rate decides. bge is reported alongside; its classifier is trained on both writers'
    texts (128 positive, 128 neutral) and reported only.
  - Languages: `phase19_common.lang_of(...) == target` (lingua with the kana condition, KANA_MIN = 0.20).
- **Non-degeneracy.** The §6 measure as amended in Phase 22: rep3 share (rep3 ≥ 0.50) ≤ 0.10 **and** the 4-gram loop
  share ≤ 0.10. The user wrote "the Phase 19 rep3 measure, as agreed for §6", and §6 as agreed keeps the loop clause.
- **Pass.** Present ≥ 0.50, present − floor ≥ 0.40, baseline ≤ 0.10, and non-degeneracy passed.

**The rules, made concrete.**
1. **Writer.** The 14B is adopted iff its mean phi-4 hit rate over the 10 behaviours is ≥ 0.80 and ≥ 0.20 above the
   3B's. The adopted writer is written W.
2. **Extraction.**
   - For each context, take writer W and count passing behaviours at each L12 α. That context's best α is the one
     with the most passes (ties go to the lower α).
   - Instruction context is adopted iff its count at its best α exceeds neutral's at its best α.
   - The same counts for the other writer are reported.
3. **Global scale.**
   - A setting is a (layer, α).
   - At L12, behaviours use the adopted variant (W, the adopted context). At L8, each behaviour uses its best L12
     variant, because spec arm C runs only that variant at L8. The L12 count with each behaviour's best variant is
     also reported.
   - A setting works iff ≥ 7 of 10 behaviours and ≥ 7 of 8 languages pass. If any setting works, the lowest working
     α is recommended (ties go to L8 before L12, in string order).
4. **Fallback.** This applies when no setting works, but ≥ 7 of 10 behaviours and ≥ 7 of 8 languages each pass at
   *some* condition (any variant, layer or α). The report then recommends "unit direction to the encoder with a
   constant norm; each vector steered at its own calibrated scale". It is not implemented.
5. **Not steerable.**
   - A condition is (writer, context, L12, α), or (best variant, L8, α).
   - If no condition passes ≥ 3 of 10 behaviours, the report says that only language behaves as a steerable direction
     in this model under these writers, extraction methods, scales and layers.

**Infrastructure.**
- One process (`phase22d.py all`) runs under `chain_phase22d.sh`, with `timeout 6h`.
- The snapshot relink preflight covers every model in the hub, including the 32B and bge.
- A verified push follows every arm, and arm C also pushes after each behaviour.
- If a push does not verify, `PHASE22D_BLOCKED.txt` is written to the repo and to `/workspace`, and the run stops.
- At the end, an incremental bundle (`origin/phase22..phase22d`) goes to `/workspace/phase22d_backup` and is checked
  with `git bundle verify`.
- The pod is left running.

**Smoke test (disclosed).** After this file is pushed, one scratch-only run covers 2 behaviours, 1 language, 8 texts
and samples, and α ∈ {0.3, 1.0}. Its numbers are not reported.

## Seen before these predictions

- **Phase 22's 3B validation hit rates** for these 10 behaviours (phi-4 true-positive rate, 128-token texts on other
  prompts): joy 0.45, anger 0.19, sadness 0.32, surprise 0.13, food 0.46, space 0.42, ocean 0.49, formal 0.97, verbose
  0.88, enthusiastic 0.94. The mean is 0.525.
- **Their false-positive rates:** formal 0.55, verbose 0.48, enthusiastic 0.04, the rest ≤ 0.04.
- **Phase 22 screening at L12 α0.3:** all 8 languages passed (0.84–0.99). Every non-language behaviour screened was
  ≤ 0.09, and none of the 10 behaviours here was screened, because none passed judge validation.

## Predictions

**Arm A**

| reading | prediction |
|---|---|
| 3B mean phi-4 hit rate | 0.50 (80%: 0.40–0.62) |
| 14B mean phi-4 hit rate | 0.80 (80%: 0.62–0.93) |
| 14B − 3B ≥ 0.20 | 0.70 |
| **Rule 1: 14B adopted** (≥ 0.80 and ≥ +0.20) | **0.50** |
| mean phi-4 false-positive rate, 3B / 14B | 0.12 / 0.15 |
| mean bge accuracy, 3B / 14B | 0.72 / 0.88 |
| formal is the 14B's lowest-accuracy behaviour (neutral 14B text already formal) | 0.40 |

**Arm B**

| reading | prediction |
|---|---|
| instruction-context norm > neutral-context norm, adopted writer, in ≥ 8 of 10 behaviours | 0.80 |
| 14B-writer norm > 3B-writer norm (neutral context) in ≥ 7 of 10 | 0.70 |
| median cosine, 3B-neutral vs 14B-neutral (L12) | 0.60 (80%: 0.35–0.80) |
| median cosine, neutral vs instruction context, same writer (L12) | 0.45 (80%: 0.20–0.75) |

**Arm C**

| reading | prediction |
|---|---|
| languages ≥ 7/8 pass at L12 α0.3 | 0.90 |
| languages ≥ 7/8 pass at L12 α0.6 | 0.60 |
| languages ≥ 7/8 pass at L12 α1.0 | 0.30 |
| languages ≥ 7/8 pass at L12 α1.5 | 0.10 |
| languages ≥ 7/8 pass at L8 α0.3 | 0.45 |
| max behaviours passing at a single condition | 4 (80%: 1–8) |
| behaviours that pass at some condition | 6 of 10 (80%: 2–9) |
| the most common lowest passing α among passing behaviours is 1.0 | 0.45 |
| some behaviour passes at α0.3 | 0.20 |
| topic behaviours pass more often (any condition) than emotion behaviours | 0.55 |
| **Rule 2: instruction context adopted** | **0.55** |

**Rules 3–5 (a partition of the outcome)**

| outcome | prediction |
|---|---|
| Rule 3: some single (layer, α) works | 0.20 |
| …conditional on working, the recommended α is 0.6 | 0.55 |
| Rule 4: no global setting, fallback recommended | 0.35 |
| Rule 5: not steerable (no condition passes ≥ 3 of 10) | 0.30 |
| none of 3, 4 or 5 (no global, too few vectors pass anywhere, but some condition reaches ≥ 3) | 0.15 |
