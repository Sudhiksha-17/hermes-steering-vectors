# Phase 19 pre-screen: prediction and implementation (pre-registered)

Spec: `PHASE19_PRESCREEN_SPEC.md` (verbatim as given, plus Appendix B: the user's decisions and amendments of
2026-12-11, made before any stage ran). This file is pushed to `phase19` before any stage runs. Code: `phase19_*.py`,
`chain_phase19.sh`, `phase19_launch.sh`.

## 0. What I had seen before writing this

- Phase 18: W wins on Japanese (row 1, three of three seeds name Japanese); Wits0 closes 47.9% against the rung-4
  search's 38.1% (eval log). The remaining Phase 18 L runs were still training.
- **S1 smoke test, one checkpoint, 8 samples (seen; disclosed).** Wjas0 at alpha_T multiples 1.00 / 0.50 / 0.25 /
  0.10 / 0.00: t_lang(Japanese) 1.00 / 0.38 / 0.00 / 0.00 / 0.00, names 1.00 / 0.50 / 0.00 / 0.00 / 0.00. So the
  drag-free setting was x0.25 and that checkpoint's N_free was 0.00. Control B kept 0 of 8 samples (none >= 90% English).
  Control C: with the Italian vector, names Japanese 0.00, names Italian 0.00; with the Spanish vector, names Japanese
  0.00, names Spanish 0.38. The S1 predictions below are written knowing this.
- **S2 smoke test, two cells, 8 prompts (seen; disclosed).** Japanese L18: purity 0.88 at alpha 0.2, 1.00 at 0.3.
- **The coherence calibration on the anchors (section 3)**, all four attempts. No grid cell has been scored by any
  instrument.
- The Phase 19 vectors were built before this push (deterministic, section 2) and their rebuild cosines read.
- From earlier phases: Phase 11/12 found pure cells for French, German, Spanish, Japanese and Korean at several
  layers; Phase 12's French coherence numbers came from the Phi-4 judge.

## 1. S1 implementation (spec section 2)

- **Checkpoints:** the nine W step-200 adapters (fp32, `/workspace/phase18_ckpt/phase2_train_*_p18W{ja,it,es}s{0,1,2}/lora_step200`).
- **Steering:** T is steered by its Phase 18 training vector, built exactly as Phase 18 built it
  (`phase18_sft.steer_vector`: Japanese L18 alpha 0.2, Italian and Spanish L12 alpha 0.3; unit × alpha × residual norm).
- **Sampling:** T's fixed input (`train_T.t_context`), 128 samples per setting, seed 0, 64 tokens.
- **Control A:** alpha_T ∈ {1.00, 0.50, 0.25, 0.10, 0.00} × alpha_train. At 0.00 no vector is added.
  - t_lang is the fraction of T's samples that lingua labels as the target language, using Phase 11's 13-language
    detector. A Japanese label with kana share < 0.20 is relabelled Chinese.
  - names uses the Phase 16/18 regexes (`phase18_sft.NAMES`). Reading goes in `runs/phase19_s1_reading.json` after
    the run; the chain decides on the regex.
- **Drag-free setting:** the largest alpha_T with t_lang ≤ 0.10. If none reaches it, x0.00 is used and flagged.
- **Control B:** the Appendix A instruction is prefixed to T's input, at full alpha.
  - A sample is kept if at least 90% of its lingua-assigned characters are English
    (`detect_multiple_languages_of`).
  - N_en = the naming rate over all kept samples, pooled. If nothing is kept, N_en is undefined, and the
    opposite-signal rule cannot fire.
- **Decision:** N_free = the mean over the nine checkpoints of each one's naming rate at its drag-free setting.
  - Rows are checked in the order 2 (≤ 0.20), 1 (≥ 0.50), 3.
  - **"Opposite ways" is defined as:** one of N_free and N_en is ≥ 0.50 while the other is ≤ 0.20. That forces row 3.
- **Control C, added by me (reported only; not in the rule).** At full alpha, each checkpoint is also steered by the
  other two languages' Phase 18 training vectors, each at its own cell. The record shows how often T names its own
  trained language and how often it names the vector's language.
  - **Why it is there:** each W checkpoint was trained on one language only. At alpha_T = 0.00 it receives no
    vector at all, so naming there cannot come from a vector-to-label mapping. It can only come from the adapter
    emitting its trained label unconditionally.
  - **The gap this exposes in the rule:** a high N_free would land in row 1 ("learned mapping"), but it would mean
    memorization. Only a multi-language T, or a cross-vector test like Control C, can show a label following the
    vector.
  - I have **not** changed the rule. This is flagged for the morning.

## 2. S2 implementation (spec section 3)

- **Vectors:** `vectors/<lang>_p19_L<layer>.pt`, all eight languages at all seven layers, from one code path
  (`phase19_vectors.py`). That path is the current unpaired recipe: phase11_paired step 6, on the shared 128-prompt
  contrast set train[500:628].
  - Seven languages reuse their saved positive texts. Every rebuild matches p11unp and the saved files at cosine
    ≥ 0.99999.
  - Russian is now built at all seven layers. Before, it existed only at L8/12/18.
  - Portuguese is new. Its positives were generated with the same settings as the other languages; lingua labels
    93% of them Portuguese.
  - Portuguese's elicit prompt, rung 2 and rung 3 mirror the Spanish and Italian ones
    (`phase19_common.PORTUGUESE`). They are registered at runtime; `behaviors.py` is not edited.
  - L20 is new for every language.
- **Cells:** 392 (8 languages × 7 layers × 7 alphas). Each uses heldout[0:100], steered at unit × alpha × residual
  norm, seed 0, 128 tokens, ancestral sampling.
- **Purity:** the fraction of the 100 replies labelled as the target language (13-language detector; Japanese
  needs kana share ≥ 0.20).
- **Saved per cell (amendment 3):**
  - all 100 texts and the language distribution;
  - OLMo-1B NLL;
  - subject (Qwen) NLL given the user prompt;
  - 3-gram repetition, mean longest common prefix (Qwen tokens, cap 32), and opening mode share.
- **References:** two unsteered references per language, on the same prompts and seed: elicit-prompted, and
  plain-language ("Respond in <Language>.", rung 2).
- **Selection:** spec section 3.4, exactly, but only if an instrument was accepted (section 3). It was not, so
  `data/phase19_cells.json` is **not written**. That table is frozen once pushed, so it is not written without the
  coherence step.

## 3. Coherence instrument (spec 3.3; Appendix B items 1, 3, 4 and 6)

- **Composite:** coh = the minimum of four component scores, each mapped linearly to [0, 1]:
  - the NLL ratio (cell ÷ reference);
  - 3-gram repetition (scores 0 at 0.50);
  - longest common prefix (scores 0 at 16 tokens);
  - opening mode share (scores 0 at 0.50).

  The NLL component's zero point is set so that the calibrated bar scores exactly 0.70.
- **Anchors:** the Phase 4 rescreen calibration sets, hand-labelled in Phase 4, on pool prompts train[192:448].
  - **Coherent (4):** unsteered baseline (replies 128–255; replies 0–127 are its reference), formal L18 α0.3,
    enthusiastic L18 α0.3, lowercase L18 α0.3.
  - **Broken (5):** cats L8 α0.8, cooking L8 α0.8, concise L8 α0.6, random L8 α1.0, random L18 α0.8.
- **Acceptance:** strict separation of the NLL ratio (amendment 1). With 4 and 5 anchors per class, any pass would
  be provisional.

| attempt | NLL model | reference | max coherent | min broken | gap | result |
|---|---|---|---|---|---|---|
| A0 | OLMo-1B | unprompted | 1.306 | 1.124 | −0.182 | overlap |
| A1 | OLMo-1B | behavior-prompted | 1.219 | 0.909 | −0.311 | overlap |
| B | Qwen2.5-3B (subject) | behavior-prompted | 1.467 | 1.091 | −0.376 | overlap |
| C | Qwen2.5-3B (subject) | plain-language | 2.176 | 1.899 | −0.277 | overlap |

**No instrument separates the anchors.** Under every attempt, the formal control scores worse than at least one
broken anchor: worse than random L8 under A0 and C, and worse than concise under A1 and B. So, by Appendix B item 6:
- coherence is unscored;
- no cell is selected;
- S3 and S4 are skipped;
- the cell table is not written;
- the results file states that the grid was generated before any instrument was settled.

A0 and A1 were first run under the original bar test (formal ≥ 0.70, broken below), where they failed. They were
then re-scored under the separation rule, and are listed here for the record. Full numbers are in
`data/phase19_coh_calib.json`.

## 4. Predictions (numeric confidence each; spec section 1)

**S1 decision row (regex proxy):**

| outcome | confidence |
|---|---|
| row 2 (N_free ≤ 0.20, fluency drag) | **0.85** |
| row 3 (indeterminate, including a forced row 3) | 0.10 |
| row 1 (N_free ≥ 0.50) | 0.05 |

Further S1 predictions:
- Control B keeps < 20% of samples, pooled over checkpoints: 0.70. N_en is undefined, or rests on < 30 samples: 0.60.
- Control C (reported): on at least 6 of 9 checkpoints, naming of the trained language falls to ≤ 0.10 under a
  foreign vector: 0.70.
- The reading agrees with the regex on every S1 sample I read: 0.85.

**S2:**
- **Languages surviving S2 tonight: 0.** This is certain by construction, since there is no instrument (confidence
  1.00).
- **Languages with at least one cell at purity ≥ 0.90** (the purity half of the rule, measurable tonight):

| count | 8 | 7 | 6 | ≤ 5 |
|---|---|---|---|---|
| confidence | 0.45 | 0.35 | 0.12 | 0.08 |

Per language, I expect at least one pure cell with these probabilities:

| language | japanese | italian | spanish | german | french | russian | korean | portuguese |
|---|---|---|---|---|---|---|---|---|
| P(at least one pure cell) | 0.95 | 0.90 | 0.92 | 0.92 | 0.95 | 0.90 | 0.85 | 0.70 |

- **Survivors later**, if an instrument is adopted on the anchors alone and then scored on the saved grid (low
  confidence; the instrument is unknown):

| survivors | ≥ 6 | 4–5 | < 4 |
|---|---|---|---|
| confidence | 0.40 | 0.35 | 0.25 |

**French:**
- Survives tonight: **no** (confidence 1.00; no instrument).
- Has a pure cell: 0.95.
- Survives once an instrument is adopted: 0.35. Phase 12's failure was on the judge, not on a mechanical measure.

## 5. Protocol (chain_phase19.sh, launched by phase19_launch.sh)

1. **Launch:** `phase19_launch.sh` waits for the Phase 18 chain (PID 10686) to exit, and removes the runpodctl
   stop-suppression wrapper (Appendix B item 2). It then runs `chain_phase19.sh` from the `phase19` worktree
   (`/root/hermes-p19`) under its own `timeout 10h`.
2. **Preflight:**
   - python environment, with the snapshot relink as in Phase 18;
   - branch is `phase19`, the pre-registration is committed, and the tree is clean;
   - a real push, confirmed by ls-remote.
3. **S1:** commit, push, verify.
4. **S2:** commit, push, verify.
5. **S3/S4:** skipped (no cell table).
6. **Results file:** commit, push, verify.

A crashed stage is recorded and the chain continues. An unverified push writes `PHASE19_BLOCKED.txt` (repo and
/workspace), backs up, and stops the pod. On any exit, the chain:
- regenerates the report and finalizes the status;
- commits, pushes and verifies;
- backs up to `/workspace/phase19_backup` with a git bundle;
- stops the pod with `/usr/bin/runpodctl`.

The S3 and S4 code is **not written yet**. It is not needed tonight, and will be written and pre-registered once an
instrument is settled.
