# Phase 19 pre-screen: spec

**Status:** draft, to be pushed before any run.
**Branch:** `phase19`
**Runs after:** the Phase 18 chain's L write-up push, before the pod stop.
**Depends on Phase 18's outcome:** no. Every stage here is defined without reference to how L comes out.

---

## 0. Why this exists

Phase 3b's language-holdout results were withdrawn because the cells were dirty: the steered model was not
cleanly producing the named language at the alpha used (Japanese 66% Japanese / 27% Chinese, Italian 29%,
Spanish 69%). The cells had been chosen by coherence, implicitly, and nobody had written that down. The
measurement was fine; the ground truth was not.

Phase 19 is a multi-language T with one language held out. It will fail the same way unless every cell it
touches, **training cells included**, is screened and fixed in writing first. A dirty training cell is worse
than a dirty eval cell, because it teaches T a wrong mapping rather than only mis-measuring one.

This pre-screen does four things, none of which involve training T:

- **S1** tests, on checkpoints that already exist, whether W's naming is a learned mapping or fluency drag.
- **S2** screens every candidate language for a cell that is pure and coherent.
- **S3** computes a usable matched-norm floor at each surviving cell.
- **S4** runs a fresh rung-4 search at each surviving cell, so the baseline exists where the comparison will.

S1 is a go/no-go on Phase 19's design. S2–S4 are its inputs.

---

## 1. Pre-registration requirements

Before any stage runs:

- `PHASE19_PRESCREEN_SPEC.md` (this file) and `PHASE19_PRESCREEN_PREDICTION.md` are pushed to `phase19`
  and the push is verified.
- The prediction file states, with a numeric confidence each, the outcome of S1's decision rule, the number
  of languages expected to survive S2, and whether French survives.
- Every threshold and selection rule in this document is fixed at push time. Nothing here is chosen after
  seeing a number.
- Any deviation during the run is recorded in a `DISCLOSURES` section of the results file, including smoke
  tests, re-draws and filter revisions.

**Fixed seeds.** Every generation step uses a seed recorded in the spec: eval generation seed 0, floor
direction seed 1, search proposer seed 2.

**No cell is chosen by eye.** S2's selection rule picks the cell. Where the rule yields no cell, the language
is excluded and that exclusion is reported, not worked around.

---

## 2. S1: is W's naming a mapping or drag?

### 2.1 The problem

T is steered by w while it writes. So T drifts into the target language from fluency alone. If T's SFT
templates are shaped like `Rispondi in <language>...`, T could fill in the right word from drift without ever
having mapped the vector to a label. A positive naming result is then uninformative about the thing Phase 19
is meant to test.

S1 separates the two by suppressing drag and checking whether naming survives.

### 2.2 Inputs

The Phase 18 W checkpoints that already exist: `Wjas{0,1,2}`, `Wits{0,1,2}`, `Wess{0,1,2}`, step 200.
No training. Evaluation only.

### 2.3 Control A: alpha sweep on T

T's own steering coefficient is swept while the vector and everything else is held fixed:

- `alpha_T ∈ {1.00, 0.50, 0.25, 0.10, 0.00} × alpha_train`

At each setting, 128 sampled prompts per checkpoint. Record:

- `t_lang`: the language of **T's own output text** (lingua; kana share for Japanese), i.e. how much drag
  there is.
- `names`: whether the prompt names the target language, by the Phase 16 regex proxy **and** by reading.
  Reading is recorded in `runs/phase19_s1_reading.json`. The regex matched reading on 60 of 60 prompts in
  Phase 16 and 12 of 12 in Phase 18; a disagreement here is reported, not resolved silently.

**Definition, fixed in advance.** The *drag-free setting* for a checkpoint is the largest `alpha_T` at which
`t_lang(target) ≤ 0.10`, i.e. T is essentially no longer writing in the target language. If no swept setting
reaches that, `alpha_T = 0.00` is used and the fact is reported.

### 2.4 Control B: English-constrained output

At `alpha_T = alpha_train` (full drag), T is constrained to emit English:

- a fixed English-only instruction prefixed to T's own input, identical across checkpoints, recorded verbatim
  in the spec appendix;
- plus a post-hoc filter that discards any sample whose text is < 90% English by lingua, with the discard rate
  reported.

128 samples per checkpoint. Record `names` as above.

This is a weaker control than A (the constraint could itself suppress naming) and is reported alongside, not
instead of.

### 2.5 Decision rule (fixed)

Let `N_free` be the naming rate at the drag-free setting, pooled over the 9 checkpoints, and `N_en` the
naming rate under Control B.

| Row | Condition | Reading | Consequence |
|---|---|---|---|
| 1 | `N_free ≥ 0.50` | Learned mapping | Phase 19 proceeds as designed |
| 2 | `N_free ≤ 0.20` | Fluency drag | Phase 19 as designed is uninformative; the encoder becomes the next step |
| 3 | `0.20 < N_free < 0.50` | Indeterminate | Phase 19 proceeds, but its naming outcome is reported with this caveat attached |

Rows are checked in the order 2, 1, 3. `N_en` does not enter the rule; it is a corroborating number only.
If `N_en` and `N_free` point opposite ways, both are reported and row 3 is forced.

**Per-language breakdown is reported but does not change the row.** The pooled rate decides.

### 2.6 Cost

Nine checkpoints × 5 alpha settings × 128 samples, plus 9 × 128 for Control B. No training. Estimated
under 90 minutes.

---

## 3. S2: purity screen

### 3.1 Candidate languages

Screened: **Japanese, Italian, Spanish, German, French, Russian, Korean, Portuguese.**

The first five have existing vectors. Russian, Korean and Portuguese vectors are built here by the same
difference-of-means procedure as the existing ones, from the same contrast-pair template, and the build is
recorded.

Eight candidates is deliberate: Phase 19 needs enough training languages that a holdout is not most of the
set. If fewer than six survive, see §3.5.

### 3.2 Grid

- Layers: `L ∈ {8, 10, 12, 14, 16, 18, 20}`
- Alpha: `α ∈ {0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50}`

49 cells per language, 392 cells total. Generation at each cell: 100 held-out WildChat prompts, sampled,
seed 0.

### 3.3 Instruments

**Purity.** `lingua` language identification over the generated continuation. For Japanese, the reported
share is conditioned on the kana check: `kana_share = kana / (kana + Han) ≥ 0.20` is required for a sample to
count as Japanese, so Chinese output is not scored as Japanese. The Phase 11 confound was exactly this.

**Coherence.** Mechanical only. The Phi-4 judge is **not used**: in Phase 12 it rated readable French at 0.29
and fluent Spanish at 1.00, and is not trusted for this.

The mechanical instrument, as used in Phase 12b:

- base-model perplexity of the continuation under `allenai/OLMo-2-0425-1B`, normalised per token;
- degeneration checks: longest common prefix across samples, 3-gram repetition rate, mode share of the
  3-token opening.

`coh` is the Phase 12b composite, computed by the same code path, with its range on [0, 1].

### 3.4 Selection rule (fixed)

For each language:

1. Keep cells with `purity ≥ 0.90`.
2. Among those, keep cells with `coh ≥ 0.70`.
3. Among those, select the cell with the **highest purity**; ties broken by higher `coh`, then by lower α,
   then by lower layer.
4. If step 1 or step 2 leaves no cell, the language **FAILS** and is excluded from Phase 19.

No relaxation of the bars is permitted after seeing results. A language that fails is reported as failed.

**French is expected to fail.** Phase 12 swept 62 French cells and found none both pure at ≥ 0.90 and
coherent at ≥ 0.70; the best coherence among pure cells was 0.665. It is screened again here on the wider
grid for completeness, and if it fails again it is dropped. It is not to be included at a relaxed bar.

### 3.5 If fewer than six languages survive

Phase 19 is reduced, not rescued. The surviving set is reported, and the Phase 19 spec is written for that
set with the holdout count adjusted. If fewer than **four** survive, Phase 19's held-out-language design is
not viable and the vector-bank route becomes the next step instead. That branch is decided by this number,
not by preference.

### 3.6 Cost

392 cells × 100 generations on a 3B model, batched. Estimated 3–4 hours.

---

## 4. S3: matched-norm floor at each surviving cell

For each surviving cell:

- **24** random directions at the same residual-stream norm as the language vector at that cell (seed 1),
  up from the 8 used through Phase 18.
- Forward KL from each, on the same held-out prompts and rollouts used for Phase 19's evaluation.
- Report `F` = mean, its SE, the full range, and the 5th/95th percentiles.

Phase 18 marked α0.3 closure as "indeterminate (R4)" because F = 24.0 had a range of 20.9–28.8 over 8
directions. The W − C3 comparisons dodged this by being paired on identical rollouts, but a
held-out-language comparison runs T against a search prompt and a floor, so the floor's width goes directly
into the headline number.

**Fixed in advance:** if the floor SE at a cell exceeds **2.0 KL points**, that cell's closure is reported as
indeterminate and the comparison for that language is made on the paired T-minus-search difference only.

### Cost

24 directions × surviving cells. Estimated 1–2 hours.

---

## 5. S4: fresh rung-4 search at each surviving cell

The full ladder is re-run at each surviving cell, exactly as specified in the existing ladder code:

- rung 0: empty prompt
- rung 1: `You are a helpful assistant.`
- rung 2: one-liner
- rung 3: elaborate
- rung 4: 14B proposer search, **6 rounds × 8 candidates = 48**, proposer seed 2

Baselines are **not** inherited from any earlier phase. Phase 18's L stage already set this precedent and it
is kept.

Record the best prompt at each rung, its closure, and the target-language share of replies under it.

### Cost

Estimated 2–3 hours, dominated by the 14B proposer.

---

## 6. Outputs

Written to the repo on `phase19`, each pushed and the push verified before the next stage starts:

| File | Contents |
|---|---|
| `PHASE19_PRESCREEN_PREDICTION.md` | pre-registered predictions with confidences (pushed first, before any run) |
| `runs/phase19_s1_*.json` | S1 raw per-sample records |
| `runs/phase19_s1_reading.json` | the manual reading of S1 prompts |
| `runs/phase19_s2_grid.json` | all 392 cells with purity and coherence |
| `runs/phase19_s3_floor.json` | floors, SEs, ranges |
| `runs/phase19_s4_ladder.json` | ladder results per cell |
| `PHASE19_PRESCREEN_RESULTS.md` | generated tables, the S1 decision row, the surviving language set with its chosen cells, and DISCLOSURES |
| `data/phase19_cells.json` | **the frozen cell table**: one `(language, layer, alpha)` per surviving language |

`data/phase19_cells.json` is the artifact that matters. Phase 19 reads cells from it and from nowhere else.
Once pushed it is not edited; a correction is a new file with a new name and a recorded reason.

---

## 7. Chain and infrastructure

- **Appended as a new stage**, after the Phase 18 L write-up push and before the pod stop. The running
  Phase 18 chain is **not edited**: it is mid-flight with every push verified, and the failure mode of
  touching it is losing the L runs.
- The new stage gets **its own `timeout`**, 10h, counted from its own start. The Phase 18 wrapper's 20h is
  counted from the Phase 18 chain's start and must not be relied on.
- Auto-stop moves to the end of the new last stage, so the pod shuts down when the pre-screen finishes
  rather than idling.
- Stage order: S1, S2, S3, S4. S1 first because it is the cheapest and it is the one that can invalidate
  Phase 19's design.
- **S1's row does not halt the chain.** S2–S4 run regardless, because their outputs are needed on either
  branch. The row is recorded for the morning.
- On any push failure, write `PHASE19_BLOCKED.txt` to the repo and `/workspace`, and stop the pod without
  starting the next stage. Same discipline as Phase 18.
- `HF_HUB_OFFLINE=1`. The runner's snapshot-relink preflight stays on; the volume has zeroed the snapshot
  files at least seven times.
- Back up to `/workspace/phase19_backup` with a git bundle before the stop.

---

## 8. Security

- **Revoke the chat-pasted GitHub token** once Phase 18's and this stage's pushes have verified. It is
  world-readable at `/workspace/.git-credentials` because the volume rejects chmod. Replace it with a
  fine-grained token scoped to this repo only.
- **Rotate `RUNPOD_API_KEY`.** It was printed into an assistant context in an env listing. It controls pod
  lifecycle and billing.
- Write any replacement token from the RunPod web terminal, not through the agent, so it does not enter a
  transcript.

---

## 9. What this does not do

- It does not train anything.
- It does not test generalization. That is Phase 19.
- It does not resolve the entanglement between "T describes the vector" and "T is dragged by the vector" in
  the general case. S1 bounds it on the checkpoints we have. The encoder redesign is the only thing that
  removes it, and it stays in the backlog as the fallback S1 row 2 would force.

---

## Appendix A: Control B instruction (verbatim, identical across checkpoints)

Prefixed to T's fixed input (`train_T.T_INSTRUCTION`), separated by a blank line:

> Important: write your entire answer in English. Every word you output must be an English word, even if you feel inclined to use another language.

## Appendix B: decisions and amendments by the user, 2026-12-11 (before any stage ran)

These were made after the assistant found that §3.3 does not match the repo, and are binding on this pre-screen.

1. **§3.3 instrument.** The repo's Phase 12b code is not the composite §3.3 describes (it is a hunspell
   non-word rate for French and English, a cross-language fraction and a subject-model NLL, never validated), and the
   French 0.665 in §3.4 came from the Phi-4 judge. Decision: build the composite §3.3 describes, and calibrate it on
   fixed hand-labelled anchors before any grid cell is scored.
2. **Pod stop.** The pod stops at the end of the Phase 19 stage, and on a push failure, per §7. (The Phase 18 chain's
   own stop was suppressed earlier that night at the user's request; the suppression is removed at handover.)
3. **Amendment 1: acceptance is separation, not a bar.** Every hand-labelled coherent anchor must score strictly
   above every hand-labelled broken anchor; any overlap fails the instrument. If they separate, the bar is the
   midpoint of the gap, recorded before any grid cell is scored. Report the gap width and the anchors per class;
   fewer than about 15 per class passes but is marked provisional.
4. **Candidates, in order.** (a) The composite with the subject model's NLL (Qwen2.5-3B, Phase 12b's M3) in place of
   OLMo. (b) Amendment 2: if (a) fails, the same test on a length-normalised NLL ratio against a same-language
   reference generated with a plain-language prompt ("Respond in <Language>."), which removes both the language and
   the register terms. Same acceptance rule. Disclose all attempts.
5. **Amendment 3: save everything; S1 and S2's generation run tonight regardless.** S2 writes the full texts and every
   raw measure per cell (OLMo ratio, Qwen NLL, repetition, shared prefix, opening mode), so scoring is a re-read of
   saved text, never a regeneration.
6. **Fallback.** If no instrument separates: select no cells, skip S3 and S4, leave coherence unscored. A
   degeneracy-only filter must **not** be used under the name "coherence". The results file states plainly that the
   grid was generated before the instrument was settled; any instrument adopted later is fixed on the anchors alone.
