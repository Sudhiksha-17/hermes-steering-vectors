# Phase 4 — Decorrelated vectors and varied alpha

> **SUPERSEDED by `PHASE4_SPEC_v2.md` (2026-12-01).** Change 1's premise (training-vector pairwise
> cosines of 0.72–0.90) was a misreading and was falsified by this spec's own pre-training check; see
> `PHASE4_STATUS.md`. Kept verbatim below for the record.

Status: not started. Prerequisites: Phases 0-3b done (`PHASE*_STATUS.md`), plus
the housekeeping below.

## What this tests

Phase 3b found that T does not read arbitrary `w`. Its margin over a search is
monotone in cosine to the nearest training vector, and it loses to an empty
system prompt on the two most novel holdouts. Two candidate explanations came
out of that, and this phase removes both at once so the negative can be trusted
or overturned.

**The vectors are too similar.** Pairwise cosines run 0.72 to 0.90. Each vector
is built as (response under eliciting system prompt) minus (response under empty
system prompt), so every vector encodes "being under an unusual system prompt"
alongside its specific behavior. That shared component is almost certainly what
T learned. Mean-centering was tried in Phase 2 and rejected: it made vectors
more distinct but weakened the behavior per nat, so the shared part carries real
signal and cannot simply be subtracted after the fact. The fix has to be at
construction time.

**Magnitude and identity are confounded.** Each vector appears at exactly one
calibrated alpha during training (French always 0.20, pirate always 0.50). T has
never seen one direction at two strengths, so it cannot have learned magnitude
as its own axis even though the input is alpha-scaled. The intensity calibration
that is Phase 2's best result may therefore be a per-vector lookup rather than a
learned function. This came out of Francisco's question about passing steering
strength as a separate input; the norm already carries it, but the training
distribution never varied it.

Both changes are to how training data is built, not to the model or the loss, so
they belong in one run.

---

## Housekeeping (blocking)

**Volume is at 94%, 3.0 GB free, and Phi-4 is on the ephemeral disk again.** A
training run that fills the volume mid-checkpoint loses the run. Resolve before
starting.

Audit first:

```
df -h /workspace
du -sh /workspace/* /workspace/.* 2>/dev/null | sort -h | tail -20
du -sh /workspace/.cache/huggingface/hub/* | sort -h
```

Expected large items and what to do with each:

| Item | Size | Action |
|---|---|---|
| Qwen2.5-14B-Instruct (rung-4 proposer) | ~28 GB | **Delete.** The rung-4 baselines are already computed and recorded. Re-download only if a new vector needs a search baseline. |
| Qwen2.5-3B-Instruct (subject) | ~6 GB | Keep. Needed every run. |
| OLMo-2-0425-1B (base-perplexity gate) | ~2 GB | Keep, small. |
| Phi-4 (readability judge) | ~29 GB | Move to `/workspace/.cache/huggingface` once the 14B is gone. It is a reward term now, so losing it mid-run is fatal. |
| `runs/**/lora_step*` | varies | Keep step 200 for the 6-vector run. Earlier checkpoints can go. |
| `runs/*stdout*.log` | varies | Already gitignored. Delete old ones. |
| `node.tar.xz` | ~50 MB | Delete if still present. |

Deleting the 14B frees enough for Phi-4 to live on the volume with headroom.
After the move, confirm `HF_HOME` in `env.sh` points at the volume cache and
that Phi-4 loads from there, not from `/root`.

**Target: at least 10 GB free before the run starts.**

Also worth doing while in there: Node and Claude Code now live on the volume
(`/workspace/nodejs`, `/workspace/.npm-global`), so a pod restart only needs
`source /workspace/env.sh`.

---

## Change 1: contrast baseline

Current recipe (Phase 1 Step 2, carried into Phase 2):

```
positive = response under eliciting system prompt
negative = response under EMPTY system prompt
vector   = mean(positive) - mean(negative)
```

New recipe:

```
positive = response under eliciting system prompt
negative = response under a DIFFERENT, UNRELATED system prompt
vector   = mean(positive) - mean(negative)
```

The "being prompted at all" component appears in both terms and cancels.

**Choosing the negative prompt.** Use a pool of neutral system prompts unrelated
to any behavior in the training set, and sample a different one per contrast
pair rather than fixing one. Fixing a single negative prompt just swaps one
shared component for another. Three or four neutral prompts of varying length
and phrasing is enough.

**Secondary benefit.** This also weakens the Phase 1 circularity caveat. The
vector stops being a recording of what one specific prompt does, which has been
a standing weakness in the French result.

**Check before training.** Rebuild all six vectors this way and report pairwise
cosines. If they do not drop meaningfully below the current 0.72-0.90 range,
the hypothesis is wrong and this phase should stop and be rethought rather than
proceeding to a training run.

Also re-run the Phase 2 screening criterion on the new vectors, on the training
pool size (`train[192:448]`), not a 64-prompt screen. Phase 2's lesson was that
a small screen is too noisy for a criterion with a 3x margin, and two vectors
failed on re-measurement. Expect some of the six to shift; the new vectors are
not the old ones.

---

## Change 2: varied alpha

Instead of one calibrated alpha per vector, sample alpha per training example
from a range around the calibrated value.

**Range.** Per vector, find the window where behavior is present and text is
coherent (the Phase 1 Step 3 criterion), then sample within it. Do not sample
below the point where behavior disappears or above the point where fluency
degrades; T cannot describe a behavior that is not there, and degenerate text
triggers the R5 penalty for the wrong reason.

**Record alpha per example** so the eval can condition on it.

**What this makes possible.** A new diagnostic: hold the direction fixed, vary
alpha at eval time, and check whether T's emitted prompt changes intensity in
step. If it does, T has learned magnitude as a dimension. If the prompt is
identical across alphas, it is reading identity only, and the Phase 2 intensity
result was a lookup.

Run this diagnostic on a training vector and on a holdout.

---

## Everything else stays fixed

Same subject model, same architecture (LoRA on Qwen2.5-3B, vector injected at
its own layer), same GRPO setup, same reward shape (normalised closure, minus
readability and degeneration penalties, plus KL-to-reference), same evaluation
protocol, same held-out prompts.

The point is to change the training distribution and nothing else, so the
comparison against Phase 2 is clean. Resist the urge to also fix the in-style
prior in the same run; that is a separate change with its own confound.

Protocol rules R1-R5 from `PHASE2_SPEC.md` carry over unchanged. R1 as amended:
an `S` helps only if it beats the better of rung 0 and rung 1.

---

## Evaluation

Identical to Phase 2 and 3b so numbers are directly comparable.

Report per vector: closure against the better baseline, closure against the
floor, closure against the Phase 2 result for the same vector, distinct-token
fraction, gate status, behavior metric, and the emitted `S`.

**The headline comparison is Phase 4 holdouts against Phase 3b holdouts.** Use
the same holdout set where the vectors still exist under the new recipe
(japanese, korean, uppercase at minimum, since those are the genuinely novel
ones), and report cosine to nearest training vector alongside each.

Both negative controls carry over: hedging and a random direction. Both must
still fail to beat the empty prompt.

---

## Outcomes

**Generalization improves.** The Phase 3b negative was about the vector recipe,
not the method. SAE features become worth the cost, and the project has a
positive result worth writing up properly.

**Generalization does not improve.** The negative is much stronger, because the
obvious confound has been eliminated by construction. Publishable as it stands,
and it says something real about whether a prefix can carry arbitrary
activation-space information.

**Alpha diagnostic separately informative either way.** Whether T tracks
intensity across alpha is a fact about what it learned, independent of whether
holdout performance moves.

---

## What is still not tested after this

SAE features and neuron directions. That remains the case the idea came from,
and Phase 4 is the prerequisite for testing it fairly rather than a substitute
for it. Do not describe Phase 4 results as settling the activation-maximization
question.
