# Phase 4 (v2) — Coverage and alpha

Supersedes `PHASE4_SPEC.md`. Change 1 (neutral-pool contrast) is dropped: its
premise was falsified by its own pre-training check. See
`PHASE4_STATUS.md` for the run.

## What happened to v1

The spec claimed the training vectors had pairwise cosines of 0.72 to 0.90 and
that T had therefore learned a shared "behaving unusually" direction instead of
what distinguishes them. That figure was a misreading of
`runs/phase2_vecscreen_20261123_011625.json`: it is the range of the **top 15 of
171 pairs** across all **16 Phase 2 candidates**, which is all
`build_vectors_p2.py` prints. The median over all pairs is +0.23, and the six
vectors actually trained on run −0.01 to +0.77 with a median around +0.18.

The training vectors were never near-duplicates, so decorrelating them could not
have been the fix. Rebuilding with neutral-pool negatives confirmed this
directly: the vectors moved by |d| = 1.5 against |w| = 11.3, with
cos(d, shared component) = −0.01, and no pair moved by more than 0.05.

**Corrections required before any writeup goes further.** The 0.72-0.90 sentence
appears in `PHASE2_STATUS.md` finding 2, in the cosine discussion of
`PHASE3B_STATUS.md`, in the Francisco writeup, and in a Slack message already
sent. It is the causal claim, not a detail, so correct it explicitly rather than
quietly.

## The revised diagnosis

Phase 3b's finding stands: T's margin over a search is monotone in cosine to the
nearest training vector, and it loses to an empty prompt on the two most novel
holdouts. What changes is why.

Not "the training vectors were too similar to each other." Instead: **the
training set was too small and too narrow.** Six vectors, of which only two are
languages, and every novel holdout's nearest neighbour is one of those two
language vectors at 0.5 to 0.7. T interpolates within a sparse distribution
rather than reading `w`.

That is a coverage problem, and it predicts a different fix: more vectors
spanning more behavior types, not more distinct ones.

It also runs straight into the Phase 2 screening wall. Of 16 screened behaviors,
11 had a norm floor of 45 to 65% at every strength where the behavior was
visible, and topic and format vectors only appeared once fluency broke down, at
every layer tried. Expanding coverage means solving that, not just building more
vectors with the same recipe.

---

## Prerequisite P1 — the judge does not fit (blocking for training)

The GPU on this pod is an RTX 5090 at 31.4 GiB. Phi-4 in bf16 is about 29 GB and
does not fit alongside the subject model. GRPO training and gated evaluation are
blocked until this is resolved.

Options, cheapest first:

1. **4-bit Phi-4** via bitsandbytes. Likely fine for a pass/fail classifier.
   **Recalibrate after quantizing**: re-run `gate_redteam.py` against good_dev,
   good_test, red_dev, wave2, wave3 and the short-prompt set, and confirm the
   P(A) threshold of 0.5 still sits in a wide gap. Quantization can move a
   decision boundary, and this gate is a reward term.
2. **Sequence the passes.** Generate and score rollouts with the subject model,
   unload it, then run the judge over the candidate prompts in a separate pass.
   Slower per step but no accuracy question.
3. **A smaller judge.** Changes the gate's behavior and needs full
   recalibration plus a new red-team wave. Last resort.

Report which option was taken and the recalibration numbers before training.

---

## Change 2 — varied alpha (proceed)

Independent of the dropped Change 1, still well motivated, and it came out of
Francisco's question about passing steering strength as an input.

Each vector currently appears at exactly one calibrated alpha during training.
Magnitude and vector identity are perfectly confounded, so T cannot have learned
strength as its own axis even though the input is alpha-scaled. The intensity
calibration that is Phase 2's best result may be a per-vector lookup.

**Method.** Sample alpha per training example from a range around the calibrated
value, rather than fixing it. Per vector, bound the range by the Phase 1 Step 3
criterion: behavior present at the bottom, text still coherent at the top. Do
not sample outside that window. T cannot describe a behavior that is not there,
and degenerate text trips the R5 penalty for the wrong reason.

Record alpha per example so evaluation can condition on it.

**The diagnostic this enables.** Fix the direction, vary alpha at eval time, and
check whether T's emitted prompt changes intensity in step. If it tracks, T has
learned magnitude as a dimension. If the prompt is identical across alphas, it
reads identity only and the Phase 2 intensity result was a lookup. Run this on a
training vector and on a holdout.

Either outcome is a fact about what T learned, independent of whether holdout
performance moves.

**Vectors.** Old and p4 vectors are interchangeable (cos ≥ 0.96). Use the
originals so the comparison against Phase 2 is clean.

---

## Change 3 — coverage (the replacement for the dropped Change 1)

Test the revised diagnosis directly. Does a wider training distribution help?

**The constraint is screening, not construction.** Before building anything,
re-examine why 11 of 16 behaviors failed. Phase 2 screened at L18, with a short
sweep at L8 and L12 in Phase 3b's run 3 that found earlier layers much cheaper
per nat (F/KL0 14-40% against 45-65%) but behavior appearing only as fluency
collapsed. That suggests the alpha grid or the layer choice, not the behaviors
themselves, may be the binding constraint.

**Step 1.** Re-screen a handful of the failed behaviors (cats, cooking, bullets,
concise, casual) on a finer alpha grid and across more layers, with coherence
judged on the training pool size rather than 3 samples. If a coherent window
exists anywhere, the Phase 2 screen missed it.

**Step 2.** If new usable behaviors emerge, train on 10 to 12 vectors spanning
more types rather than 6 dominated by languages and register. If they do not,
that is itself the result: **this vector recipe can only express a narrow band
of behaviors**, which bounds what the whole steering-to-prompt objective can be
tested on, independent of T.

**Step 3.** Either way, evaluate on the same Phase 3b holdouts so the numbers
are directly comparable, and report cosine to nearest training vector alongside
each as before.

---

## Order

1. Corrections to the status docs and the writeup (cheap, do first, it is a
   correctness issue in material already sent).
2. P1, the judge. Blocking for anything that trains.
3. Change 2 alone, as a single training run. Clean comparison against Phase 2
   with only the alpha distribution changed.
4. Change 3 step 1, the re-screen. Cheap, no training, and it decides whether
   step 2 is possible at all.
5. Change 3 step 2 if step 1 yields vectors.

Steps 3 and 4 are independent and can run in either order. Do not combine them
into one training run; that would reintroduce exactly the confound that made v1
unfalsifiable until its own gate caught it.

---

## Protocol

Unchanged from `PHASE2_SPEC.md`. R1 as amended (beat the better of rung 0 and
rung 1), R2, R3 as revised, R4, R5. Same subject model, same architecture, same
reward shape, same held-out prompts, same pinned ancestral sampling.

Both negative controls carry over: hedging and a random direction, both of which
must still fail to beat the empty prompt.

---

## What is still not tested

SAE features and neuron directions, which remain the case the idea came from.
Nothing in Phase 4 settles that question, and results here should not be
described as if they do.

## A note on the v1 failure

The pre-training cosine check existed because the spec said to verify the
premise before spending a training run on it. It cost about an hour and saved
five, and it caught an error that had propagated through three status documents
and into material already sent to a collaborator. Keep writing specs with a
falsifiable gate before the expensive step.
