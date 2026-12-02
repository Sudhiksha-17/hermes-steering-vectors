# Phase 5 (v2) — Varied alpha, modestly widened training set

Revised after `PHASE5_PRECHECK.md` (2026-12-02). Supersedes the earlier draft,
which assumed five new vectors would survive verification. Three did, and two of
those are near-duplicates of an existing training vector.

## What this run actually tests

**Primarily varied alpha.** Each vector currently appears at exactly one
calibrated alpha during training, so magnitude and vector identity are perfectly
confounded. T cannot have learned strength as its own axis even though the input
is alpha-scaled, which means Phase 2's intensity calibration, the single best
result in the project, may be a per-vector lookup. This came out of Francisco's
question about passing steering strength as a separate input.

**Coverage, weakly.** The training set goes from 6 to 8, but only one addition
(concise) is genuinely novel at max cos 0.47 to any training vector. Casual sits
at 0.74 to enthusiastic. This is not a real test of the coverage hypothesis and
should not be written up as one.

**State this plainly in the writeup.** Of ten re-screened behaviors, exactly one
was both coherent and distinct from the existing set. That is itself a finding
about the vector recipe's expressiveness, consistent with everything since
Phase 2, and it is more informative than the training result is likely to be.

## Training set: 8 vectors

Carried from Phase 2: french L18, german L18, pirate L8, formal L18,
enthusiastic L18, lowercase L18.

Added from the precheck: **casual L22 α0.3**, **concise L22 α0.35**.

**Emoji stays a holdout.** It passed verification at L8 α0.7, but it is cos 0.85
to enthusiastic, so it adds almost no coverage, and it is a Phase 3b holdout with
a +46% result that would be lost by training on it. Keeping it held out costs
nothing and preserves the comparison.

**Archaic and gloomy are dropped.** Archaic fails criterion B on the independent
seed (0.94), plateaus at ratio ~1.0 across every alpha while coherence falls, and
sits at cos 0.73 to 0.83 with pirate. Gloomy is mislabelled: the steered text is
florid and inflated rather than pessimistic, which is now the third independent
finding to that effect (Phase 2 screening, Phase 3b, this precheck). Its B pass
rests on gloom-lexicon words in 10 to 12% of replies, and coherence on the fresh
seed is 0.703 against a 0.70 bar.

## Required fix before anything else: criterion B

The per-reply shift ratio is defective and inflated the Phase 4 re-screen.

It divides a per-reply metric by that reply's word count, and the word count
collapses toward 1 as text becomes emoji-only or non-Latin. The cells reporting
ratios of 54 and 66 have F/KL0 at 256% and 136%, meaning a random direction at
that norm moves the distribution more than the real one does. Their top replies
are emoji soup scoring 5,700 on a single sequence.

**Switch B to the pooled ratio** (Σ hits / Σ words over all replies), or report
both with pooled as the gate. Also report the fraction of replies showing the
behavior, which is the most interpretable of the three.

Related, and worth recording: the unsteered emoji baseline mean moved from 0.31
to 1.39 between seeds with no steering at all, which is more than half the
required shift. Emoji metric numbers from Phase 4 carry seed noise comparable to
the effect size.

## Varied alpha

Sample alpha per training example from the window where behavior is present and
text stays coherent, instead of fixing it per vector. Bound the range by the
Phase 1 Step 3 criterion: behavior visible at the bottom, coherent at the top. Do
not sample outside it. T cannot describe a behavior that is not there, and
degenerate text trips the R5 penalty for the wrong reason.

Record alpha per training example so evaluation can condition on it.

## Everything else unchanged

LoRA on Qwen2.5-3B, vector injected at its own layer and strength, GRPO, same
reward shape (normalised closure against the better baseline, minus readability
and degeneration penalties, plus KL-to-reference), same held-out prompts, same
pinned ancestral sampling. Protocol rules R1 to R5 carry over; R1 as amended
means an `S` helps only if it beats the better of rung 0 and rung 1.

The judge fits in bf16 on this H200 and is identical to Phase 2's, so no
recalibration. Confirm before relying on it.

**Memory.** 8 vectors against Phase 2's 6. The precheck ran subject and judge
co-resident on this H200 without trouble. Check headroom on the first training
step and report before committing to 200 steps.

## Evaluation

Identical protocol to Phase 2 and 3b.

Per vector: closure against the better baseline, against the floor, against the
Phase 2 result where the vector existed then, distinct-token fraction, gate
status, behavior metric (pooled), and the emitted `S`.

**The alpha diagnostic is the headline, not the holdout table.** Fix a direction,
vary alpha at eval time, and check whether T's emitted prompt changes intensity in
step. Run on at least one training vector and one holdout. If the prompt tracks
alpha, T learned magnitude as a dimension and Phase 2's intensity result is a
learned function. If the prompt is identical across alphas, it reads identity only
and that result was a lookup. Either answer is a fact about the project's best
finding.

**Holdouts:** japanese, korean, uppercase, plus emoji. The Phase 3b numbers to
beat are japanese +2.3%, korean +14.7%, uppercase −22.5%, emoji +46.0%, against
baselines of +25.6%, +24.8%, 0 and +48.8%. Report cosine to nearest training
vector alongside each.

Expect little movement. Two added vectors, one novel, does not populate the
cos 0.51 to 0.69 region where Phase 3b failed. If holdout performance does
improve, varied alpha is the more likely cause than coverage, and the ablation
(8 vectors, fixed alpha) would be the follow-up.

Both negative controls carry over: hedging and a random direction, both of which
must still fail to beat the empty prompt.

## Infrastructure

This pod's volume rejects chmod, so Node, the repo, pip packages and the Claude
Code config live on `/root` (ephemeral). Only `HF_HOME` and run data sit on
`/workspace`.

**A push that does not happen is data lost.** The repo does not survive a restart.

- Preflight the git push before any long work; refuse to start if it fails.
- Push after each vector is built and after each checkpoint save, not only at
  exit.
- Keep the autostop exit trap: finalize status, push, then stop the pod, on
  success, crash, timeout or signal.
- Write `PHASE5_STATUS.md` incrementally during the run.

## Outcomes

**Alpha tracks.** T learned magnitude as a dimension. Phase 2's intensity result
is a learned function, which strengthens the headline positive.

**Alpha does not track.** The intensity calibration was a per-vector lookup. That
weakens the Phase 2 positive and should be stated, not buried.

**Holdouts improve.** Attribution is ambiguous between the two changes; run the
fixed-alpha ablation to separate them.

**Holdouts do not improve.** Expected. Combined with the precheck's finding that
the recipe yields almost no novel usable behaviors, the coverage hypothesis is
untestable here rather than refuted, and that should be the writeup's framing.

## What is still not tested

SAE features and neuron directions. Nothing here settles the
activation-maximization question.
