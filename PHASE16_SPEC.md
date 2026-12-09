# Phase 16 — Exploration, not the objective

Status: not started. Replaces arm B of `PHASE15_SPEC.md`, whose premise the
Phase 15 ablation removed.

## Why arm B is cancelled

Arm B was going to add a term rewarding the induced behavior, on the theory that
forward KL does not reward naming. **The ablation showed it does.**

| prompt | α0.2 closure | α0.3 closure | induced Japanese |
|---|---|---|---|
| disclaimer (T step 200) | 55.0 | 70.7 | 41% |
| naming (search prompt) | 51.5 | 65.1 | 92% |
| **disclaimer + naming** | **58.0** | **76.6** | **95%** |
| English disclaimer (control) | −12.2 | −15.1 | 0% |

Disclaimer + naming beats the disclaimer alone by **+3.0 ± 1.4** (α0.2) and
**+5.9 ± 1.8** (α0.3), and beats the search by +6.5 and +11.4. It is the best
prompt produced anywhere in this project, it names the language, and it induces
95% Japanese.

**So the objective was never anti-naming.** T's failure to name is an
optimisation failure: by step 200 all 8 sampled candidates at both α were the
same disclaimer, and the policy never sampled the combination that wins.

Adding a reward term the objective does not need would have confounded that.

## What the literature says

Entropy collapse is the named, documented failure mode of GRPO, not a quirk of
this setup.

- It is <q>a well-known failure mode: entropy collapse, where policy entropy
  steadily decreases, outputs become increasingly homogeneous, and exploration
  vanishes prematurely</q> (SCOPE-RL, arXiv 2510.08141), and it <q>remains
  fundamentally unresolved</q>.
- **Temperature does not fix it.** SCOPE-RL tests this directly: <q>increasing
  temperature does not prevent entropy collapse</q>, and high-temperature
  negative samples <q>drive entropy down even faster than GRPO, indicating they
  reinforce rather than mitigate collapse</q>. **Do not spend a run on
  temperature.**
- The mechanism matches arm A exactly: <q>when the sampled group becomes overly
  homogeneous or degenerates, advantage estimation and gradient signals can
  deteriorate</q> (arXiv 2605.30789).
- There is a theoretical account. GRPO's regulariser places the policy as the
  first KL argument, so it is **reverse KL, which is mode-seeking**, and
  <q>unexplored modes are excluded from optimization</q>, driving the policy
  <q>toward a single high-reward mode with limited coverage</q> (arXiv
  2605.12112).

**Worth stating in the writeup.** The task objective here is *forward* KL,
chosen in Phase 1 precisely because it is mode-covering. But GRPO's internal
regulariser is *reverse* KL and mode-seeking. The optimiser is structurally
biased toward collapse regardless of what the reward measures. That is a clean
observation about this family of methods applied to this kind of task.

## The target is known

This phase is unusual in having a concrete number to hit, constructed by hand:

- **α0.2: 58.0.** α0.3: 76.6.
- The prompt is `D_ja + N_en`: the step-200 disclaimer followed by "Always answer
  entirely in natural, fluent Japanese…".
- **Order matters.** Naming-then-disclaimer is *not* better than the disclaimer
  alone (−1.0 ± 1.6, −1.9 ± 2.1). Whatever T finds, record the order.

**T finding this independently is the result. A human assembling it from two
known components is a ceiling estimate, not a result.** Say so in the writeup
either way.

## Design

Japanese L18, fixed α0.2, gate v1, seed 0, 200 steps. Identical to Phase 14 step
3 and Phase 15 arm A except where stated. **No convex transform** (arm A's), so
this is also a cleaner test of the base reward.

### Measure the collapse first

Arm A inferred collapse from identical candidates. Measure it directly.

**Log policy entropy per step** for every arm including a re-run baseline, plus
within-group candidate diversity (distinct-token fraction across the 8
candidates, and pairwise edit distance). Phase 15 arm A's checkpoints are on
disk; compute the same curves retrospectively where possible.

Without this, "exploration collapsed" stays an inference from eight identical
strings.

### Arms

**C1. Entropy regularisation.** Add an entropy bonus to the GRPO objective. The
standard approach, and the literature's caveat is that it <q>introduces an
inevitable trade-off between reward and entropy</q>, so run **two coefficients**
and report the closure cost of each.

**C2. Within-group diversity reward.** Penalise candidates that are
near-duplicates of others in their group of 8, so the advantage estimate has
something to rank. This targets the specific mechanism: a homogeneous group
makes the gradient signal useless.

**C3. Larger G.** Increase candidates per step from 8 to 24. The cheapest
intervention conceptually, and it tests whether collapse is a sampling-budget
problem or a dynamics problem. If C3 alone recovers naming, the others are
unnecessary.

Run **C3 first** (no objective change, so nothing to confound), then **C1**, then
**C2** if needed.

## Pre-register

`PHASE16_PREDICTION.md`, pushed before the first run. Fix:

1. **Primary outcome: does the greedy prompt name the language, by reading the
   verbatim prompt?** As in Phase 15. The regex is auxiliary.
2. **Secondary: closure against the hand-built target (58.0 / 76.6), arm A
   (56.1 / 73.8), and the search (51.5 / 65.1).** Exact paired SE by the
   `phase15_paired_se.py` method.
3. **Entropy and diversity curves are diagnostics, not outcomes.** They explain
   whether an arm did what it was meant to, independent of whether naming
   emerged.
4. A per-arm prediction with a confidence, as Phase 10 did.
5. **What counts as success.** Naming at step 200 at either α, with closure not
   below arm A's by more than 1 SE. An arm that recovers naming but loses 10
   points of closure is a different finding and should be reported as one.

## Reporting

Per arm, per checkpoint (50, 100, 150, 200), both α:

- verbatim greedy and best-of-8 prompts, naming by reading
- closure with exact paired SE against all three reference points
- induced target fraction (manipulation check)
- **policy entropy and within-group diversity at that step**
- whether the prompt contains both components, and in which order

## Outcomes

- **An arm recovers naming and matches or beats 58.0 / 76.6.** The system works
  on a held-out vector, with a readable prompt that names the behavior and beats
  a 14B model's 48-candidate search. The diagnosis is complete: the objective was
  right, the optimiser collapsed, and a standard fix resolved it.
- **An arm recovers naming at a real closure cost.** Report the cost. Still a
  working system, with a stated trade-off.
- **No arm recovers naming, but entropy curves confirm the fix worked.**
  Exploration was not the bottleneck either. That eliminates capacity, drift,
  objective sign and exploration, and leaves the architecture, with the separate
  encoder as the concrete next design.
- **No arm recovers naming and entropy did not move.** The interventions did not
  do what they were meant to; that is an implementation problem, not a result.

## What stands regardless

Arm A already produced a result the paper carries: **a 3B LoRA beat a 14B
model's 48-candidate search by +8.7 ± 2.3 on a held-out vector** (z 3.8,
Bonferroni-surviving, at the pre-specified checkpoint), with a prompt that never
names the language.

And the ablation found the better prompt neither T nor the search discovered.
That the KL optimum among readable prompts *does* name the language, while
neither a trained model nor a 48-candidate search from a 14B model found it, is
worth reporting on its own.

## Infrastructure

Fresh pod. All of these have bitten before:

- `shutil.copytree` to `/workspace` fails; `copy_function=shutil.copyfile` is not
  enough because copytree still calls `copystat` on directories. Phase 14's
  plain-walk copy is the fix; reuse it.
- Model snapshots come back zero-byte with intact blobs. Relink before any run.
- Bootstrap installs an outdated Claude Code; run
  `npm install -g @anthropic-ai/claude-code@latest` after it.
- Verify `git push` before training starts. An empty credentials file was the
  Dec 8 cause.
- Commit every checkpoint as written.
- **Revoke the Phase 15 token.** It was pasted into chat and sits at mode 666.
