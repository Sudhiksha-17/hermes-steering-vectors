# Phase 15 — The reward fix

Status: not started. This is Phase 14 step 4, promoted to its own phase because
steps 1–3 eliminated the other two causes.

## What Phase 14 established

**Capacity is eliminated.** The Japanese-only T, one vector and 200 steps with
nothing competing for the LoRA, never names Japanese at any checkpoint. Its
prompts stay generic politeness instructions, and several still open with the
Chinese 你的 rather than あなたの at step 200.

**Drift is eliminated.** The Phase 2 configuration retrained reproduces to the
digit on all six training vectors (Δ 0.0 everywhere), and that T *does* name
French (92% induced) and German (77%).

**Training worked; it optimised the wrong thing.** Japanese closure improved
steadily across checkpoints at α0.3: 44.7 → 43.8 → 53.2 → **61.7**, approaching
the search's 65.1. The run was healthy. The objective was the problem.

### The direct evidence that KL is the cause

Best-of-8 selects the candidate scoring highest on KL. In 4 of 8 cells it picks a
prompt that induces **less** Japanese than the model's own greedy output:

| checkpoint | cell | greedy induces | best-of-8 induces |
|---|---|---|---|
| 50 | α0.2 | 34% | **13%** |
| 100 | α0.3 | 30% | **10%** |
| 150 | α0.2 | 26% | **18%** |
| 200 | α0.3 | 32% | **27%** |

The objective systematically prefers prompts that do worse at the thing the
project wants.

**The mechanism.** A prompt *written in* Japanese moves the output distribution
toward the steered model, so it scores. A prompt *naming* Japanese moves it much
further (the ladder prompt induces 92% against T's best of 48%), but forward KL
does not reward that gap steeply enough for training to climb out of the
imitation optimum.

**Independent corroboration.** Rohan Das hit the same wall on the neuron
elicitation side: KL-based system-prompt RL recovered ≤ 25% of max neuron
activation; adding the activation directly to the reward reached ~100%. He called
it redundant. Here it is diagnostic.

## The hypothesis

Forward KL cannot distinguish imitating a behavior from instructing it, because
both move the output distribution toward the target. The gradient between them is
too shallow to learn from.

**If true, steepening or supplementing the signal should produce prompts that
name the behavior.**

## Pre-register before any run

`PHASE15_PREDICTION.md`, pushed before training starts. This phase needs it more
than any other in the project, for a specific reason:

**Adding a term that rewards the induced behavior will improve the induced
behavior almost by construction.** That is not the result. The result is whether
the emitted prompt **names** the behavior, which is not what is being rewarded.

Fix in advance:

1. **Primary outcome: does the greedy prompt name the language?** Judged by
   reading the verbatim prompt, not by the regex. Phase 14's report notes the
   automatic "names it?" flag is a regex and the verbatim prompts are the real
   verdict.
2. **Secondary: closure against the search** (+65.1% at α0.3) and against Phase
   14's Japanese-only T (+61.7% at α0.3).
3. **The induced-target fraction is a manipulation check, not an outcome.** State
   this explicitly so it cannot be presented as the finding later.
4. A per-arm prediction with a confidence, as Phase 10 did.

## Two arms

Both on **Japanese alone**, at **L18 α0.2, fixed alpha**, gate v1, otherwise
identical to the Phase 14 reference configuration. Japanese because Phase 14's
run gives a direct same-vector comparison.

### A. Steepen the existing signal

No new reward term. Reshape the existing one so the top of the range matters
more: the difference between 45% and 93% of the gap closed should carry more
gradient than the difference between 0% and 45%.

Concretely, apply a convex transform to the normalised closure before it enters
the advantage, so improvements near the ceiling are worth more than improvements
near the floor. Specify the exact transform in the pre-registration.

**This arm is the cleaner result if it works**, because it adds nothing the
objective did not already contain. It only changes how the existing signal is
weighted.

### B. Add a direct behavior term

Reward the behavior the emitted prompt induces in the *unsteered* model,
alongside KL:

```
r = r_KL + λ · (induced target fraction)
```

Set λ so the behavior term cannot dominate on its own: a prompt that induces 100%
Japanese but misses the steered distribution badly must still score below one
that does both. Report the λ chosen and why.

**This is the arm most at risk of proving nothing**, which is why outcome 1 above
is the primary measure. If it induces 92% Japanese but the prompt still says only
"please answer clearly and politely", the fix failed even though the
manipulation check passed.

## Order

Run **A first**. If it works, B is unnecessary and the result is stronger.

If A fails, run B. If B also fails to produce naming while succeeding on the
induced fraction, the reward is eliminated too, and the remaining cause is
architectural: T is steered by the vector while writing, so imitation may be
structurally the path of least resistance. That would point at a separate encoder
mapping the vector to a prompt without steering T itself, which is the design
rejected in Phase 2 for reasons that no longer apply.

## Reporting

Per arm, per checkpoint (50, 100, 150, 200):

- the verbatim greedy prompt and the verbatim best-of-8 prompt
- whether either names the language, by reading
- induced target fraction for both
- closure against floor, best-of-8 and greedy
- **the greedy-versus-best-of-8 induced gap**, which is the Phase 14 diagnostic:
  if the KL-selected prompt still induces less than the greedy one, the objective
  is still mis-ranking and that should be visible in the table

Evaluate at both α0.2 and α0.3 for comparability with Phase 14.

## Where this leaves the project

**If naming emerges:** the system works as intended on a held-out vector, and the
KL formulation's failure mode is a finding in its own right, diagnosed with three
causes eliminated and fixed.

**If it does not:** the negative is sharper than before. Capacity, drift and
reward all eliminated, with the architecture named as the remaining cause and a
concrete alternative design to test. Everything independent of this still stands:
T beats search on 4 of 6 training vectors, the presence cost, the Gaussian
result, the alpha confound, and the in-style failure characterised across four
languages.

## Infrastructure

The pod is being rebuilt. Known failure modes, all of which have bitten before:

- **`shutil.copytree` to `/workspace` fails.** The volume rejects chmod, and
  `copy_function=shutil.copyfile` is not sufficient because copytree still calls
  `copystat` on directories. Phase 14 fixed this with a plain walk that copies
  file bytes and checks sizes; reuse it.
- **Model snapshots come back zero-byte** with intact blobs. Fourth occurrence.
  Relink with `rm -rf snapshots && hf download` before any run.
- **Bootstrap installs an outdated Claude Code.** Run
  `npm install -g @anthropic-ai/claude-code@latest` after bootstrap.
- **The git push must be verified before training starts.** Pass a token to
  bootstrap; an empty credentials file was the Dec 8 cause.
- **Commit every checkpoint as it is written.** The Phase 2 T was lost this way.
- **Revoke the current GitHub token.** It was pasted into a chat session and sits
  in plain text at mode 666 on a volume that refuses chmod.
