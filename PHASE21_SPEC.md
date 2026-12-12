# Phase 21: the encoder, plumbing run

**Status:** draft, to be pushed before any run.
**Branch:** `phase21`
**Scope:** does a soft prefix carry the vector at all. Nothing else.
**Blocks on:** `git push --dry-run` succeeding on `phase21`, with the fine-grained repo-scoped token.

---

## 0. Why this exists

Phase 20 returned row 3. The pre-registered consequence is the encoder redesign.

The reason is architectural, not a tuning problem. Today the vector enters T in exactly one way: it is injected
into T's residual stream while T writes. So "T reads w" and "T is steered by w" are the same operation, and
every finding since Phase 18 follows from that:

- naming dies as soon as T stops writing in the target language (Phase 19, pooled `N_free` 0.028 after reading);
- T cannot write English while steered at all (Control B discarded 100% of samples on all nine checkpoints);
- a vector T never trained on produces a prompt that names the right language and does not work (Phase 20 E1,
  pooled greedy −8.83 ± 0.70, z −12.7).

The encoder gives the vector a second route. A learned map takes `w` to a short soft prefix on T's input, and
T itself is **unsteered**. Three things follow mechanically:

- T writes in English, because nothing drags it. The prompt becomes a description a reader can use.
- Naming cannot be drag, because there is no drag. If T names the behavior, it computed it.
- A held-out vector becomes a real test of the map.

**This phase does not test generalization.** It tests whether the channel exists. If a soft prefix cannot
carry the signal even on vectors the encoder trained on, every downstream plan dies here for the cost of two
short runs, and the vector bank never gets built.

---

## 1. Pre-registration requirements

Before any run:

- `PHASE21_SPEC.md` and `PHASE21_PREDICTION.md` pushed to `phase21`, push verified.
- The prediction file gives a numeric confidence for each decision row of A and B, and for each control.
- Every threshold below is fixed at push time.
- Deviations recorded in `PHASE21_DISCLOSURES.md`: smoke tests, re-draws, filter revisions, anything seen
  before predictions were written.
- Seeds: encoder init and data order seed 0 (runs at seeds 1 and 2 follow for A only), evaluation generation
  seed 0.

---

## 2. Architecture

**Input.** The Phase 19 vector family, `vectors/<lang>_p19_L12.pt`, 8 languages. **L12 for every language**,
including Japanese, whose Phase 18 cell is L18. Consistency of the input space matters more here than cell
quality, because this is a plumbing test and not a closure claim. The choice is recorded as a limitation.

`w` is split into direction and magnitude: the unit vector `w/|w|` and the scalar `|w|`, concatenated. This
keeps the encoder from having to learn scale and direction in one map.

**Encoder.** A two-layer MLP.

```
in:   d + 1          (d = hidden size at L12; unit direction, then norm)
hid:  1024           GELU
out:  k * d_model    reshaped to k prefix embeddings
k = 8
```

Roughly 20M parameters. It trains in minutes.

**T.** Base `Qwen2.5-3B-Instruct`, **frozen**, no LoRA, no residual-stream injection anywhere. The prefix
embeddings are prepended to T's input embeddings. Freezing T is deliberate: if the run fails, a frozen T means
the failure is the channel and not the optimiser. A LoRA'd variant is listed in §7 as the follow-up if A fails.

**Objective.** Supervised. Cross-entropy on the target prompt's tokens, teacher-forced. No RL in this phase.
RL is a refinement step and adds the GRPO failure modes we spent Phases 16 to 18 characterising.

---

## 3. Targets

The supervised targets are **English** prompts that name the behavior. This is the point of the phase, so it
is worth being explicit: Phase 18's SFT sets are in-language and must not be reused here. An in-language
target would teach the encoder to reproduce drag.

Per language, 32 targets, built the same way Phase 18's sets were built and then filtered:

- the ladder's English rung-2 and rung-3 prompts for that language (`Respond in <Language>.` and its
  elaborated forms), which already exist in the repo;
- the rung-4 search best for that language where one exists;
- generated variants to reach 32, filtered for instruction echoes, truncation, and any non-English token.

**Filters, fixed:** a target is dropped if it is not ≥ 99% English by lingua, if it fails the Phase 15
readability gate, or if it duplicates another target verbatim. The draw count and every filter revision go in
DISCLOSURES.

The target sets are pushed **before** training, as `data/phase21_targets_<lang>.json`.

---

## 4. Run A: capacity

**Question.** Can a soft prefix carry enough of `w` for a frozen T to emit the right English prompt for a
vector the encoder trained on?

Train on all 8 languages, 3 seeds. Evaluate on the same 8.

**Measured, per language, 128 samples at temperature 1.0 plus a greedy decode:**

- `names`: does the prompt name that vector's language, by regex proxy **and** by reading
  (`runs/phase21_a_reading.json`);
- `english`: lingua share of English in T's own output, which should be ~1.0 since nothing is steering T;
- hard-fail rate under the Phase 15 readability gate;
- whether the greedy outputs for different vectors are distinct strings, which catches an encoder that
  collapses to one prompt regardless of input.

**Decision rows (fixed), on the pooled naming rate over 8 languages and 3 seeds:**

| Row | Condition | Reading | Consequence |
|---|---|---|---|
| A1 | pooled naming ≥ 0.80 and ≥ 6 of 8 languages above 0.50 | The channel works | Run B proceeds |
| A2 | pooled naming 0.50–0.80, or fewer than 6 languages above 0.50 | Partial | Run B proceeds, flagged |
| A3 | pooled naming < 0.50 | The channel does not carry the signal | Run B is **not** run. Go to §7. |

Checked in the order A3, A1, A2.

**Controls, run with A and reported, not in the rule:**

- **Zero vector.** Feed zeros. Record what it names. A healthy encoder should name nothing in particular.
- **Shuffled vector.** Feed language X's vector while scoring against language Y's target. Naming should
  track the vector, not the position. This is the Phase 19 Control C check, repeated in an architecture where
  drag cannot explain a pass.
- **Collapse check.** The 8 greedy prompts must not be the same string. If they are, A fails regardless of
  the naming rate, since naming would be coming from a constant.

**Cost.** Encoder training is minutes. Evaluation dominates. Estimated 1 hour for 3 seeds.

---

## 5. Run B: held-out, and what it can and cannot show

**Only if A returns A1 or A2.**

Train on 6 languages, hold out 2. The held-out pair is fixed now, before any result:
**German and Korean.**

Reasoning, recorded in advance: Italian and Spanish cannot be a holdout. Phase 11 found 65 to 79 percent of
each language vector's squared norm is a shared non-English component, Phase 20 E1's only positive pairing was
it↔es at +7.0 while both Japanese pairings were negative, and the Phase 19 S1 reading found 15 samples naming
Spanish under the Italian vector. Those two are partly interchangeable at every stage we have measured. German
is Germanic and Korean is typologically and orthographically distant from everything in the training set, so
they are the hardest available holdout.

**Measured.** Everything from §4, on the two held-out vectors, plus:

- **closure.** Run the generated prompt through the standard closure eval at that language's cell, against
  that cell's rung-4 search, with exact paired SEs on identical rollouts. Naming is the hint; closure is the
  deliverable, and Phase 20 is the reason not to report one without the other.
- **nearest-neighbor baseline.** For each held-out vector, find its highest-cosine training vector and use
  that language's target prompt. Report the encoder against this baseline. If the encoder does not beat it,
  the encoder has learned vector similarity and nothing more.

**Decision rows (fixed), pooled over the two held-out languages and 3 seeds:**

| Row | Condition | Reading |
|---|---|---|
| B1 | held-out naming ≥ 0.50 **and** closure beats the search by ≥ 2 paired SE **and** the encoder beats the nearest-neighbor baseline | A mapping exists and generalizes |
| B2 | naming ≥ 0.50, but closure fails or the baseline is not beaten | Names correctly, does not function, or is only similarity |
| B3 | naming < 0.50 | No held-out mapping |

**What B cannot settle, stated now.** Eight language vectors sharing most of their mass is a weak holdout
whatever the result. B1 would be encouraging and would not be a generalization claim; it licenses building the
vector bank, nothing more. B3 on this set is closer to decisive, because failing an easy holdout is bad news
for a hard one. The results file says this in these words.

**Cost.** Estimated 1.5 hours including the closure evals.

---

## 6. Outputs

| File | Contents |
|---|---|
| `PHASE21_PREDICTION.md` | predictions with confidences, pushed first |
| `data/phase21_targets_<lang>.json` | the English target sets, pushed before training |
| `runs/phase21_a_*.json` | per-language naming, English share, hard-fail, greedy strings, controls |
| `runs/phase21_a_reading.json`, `runs/phase21_b_reading.json` | manual readings |
| `runs/phase21_b_*.json` | held-out naming, closure, paired SEs, nearest-neighbor baseline |
| `PHASE21_RESULTS.md` | generated tables, the A and B rows, DISCLOSURES |
| `encoders/phase21_<run>_seed<k>.pt` | encoder weights, committed as written |

Checkpoints are committed as they are written. A Phase 2 T checkpoint was lost once because it was gitignored
on ephemeral `/root`, and that single loss is what made Phase 14 step 2 necessary.

---

## 7. If A fails (row A3)

Do not go to the vector bank, and do not start B. Two follow-ups, in order, each a separate pre-registration:

1. **Unfreeze T.** LoRA r16 on T alongside the encoder, same targets, same rule. A frozen T may simply lack a
   way to use prefix embeddings it was never trained to read. This is the cheaper and more likely fix.
2. **Widen the prefix.** k = 32 instead of 8, and a deeper encoder. If 8 tokens cannot carry a 2048-dimensional
   direction, more tokens might.

If both fail, the soft-prefix channel is not viable, and the next design question is whether the vector should
reach T through its input at all, rather than through a different conditioning mechanism. That is a new
design and gets its own spec.

---

## 8. Chain and infrastructure

- Preflight refuses to start without a verified push on `phase21`.
- Own `timeout 6h`.
- Snapshot relink preflight stays on. The HF snapshots have been zero-byte on eight separate occasions.
- Push and verify after each run. A push that fails to verify writes `PHASE21_BLOCKED.txt` to the repo and
  `/workspace`, and halts without starting the next stage.
- Back up to `/workspace/phase21_backup` with an incremental git bundle.
- **Auto-stop stays disabled** while the wrapper is in place. Restore it with
  `mv /usr/bin/runpodctl.real /usr/bin/runpodctl` and removing `/usr/local/bin/runpodctl` when auto-stop is
  wanted again.
- Remove the stale worktrees `/root/wt18` and `/root/wt19` in preflight.

---

## 9. Security

- The classic token must be replaced with a **fine-grained token scoped to this repo only**, written from the
  RunPod web terminal so it never enters an agent transcript. Open since Phase 16.
- **Rotate `RUNPOD_API_KEY`.** Printed into an assistant context in an env listing; it controls pod lifecycle
  and billing.
- `/workspace/.git-credentials` stays world-readable because the volume rejects chmod. That is the reason to
  scope the token narrowly.

---

## 10. What this phase is not

It is not the generalization experiment. It is not the vector bank. It does not produce a result for the
paper. It answers one question, cheaply, whose answer decides whether the remaining plan is worth building:
can the vector reach T through anything other than being dragged by it.
