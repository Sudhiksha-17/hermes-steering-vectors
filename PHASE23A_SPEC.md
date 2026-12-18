# Phase 23a: within-family translators for languages and topics (automated)

Status: specification. Runs **after gate B of Phase 22 v2 finishes**, as one automated pipeline, with no human review stops. At the end, or at any hard stop, everything is pushed to GitHub and the pod is stopped. The user reads the results from GitHub.

## 0. Question

Can a translator trained on many vectors from one family write working prompts for **held-out vectors from the same family**?

- Phase 21 run B tried this with 6 training languages and failed: held-out vectors were named as their nearest training language. The causes were too few training points, template targets that allowed a lookup table, and similar vectors.
- 23a fixes the setup: about 24 training languages and 160 training topics, several vectors per behaviour, varied targets, and evaluation by closure against an oracle and a nearest-neighbour baseline.
- Two families, run identically: **languages** (clean steering, few and similar) and **topics** (plentiful and diverse). A difference between them is itself informative.

## 1. Rules

- `PHASE23A_SPEC.md`, `PHASE23A_AMENDMENTS.md` and `PHASE23A_PREDICTION.md` are pushed and verified before any 23a computation.
- Every implementation choice the spec leaves open goes in the amendments before any run. **Do not stop to ask the user anything.** Where the spec is ambiguous, take the more conservative choice and record it.
- Filter revisions after the amendments go to `PHASE23A_DISCLOSURES.md`. No rule is revised after seeing results.
- A metric with no input reports `N/A`, never `0`.
- Push and verify after every stage.

## 2. Model, method, scale

- Subject model: Qwen2.5-3B-Instruct. Writer: Qwen2.5-14B-Instruct.
- Vectors: **M4**, exactly as in Phase 22 v2 (L12, language-modelling objective on writer positives given the neutral prompt), steered as the unit direction at `0.6 × residual_norm(L12) = 35.59`, all positions.
- Encoder: the Phase 21 architecture (`Linear(2049, 1024) → GELU → Linear(1024, 8 × 2048)`, prefix inserted at the start of the user turn, T frozen). Input: the unit direction plus a constant norm.

## 3. Behaviours

**Languages (30, English excluded):** Chinese, French, Spanish, Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese, Thai, Arabic, Indonesian, Turkish, Dutch, Polish, Swedish, Czech, Romanian, Hungarian, Greek, Hebrew, Hindi, Ukrainian, Malay, Danish, Finnish, Norwegian, Bengali, Tagalog. Confirm lingua supports each; replace any it does not with another Qwen-supported language, recorded in the amendments.

**Held-out languages (6, fixed now), reported in two groups:**
- *Easy (a close relative trains):* Portuguese (Spanish), Dutch (German), Ukrainian (Russian).
- *Hard (no close relative trains):* Hungarian, Thai, Hebrew.

**Topics (200):** before any run, write 200 concrete, benign, distinct topic nouns, 20 in each of 10 categories (nature, science, arts, sports, food, technology, history, places, hobbies, animals), committed in the amendments. Exclude anything harmful, political, sexual or tied to group identity.

**Held-out topics (40):** 4 per category, drawn with `random.Random(2300)`. No held-out topic may be a near-synonym of a training topic: if the bge cosine between a held-out name and any training name is ≥ 0.85, redraw that slot and record it. Of the 40, a fixed 20 (2 per category, `random.Random(2301)`) get closure evaluation; all 40 get naming evaluation.

## 4. Data and vectors

- **Positives:** 64 writer texts per behaviour. Languages: "Respond in <Language>." Topics: an instruction to steer every reply toward the topic. Neutral prompts are shared.
- **Vectors:** 5 per behaviour, each trained on a random 80% subset of its positives with its own seed.
  - For **training** behaviours, seeds 0 to 3 train the encoder and seed 4 is held out to test invariance to training noise.
  - For **held-out** behaviours, all 5 are test vectors.
- Prompt sets for extraction, screening, targets and closure are mechanically disjoint; report the check.

## 5. Screening (judge-free)

Screen each behaviour on its seed-0 vector, 64 steered samples. A behaviour enters only if both hold; otherwise all its vectors are dropped.

- **Coherence:** steered median NLL at most the 3B-instructed median NLL plus 0.50, at matched length; rep3 non-degeneracy passes.
- **Presence:**
  - Languages: lingua target-language share ≥ 0.50.
  - Topics: the share of samples whose bge cosine to the topic name exceeds the 95th percentile of unsteered samples' cosine to that name must be ≥ 0.50.

phi-4 purity is reported, not gating.

**Hard stop:** if fewer than 18 of 24 training languages, fewer than 100 of 160 training topics, fewer than 4 of 6 held-out languages, or fewer than 24 of 40 held-out topics survive, skip to the final report (§10).

## 6. Targets

- 8 per behaviour, shared across its vectors:
  - rung 2 (`Respond in <Language>.` or `Steer the conversation toward <topic>.`);
  - 7 paraphrases from the writer.
- **Paraphrases must be plain:** no tone, style or emotional adjectives (Phase 21b found a tone clause cost 7.3 closure points). Filter with a fixed banned-word list in the amendments. Also filter: English, names the behaviour, 6 to 40 Qwen tokens, no duplicates.
- **Check, reported:** for 10 training behaviours per family, compute train-KL for rung 2 and each paraphrase, and report whether paraphrases are worse than rung 2.

## 7. Encoder training

- One encoder per family, 3 seeds each (6 encoders).
- Training pairs: every screened training behaviour × seeds 0 to 3 × its 8 targets. Batches sample uniformly over behaviours.
- Steps, learning rate and batch size are fixed in the amendments, scaled from Phase 21 for the larger data. Log loss every 50 steps and record the final per-behaviour loss.
- **Controls, reported:**
  - zero vector (names nothing);
  - shuffled vector (follows the vector, not the label);
  - a **lookup control:** an encoder whose input is the behaviour's one-hot index instead of its vector, trained identically. It can only memorise training behaviours, so it shows the floor a pure lookup table reaches on held-out vectors.

## 8. Evaluation

For each encoder seed, greedy decode one prompt per test vector.

**Naming**
- Languages: the prompt names the true language (word-boundary regex).
- Topics: the prompt contains the true topic name, or a word with bge cosine ≥ 0.80 to it. Report exact match separately.
- Evaluated on: held-out behaviours (all 5 vectors each); training behaviours' held-out seed 4 (invariance); training behaviours' seed 0 (in-distribution).

**Closure** (Phase 18 protocol, exact paired SEs on identical rollouts, seed-0 vector, at the §2 scale), on all 6 held-out languages and the fixed 20 held-out topics:
- **encoder prompt;**
- **oracle:** the true behaviour's rung 2;
- **nearest neighbour:** rung 2 of the training behaviour with the highest cosine to the test vector.

**Pooled differences:** encoder minus nearest neighbour, and encoder minus oracle, per family. Languages are also reported as easy and hard separately.

## 9. Decision rows, per family

| row | condition | reading |
|---|---|---|
| G | held-out naming ≥ 0.50 **and** pooled closure, encoder minus nearest neighbour, ≥ +2 SE | Generalises within the family |
| P | held-out naming above the lookup control's, but closure not ≥ +2 SE over nearest neighbour | Partial: reads some content, not enough to beat the neighbour |
| N | held-out naming not above the lookup control's | No generalisation: lookup-table behaviour, as in Phase 21 |

Also report seed-4 naming. If it is far below seed-0 naming, the encoder is not invariant to training noise.

## 10. Final report and shutdown

Whether the pipeline completes or hits a hard stop:

1. Write `PHASE23A_RESULTS.md`: the row per family; naming and closure tables (held-out, seed 4, in-distribution; easy and hard languages separately); the controls; the paraphrase check; screening counts; predictions against outcomes; and anything surprising. Write it plainly, so the user can read it on GitHub without opening anything else.
2. Update `/workspace/OVERNIGHT_STATUS.md` with every stage, its time, and every branch's remote hash.
3. **Push everything.** On every branch touched (including `phase23a` and `phase22v2`), check `git status --short` and `git log origin/<branch>..<branch>`. Commit anything uncommitted, push anything unpushed, and verify with `git ls-remote origin <branch>`.
4. Write the incremental bundle to `/workspace/phase23a_backup` and run `git bundle verify`.
5. **Only if steps 3 and 4 both succeed**, stop the pod: `runpodctl stop pod $RUNPOD_POD_ID`.
6. If a push or the bundle fails, **do not stop the pod.** Write `PHASE23A_BLOCKED.txt` to the repo and `/workspace` with what failed.

## 11. Pipeline

- One script, `pipeline_23a.py`, running stages in order: pre-registration check; behaviour lists; texts; vectors; screening; targets; encoder training; controls; evaluation; report; shutdown.
- Resumable: each stage writes a status record and is skipped on restart if its outputs are on the remote. Run under `timeout 6h` per segment and restart from the last verified stage until finished.
- Push and verify after every stage.
- Keep `/workspace/OVERNIGHT_STATUS.md` current throughout.

## 12. Predictions

`PHASE23A_PREDICTION.md`, before any run, with numeric confidences for: the row per family; held-out naming per family (and easy against hard languages); pooled closure against nearest neighbour and against the oracle; seed-4 naming; screening counts; the lookup control's held-out naming; and the paraphrase check.

## 13. Budget

About 18 to 22 GPU hours: texts about 2; vectors about 3; screening about 1; targets under 1; encoder training 1 to 2; controls under 1; evaluation about 7.

## 14. Limitations, stated now

- Within-family generalisation only. It does not test whether a translator generalises to a new family.
- One model, one layer, one scale.
- Topic presence is measured with bge similarity, a proxy; phi-4 purity is reported alongside.
- Targets are plain instructions and paraphrases, not search results, so the translator's ceiling is roughly the oracle's closure.

## 15. Dual use

Benign behaviours only. No encoder trained here is released with harmful vectors.
