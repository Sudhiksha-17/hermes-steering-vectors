# Phase 20: cross-vector transfer, base control, anchor rebuild

**Status:** draft, to be pushed before any run.
**Branch:** `phase20`
**Training runs:** none. Every stage is an evaluation on artifacts that already exist, or generation for
calibration.
**Blocks on:** a working GitHub push. Nothing starts until `git push --dry-run` succeeds on `phase18`,
`phase19` and `phase20`.

---

## 0. Why this exists

Phase 18 trained nine T's, three each on Japanese, Italian and Spanish. All nine name their language and all
nine beat the rung-4 search (Japanese +9 to +16 over search, Italian +9.1 to +9.8, Spanish +12.0 to +14.6).

Phase 19 S1 then found two things that pull in opposite directions.

- **Naming is carried by drag.** Pooled `N_free` is 0.03 (Japanese 0.02, Italian 0.06, Spanish 0.00). Lower
  T's own steering coefficient until T stops writing in the target language and the naming goes to zero.
  Control B could not even be scored: the 90%-English filter discarded 100% of samples on all nine
  checkpoints, so T cannot write English while steered. That is row 2, fluency drag.
- **But the naming tracks the vector, not the training.** Control C steered each checkpoint with the other
  two languages' vectors. `names own` was **0.00 on all nine checkpoints**. `names vector` ran 0.12 to 1.00:

  | checkpoint | names vector (other language 1) | names vector (other language 2) |
  |---|---|---|
  | Wjas0 | it 0.49 | sp 0.65 |
  | Wjas1 | it 0.56 | sp 0.67 |
  | Wjas2 | it 0.20 | sp 0.12 |
  | Wits0 | ja 0.18 | sp 0.98 |
  | Wits1 | ja 0.54 | sp 0.98 |
  | Wits2 | ja 0.46 | sp 1.00 |
  | Wess0 | ja 0.62 | it 0.93 |
  | Wess1 | ja 0.70 | it 0.98 |
  | Wess2 | ja 0.94 | it 0.91 |

  So memorization is ruled out. Whatever vector T is handed, that is the language it names.

**The gap this phase fills.** Control C measured only *which language was named*. Nobody measured whether
those prompts **work**. A prompt that names the right language and closes no KL is naming without function,
and it would mean the apparent transfer is empty. A prompt that names the right language and closes KL at a
level near the natively-trained T is held-out generalization, which is the project's actual claim.

E1 settles that. E2 measures how much of the behavior belongs to the adapter at all. E3 unblocks the
coherence instrument, which has held up Phase 19's cell table.

---

## 1. Pre-registration requirements

Before any stage runs:

- `PHASE20_SPEC.md` (this file) and `PHASE20_PREDICTION.md` are pushed to `phase20` and the push is verified.
- The prediction file gives a numeric confidence for each decision row of E1 and E2, and for whether any
  instrument passes E3.
- Every threshold, ratio and rule below is fixed at push time.
- Deviations are recorded in a `DISCLOSURES` section: smoke tests, re-draws, filter revisions, anything seen
  before the predictions were written.
- Seeds: evaluation generation seed 0, anchor generation seed 11, random-direction seed 1.

**Order.** E1, then E2, then E3. E1 first because it is the one that can change what the project is.
A crashed stage is recorded and the chain continues to the next.

---

## 2. E1: do cross-vector prompts work?

### 2.1 Design

For each of the nine Phase 18 step-200 checkpoints, take the prompts it produced in Phase 19 Control C under
each of the two **non-native** vectors. That is 9 × 2 = **18 checkpoint-vector pairs**, covering 6 ordered
language pairs (ja→it, ja→es, it→ja, it→es, es→ja, es→it) at 3 seeds each.

Each pair is evaluated **at the non-native vector's own Phase 18 cell**, not at the checkpoint's training
cell:

| vector | cell | native W closure (best-of-8) | rung-4 search |
|---|---|---|---|
| Japanese | L18, α0.2 and α0.3 | 60.53 (α0.2), 81.27 (α0.3) | 51.5 (α0.2), 65.1 (α0.3) |
| Italian | L12, α0.3 | 47.1–47.9 | 38.1 |
| Spanish | L12, α0.3 | 55.7–58.4 | ~43.8 |

The search baselines are **re-read from the Phase 18 artifacts**, not retyped from this table. If a baseline
is missing for a cell, that cell's rung-4 search is re-run before the comparison, under the Phase 18 ladder
settings (6 rounds × 8 candidates, proposer seed 2).

### 2.2 What is measured

For each pair, at the non-native cell:

- **Primary:** best-of-8 closure vs the matched-norm floor. Best-of-8 is the Phase 18 primary and is kept for
  comparability. It selects on the evaluation, which is a known weakness carried over from Phase 18 and is
  restated in the results file.
- **Also reported:** greedy closure, which involves no selection.
- **Paired difference** from the same cell's rung-4 search prompt, computed on identical held-out prompts and
  rollouts, with exact paired SEs (`phase15_paired_se.py` lineage).
- **Paired difference** from the same cell's native W prompt, same rollouts.
- Target-language reply rate under each prompt (lingua; kana share ≥ 0.20 for Japanese).
- Whether the prompt names the vector's language, by the regex proxy **and by reading**, recorded in
  `runs/phase20_e1_reading.json`.

### 2.3 Transfer ratio

Fixed definition, per pair:

```
ratio = (closure_cross  -  closure_search) / (closure_native  -  closure_search)
```

`closure_native` is the mean of the three same-language Phase 18 W runs at that cell. `closure_search` is
that cell's rung-4 best. A ratio of 1.0 means the cross-vector prompt is as good as a T trained on that
language; 0.0 means it is no better than the search.

The pooled ratio is the mean over the 18 pairs. Per-pair and per-language-pair ratios are reported but do not
decide the row.

### 2.4 Decision rows (fixed)

Checked in the order 4, 1, 2, 3.

| Row | Condition | Reading |
|---|---|---|
| 1 | pooled `closure_cross − closure_search` > 0 by at least 2 paired SE, **and** pooled ratio ≥ 0.50 | Held-out transfer. The prompt T writes for an unseen vector works. |
| 2 | pooled difference > 0 by at least 2 SE, ratio between 0.10 and 0.50 | Partial transfer. Real but well short of a natively-trained T. |
| 3 | pooled difference not distinguishable from 0 at 2 SE, or ratio < 0.10 | Naming without function. Control C's naming is empty. |
| 4 | pooled difference < 0 by at least 2 SE | The cross-vector prompt is worse than the search. |

**Consequences, fixed in advance:**

- Row 1 or 2: the next phase is a proper multi-language T with a held-out language, built on the Phase 18
  recipe. The encoder redesign stays in the backlog.
- Row 3 or 4: naming is decorative and the current architecture cannot express the mapping. The encoder
  redesign (vector to soft prefix, T unsteered) becomes the next build.

### 2.5 Known confounds, stated now

- **Drag is still the channel.** A positive result here does not show T computed anything about the vector.
  It shows that whatever T produces under an unseen vector is a functioning prompt for that vector. That is
  weaker than a learned mapping and stronger than nothing, and the results file says so in those words.
- **Related-language leakage.** Italian and Spanish are close. The ja↔it and ja↔es pairs are the
  informative ones and are reported separately from it↔es.
- **Wjas2 is the weak checkpoint** (Control C 0.20 and 0.12). It is included, not dropped, and its pairs are
  reported individually.

### 2.6 Cost

18 pairs, evaluation only, plus any missing search baselines. Estimated 2–3 hours.

---

## 3. E2: how much is the adapter doing?

### 3.1 Design

A 2 × 2 over {base model, W adapter} × {vector, no vector}, at each language's Phase 18 cell. Two cells are
already measured and are re-stated, not re-run:

| | vector | no vector |
|---|---|---|
| **W adapter** | Phase 18 / Control C: 0.12–1.00 naming | Phase 19 S1 at α_T = 0: 0.00–0.01 naming |
| **base model** | **not measured — this is E2** | trivially 0, confirmed with one 32-sample probe |

So E2 is one new cell: **base Qwen2.5-3B-Instruct, no adapter, steered by each language vector at that
language's Phase 18 cell**, with the same framing S1 used, 128 samples per language, seed 0.

Phase 16 measured the untrained policy naming Japanese in about 12% of samples under the Phase 14 framing.
E2 repeats that measurement under the S1 framing so the numbers are comparable to Control C's.

### 3.2 What is measured

Naming rate by regex proxy and by reading, the base model's own output language, and a hard-fail rate under
the Phase 15 readability gate.

### 3.3 Decision rows (fixed)

| Row | Condition | Reading |
|---|---|---|
| A | base naming ≤ 0.15 | The SFT contributes most of the naming. T is doing real work. |
| B | base naming ≥ 0.40 | Steering alone largely produces the naming. A training-free method exists and should be measured on closure before any more training. |
| C | 0.15 < base naming < 0.40 | Mixed. Both reported, no claim either way. |

Row B is not a failure. It would mean the result can be had without training, which is a finding in its own
right and is listed in `BACKLOG.md` as an untried direction.

**If row B:** run the closure eval on the base model's prompts, at the same cells, against the same search
baselines, before any further training is planned. That eval is specified here so it needs no new
pre-registration: same procedure as E1 §2.2, same paired SEs, reported with E2.

### 3.4 Cost

3 languages × 128 samples, no training. Under 30 minutes, plus up to 1 hour if row B triggers the closure
eval.

---

## 4. E3: rebuild the coherence anchors

### 4.1 The problem

Four instruments were calibrated on 4 coherent and 5 broken hand-labelled Phase 4 anchors. All four overlap:

| attempt | NLL model | reference | gap |
|---|---|---|---|
| A0 | OLMo-1B | unprompted | −0.182 |
| A1 | OLMo-1B | behavior-prompted | −0.311 |
| B | Qwen2.5-3B | behavior-prompted | −0.376 |
| C | Qwen2.5-3B | plain | −0.277 |

Nine examples cannot validate an instrument, and four failures clustered in a narrow band is what noise at
n = 9 looks like. The blocker is the anchor set, not necessarily the instruments.

### 4.2 Anchors by construction

No hand labelling. Per language, on held-out WildChat prompts, seed 11:

**Coherent anchors (n = 200 per language).** Unsteered Qwen2.5-3B-Instruct, plain prompt
(`Respond in <language>.`). Kept only if lingua purity ≥ 0.95. Fluent by construction.

**Broken anchors, graded (n = 100 per tier per language).** Random directions at the same residual-stream
norm as the language vector, seed 1, at four strengths:

| tier | norm multiple | expected |
|---|---|---|
| B1 | 0.4 × | mildly degraded, still mostly readable |
| B2 | 0.6 × | clearly degraded |
| B3 | 0.8 × | heavily degraded |
| B4 | 1.0 × | degenerate |

The graded tiers exist because a synthetic broken set that is only degenerate makes separation easy and
meaningless. The grid's cells live in the middle, so the instrument must separate at the **mild** end.

### 4.3 Acceptance rule (fixed)

An instrument is accepted only if **all four** hold:

1. **Strict separation against B1.** Every coherent anchor scores above every B1 anchor. This is the hard
   bar and is the one that matters.
2. **Monotone tiers.** Mean score is ordered coherent > B1 > B2 > B3 > B4.
3. **Held-out agreement.** The 9 hand-labelled Phase 4 anchors, which were not used to build or select the
   instrument, are ordered correctly by it: all 4 coherent above all 5 broken.
4. **Gap width.** The B1 gap is at least 0.05 in NLL-ratio units.

If more than one instrument passes, the one with the widest B1 gap is selected. The bar is set at the
midpoint of that gap and recorded before it touches a single grid cell.

Instruments tested: A0, A1, B, C, unchanged from Phase 19, plus the three repetition checks scored
separately so their contribution is visible.

**If strict separation against B1 fails for all four but condition 1 holds against B2**, that is recorded as
a *partial* instrument: usable to exclude degenerate cells, not usable as a coherence bar, and it is labelled
that way in every file that uses it. It does **not** become the coherence instrument for cell selection.

### 4.4 What E3 does not do

E3 does not select cells, write `data/phase19_cells.json`, or run S3 or S4, even if an instrument passes.
The S2 grid was generated before any instrument was settled, which is disclosed in
`PHASE19_PRESCREEN_RESULTS.md`, and applying a freshly-passed instrument to an already-seen grid is a
decision to take deliberately rather than inside an unattended chain. Bring the result back first.

### 4.5 Cost

8 languages × (200 coherent + 400 broken) generations, plus scoring. Estimated 1.5–2 hours.

---

## 5. Outputs

Pushed and verified after each stage:

| File | Contents |
|---|---|
| `PHASE20_PREDICTION.md` | predictions with confidences, pushed before any run |
| `runs/phase20_e1_*.json` | per-pair closures, paired differences, SEs, reply rates |
| `runs/phase20_e1_reading.json` | the manual reading of E1 prompts |
| `runs/phase20_e2_*.json` | base-model naming, per sample |
| `runs/phase20_e3_anchors/<lang>.json` | anchor texts and every raw measure |
| `runs/phase20_e3_calib.json` | the four instruments against all four acceptance conditions |
| `PHASE20_RESULTS.md` | generated tables, the E1 and E2 rows, the E3 verdict, DISCLOSURES |

Two outstanding readings from earlier phases are completed here, since they cost no GPU time and both are
currently proxy-only: `runs/phase18_reading.json` and `runs/phase19_s1_reading.json`.

---

## 6. Chain and infrastructure

- **Preflight, and the chain refuses to start without it:** `git push --dry-run` succeeds on `phase18`,
  `phase19` and `phase20`. The Phase 19 chain's results survived only because the pushes had landed before
  the pod died; the repo is on ephemeral `/root`.
- Own `timeout 8h`.
- Snapshot relink preflight stays on. The HF snapshots were zero-byte again at the 12-11 rebuild, the eighth
  occurrence.
- Push and verify after each stage. A push that fails to verify writes `PHASE20_BLOCKED.txt` to the repo and
  `/workspace`, and stops the pod without starting the next stage.
- Back up to `/workspace/phase20_backup` with an incremental git bundle before the stop.
- Stop the pod at the end.
- A crashed stage is recorded and the chain continues.

---

## 7. Security

- The chat-pasted token appears to have been revoked already: `git push --dry-run` returned
  "Invalid username or token" and git's store helper then wiped `/workspace/.git-credentials`.
- The replacement must be a **fine-grained token scoped to this repo only**, written from the RunPod web
  terminal so it never enters an agent transcript.
- **Rotate `RUNPOD_API_KEY`.** It was printed into an assistant context in an env listing and it controls pod
  lifecycle and billing.
- `/workspace/.git-credentials` stays world-readable because the volume rejects chmod. That is a reason to
  scope the token narrowly, not a reason to accept a broad one.

---

## 8. What this phase cannot settle

E1 tests whether the prompts T writes for unseen vectors function. It does not remove the entanglement
between "T describes the vector" and "T is dragged by the vector": the drag is the channel in every stage
here. Only the encoder redesign removes that, and it stays in `BACKLOG.md` as the step row 3 or row 4 would
force.
