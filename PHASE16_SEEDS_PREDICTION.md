# Phase 16 — seed replication of C3 (pre-registration, written 2026-12-09 before any seed ≥ 1 run)

**Why this run.** C3 (G = 24) named Japanese at step 200 and matched the hand-built target. G = 8 did not name it.
That is one seed per group size. The diagnostics allow a deflationary reading: G = 8 and G = 24 both collapsed
fast, onto *different* openings. That is what one would see if the early contest between openings is close to a
coin flip and seed 0 happened to land differently. This replication separates:

- **G matters.** G = 24 lands on a naming opening reliably; G = 8 rarely does.
- **Luck.** Each group size names Japanese on some seeds and not others, at similar rates.

**What I had seen when I wrote this:** all of Phase 16 at seed 0 (C3 and the base re-run, every checkpoint, the
paired SEs, the probe). **What I had not seen:** any run at seed ≥ 1.

## Design

Four runs. Each is the seed-0 arm's exact configuration with `train_T.SEED` set to 1 or 2. Nothing else changes.

| run | G | seed |
|---|---|---|
| `C3s1` | 24 | 1 |
| `bases1` | 8 | 1 |
| `C3s2` | 24 | 2 |
| `bases2` | 8 | 2 |

- **What the seed changes:** the LoRA initialisation, the per-step 32-prompt minibatch, and candidate sampling
  (seed s + 1000·step).
- **What it does not change:** vector prep (fixed seeds SEED_P and FLOOR_SEED_BASE), the reward, the gate, or the
  eval.
- **Drift check:** the config must equal p14jap's except G, ARM and SEED, and the prep constants must be equal to
  1e-6.
- **Order:** interleaved, as listed, so that a partial run still has both group sizes.
- **Eval:** step 200 only (`CKPTS=200`), both α, by the `P16ck` protocol. The seed-0 runs already show the
  trajectory. The per-step collapse log (opening mode, entropy) is still written for every step of every run.
- **Collapse probe:** run once, after all four runs, as a diagnostic.
- **Paired SEs:** `phase16_paired_se.py` against the same three references, for each new run.

## Outcomes, fixed now

1. **Per run, primary:** does the step-200 greedy prompt name Japanese at α0.2 or α0.3, by reading? The definition
   is unchanged from `PHASE16_PREDICTION.md` §5.1. Per run, the §5.5 success criterion (naming, and best-of-8
   closure not below arm A's by > 1 paired SE) is also reported.
2. **Pooled with seed 0**, n = 3 per group size, the count of seeds whose step-200 greedy prompt names Japanese
   decides the reading:

   | G = 24 names | G = 8 names | reading |
   |---|---|---|
   | ≥ 2 of 3 | ≤ 1 of 3 | **consistent with "G matters"**: C3's effect replicates |
   | ≤ 1 of 3 | any | **C3 was seed-sensitive**: report the C3 result as a single-seed result, not a fix |
   | ≥ 2 of 3 | ≥ 2 of 3 | **both name it often**: the G = 8 failure at seed 0 was itself partly luck |

3. **This is not a significance test.** With 3 runs per group size, even 3/3 vs 0/3 has Fisher exact p = 0.10
   (two-sided). The table is a pre-committed interpretation, not an inference. The writeup will say "consistent
   with", never "shows", whatever the counts.
4. **Diagnostics (not outcomes):**
   - online `open_mode` and `names` per 25-step window;
   - whether the winning opening carries 日本語;
   - the step at which `names` (regex) first exceeds 50% in a 25-step window.

## Predictions, with confidence

| # | prediction | confidence |
|---|---|---|
| S1 | `C3s1` step-200 greedy names Japanese (either α) | 65% |
| S2 | `C3s2` step-200 greedy names Japanese (either α) | 65% |
| S3 | at least one of `C3s1`, `C3s2` names Japanese | 80% |
| S4 | neither `bases1` nor `bases2` names Japanese | 70% |
| S5 | the pooled reading is "consistent with G matters" (row 1 of the table) | 55% |
| S6 | every G = 24 run that names Japanese also meets §5.5 (closure not below arm A by > 1 SE) at that α | 60% |
| S7 | all four runs collapse openings anyway: online `open_mode` ≥ 0.85 averaged over steps 50–99 | 80% |

**Reasoning.** At seed 0, naming in the G = 24 training groups rose from 5% to 11% to 74% over steps 0–74. In the
G = 8 groups, it fell from 4% to 3% to 3%. The G = 24 trajectory looked like a stable climb rather than a lucky
jump, so I lean toward "G matters". But I gave C3 only 15% before seed 0 and was wrong, so these confidences are
deliberately moderate.

## Protocol

- This file is committed and pushed (verified) before the first seed ≥ 1 run.
- `chain_phase16_seeds.sh` runs `CKPTS=200 SKIP_PROBE=1 bash run_phase16.sh <run>` for each run in order, then the
  probe and the paired SEs.
- Every checkpoint is committed and pushed as written.
- Results are added to `PHASE16_RESULTS.md` as a seed-replication section, with my reading in
  `runs/phase16_reading.json`.
