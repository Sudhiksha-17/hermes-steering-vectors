# Phase 16 — C2 (within-group diversity reward) at G = 24, three seeds: pre-registration

Written 2026-12-10, before any C2 run (a 2-step smoke test of the penalty code was run and deleted; no checkpoint, no
eval).

**What I had seen:** all of Phase 16, including the seed replication (`PHASE16_SEEDS_PREDICTION.md`, verdict in
`PHASE16_RESULTS.md`):
- G = 24 names Japanese on 1 of 3 seeds, G = 8 on 0 of 3.
- G = 24 raised closure on all 3 seeds.

**What I had not seen:** any C2 training step beyond the smoke test, any C2 prompt or eval.

## 1. Design

C2 exactly as fixed in `PHASE16_PREDICTION.md` §4, on the G = 24 configuration:

```
r_i' = r_i − λ · o_i,   λ = 0.2
o_i  = share of the other G − 1 candidates whose first 3 tokens equal candidate i's
```

- The penalty is applied to the composite reward before group normalisation. Hard fails stay at the floor (−2) and
  are not penalised. `candidates.jsonl` logs `reward_raw`, `open_share` and the penalised `reward`.
- **Runs:** `C2` (seed 0), `C2s1`, `C2s2`. Each is identical to the same-seed C3 run except for the penalty: same
  LoRA initialisation, minibatches and sampling seeds.
  - So C2 at seed s vs C3 at seed s isolates the penalty.
  - The drift check allows only G, ARM, SEED, C2_LAMBDA and C2_OPEN to differ from p14jap, and requires identical
    prep.
- **Eval:** step 200 only, both α, `P16ck` protocol.
- **Diagnostics:** the per-step collapse log only. The checkpoint probe is not run for C2.
- **Paired SEs** (`phase16_paired_se.py`): against target / arm A / search, and against the **same-seed C3 run's
  step-200 best-of-8 prompt** on the same rollouts. That last comparison is the exact per-seed cost of the penalty.

**A property to state before the run.** If every candidate in a group shares one opening, every candidate gets the
same penalty, and z-scored advantages are unchanged. So C2 resists *becoming* collapsed, and rewards a rare opening
while the group still has variety. It cannot undo a collapse that is already complete. If C2 fails to keep openings
diverse, that is the likely reason.

## 2. Primary outcome (unchanged definitions)

Per run: does the step-200 greedy prompt name Japanese at α0.2 or α0.3, by reading (`PHASE16_PREDICTION.md` §5.1)?
**Count over the three seeds.** C2 "recovers naming" if **≥ 2 of 3** seeds name it. C3 managed 1 of 3, so C2 has to
beat that to count.

## 3. The closure trade (fixed now, before any C2 number)

**Why this rule is needed.**
- G = 24's closure gain replicated on every seed; its naming did not.
- If C2 forces opening diversity at a closure cost, it trades the effect that replicates for one that has not.
- A rule that accepts any closure loss in exchange for naming would let the unreliable effect buy out the reliable
  one.

**What G = 24 bought** (step-200 best-of-8, mean over seeds 0–2):

| | α0.2 | α0.3 |
|---|---|---|
| G = 8 (base, bases1, bases2) | 49.90 | 63.83 |
| G = 24 (C3, C3s1, C3s2) | 56.80 | 74.10 |
| gain | +6.90 | +10.27 |
| **midpoint = "half the gain given back"** | **53.35** | **68.97** |

**Rule.** The trade is **not worth it** if C2's three-seed mean step-200 best-of-8 closure falls **below the midpoint
at either α**: below 53.35 at α0.2, or below 68.97 at α0.3. That means C2 gives back more than half of what G = 24
bought.
- In that case C2 is **not adopted as the fix, even if it names on ≥ 2 of 3 seeds**. Its naming is reported as an
  existence result ("forcing opening diversity can reach naming"), with the closure it costs.
- Supporting evidence, reported but not part of the rule: the per-seed exact paired difference C2 − C3 (same seed)
  ± SE, at both α.

**Why half.**
- Below half, C2 keeps less of G = 24's improvement than it gives up. Above half, the reliable gain is mostly intact.
- Seed noise is real. C3's step-200 α0.3 closures were 79.3 / 71.5 / 71.5, so a 3-seed mean has a seed sd of about
  2.6. One bad seed can move the mean by 2–3 points.
- The margin to the midpoint (5.1 at α0.3, 3.5 at α0.2) is about 1.3–2 seed-sd. So the rule tolerates ordinary seed
  scatter but not a systematic cost of the size of half the gain.
- **Under C3's own numbers the rule passes. Under G = 8's it fails.** That is the intended calibration.

## 4. Decision table, fixed now

| naming (seeds of 3) | closure vs midpoints | reading |
|---|---|---|
| ≥ 2 | above both | **C2 is the fix**: naming recovered, and G = 24's closure gain mostly kept |
| ≥ 2 | below either | **trade not worth it**: naming reachable only by giving back more than half of the replicated gain. Report as an existence result |
| ≤ 1 | any | **C2 does not recover naming.** Report its closure cost. The exploration problem stays open |

As before, n = 3 is a pre-committed interpretation, not a significance test.

## 5. Predictions, with confidence

| # | prediction | confidence |
|---|---|---|
| K1 | the penalty does its job: online `open_mode` (G = 8 footing) averaged over steps 50–99 is ≤ 0.70 on ≥ 2 of 3 seeds (C3: 0.93 / 0.94 / 0.87) | 60% |
| K2 | C2 recovers naming: ≥ 2 of 3 seeds | 30% |
| K3 | at least 1 of 3 seeds names Japanese | 55% |
| K4 | C2's three-seed mean α0.3 best-of-8 closure is below C3's 74.10 | 70% |
| K5 | the trade threshold is crossed: below a midpoint at either α | 40% |
| K6 | readability holds: training hard-fail fraction ≤ 2× C3's (C3 seeds: 2.4% / 3.2% / 3.1%), on every seed | 75% |
| K7 | if K1 holds on a seed, that seed's α0.3 closure is below its same-seed C3 run (diversity is paid for in closure) | 65% |

**Reasoning.**
- The penalty pushes mass off the best opening while the group still has variety. That should slow the polishing of
  whichever opening wins, so I expect some closure cost (K4).
- I expect less than half the gain to be lost (K5 at 40%), because the penalty cannot act once a group has fully
  collapsed. Late training should then look like C3.
- Naming at ≥ 2 of 3 (K2, 30%) needs the naming opening to survive the early contest more often. The penalty helps
  any *rare* opening, not the naming one specifically. And the disclaimer opening beat it on 5 of 6 non-C3s0 runs.

## 6. Protocol

- This file and the C2 code are committed and pushed (verified) before the first C2 run.
- `chain_phase16_c2.sh` runs `CKPTS=200 SKIP_PROBE=1 bash run_phase16.sh` for `C2`, `C2s1`, `C2s2`, then
  `phase16_paired_se.py` for the C2 arms. Every checkpoint is pushed as written.
- Results and my reading go into `PHASE16_RESULTS.md` (a C2 section) and `runs/phase16_reading.json`. The status
  write-up goes in `/workspace/a.md`.
