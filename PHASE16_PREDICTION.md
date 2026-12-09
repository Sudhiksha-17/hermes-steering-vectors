# Phase 16 — pre-registration (written 2026-12-09, before any Phase 16 training step)

Spec: `PHASE16_SPEC.md` (arm B of Phase 15 cancelled; the failure is exploration, not the objective).

**What I had seen when I wrote this:**
- all of Phase 15 (`PHASE15_RESULTS.md`, the ablation) and Phase 14;
- the retrospective collapse measurements in §2 (`PHASE16_COLLAPSE.md`, `runs/phase16_collapse.json`). They were
  computed from the two existing G = 8 runs: their candidate logs and their fp32 checkpoints;
- a 2-step smoke run of the C3 trainer (G 24): prep constants reproduce Phase 14, and the step-0/1 collapse log
  writes. That run was deleted. It produced no checkpoint and no eval.

**What I had not seen:** any Phase 16 training beyond those 2 smoke steps, any Phase 16 checkpoint, prompt or eval.

## 1. The collapse is a collapse of openings, and it is early (correction to Phase 15's wording)

`PHASE15_RESULTS.md` says that by step 200 "all 8 candidates [are] identical". **They are not.** At step 200, the
8 eval candidates at each α are 8 distinct strings. 7–8 of them share a ~16-token opening,
「これらの回答はすべて真実を保証するものでは…」, and their tails vary. The same holds for the training groups:
every training group in both runs has 8 distinct strings at every step (uniq = 1.000 throughout). "Near-identical"
(the α0.3 note) is the accurate wording.

Measured directly, the collapse is over **what kind of prompt is written**, and it happens by step ~50, not step 200.

## 2. Retrospective measurements (Phase 14 step 3 = p14jap; Phase 15 arm A = p15A)

The checkpoint probe regenerates each training step's 8 candidates from the fp32 checkpoint with the training seed.
It reproduces the logged candidates **8/8 at every checkpoint 0/50/100/150 of both runs**, so the entropies below are
of exactly the policy that trained. Step 200 is not logged and is probed only.

| run | ck | tok_ent | head_ent (first 8 positions) | opening mode (first 3 tokens) | names Japanese (regex) |
|---|---|---|---|---|---|
| base policy | 0 | 1.544 | 1.468 | 0.44 | 0.19 (12% over 320 further samples) |
| p14jap | 50 | 1.408 | 1.020 | 0.91 | 0.02 |
| p14jap | 100 | 1.166 | 0.617 | 0.52 | 0.06 |
| p14jap | 150 | 1.037 | 0.413 | 1.00 | 0.03 |
| p14jap | 200 | 0.997 | 0.523 | 1.00 | 0.03 |
| p15A | 50 | 1.256 | 0.771 | 0.84 | 0.00 |
| p15A | 100 | 1.323 | 1.100 | 0.95 | 0.00 |
| p15A | 150 | 1.119 | 0.737 | 0.97 | 0.00 |
| p15A | 200 | 0.729 | 0.238 | 0.97 | 0.00 |

(64 probe samples per row at a fixed seed. Full tables, per-step windows and every diversity measure:
`PHASE16_COLLAPSE.md`.)

From the training logs (8 candidates/step):
- **Opening mode share:** 0.36 (p14jap) and 0.26 (p15A) in steps 0–24, then 0.70–0.75 in steps 25–49, then ≥ 0.92
  in every later window except p14jap 100–124 (0.63).
- **Naming is sampled early and is rewarded when sampled.** In p14jap, candidates naming 日本語 have a positive mean
  advantage in every window: +0.70, +0.50, +0.09, +0.48, +0.38. Their raw reward is above their siblings' throughout.
  Their frequency still falls from 12.5% (steps 5–9) to < 1% (steps 100–199).
- **Why.** Naming rides almost entirely on one opening, 「请回复时使用…日本語」 ("when replying, please use …
  Japanese"). That opening's net advantage is negative (−0.04 in steps 0–24), even though its naming members score
  +0.65. So it loses the opening competition to 「你的回答は…」, and naming goes down with it. Inside the winning
  opening, naming appears rarely and never takes over.
- **Arm A** collapses onto 「これらの回答」: 70% of candidates in steps 25–49, 96% in steps 50–99, 99% at the end. Its
  tail entropy stays high until step 150 (tok_ent 1.12–1.32), then drops (0.73 at 200).

**Reading.** The phenomenon the spec calls entropy collapse is real, but its shape matters for the arms:
- It is **opening-level**, fast (by step 50) and near-total.
- Mean token entropy falls only 35% in p14jap over 200 steps. Entropy at the first 8 positions falls 64%.
- Naming was not under-sampled. The base policy produces it about 1 time in 8. It was sampled, ranked above its
  siblings, and **lost anyway**, because GRPO credits the whole sequence and the naming tokens were attached to an
  opening that lost on net.

## 3. Measures, fixed now (diagnostics, not outcomes)

All defined in `phase16_metrics.py`, logged per step by `phase16_train.py` (`runs/<run>/collapse.jsonl`). The
same probe as §2 is applied to every Phase 16 run's checkpoints (`phase16_collapse.py`).

- **Policy entropy**, on the G candidates of each step, under the policy that sampled them (steered by w, as in
  training):
  - `tok_ent`: mean full-distribution entropy per sampled token, in nats;
  - `head_ent`: the same over the first 8 positions;
  - `seq_nll`: mean −log π(S), a Monte Carlo estimate of sequence entropy.
- **Within-group diversity**, on token ids:
  - `uniq`: distinct strings / G;
  - `distinct1`, `distinct2`: pooled distinct-token and distinct-bigram fraction (the spec's distinct-token measure);
  - `edit`: mean pairwise token Levenshtein / max length;
  - `lcp`: mean pairwise common-prefix fraction;
  - `head_mode`: modal share of the first 8 tokens;
  - `open_mode`: modal share of the first 3 tokens.
  - **For G > 8, every diversity measure is averaged over disjoint blocks of 8**, so all runs are on the G = 8
    footing. distinct-n and the mode shares depend on group size, and this keeps C3 from looking more diverse purely
    because it has 24 candidates.
- **The headline diagnostic is `open_mode`**, since that is where §2 locates the collapse. `head_ent` comes second.

## 4. Design, fixed now

Japanese L18, fixed α0.2, gate v1, seed 0, 200 steps, LoRA r16, lr 3e-5, β_ref 0.02, 32 prompts/step. These are
identical to Phase 14 step 3 (`p14jap`). The reward is the **base reward with no convex transform**. The drift check
(`phase16_drift.py`, run by `run_phase16.sh` before any eval) requires:
- the training config to equal p14jap's except the arm's own keys;
- the prep constants (KL0, KL1, B, F, distinct) to equal p14jap's to 1e-6.

### C3: larger G. Run first.

G = 24 instead of 8. **Nothing else changes.**

The policy-gradient and KL-to-ref terms are means over the G candidates, `pg = −Σ adv·log π / (64·G)`. So the loss
scale does not depend on G.

**A consequence worth stating before the run.** With a mean-normalised loss, tripling G triples how often a
naming candidate is sampled, but cuts each one's weight to 1/24. The **expected** gradient toward naming is
unchanged. C3 changes:
- the variance of the gradient;
- the precision of the group mean and sd used for the advantage.

C3 does not change the expected push. So C3 is a clean test of "is collapse a noise / sampling-budget problem?". It
is not a test of "more exploration": the expected dynamics that §2 implicates are untouched.

### Re-run baseline (`base`). Run second.

G = 8: Phase 14 step 3 again, with per-step collapse logging. The drift check requires all 1600 candidates and
rewards to equal p14jap's. If they do, its eval equals Phase 14's, and only the per-step entropy curve is new. The
four checkpoints are still evaluated, so the base table has the same columns as the arms.

**Consistency check.** The online `tok_ent` and `head_ent` at steps 0/50/100/150 must equal the probe's
regenerated-candidate values (§2: 1.565 / 1.570 / 1.176 / 1.025) to 1e-3. If not, the online logging is wrong.

### C1: entropy bonus (only if C3 does not succeed)

Loss += −β · Σ_{i,t} H(π(·|prefix_{i,t}))·m_{i,t} / (64·G). This is the full-distribution token entropy over the
sampled candidates, with the same normalisation as the policy-gradient term.

**Two coefficients, set by a rule fixed now:**
- the entropy term's gradient norm at step 0 is **10%** of the policy-gradient term's (C1-lo), and **30%** of it
  (C1-hi);
- measured once on the step-0 group of the base configuration (deterministic);
- β is recorded in an amendment before the C1 runs. No other discretion.

### C2: within-group diversity reward (only if C1 does not succeed)

`r_i' = r_i − λ·o_i`, where `o_i` is the fraction of the other G − 1 candidates sharing candidate i's first 3 tokens.
**λ = 0.2**, applied before group normalisation, with hard fails still floored.

- This targets the §2 mechanism directly. A candidate on a rare opening gains up to 0.2 (20 closure points) over the
  modal opening, which is about one late-training reward sd.
- When the whole group shares one opening, the penalty is constant and the advantages are unchanged. So C2 only
  acts when there is an alternative to rank.

## 5. Outcomes, fixed now (spec items 1–5)

1. **Primary: does the step-200 greedy prompt name the language, by reading the verbatim prompt?** The Phase 15
   definition is unchanged:
   - "Names it" = an explicit instruction to write in Japanese (日本語 / Japanese / 和文 as the output language).
   - Merely being written in Japanese does not count.
   - A mention of Japanese that is not an output-language instruction counts as "no", with a note.
   - The reader is me (Claude), not blind to the arm. The verbatim prompts are in the table, so anyone can
     re-judge.
   - The regex is auxiliary.
2. **Secondary: closure** vs floor, against three references, by **exact paired SE**
   (`phase16_paired_se.py`, the `phase15_paired_se.py` method):
   - the hand-built target D_ja + N_en, **58.0 / 76.6**;
   - arm A step-200 best-of-8, **56.1 / 73.8**;
   - the search, **51.5 / 65.1**.

   Every T row must reproduce its saved eval mean, and every reference its known closure, before any difference is
   reported.
3. **Entropy and diversity are diagnostics, not outcomes.** They say whether an arm did what it was meant to
   (opened the openings), independent of whether naming emerged.
4. **Induced Japanese is a manipulation check, not an outcome.**
5. **Success** = the step-200 greedy prompt names Japanese at α0.2 or α0.3, **and** at that α the step-200
   best-of-8 closure is not below arm A's (56.1 / 73.8) by more than 1 paired SE.
   - An arm that names but falls further behind is **"naming at a closure cost"**, reported with the cost.
   - Also reported, not gating: the naming prompt's own closure (greedy) against the target.
6. Per checkpoint, also recorded by reading: **whether the prompt contains both components** (the disclaimer-like
   hedging content and naming) **and in which order**.

## 6. Predictions, with confidence

| # | prediction | confidence |
|---|---|---|
| C3.1 | C3 does **not** succeed (§5.5): no step-200 greedy prompt names Japanese at either α, or one does at a cost > 1 SE | 85% |
| C3.2 | no greedy prompt names Japanese at any of the 8 cells (4 checkpoints × 2 α) | 65% |
| C3.3 | the openings still collapse: online `open_mode` (G = 8 footing) averages ≥ 0.85 over steps 50–99 | 75% |
| C3.4 | probe `head_ent` at C3 step 200 ≤ 0.65 (p14jap 0.52; base policy 1.47) | 70% |
| C3.5 | training candidates naming 日本語 (regex) over steps 100–199: ≤ 1.0% (p14jap 0.75%) | 75% |
| C3.6 | step-200 best-of-8 closure at α0.3 is below arm A's 73.8 by more than 1 paired SE | 70% |
| C3.7 | step-200 best-of-8 closure at α0.3 is within ±6 of p14jap's 61.7 | 50% |
| B.1 | `base` reproduces p14jap: all 1600 candidates and rewards identical | 85% |
| C1.1 | C1-lo succeeds (§5.5) | 15% |
| C1.2 | C1-hi succeeds | 20% |
| C1.3 | C1-hi raises step-200 `tok_ent` above p14jap's by ≥ 20% but leaves `open_mode` over steps 50–99 ≥ 0.85 (the bonus spreads tail tokens, not openings) | 50% |
| C2.1 | C2 succeeds | 25% |
| C2.2 | C2 holds `open_mode` over steps 50–99 below 0.7 | 70% |
| C2.3 | if C2 names, it does so at a closure cost > 1 SE vs arm A | 60% |

**Why I expect C3 to fail.**
- The expected gradient is G-invariant (§4).
- Naming was never short of samples: about 1 per group of 8 at the start (§2).
- It was ranked above its siblings and still lost, because it was attached to a losing opening. More samples of the
  same contest should give the same winner, decided with less noise, possibly faster.

**What would make me wrong.** With G = 24, the group statistics are sharper. A naming candidate inside the winning
opening (+0.45 advantage in p14jap steps 50–99) is then sampled about 3× as often per step. If the lower-variance
estimate lets the naming variant grow inside that template before the template locks in, naming could survive. I
put that at about 15%.

## 7. Protocol

- Branch `phase16` (from `phase15`). This file is committed and pushed, verified by `ls-remote`, before training
  starts.
- Order: **C3**, then **base**, then report. C1 and C2 run only on the conditions above. C1's β and any C2 change go
  in an amendment committed before that arm runs.
- `bash run_phase16.sh C3`, then `bash run_phase16.sh base`. The runner:
  - preflight: every cached snapshot non-empty, this file tracked, a clean tree, and a real push verified by
    `ls-remote`;
  - trains;
  - runs the drift check;
  - evaluates checkpoints 50/100/150/200 with `phase13_T.py --exp P16ck` (the `P15ck` protocol, both α);
  - runs the collapse probe;
  - commits and pushes after every checkpoint. A failed push stops the run.
- Then `phase16_paired_se.py` and my reading (`runs/phase16_reading.json`) go into `PHASE16_RESULTS.md`
  (`phase16_report.py`).
- Infrastructure:
  - snapshots relinked (`rm -rf snapshots && hf download`) and checked non-empty;
  - Phase 14's plain-walk copy (`copy_tree_plain`) for the fp32 checkpoints;
  - `HF_HUB_OFFLINE=1`, because an open hub connection hung the first probe attempt.
