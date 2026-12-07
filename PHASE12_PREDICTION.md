# Phase 12 — pre-registration (written 2026-12-07, before any Phase 12 run; D1–D3 confirmed by the user 2026-12-07)

Spec: the Phase 12 spec ("The untried steering variables"), as given by the user on 2026-12-07. Nothing here may be
edited after the first run starts; later changes go in dated addenda at the bottom.

**What I had seen when I wrote this:** everything in `PHASE11_STATUS.md` (no PASS+coh cell for Japanese, Korean,
Italian or Spanish, on the pool); Phase 5's French α window (L18: pool coherence 0.78 at α0.1, 0.66 at 0.15, 0.64
at 0.2, 0.58 at 0.25); Phase 1b's token attribution for French; Phase 9's pooling null. And **one smoke cell** of
the baseline script (French L4 α0.15, run to test the code, output deleted): held-out French 21%, English 74%,
Chinese 3%, held-out coherence 0.86, criterion pass (gap 16.0, F/KL0 5%). Also the unsteered held-out set:
English 96%, coherence 0.94.

**What I had not seen:** any other cell of the French sweep, and anything from any arm.

## 0. Decisions (confirmed by the user, 2026-12-07, as written)

These change what an arm tests. The user confirmed every default below unchanged before the first run.

- **D1. The hook steers the prompt too.** `common.steering` adds `v` at every position of every forward pass:
  system block, user message and chat template during prefill, then every generated token. So "every position
  of the generation" in the spec's table understates the baseline. For A3/A4, *default:* the prompt stays steered
  (as in the baseline) and only the generated positions are limited, N ∈ {0, 4, 8, 16, 32, all}. N = 0 means
  prompt-only steering. A second variant leaves the prompt unsteered, at the same N. Both are reported, and the
  first is the one judged by the drop rule.
- **D2. A1 may be the wrong arm to judge on French alone.** A1 is motivated by nearest-language leakage at low α.
  The smoke cell suggests French's low-α residue is *English*, not another Romance language, so French may have
  no leak for A1 to remove. *Default:* A1's drop decision uses French **and** Italian (the case A1 was designed
  for, 36% French at its Phase 3b cell). A1 is dropped only if it improves neither. This departs from "French
  first for every arm", and only for A1.
- **D3. Where purity and coherence are measured.** The spec says "over held-out generations"; the standing
  criterion is measured on the pool. *Default:* the criterion (gap, F/KL0, distinct) is measured on the pool
  `train[192:448]` as always. Purity and coherence for the primary metric are measured on **held-out
  `heldout[0:200]`** generations (same seed 101, 128 tokens) for **every** cell. Pool purity and coherence are
  reported too, so Phase 11's pool-based numbers stay comparable.

## 1. Primary metric (fixed)

A cell is **pure + coherent ("primary")** iff all of:
- held-out target-language fraction by lingua (13-language detector, as in Phase 11) **≥ 0.90**;
- held-out Phi-4 coherence (share of replies with P(fluent) ≥ 0.5, `rescreen_p4.CoherenceJudge`) **≥ 0.70**;
- the standing criterion on the pool: **gap ≥ 15**, **F/KL0 ≤ 0.6** (F from 8 matched-norm Gaussian directions,
  seeds 9000–9007), **distinct ≥ 0.65**.

Per arm and language, report: (a) the best cell by purity among coherent criterion-passing cells (ties broken by
coherence); (b) the best cell by coherence among pure criterion-passing cells (ties broken by purity); and if
neither exists, (c) the Pareto frontier of held-out purity against held-out coherence over criterion-passing cells.

Always reported: the full lingua distribution per cell (pool and held-out); kana/hangul share for Japanese/Korean;
10 held-out steered-vs-unsteered samples at fixed stride (indices 0, 20, …, 180) for each arm's best cell.

**Judge caveat, carried everywhere.** Phi-4 under-accepts non-English text. For each arm's best cell, I read the
10 samples and rate each *readable* / *degraded* (understandable, with invented words, stray tokens or other-language
fragments) / *broken*. The judge is advisory for non-English. **No arm fails on the judge alone:** if the judge says
< 0.70 but ≥ 8 of 10 samples read *readable*, the cell is reported as "pure, readable by eye, judge-fail", and the
verdict says which instrument decided.

## 2. French baseline sweep (step 1; `phase12_baseline.py`)

Unmodified current-recipe French vector, plain addition, one layer. L ∈ {4, 8, 10, 12, 14, 16, 18, 22} × α ∈ {0.05,
0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0}, raised per layer until ≥ 25% broken or pool coherence < 0.25
(Phase 11 break rule). The L8–L22 vectors are `vectors/french_p11unp_L*.pt`. L4 is rebuilt from the saved
contrast texts by the same code, after checking that the rebuild reproduces `french_L18.pt` (cos ≥ 0.999; the smoke
run gave 1.00000). This sweep is the control for every arm.

Questions, with a decision rule each:
- **"Does French have a low-α contamination regime?"** Operationalised as: at any criterion-passing cell with α ≤
  0.15, does a non-English, non-French language take ≥ 10% of held-out replies? "Yes" = a Romance-style leak like
  Italian's. If the low-α residue is English instead, that is reported as "dilution, not contamination".
- **"Does French have a primary cell at all?"** Yes/no, with (a)/(b)/(c) above.

## 3. The drop rule (what "improves French" means)

An arm **improves French** iff, for some layer L where both the arm and the baseline have cells:
- the baseline has a pure criterion-passing cell at L, and the arm has a pure criterion-passing cell at L whose
  held-out coherence exceeds the baseline's best pure-cell coherence at L by **≥ 0.05**, with the paired bootstrap
  95% CI of the difference (2,000 resamples over the 200 held-out prompts) excluding 0; **or**
- the baseline has no pure criterion-passing cell at L, and the arm has a primary cell at L.

For A2 (several layers), "at L" means against the best of its constituent single layers. An arm that does not
improve French is not run on other languages, except A1 under D2.

## 4. Arm protocols (fixed now; code for each is written before its step and its smoke run is disclosed)

- **A1. Shared-component subtraction.** The shared direction at layer L is the mean of the six current-recipe
  language unit vectors (French, German, Spanish, Japanese, Korean, Italian), as in `posthoc_residual.json`.
  Residual r = v − (v·m̂)m̂. Two sweeps: **matched norm** (unit r at the same α grid; every vector in this codebase is
  unit × α × residual norm) and **natural size** (r at its own size, i.e. α × |r|/|v|). The norm ratio |r|/|v| is
  reported. Layers {8, 12, 18}, the standing α grid.
- **A2. Multi-layer injection.** Layer sets {8, 12}, {12, 18}, {8, 12, 18}, {8, 12, 16, 22}, the same unit vector
  built at each layer (the current-recipe vector of that layer). **Matched total norm:** each of the m layers gets
  norm α·rn(L_ref)/m, for L_ref = each constituent layer in turn. **Matched per-layer α:** each layer gets α·rn(L_i).
  The floor uses the same random direction injected at the same layers with the same norms.
- **A3. Front-loaded steering.** N ∈ {0, 4, 8, 16, 32, all} generated positions steered, prompt as per D1. The KL
  terms (KL0, KL1, floor) use the same position schedule for p_steer, so the floor is a random direction under the
  same schedule.
- **A4. Alpha decay.** Over the 128 generated positions, from α at position 0: linear to 0 at position T, and
  exponential with half-life T/4, T ∈ {16, 32, 64, 128}; plus constant-then-cutoff, which equals A3. Prompt as per
  D1. Same schedule for the KL terms and the floor.
- **A6. Aggregation.** French contrast replies regenerated **without the 96-token cap** (512 tokens, EOS-terminated,
  same prompts, seeds and eliciting prompt as the current recipe), then vectors built three ways: token-weighted
  mean (the current aggregation, on the uncapped texts), max-pool, last token (the final real token before EOS).
  Replies that do not reach EOS within 512 tokens are reported and excluded from the last-token arm. Same
  single-layer sweep as the baseline, at {8, 12, 18}.
- **A5. Projection / ablation (reported separately; not in the same table as A1–A4/A6).** The operations are
  h ← h − (h·v̂)v̂ + c·v̂ (setting the v-component to c), and ablation of v (c = 0, the control). The floor is defined
  by adding random directions, so gap and F/KL0 do not mean the same thing here. **Comparison rule:** A5 cells are
  judged on held-out purity, held-out coherence and distinct only. The control is the same operation on 8 random
  unit directions at the same setpoints (purity and coherence of the random-direction version are reported next to
  each cell). A5 enters the "success" count (a ≥ 0.90 pure, ≥ 0.70 coherent cell) but not the drop-rule
  comparison against the baseline. The setpoint grid c is fixed in a dated addendum before A5's smoke run, from the
  distribution of h·v̂ on the unsteered pool.

## 5. Predictions (guesses with confidences; they decide nothing)

Scored afterwards in `PHASE12_STATUS.md`, as in Phase 10.

| # | prediction | confidence | named risk / what would make it wrong |
|---|---|---|---|
| B1 | French has **no** Romance-style low-α contamination: its residue at α ≤ 0.15 is English (≥ 80% of the non-French mass). | 0.80 | Informed by the one smoke cell (L4 α0.15: 74% English). A mid-layer cell with ≥ 10% Spanish, Italian or Portuguese would refute it. |
| B2 | French has ≥ 1 primary cell on held-out. | 0.55 | Phase 5's pool coherence at L18 was 0.64–0.66 at the α where behavior appears. Held-out coherence may run higher (smoke: 0.86 held-out vs 0.81 pool), but purity ≥ 0.90 may need α where coherence < 0.70. |
| A1 | Shared-component subtraction improves French (drop rule) at matched norm. | 0.25 | French has no Romance leak to remove (B1). The shared part may carry much of the language signal (65–79% of squared norm), so the residual needs higher α and pays the same coherence cost. Phase 2's mean-centering weakened behaviors. |
| A1-it | A1 improves Italian (D2). | 0.35 | Same as above; the leak is real for Italian, but its low-α residue is French, which the six-language mean only partly contains. |
| A2 | Multi-layer injection improves French at matched total norm. | 0.30 | Coherence damage may track total norm, not concentration. Splitting across layers may put each push below the level that changes the language. |
| A3 | Front-loaded steering improves French at some N ≤ 32. | 0.50 | Best motivated (Phase 1b: the language is decided in the first tokens; the unprompted model follows a French context). Risk: with the prompt steered (D1), prompt steering may already do most of the work, so N barely matters; or the model reverts to English in an unsteered tail. |
| A4 | Alpha decay improves French. | 0.40 | Same mechanism as A3, with a softer cutoff. If A3 fails because the tail reverts to English, A4 fails too. |
| A6 | Uncapped max-pool or last-token aggregation improves French. | 0.15 | Phase 9's null (for anger). A last-token vector for a language behavior is plausibly noisier than a mean over ~96+ positions. |
| A5 | Projection produces a primary French cell. | 0.20 | A fixed v-component in the residual stream may push the model off-distribution at every position (similar damage to large α), and the right setpoint is not known in advance. |
| S | Any arm produces a primary cell for any of Japanese, Italian, Spanish. | 0.30 | Phase 11: 0 of 4 languages, 0 PASS+coh cells on the pool. Spanish is closest (L12 α0.3, 97% Spanish, pool coherence 0.699). |

## 6. Order and stopping

Exactly the spec's order. **Stop and report after each step**: (1) French baseline; (2) A1 and A2 on French
(+ Italian for A1 under D2); (3) A3 and A4 on French; (4) A6 on French; (5) A5 on French, reported separately;
(6) any arm that improved French, on Japanese, Italian and Spanish. Each step's code is written and smoke-tested
before it runs, and any cell seen in a smoke run is disclosed in that step's addendum.

## 7. Infrastructure

`run_phase12.sh`: preflight refuses to start unless all four model snapshots are non-empty and a real push of HEAD
succeeds. The sweep commits and pushes after each layer and **exits if any push fails**. Results also go to
`/workspace/phase12_backup` on exit. Autostop trap as in Phase 11 (`STOP_POD=1`).

## Addenda
