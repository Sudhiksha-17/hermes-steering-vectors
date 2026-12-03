# Phase 5: Status — COMPLETE (run 2026-12-02 22:44 → 2026-12-03 01:27, runner exit 0)

## Results (written 2026-12-03)

Run `runs/phase5_train_20261202_224447`. Full tables in `PHASE5_RESULTS.md`; held-out eval `runs/phase2_eval_T_20261203_012754_phase5.json`.

### Headline: the alpha diagnostic is negative, and it did not test the case it was meant to

**No evidence that T learned to encode steering magnitude.** Matched-S wins across the 5 diagnostic vectors were: T 20 / 40 / 60 / 0 / 0 % (mean 24%), T0 20 / 0 / 20 / 20 / 20 % (mean 16%). Chance is 20%. Mean rank of the matched S out of 5 was T 2.68 and T0 2.80, where 3.0 is chance. On five vectors with five α each, that difference is noise.

- **Design flaw, found on write-up: none of the three "trained" diagnostic vectors was trained at varied α.** Their windows came out as single points:
  - pirate_L8 [0.5] and enthusiastic_L18 [0.3]: FLAGGED, because the canonical α failed its own criteria;
  - concise_L22 [0.35]: only the canonical point passed.

  So on all five diagnostic vectors the diagnostic tested **α extrapolation from a single training α**, not whether varied-α training teaches magnitude. The vectors that did get multi-point windows were left out of the diagnostic: formal [0.2–0.45], lowercase [0.2–0.35], french and german [0.15–0.2]. **The question Phase 5 was built to answer is still open.** The cheapest real test is to rerun `phase5_alpha_diag.py` on formal_L18 and lowercase_L18 with the step-200 checkpoint. That needs no retraining.
- **The KL matrices are dominated by column effects, not by the diagonal.** One emitted S is often best for every row: pirate S@0.5, concise's repeated S, emoji S@0.3. Whether the diagonal wins depends mostly on which S happens to be generically good.
- **Where the prompt does track α, T0 tracks it about as well:**
  - rho_q: T0 > T on pirate (+0.70 vs +0.30) and concise (+0.90 vs −0.22). T > T0 on enthusiastic (+0.60 vs −0.50) and emoji (+0.90 vs +0.20).
  - On emoji the induced behavior stays tiny at every α: q 0.03–0.64 against steered 0.22–8.67. So emoji's ρ = 0.90 does not mean the prompt reproduces the behavior.
  - This matches the design-note warning: a steered T writes in style at the strength it is steered with.
- **T collapsed on concise:** it emitted the same S, "Friendly and helpful with a youthful wit.", at 3 of 5 α. That prompt induces no concision: q stays at about 12% showing at every α, while steered goes from 13% to 85%.

### Windows

Only 4 of 8 vectors got a usable varied-α window (formal, lowercase, french, german). Three were FLAGGED because their canonical α fails the window criteria (pirate, enthusiastic, casual), and concise got a single point. Pirate fails pooled criterion B at its own canonical α: steered 2.7 vs prompted 9.2 pirate words per 100 words. The varied-α part of the intervention therefore reached half the training set.

### Held-out table (secondary)

Best-of-K vs floor, compared with Phase 3B's T (6 training vectors, single α):

| holdout | Phase 3B | Phase 5 | note |
|---|---|---|---|
| japanese L18 | +2.3% | **+21.8%** | greedy S is still **Chinese**, not Japanese |
| korean L12 | +14.7% | +17.9% | |
| uppercase L18 | −22.5% | **−2.8%** | still loses to the empty prompt; S has caps but no all-caps instruction |
| emoji L12 | +46.0% | +47.5% | |

- Both negative controls pass, since neither beats rung 0: hedging −21.1% and random −39.4% vs the better baseline.
- Concise, a training vector, is −4.1%, which is consistent with the collapse above.
- **The holdout gains are confounded.** Phase 5 changed two things at once, adding two training vectors (casual, concise) and varying α, so the gains on japanese and uppercase cannot be credited to α variation.
- Floors were recomputed per run, so the cross-phase comparison is approximate.

### What this means for later phases

- The magnitude question is untested rather than answered no. The one-cell follow-up is the diagnostic on formal and lowercase.
- That most vectors could not get a varied-α window is the same failure Phase 9 targets: the vector set is thin and fragile.


**Scope (your instruction, 2026-12-02):** only the varied-alpha training and the alpha diagnostic, on the 8 vectors of `PHASE5_SPEC_v2.md`. Those are the original 6 plus casual L22 α0.3 and concise L22 α0.35. Emoji stays a holdout. The criterion B fix (pooled ratio) was already done and is used for the α windows. The headline is the alpha diagnostic; the held-out table is secondary.

**Running unattended:** tmux session `phase5`, runner `run_phase5.sh`, branch `phase5b`. Results land in `PHASE5_RESULTS.md`; progress lines are appended under "Run log" below.

**Implementation decisions** (taken from the design notes below unless stated):
- **α windows:**
  - The grid steps 0.05 outward from the canonical α, at most 3 steps each way.
  - Every window point must pass all of: pooled B ≥ 1.0; coherence ≥ min(0.70, coherence at canonical − 0.05); distinct ≥ 0.65; broken < 5%; gap ≥ 15; F/KL0 ≤ 0.6.
  - The walk stops at the first failing point in each direction.
  - The window cells' rollouts are the training pools.
- **Training:**
  - `phase5_train.py` follows `train_T.py` with every hyperparameter unchanged: 200 steps, G 8, LR 3e-5, β_ref 0.02.
  - Each step, each vector draws one α uniformly from its window, logged per candidate.
  - Checkpoints every 50 steps: fp32 to `/workspace/phase5_ckpt/`, and a bf16 copy pushed in the run dir.
- **α diagnostic (`phase5_alpha_diag.py`):**
  - Vectors: pirate L8, enthusiastic L18, concise L22 (trained); emoji L12, korean L12 (holdouts).
  - α = canonical × {0.5, 0.75, 1, 1.25, 1.5} for **all five**. This departs from the design note, which used window points for the trained vectors: the windows can be 1–2 points wide, and a 5-point grid keeps every vector comparable. The in-window flag is reported per α.
  - Measures on heldout[0:100]:
    - steered behavior (pooled) and the behavior q(·|S_α) induces;
    - Spearman ρ against α for both;
    - the cross-α KL matrix KL(p_αi ‖ q(S_αj)), checking whether the matched S wins its row;
    - the number of distinct greedy S.
  - **The same diagnostic is run on T0 (adapter disabled) as the control.**
- **Held-out table:** `eval_T.py` on the final T, at canonical α. Holdouts: japanese L18, korean L12, uppercase L18, emoji L12. Negative controls: hedging and random. Also the 8 training vectors.

## Run log



Spec: `PHASE5_SPEC_v2.md`. Branch: `phase5`.

| Step | Status |
|---|---|
| Criterion B fix (spec: "do this first") | **DONE, pushed.** See below. |
| Judge confirmation ("confirm before relying on it") | **DONE.** Phi-4 gate v2 rescored all 452 stored items of `runs/phase2_gate_20261123_033816.json`: **0 decision flips, max \|ΔP(A)\| 0.0000.** Memory: subject + Phi-4 + OLMo resident 35.8 GiB, peak 38.5 GiB of 139.8 on the H200. Log `runs/phase4_judge_confirm_20261202_175941.json`, stdout `runs/phase5_judge_confirm_stdout.txt`. |
| Build final 8-vector set with α windows | not started (design below) |
| Training (varied α) | not started |
| Evaluation + α diagnostic | not started |

No tmux session was launched; nothing is running.

## Criterion B fix (done)

- `behaviors.metric_summary(name, texts)` returns `pooled` (Σ hits / Σ denominators over all replies: the gate), `mean` (legacy per-reply mean), and `frac_showing` (the fraction of replies showing the behavior; thresholds per metric kind are documented in `behaviors.py`).
- `behaviors.shift_b(name, steered, base, pos, neg)` computes B on the pooled values, with the requirement also pooled: 0.5 × (pooled pos − pooled neg).
- It is switched in `rescreen_p4.py`, `build_vectors_p2.py`, `phase3_eval.calibrate_alpha` and `precheck_p5.py`.
- The legacy per-reply means reproduce the saved contrast values exactly (for example emoji 3.009).
- **The re-screen was recomputed from its saved samples** (`runs/phase4_rescreen_summary_pooled.md`). Its first table now also requires G, which the old one did not; that missing requirement is how emoji showed 54 and 66.
  - Strict cells: **emoji 20 → 7**, **archaic 1 → 0** (its one cell drops to 0.99), and casual 5, concise 1, gloomy 1 unchanged.
  - The largest lenient-bar emoji ratio falls from 66.3 to 7.3.

## Design notes for when Phase 5 resumes (not yet implemented)

- **α window per vector**, measured on the pool `train[192:448]`, seed 101, on a 0.05 grid outward from the canonical α.
  - Bottom of the window: pooled B ≥ 1.0 (behavior visible).
  - Top of the window: three conditions.
    - Coherence ≥ min(0.70, judge coherence at the canonical α − 0.05). The judge under-accepts German, lowercase and pirate text: german L18 scored 0.234 and pirate was 2 of 10 by hand at their trained α. A flat 0.70 bar would therefore exclude the human-accepted operating point.
    - Distinct ≥ 0.65, and broken < 5%.
    - F/KL0 ≤ 0.6 and gap ≥ 15 (R4), so the reward normalization stays determinate.
  - If the canonical α itself fails, the vector stays at its single Phase 2 α, flagged.
  - These pools double as the training pools.
- **Training:** in train_T, one α per vector per step is drawn from the window, shared by the G candidates of that group, and logged in `candidates.jsonl`.
  - Checkpoints are saved fp32 to `/workspace/phase5_ckpt/`, and a bf16 copy (about 60 MB) is force-pushed. The fp32 adapter is about 120 MB, over GitHub's 100 MB limit.
- **α diagnostic:**
  - Vectors: pirate L8, enthusiastic L18 and concise L22 (trained), plus emoji L12 and korean L12 (holdouts).
  - Grid: 5 α values, using the window points for trained vectors and the canonical α × {0.5, 0.75, 1, 1.25, 1.5} for holdouts.
  - Metrics:
    - pooled behavior of q(·|S_α) against steered p_α;
    - the cross-α KL matrix KL(p_αi ‖ q(S_αj)), which tests whether the matched prompt wins;
    - prompt-text identity across α.
  - **Run the same diagnostic on T₀ (untrained) as a control.** A steered T writes *in style* at the strength it is steered with, so its prompt can track α with no learning at all.
- **The Phase 2 LoRA is lost** (gitignored), so the diagnostic cannot be run on Phase 2's own T. The spec's claim about the Phase 2 result can be tested only through a varied-α T against T₀, or by retraining Phase 2.
- 2026-12-02 22:44 window german_L18: canonical 0.2, coherence bar 0.25, window [0.15, 0.2]
- 2026-12-02 22:47 first launch (22:38) aborted by hand after 2 windows: per-vector pushes failed because floor.json is only written when a floor is computed fresh (all were cached). push() now skips missing paths. Relaunched; windows reload from the /workspace pool cache. Logged before abort: pirate_L8 canonical 0.5 fails pooled criterion B (ratio 0.58: 2.7 vs prompted 9.2 pirate words/100w) and is FLAGGED, trained at canonical only.
- 2026-12-02 22:46 window french_L18: canonical 0.2, coherence bar 0.59, window [0.15, 0.2]
- 2026-12-02 22:46 window pirate_L8: canonical 0.5, coherence bar 0.39, window [0.5] (FLAGGED: canonical fails its own criteria; trained at canonical only)
- 2026-12-02 22:47 window german_L18: canonical 0.2, coherence bar 0.25, window [0.15, 0.2]
- 2026-12-02 22:49 window formal_L18: canonical 0.3, coherence bar 0.70, window [0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
- 2026-12-02 22:49 window enthusiastic_L18: canonical 0.3, coherence bar 0.70, window [0.3] (FLAGGED: canonical fails its own criteria; trained at canonical only)
- 2026-12-02 22:49 window lowercase_L18: canonical 0.3, coherence bar 0.65, window [0.2, 0.25, 0.3, 0.35]
- 2026-12-02 22:49 window casual_L22: canonical 0.3, coherence bar 0.70, window [0.3] (FLAGGED: canonical fails its own criteria; trained at canonical only)
- 2026-12-02 22:50 window concise_L22: canonical 0.35, coherence bar 0.70, window [0.35]
- 2026-12-02 22:53 training started: 8 vectors, 200 steps, G 8; windows french_L18 [0.15, 0.2], pirate_L8 [0.5], german_L18 [0.15, 0.2], formal_L18 [0.2, 0.25, 0.3, 0.35, 0.4, 0.45], enthusiastic_L18 [0.3], lowercase_L18 [0.2, 0.25, 0.3, 0.35], casual_L22 [0.3], concise_L22 [0.35]
- 2026-12-02 22:54 first step done; peak GPU memory 44.7 GiB
- 2026-12-02 23:25 checkpoint step 50: fp32 /workspace/phase5_ckpt/phase5_train_20261202_224447/lora_step50, bf16 runs/phase5_train_20261202_224447/lora_step50_bf16
- 2026-12-02 23:56 checkpoint step 100: fp32 /workspace/phase5_ckpt/phase5_train_20261202_224447/lora_step100, bf16 runs/phase5_train_20261202_224447/lora_step100_bf16
- 2026-12-03 00:26 checkpoint step 150: fp32 /workspace/phase5_ckpt/phase5_train_20261202_224447/lora_step150, bf16 runs/phase5_train_20261202_224447/lora_step150_bf16
- 2026-12-03 00:55 checkpoint step 200: fp32 /workspace/phase5_ckpt/phase5_train_20261202_224447/lora_step200, bf16 runs/phase5_train_20261202_224447/lora_step200_bf16
- 2026-12-03 00:58 alpha diagnostic pirate_L8 (trained): rho_p +0.80; T: rho_q +0.30, matched-S best in 20% of rows (mean rank 2.6/5), 5 distinct S; T0: rho_q +0.70, matched-S best in 20% of rows (mean rank 3.0/5), 5 distinct S
- 2026-12-03 00:59 alpha diagnostic enthusiastic_L18 (trained): rho_p +1.00; T: rho_q +0.60, matched-S best in 40% of rows (mean rank 2.4/5), 5 distinct S; T0: rho_q -0.50, matched-S best in 0% of rows (mean rank 2.2/5), 5 distinct S
- 2026-12-03 01:01 alpha diagnostic concise_L22 (trained): rho_p +1.00; T: rho_q -0.22, matched-S best in 60% of rows (mean rank 2.2/5), 3 distinct S; T0: rho_q +0.90, matched-S best in 20% of rows (mean rank 3.0/5), 5 distinct S
- 2026-12-03 01:03 alpha diagnostic emoji_L12 (holdout): rho_p +1.00; T: rho_q +0.90, matched-S best in 0% of rows (mean rank 3.2/5), 5 distinct S; T0: rho_q +0.20, matched-S best in 20% of rows (mean rank 3.0/5), 5 distinct S
- 2026-12-03 01:05 alpha diagnostic korean_L12 (holdout): rho_p +1.00; T: rho_q +nan, matched-S best in 0% of rows (mean rank 3.0/5), 5 distinct S; T0: rho_q +0.45, matched-S best in 20% of rows (mean rank 2.8/5), 4 distinct S
- 2026-12-03 01:27 runner exit 0 (COMPLETE); results in PHASE5_RESULTS.md
