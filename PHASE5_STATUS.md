# Phase 5: Status — PAUSED (2026-12-02) for Phase 6 (emotion vectors, Francisco, Thursday)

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
