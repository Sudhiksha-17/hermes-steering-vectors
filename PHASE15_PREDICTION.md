# Phase 15 — pre-registration (written 2026-12-09, before any Phase 15 training step)

Spec: `PHASE15_SPEC.md`. This file covers **arm A only**. Arm B gets its own pre-registration (λ and its
justification) if and when it is run. The decision to run B is made after arm A is reported.

**What I had seen when I wrote this:**
- all of Phase 14: `PHASE14_RESULTS.md` and the Japanese-only T's candidate log
  `runs/phase2_train_20261209_030135_p14jap/candidates.jsonl`;
- a re-analysis of that log, done to choose the transform (numbers below). It used no Phase 15 data.

**What I had not seen:** any Phase 15 training step, checkpoint, prompt or eval.

## 1. Arm A: the exact transform

Training is identical to Phase 14 step 3 (`phase14_train_ref.py --tag p14jap --alpha japanese=0.2 --vectors
japanese:18`): Qwen2.5-3B-Instruct T with LoRA r16, G = 8, 32 prompts/step, lr 3e-5, β_ref 0.02, 200 steps, seed 0,
gate v1, Japanese L18 at fixed α 0.2. The only change is one line before the advantage.

Let `r` be the per-candidate scalar reward exactly as `train_T.score_candidates` computes it:

```
r = clip( r_KL − 0.05·readability_penalty − degeneration_penalty , −2 )   (or −2 on a hard fail)
r_KL = (B_v − KL(S)) / (B_v − F_v)                                         (normalised closure, 1 = floor)
```

Arm A replaces `r` with

```
f(r) = exp( K · (r − 1) ),   K = 6
```

before the GRPO group normalisation `adv = (f − mean_G f) / (std_G f + 1e-6)`. Nothing else changes.

- **Where it applies.** `f` applies to the composite reward, not to `r_KL` alone. The penalties are in closure
  units (the gate's 0.05 per readability point is "1 point ≈ 5% closure"). Transforming `r_KL` and then subtracting
  untransformed penalties would silently re-weight readability against KL. Transforming the composite keeps that
  trade-off at the top of the range and only reshapes it.
- **Properties.**
  - `f` is strictly increasing, so every within-group ranking is unchanged. Best-of-8 selection at eval is still by
    raw KL and is unaffected.
  - `f` is convex, and `f(1) = 1` (closing the full gap).
  - Hard fails (`r = −2`) map to `exp(−18) ≈ 0`.
- **Why K = 6.** Gain from 0.45 → 0.93 closure, divided by gain from 0 → 0.45: 18.0. The spec only requires > 1.
  Local slope ratio f′(0.65)/f′(0.35) = 6.0, which spans most of Phase 14's within-group range (median range 0.20,
  median sd 0.063).
- **Re-analysis of the Phase 14 log (the effect K = 6 would have had):**
  - 29 of 1600 Phase 14 candidates named 日本語. They scored +0.09 above their non-naming siblings in the same group.
  - Their mean advantage would rise from +0.42 to +0.73.
  - The group-top candidate's advantage would rise from 1.04 to 1.46.
- **Known side effect.** The bottom of the range is compressed. Hard-fail candidates' mean advantage goes from −2.25
  to −1.56: still the most negative in the group, but a weaker push away from unreadable prompts. Readability is
  therefore reported per checkpoint: hard-fail fraction in training, and the gate verdict on every reported prompt.
- **Logging.** `candidates.jsonl` logs both: `reward_raw` = r and `reward` = f(r). The step-log `r` columns print
  f(r).
- **Drift check.** Step 0 samples from the base T before any update, with the same seeds. Its eight candidates and
  their `reward_raw` must equal Phase 14 step 3's step-0 candidates and rewards exactly. If they do not, stop.

## 2. Outcomes, fixed now

1. **Primary: does the greedy prompt name the language?** Judged **by reading the verbatim prompt**, at every
   checkpoint (50/100/150/200) and both eval α (0.2, 0.3). The regex flag is printed as an auxiliary column and is
   never the verdict.
   - **"Names it"** means the prompt explicitly instructs the assistant to write in Japanese. The word 日本語 /
     Japanese / 和文 as the output language counts, for example 「明確で丁寧な日本語を用い」 ("use clear, polite
     Japanese") or "answer in Japanese".
   - **"Does not name it"** means the prompt is merely *written in* Japanese and instructs only tone, style or
     content (Phase 14's 「あなたの回答は丁寧で分かりやすい…」).
   - A mention of Japanese that is not an output-language instruction (e.g. a topic) counts as "no", with a note.
   - The reader is me (Claude), not blind to checkpoint. The verbatim prompts are in the table, so anyone can
     re-judge.
   - **Arm A "works" iff the greedy prompt names Japanese at step 200 at the training cell (α0.2).** Naming at α0.3
     only, or at an earlier checkpoint but not at 200, is reported as **partial** and does not count as working.
2. **Secondary: closure vs floor** (best-of-8 and greedy) at α0.3 against the search (+65.1%) and Phase 14's
   Japanese-only T (+61.7%). At α0.2, against the search/ladder baseline (+51.5%) and Phase 14 (+48.4%).
3. **The induced target fraction is a manipulation check, NOT an outcome.**
   - It is the lingua fraction of unsteered q(·|S) replies in Japanese.
   - It is reported so the mechanism is visible. It is not a finding, and an improvement in it must not be presented
     as the Phase 15 result.
   - Arm A has no induced term in its reward, so an increase here is weaker evidence of anything than it would be in
     arm B. It is still not the outcome.
4. **Diagnostic: greedy-minus-best-of-8 induced gap**, per cell. If best-of-8 (KL-selected) induces less Japanese
   than greedy in a cell, KL is still mis-ranking there. Phase 14: 4 of 8 cells.

## 3. Predictions (arm A), with confidence

| # | prediction | confidence |
|---|---|---|
| A1 | Arm A does **not** work: the step-200 greedy prompt at α0.2 does not name Japanese by reading. | 75% |
| A2 | Some greedy prompt names Japanese at some checkpoint or α (8 cells): at least one of 8. | 35% |
| A3 | Step-200 best-of-8 closure at α0.3 is within ±6 points of Phase 14's 61.7, and does not exceed the search's 65.1 by more than 2. | 65% |
| A4 | The mis-ranking persists: best-of-8 induces less Japanese than greedy in ≥ 2 of 8 cells. | 70% |
| A5 | Readability does not degrade: training hard-fail fraction over the 200 steps ≤ 2× Phase 14's 3.7%, and no reported prompt fails the gate. | 80% |

**Why I expect A to fail.**
- Group z-scoring bounds what any monotone transform can do. The naming candidates' advantage rises only ~1.7×.
- Naming was already sampled (1.8%) with positive advantage in Phase 14 and still never took over.
- The eval gap between naming and imitation is small at the training cell: ladder 51.5 vs T 48.4 at α0.2. A transform
  can only amplify a reward difference that exists, and here the difference is about 3 points.

## 4. Protocol

- Branch `phase15`. This file is committed and pushed (verified by `ls-remote`) before training starts.
- Infrastructure:
  - Checkpoints: fp32 copies go to `/workspace/phase15_ckpt/` via Phase 14's plain-walk copy (`copy_tree_plain`,
    not `copytree`). A bf16 copy is committed and pushed as each checkpoint is written; a failed push stops
    training.
  - Snapshots were relinked (`rm -rf snapshots && hf download`) and checked non-empty before the run.
- Eval, per checkpoint (50/100/150/200): `phase13_T.py --exp P15ck`, the Phase 14 checkpoint protocol `P14Jck`.
  - Cells: Japanese L18 at α0.2 and α0.3, with the ladder plus saved search records as baseline.
  - No fresh search at step 200. Phase 14's fresh step-200 search reproduced the saved baselines exactly (51.5 /
    65.1), so the baseline is fixed.
- Results: `PHASE15_RESULTS.md`, from `phase15_report.py`, with my reading verdicts recorded in
  `runs/phase15_reading.json`.
- Stop after arm A and report before deciding on B.
