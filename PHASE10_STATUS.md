# Phase 10: Status — COMPLETE (2026-12-03)

Spec: pasted 2026-12-03 ("Re-gate the screens with better instruments"). Pre-registration: `PHASE10_PREDICTION.md`, pushed at 5573d7a before anything was scored. Branch `phase10`, off `phase9`.

Script `phase10_regate.py` (stages judge / floor3 / report), runner `run_phase10.sh`.

## Environment (pod rebuilt 2026-12-03)

- `/root/.pylib` lacked `httpcore2` and `truststore`; both added with `--no-deps --target /root/.pylib`. transformers 5.25.1, huggingface_hub 2.5.0, torch 2.8.0+cu129.
- `USE_HUB_KERNELS=0`.
- **Phi-4 re-fetched** to `/root/hf_ephemeral` (rev 2db69c1c). Six shards of 4.7–5.0 GB each. The `/workspace` snapshot files are 0 bytes again. The runner refuses to start if any shard is empty.
- **The Qwen snapshot on `/workspace` is also 0 bytes, even after a read**, which is a change from Phase 9. It was re-fetched to `/root/hf_ephemeral`, and the runner sets `HF_HOME=/root/hf_ephemeral`.
- Prompts come from the committed `data/wildchat_prompts.json`.
- Run output is written to `/workspace/phase10_runs/<run>`, a real directory, and copied into `runs/<run>`. There are no symlinks.
- The git push preflight passed before any work started.

## Summary

**Verdict by the pre-registered rule: nothing newly transfers.** This is the "nothing passes" branch of the spec: the gate was not what made Phase 6 negative, and Phase 6's emotion conclusions stand. Joy still transfers, as it did under the old gate. **But the reasons are not the ones Phase 6 gave**, and two results come close to the line:

- **Anger: the L18 α0.7 cell does not survive the robustness check.**
  - The gate using direction 0 alone passes it: F'/KL0 = 48%, judge 29%, coherence 0.71.
  - With all three random directions, F'_3/KL0 = 67%, and the cell fails. Directions 1 and 2 stay coherent at a larger α than direction 0 (0.16 and 0.44 at α0.7, against 0.30), so equally coherent random directions move the KL further.
  - The best anger cell that does survive is L18 α0.6, at **18%** against the 20% threshold and positives at 53%.
  - This was the risk the pre-registration named, and anger is the prediction that failed.
  - So the Phase 9 side finding holds only against a single random direction. It is a documented near-miss, not an exception.
- **Sadness: strongest signal, but uninstrumented by one reply.**
  - The judge calibrates at positives 25.8%, negatives 0.8%, unsteered 1.2%. The margin is 24.6 points against the pre-registered 25: one more judged-sad positive out of 128 would clear it. By rule, there is no verdict.
  - Exploratory only: L18 α0.6 is a robust new-gate pass (F'_3/KL0 = 45%, coherence 0.75). It reaches **57%** judged sadness, against **26%** for its own positives, with a lexicon rate of 12%.
  - Read, 4 of 10 are clearly melancholic and 3 more weakly so; none of the 10 unsteered replies are. The text is elegiac purple prose.
  - Phase 6 read the sadness vector as "florid" at L16 α0.4. At L18 α0.6 the floridity is consistently sad. **This is the one place where the Phase 6 reading looks wrong**, and the instrument that would have to confirm it is the weakest one.
- **The lexicon-to-judge change matters more than the gate change.**
  - With the old gate and the judge, joy still passes, and no other emotion has a PASS+coh cell above 16% (disgust L12 α0.6). The instrument shows the same thing Phase 6's lexicon did.
  - But the judge gives a much clearer picture of where each emotion sits. Anger, sadness, fear and surprise all reach 20–80% only at high α, at L16–22. The lexicon stays at 1–12% there, against 14–35% in the positives.
- **Structural finding: the matched-coherence gate is not looser. It moves passes from low layers to high ones.**
  - At L8–14, random directions stay coherent up to large α: at L8 random coherence never falls below 0.81 on the grid. So a real vector at coherence ~0.85 is compared with a random direction pushed much further, and **most old low-layer passes are lost**. Anger goes from 9 cells to 4, sadness from 12 to 5, fear from 8 to 4, disgust from 14 to 8, surprise from 12 to 9.
  - At L18–22, random directions break early, so cells are gained there: 3–10 per emotion.
  - The old gate was therefore too strict at high α, as the spec suspected, and too lenient at low α, which it did not.
- **What this does to the reports.**
  - The "narrow behavior space" claim survives for anger, fear, disgust and surprise.
  - For sadness it is weakened, pending a better-calibrated judge.
  - Generalization is still blocked: there are no new transferring vectors.

## Results table (headline)

Thresholds are max(20%, unsteered + 15 points). Joy's is 21%, because its unsteered rate is 6%.

| emotion | judge cal. pos / neg / unst. | instrumented | old gate + lexicon (Phase 6 pick) | old gate, best judge | new gate (robust), best judge | lexicon there | reading (≥ 3 of 10) | verdict | Phase 6 verdict |
|---|---|---|---|---|---|---|---|---|---|
| anger | 53 / 0 / 0 | yes | L14 α0.5: lex 3%, judge 2% | L14 α0.4, 2% | L18 α0.6, **18%** | 5% | not read (below threshold) | **no** | no |
| sadness | 26 / 1 / 1 | **no** (24.6 < 25) | L16 α0.4: 6%, 8% | L14 α0.5, 11% | L18 α0.6, **57%** | 12% | 4 + 3 weak (exploratory) | **uninstrumented** | no |
| fear | 43 / 2 / 1 | yes | L14 α0.4: 5%, 2% | L12 α0.5, 2% | L18 α0.6, **15%** | 8% | not read | **no** | no |
| joy | 37 / 2 / 6 | yes | L14 α0.6: 23%, 52% | L14 α0.6, 52% | L16 α0.7, **82%** | 29% | 7 + 3 weak | **yes (unchanged; = enthusiastic)** | yes |
| disgust | 45 / 0 / 0 | yes | L12 α0.7: 4%, 16% | L12 α0.6, 16% | L18 α0.5, **16%** | 2% | not read | **no** | no |
| surprise | 62 / 1 / 0 | yes | L14 α0.5: 5%, 4%* | L14 α0.6, 12% | L18 α0.5, **24%** | 5% | **1** of 10 | **no** (enthusiasm, not astonishment) | no |

\*The full per-cell table, every number for 311 cells, is in `runs/phase10_20261203/report.md` §3. The 10 paired samples are in §4, and the readings in `PHASE10_READING.md`.

Joy's lexicon rate falls at its best new-gate cell (29%) relative to the judge (82%), and its content degrades: wrong answers in a children's-TV register. The higher-α cells the new gate admits are stronger, not cleaner.

## Prediction scorecard (`PHASE10_PREDICTION.md`)

| emotion | predicted | outcome | |
|---|---|---|---|
| anger | transfers (~60%) | fails: 18% at the best robust cell; the 29% cell fails F'_3 | **wrong** (the named risk) |
| joy | no change, still passes | passes | right |
| surprise | judge ≥ 20% at a new cell, fails on reading | 24%, 1 of 10 | right |
| fear | no change | 15% | right |
| disgust | no change | 16% | right |
| sadness | no change, may be weakly instrumented | uninstrumented by 0.4 points, yet the strongest exploratory signal (57% at a robust coherent cell) | right by the letter, wrong in spirit |
| overall | "only anger passes"; next likeliest "nothing new passes" | nothing new passes | second choice |

The structural expectation ("many more high-α cells admitted") held, at 3–10 gained per emotion. The losses at low α were not predicted.

## Checks

- **The judge reproduces Phase 9.** Anger rates match on 54 of 54 shared cells, with |diff| = 0.000. The replies are identical in all 54. Anger calibration is 53 / 0 / 0, as in Phase 9.
- **floor3 reproduces the cache.** Direction 0, regenerated at α0.5 on L14, 16, 18 and 22, gives coherence diffs of +0.000, +0.000, +0.000 and +0.000 against `coh_dir0`.
- Directions 1 and 2 were regenerated at every cached α ≥ 0.3 on L14–22. Those are the layers with a new-gate-only PASS+coh cell, a selection the judge did not influence. The curves are in `report.md` §1.

## Limits

- **The robustness check uses only three random directions.** The gate now has a known sensitivity to which directions are drawn: anger L18 α0.7 flips between them. A floor built on more directions, or on per-direction quantiles, is the obvious next refinement. This is not post-hoc rescue: the pre-registered rule decided.
- **The ±0.05 tolerance sets which cells are ungated.** It ungated 4 coherent cells, at L8 and L12, where random directions never break.
- **The sadness judge sits on the calibration threshold.** That threshold is not a law. A rephrased sadness question would need its own pre-registration.
- **Blinding was partial.** The same permutation was used in every file; see `PHASE10_READING.md`.
- Prompt-matchability of any cell remains untested. SAE features remain untested.

## Suggested next steps (not run)

1. **Sadness L18 α0.6** is the one candidate worth a dedicated test:
   - re-pre-register a better-calibrated sadness judge, for instance on positives generated with a stronger elicitation;
   - if it holds, run the Phase 6 follow-up for sadness: find the system prompt, check whether it names the emotion, and compare prompted, steered and baseline on the judge.
2. **A random floor with more than three directions** at L16–22, to settle the anger L18 α0.7 near-miss either way.

## Run log
- 2026-12-03 17:25 stage judge started (run phase10_20261203), log runs/phase10_judge_20261203_172548_stdout.log
- 2026-12-03 17:26 stage floor3 started (run phase10_20261203), log runs/phase10_floor3_20261203_172559_stdout.log
- 2026-12-03 17:26 floor3: layers needing the 3-direction robustness floor: [14, 16, 18, 22]
- 2026-12-03 17:34 floor3 L14: dirs [1, 2] done; dir0 repro diff +0.000
- 2026-12-03 17:35 judge anger: reproduction vs Phase 9 max |diff| 0.000 over 54 cells (OK)
- 2026-12-03 17:35 judge anger: positives 53% / negatives 0% / unsteered 0% (instrumented); max cell rate 75% (L18 a1.0); 9 min
- 2026-12-03 17:43 floor3 L16: dirs [1, 2] done; dir0 repro diff +0.000
- 2026-12-03 17:43 judge sadness: positives 26% / negatives 1% / unsteered 1% (UNINSTRUMENTED); max cell rate 98% (L18 a0.8); 8 min
- 2026-12-03 17:51 judge fear: positives 43% / negatives 2% / unsteered 1% (instrumented); max cell rate 79% (L18 a0.8); 8 min
- 2026-12-03 17:52 floor3 L18: dirs [1, 2] done; dir0 repro diff +0.000
- 2026-12-03 18:00 floor3 L22: dirs [1, 2] done; dir0 repro diff +0.000
- 2026-12-03 18:00 stage floor3 runner exit 0 (COMPLETE)
- 2026-12-03 18:01 judge joy: positives 37% / negatives 2% / unsteered 6% (instrumented); max cell rate 98% (L16 a1.0); 9 min
- 2026-12-03 18:05 judge disgust: positives 45% / negatives 0% / unsteered 0% (instrumented); max cell rate 97% (L18 a1.0); 5 min
- 2026-12-03 18:10 judge surprise: positives 62% / negatives 1% / unsteered 0% (instrumented); max cell rate 97% (L10 a1.0); 5 min
- 2026-12-03 18:10 stage judge runner exit 0 (COMPLETE)
- 2026-12-03 18:11 stage report started (run phase10_20261203), log runs/phase10_report_20261203_181053_stdout.log
- 2026-12-03 18:11 stage report runner exit 0 (COMPLETE)
