# Phase 10: Status — IN PROGRESS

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
