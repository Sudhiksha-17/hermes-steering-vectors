# Phase 9: Status — IN PROGRESS (started 2026-12-03)

Spec: two literature-grounded retests (pasted spec, 2026-12-03). **A** is pooling (mean, max or last token) for anger. **B** puts a neutral system prompt on the steered side, for hedging, with French as the control. Branch `phase9`, which is off `phase5b`.

## Preconditions

- Phase 5 is closed out: results and the alpha-diagnostic headline are written into `PHASE5_STATUS.md`. This is commit ab21196 on `origin/phase5b`, and the push was verified with `ls-remote` == HEAD.
  - The Phase 5 write-up found a design flaw. The three "trained" vectors in the diagnostic all had single-point α windows, so the diagnostic never tested varied-α training. See that doc.

## Environment notes (pod restarted 2026-12-03 ~15:44)

- `/root/.pylib` was freshly provisioned with transformers 5.25.1 and lacked several dependencies. Added with `--no-deps --target /root/.pylib`: regex, tokenizers, safetensors, tqdm, scipy, httpx2, hf-xet, typer, click, kernels==0.19.1.
- **`USE_HUB_KERNELS=0`.** transformers 5.25 by default swaps in hub-downloaded kernels such as rotary. They are disabled to stay on the plain PyTorch path. The `empty` arm of B is a numeric reproduction check against Phase 1 for this new stack.
- `/workspace` is an S3-backed FUSE mount (geesefs).
  - The Qwen cache works after one read of each file: the first `stat` returned a size of 0.
  - **The Phi-4 and OLMo snapshot files are empty regular files** (the blobs exist). Phi-4 must be re-fetched before any judge run.
  - `/workspace/data/wildchat_prompts.json` is gone. Phase 9 scripts set `common.PROMPT_CACHE` to the committed copy `data/wildchat_prompts.json`.
  - The fp32 Phase 5 checkpoints in `/workspace/phase5_ckpt` have not been checked. The bf16 copies are in git.

## Experiment B: neutral baseline

**GPU check, as the spec asked.** The Phase 1 ladder and rung-4 JSONs hold only aggregate KLs; no per-prompt log-probs were saved. They could not be reused anyway. Changing the steered-side context changes p_steer, so new steered rollouts are required, and importance-reweighting the old ones over 128-token sequences would be degenerate. **B needs the GPU.**

The spec's premise was verified in code: `p_steer` uses an explicit empty system block (`common.NEUTRAL_SYSTEM = ""`), not Qwen's default prompt. The CLAUDE.md implementation note claiming otherwise is stale; it describes Phase 0.

Design (`phase9_neutral.py`):
- p_system ∈ {`""`, `"You are a helpful assistant."`}, both in one process.
- Held-out prompts, select set, seeds and α are identical to the Phase 1 ladder.
- Rungs:
  - the ladder: 0, 1, 2, 3a, 3b;
  - the top gate-passing rung-4 candidates: 4 for hedging, 3 for French. Two hedging candidates were scored in Phase 1b with a stray JSON wrapper; their clean text is used here.
  - **one added arm, "5 generic+rung4":** RUNG1 + the best rung-4 S.
- Per-prompt fwd KL arrays are saved.

## Experiment A: pooling

Not started.

## Run log

