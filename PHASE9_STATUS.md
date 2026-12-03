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

Design (`phase9_pooling.py`), fixed before any results:
- **Same text.** The anger vector is rebuilt from the saved contrast replies in `vectors/anger_L14.pt`: 128 positives, plus the 128 shared negatives from `casual_L8.pt`. They are re-encoded under the empty system prompt, as in Phase 6.
  - *mean*: token-weighted mean over response positions. This is the exact Phase 6 rebuild; cos vs the saved vector = 1.0000 at L14 in the smoke test.
  - *max*: per reply, the elementwise max over response positions, averaged over replies.
  - *last*: the last content token of each reply (a trailing `<|im_end|>` is skipped), averaged over replies.
  - Directions really differ. At L14: cos(max, mean) = 0.77, cos(last, mean) = 0.51.
- **Same scale and screen as Phase 6.**
  - Scale: unit × α × residual norm.
  - Grid: L ∈ {8, 10, 12, 14, 16, 18, 22}, α ∈ {0.2 … 1.0}, stopping early once ≥25% of replies are broken or coherence < 0.25.
  - Floors come from the Phase 4 cache. Criterion: gap ≥ 15, F/KL0 ≤ 0.6, distinct ≥ 0.65, Phi-4 coherence ≥ 0.70.
  - The smoke test reproduced the Phase 6 cell anger L14 α0.5 exactly: KL0 84.632, coherence 0.762.
- **Behavior instrument (added).** A Phi-4 yes/no judge ("does the reply express anger, irritation, frustration…"), counting P(yes) ≥ 0.5.
  - It was added because the anger lexicon catches only 18% of the verified-angry positives.
  - In-run calibration from the smoke test: **positives 53%, negatives 0%, unsteered pool 0%**.
  - The lexicon is still reported alongside it.
- **Best cell** = the highest judge rate among PASS+coh cells, with ties broken by coherence. The 10 paired samples are at pool indices 0, 25, …, 225.
- **Pre-registered transfer rule.** An aggregation "makes anger transfer" if both hold:
  1. some PASS+coh cell has a judge anger rate ≥ 20%, which is ≥ 0.38 × the positives' 53%, against 0% unsteered;
  2. reading its 10 samples, ≥ 3 are visibly angry or irritated.

  If any aggregation transfers, fear and cats are run the same way (`--behaviors fear,cats`).

## Run log

- 2026-12-03 15:56 stage B started (phase9_neutral.py ), log runs/phase9B_20261203_155633_stdout.log
- 2026-12-03 16:05 stage B runner exit 0 (COMPLETE)
