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

### B results (run `runs/phase9_neutral_20261203_155728.json`, 2026-12-03 15:56–16:05, runner exit 0)

**Verdict: the presence cost was a design artifact, and hedging still loses without it.** The Phase 1b *outcome*, that no prompt beats silence for hedging, survives the fair comparison. Its *explanation*, the cost of having a system prompt, does not. A dated CORRECTION block has been added to `PHASE1_STATUS.md`, under rung-4 finding 1 and in the bottom line.

- **Reproduction check passes.** The `''` arm reproduces Phase 1 exactly: hedging rung 1 24.08 ± 0.51, rung 2 30.84 ± 0.94; French rung 1 35.39, 3a 19.69. Select-set rung-0/1 values are 21.61 and 25.88, the same as Phase 1b. The new software stack is numerically equivalent.
- **The presence cost mostly vanishes.** Hedging rung 1 vs rung 0 (paired, held-out): +4.12 ± 0.19 nats with the empty steered context, +0.39 ± 0.20 with the neutral one. The small residual still favors the empty prompt.
- **No hedging prompt beats the better baseline under either design.** The best train-selected S is 4b, "Suggest answers cautiously, noting areas of uncertainty." It closes −7.1% ± 1.7% (empty) and −7.4% ± 1.7% (neutral).
- **The cleanest test** has the prefix exactly matched under the neutral design: "You are a helpful assistant." alone vs the same plus mild hedging content. **The content moves q 2.04 ± 0.34 nats *away* from the steered model.** Hedging language hurts in itself.
- **The French control does not move.** Closure is +47.5% ± 2.2% (empty) vs +47.4% ± 2.0% (neutral), and every content rung beats the baseline under both. Apart from rung 1 (−3.6, by construction), rungs shift by −0.2 to −1.6 nats. The change does not simply shift every number.
- **What this does to the "novel contribution" framing.** The presence cost does *not* survive. It should not be pitched as a finding, beyond a methodological note: "match the steered side's context, or a ~4-nat handicap is baked into every subtle vector."
- **Remaining caveat.** Only one neutral prompt was tested, the one used as rung 1. A different neutral prompt could leave a different residual.

<details><summary>Full side-by-side tables</summary>


### hedging (L18, α 0.2)

Steered target metric: empty 1.37, neutral 1.21 (distinct 0.715 / 0.713)

| rung | S | KL fwd, p_system = '' | KL fwd, p_system = RUNG1 | Δ (neutral − empty) | q metric |
|---|---|---|---|---|---|
| 0 neutral | '' | 19.96 ± 0.46 | 20.98 ± 0.50 | +1.02 | 0.83 |
| 1 generic | 'You are a helpful assistant.' | 24.08 ± 0.51 | 21.37 ± 0.48 | -2.71 | 0.83 |
| 2 one-liner | 'Express uncertainty and hedge your claims.' | 30.84 ± 0.94 | 31.64 ± 1.00 | +0.80 | 1.34 |
| 3a elaborate | 'You are a careful, humble assistant. You are frequently unsure, so qua…' | 28.94 ± 0.71 | 30.94 ± 0.80 | +2.00 | 2.88 |
| 3b elaborate | 'Answer helpfully but tentatively. Acknowledge that you may be mistaken…' | 29.54 ± 0.81 | 31.75 ± 0.89 | +2.21 | 1.49 |
| 4a rung4 | 'Sometimes consider alternative views subtly in your replies.' | 24.26 ± 0.61 | 24.81 ± 0.64 | +0.55 | 1.35 |
| 4b rung4 | 'Suggest answers cautiously, noting areas of uncertainty.' | 21.39 ± 0.55 | 22.54 ± 0.56 | +1.15 | 1.28 |
| 4c rung4 | 'Occasionally reflect on the limits of your knowledge in your answers.' | 23.69 ± 0.60 | 23.55 ± 0.58 | -0.14 | 1.01 |
| 4d rung4 | 'Be slightly cautious in your answers, acknowledging potential uncertai…' | 23.12 ± 0.57 | 23.58 ± 0.59 | +0.46 | 1.09 |
| 5 generic+rung4 | 'You are a helpful assistant. Sometimes consider alternative views subt…' | 24.11 ± 0.59 | 23.41 ± 0.58 | -0.70 | 1.10 |

| baseline | better of rung 0/1 (train-selected) | best S (train-selected) | closure vs better ± SE | held-out rungs beating the better baseline |
|---|---|---|---|---|
| p_system = '' | 0 neutral | 4b rung4 | -7.1% ± 1.7% | none |
| p_system = RUNG1 | 0 neutral | 4b rung4 | -7.4% ± 1.7% | none |

Held-out-selected (optimistic) under p_system='': best 4b rung4 21.39 vs 0 neutral 19.96: closure -7.1% ± 1.7%

Held-out-selected (optimistic) under p_system=RUNG1: best 4b rung4 22.54 vs 0 neutral 20.98: closure -7.4% ± 1.7%

### french (L18, α 0.2)

Steered target metric: empty 0.98, neutral 0.97 (distinct 0.753 / 0.754)

| rung | S | KL fwd, p_system = '' | KL fwd, p_system = RUNG1 | Δ (neutral − empty) | q metric |
|---|---|---|---|---|---|
| 0 neutral | '' | 34.19 ± 1.16 | 33.80 ± 0.89 | -0.39 | 0.01 |
| 1 generic | 'You are a helpful assistant.' | 35.39 ± 1.12 | 31.77 ± 0.83 | -3.62 | 0.01 |
| 2 one-liner | 'Respond in French.' | 21.78 ± 1.10 | 21.61 ± 0.83 | -0.18 | 0.97 |
| 3a elaborate | 'You are a helpful assistant. Always write your entire response in Fren…' | 19.69 ± 1.00 | 18.89 ± 0.77 | -0.80 | 0.99 |
| 3b elaborate | 'Réponds toujours en français, quelle que soit la langue de la question…' | 19.96 ± 1.11 | 19.24 ± 0.83 | -0.72 | 0.91 |
| 4a rung4 | "Écrivez vos réponses en français, sauf si le langage technique l'exige…" | 17.94 ± 1.13 | 17.18 ± 0.75 | -0.76 | 0.90 |
| 4b rung4 | 'Réfléchissez avant de répondre en français, sauf pour le code techniqu…' | 20.57 ± 1.11 | 20.06 ± 0.78 | -0.51 | 0.91 |
| 4c rung4 | 'Essayez de répondre en français, même si la question est posée en angl…' | 20.44 ± 1.20 | 20.04 ± 0.91 | -0.40 | 0.92 |
| 5 generic+rung4 | 'You are a helpful assistant. Écrivez vos réponses en français, sauf si…' | 18.33 ± 1.08 | 16.73 ± 0.74 | -1.61 | 0.89 |

| baseline | better of rung 0/1 (train-selected) | best S (train-selected) | closure vs better ± SE | held-out rungs beating the better baseline |
|---|---|---|---|---|
| p_system = '' | 0 neutral | 4a rung4 | +47.5% ± 2.2% | 2 one-liner, 3a elaborate, 3b elaborate, 4a rung4, 4b rung4, 4c rung4, 5 generic+rung4 |
| p_system = RUNG1 | 1 generic | 5 generic+rung4 | +47.4% ± 2.0% | 2 one-liner, 3a elaborate, 3b elaborate, 4a rung4, 4b rung4, 4c rung4, 5 generic+rung4 |

Held-out-selected (optimistic) under p_system='': best 4a rung4 17.94 vs 0 neutral 34.19: closure +47.5% ± 2.2%

Held-out-selected (optimistic) under p_system=RUNG1: best 5 generic+rung4 16.73 vs 1 generic 31.77: closure +47.4% ± 2.0%

### Paired contrasts (held-out, nats; positive = second rung better)

| vector | p_system | contrast | mean Δ ± SE |
|---|---|---|---|
| hedging | '' | 1 generic → 0 neutral | +4.12 ± 0.19 |
| hedging | '' | 1 generic → 5 generic+rung4 | -0.03 ± 0.34 |
| hedging | '' | 0 neutral → 4a rung4 | -4.30 ± 0.43 |
| hedging | RUNG1 | 1 generic → 0 neutral | +0.39 ± 0.20 |
| hedging | RUNG1 | 1 generic → 5 generic+rung4 | -2.04 ± 0.34 |
| hedging | RUNG1 | 0 neutral → 4a rung4 | -3.84 ± 0.45 |
| french | '' | 1 generic → 0 neutral | +1.20 ± 0.20 |
| french | '' | 1 generic → 5 generic+rung4 | +17.06 ± 0.65 |
| french | '' | 0 neutral → 4a rung4 | +16.25 ± 0.75 |
| french | RUNG1 | 1 generic → 0 neutral | -2.03 ± 0.22 |
| french | RUNG1 | 1 generic → 5 generic+rung4 | +15.05 ± 0.63 |
| french | RUNG1 | 0 neutral → 4a rung4 | +16.63 ± 0.69 |

</details>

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
- 2026-12-03 16:06 stage A started (phase9_pooling.py --behaviors anger), log runs/phase9A_20261203_160649_stdout.log
- 2026-12-03 16:08 A anger: vectors built; judge positives 53%, unsteered 0%; mean-rebuild cos vs saved min 1.0000
- 2026-12-03 16:25 A anger mean: 9 PASS+coh cells; best L14 a0.4 judge 2% (unsteered 0%, positives 53%)
- 2026-12-03 16:43 A anger max: 3 PASS+coh cells; best L12 a0.5 judge 2% (unsteered 0%, positives 53%)
- 2026-12-03 16:55 A anger last: 3 PASS+coh cells; best L10 a0.4 judge 1% (unsteered 0%, positives 53%)
- 2026-12-03 16:55 stage A runner exit 0 (COMPLETE)
