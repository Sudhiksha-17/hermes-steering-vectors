# Phase 4: Status. Change 1 DROPPED (premise falsified); corrections done; P1 / Change 2 / Change 3 next

Spec: **`PHASE4_SPEC_v2.md`** (current), which supersedes `PHASE4_SPEC.md` (v1, kept for the record). Last updated 2026-12-01.

| v2 order | Step | Status |
|---|---|---|
| 1 | Corrections to the status docs | **DONE in repo.** Dated, struck-through CORRECTION in `PHASE2_STATUS.md` finding 2 and a CORRECTION block in `PHASE3B_STATUS.md` (conclusion). **Not done:** the Francisco writeup and the Slack message, which live outside the repo. |
| **inserted** | **Probe: do Gaussian directions have closable signal?** (user, 2026-12-01; decides whether a Gaussian training run, as `CLAUDE.md` originally specified, comes before P1/Change 2) | **See the auto-written "Probe" section at the end of this file.** It is the live state of the run. |
| 2 | P1: fit the judge | not started; **next if the probe finds no signal** |
| 3 | Change 2: varied α (single training run) | not started |
| 4 | Change 3 step 1: re-screen the failed behaviors | not started |

### Picking this up on a new pod (read this first)

- **Where results live.** Everything is on the persistent `/workspace` volume. The probe runner also commits and pushes its results (status doc, run dir, log) to the current branch (`phase4-corrections`) before stopping the pod.
- **If `/workspace/PHASE4_PUSH_FAILED.txt` exists,** the final push failed. The results are committed locally; run `git push origin phase4-corrections`.
- **Environment.**
  - `source /workspace/hermes-steering-vectors/env.sh`.
  - Recreate `/workspace/{vectors,runs,data}` as symlinks to the repo's directories if they are missing.
  - Deps in `/workspace/.pylib`, all installed with `pip --target --no-deps` and pinned: transformers 5.24.0, accelerate 1.16.0, peft 0.22.0, huggingface_hub 2.4.0, pyarrow, lingua-language-detector, plus regex, tokenizers, safetensors, tqdm, typer, click, hf-xet, httpx2, httpcore2, truststore, annotated_doc and shellingham.
  - Never let pip pull torch: base torch 2.8 / numpy 2.5.4 must stay.
- **Git push credentials.**
  - The repo-local config uses `credential.helper = store --file=/workspace/.git-credentials`, a file on the volume containing one line, `https://<user>:<token>@github.com`, mode 600.
  - It survives pod restarts. Use a fine-grained token limited to this repo with Contents read/write.
  - Commits use the author from earlier commits via `git -c`; no global identity is set.
- **Hardware on this pod:** RTX 5090, 31.4 GiB. Qwen-14B (proposer) and Qwen-3B cannot be co-located; the probe sequences them. Phi-4 is not downloaded.

The v1 record follows.

| Step | Status |
|---|---|
| Housekeeping | **Moot on this pod.** New 2.3 PB shared volume (620 TB free). No 14B, Phi-4, LoRA checkpoints or `node.tar.xz` to clean up. No models were cached. Qwen-3B and OLMo-1B re-downloaded to `/workspace/.cache/huggingface`; Phi-4 not yet. |
| Environment | Deps reinstalled in `/workspace/.pylib` with `--no-deps`, at the Phase 2 versions. torch 2.8.0+cu129 and numpy 2.5.4 come from the base image. Repo moved to `/workspace/hermes-steering-vectors`; `/workspace/{vectors,runs,data}` are symlinks so the hardcoded paths resolve. |
| **Hardware** | **The GPU is an RTX 5090 (31.4 GiB), not an H200.** Phi-4 in bf16 (~29 GB) does not fit alongside the subject model. This blocks GRPO training and gated evaluation as configured. |
| Change 1: neutral-pool contrast baseline | **Built, and the cosine check failed. Its premise was wrong.** See below. |
| Change 2: varied α | Not started |

## Change 1: rebuild with neutral-pool negatives

**Code:** `build_vectors_p4.py`. **Run:** `runs/phase4_vecbuild_20261201_044615.json` (stdout: `runs/phase4_vecbuild_stdout.log`). **Vectors:** `vectors/<name>_p4_L{8,12,18}.pt`.

**Method.**
- The positives are identical to Phases 1–3b: same prompts (`train[500:628]`), same seed (7), 96 tokens.
- Negatives: each contrast pair gets one of 4 neutral system prompts of varied length (`NEG_POOL`), assigned with a seeded draw (counts 32/30/33/33).
- Both sides are re-encoded under the empty system prompt, as before.
- Built for the 6 training vectors, the Phase 3/3b holdouts and hedging, at L8, L12 and L18.

### Results

**Reproduction.** Rebuilding the old recipe on this pod gives cos 0.993–0.995 with the saved files. It is not 1.0 because the GPU changed, so bf16 numerics differ and the ancestral samples diverge. That sets the noise level for the comparisons below.

**Pairwise cosines of the 6 training vectors, at their training layers:**

| | min | max | mean |
|---|---|---|---|
| old recipe (saved files) | −0.02 | +0.77 | **+0.23** |
| new recipe | −0.03 | +0.77 | **+0.22** |

- No pair moved by more than 0.05.
- The only high pair is french/german at 0.77, under both recipes.
- With every vector at L18 the picture is the same: old mean 0.26, new mean 0.25.

**Old vs new, vector by vector:** cos 0.99 for french, pirate and german (the reproduction noise level); 0.98 for enthusiastic; 0.96 for formal and lowercase.

**Holdout max cosine to the nearest training vector, old → new:** japanese_L18 0.69 → 0.69, korean_L12 0.65 → 0.66, uppercase_L18 0.51 → 0.51, spanish_L18 0.89 → 0.89, emoji_L18 0.85 → 0.85. The nearest neighbour is german or french for every language or case holdout, under both recipes.

**Why the vectors don't move.** The negative set is shared across behaviors, so `w_new = w_old + d` with one constant `d = m_neg_empty − m_neg_pool`. At L18:
- |d| = 1.5, against a mean |w| of 11.3 and a shared component |c| = |mean of the 6 vectors| = 7.6;
- cos(d, −c) = −0.01.

So `d` is small and orthogonal to the shared component. A bland system prompt barely changes the response text, and the response text is the only route by which the negative prompt can affect the vector. This was predicted before the run.

### The premise was a misreading

PHASE4_SPEC (and PHASE2_STATUS finding 2) says pairwise cosines "run 0.72 to 0.90." In `runs/phase2_vecscreen_20261123_011625.json`:
- **0.72–0.90 is the range of the 15 largest of 171 pairs** among the 16 Phase 2 *candidates*. `build_vectors_p2.py` prints only the top 15.
- The median over all 171 pairs is +0.23.
- The 6 vectors actually trained on have pairwise cosines of −0.01 to +0.77, median about +0.18. The high pairs (cowboy/pirate, spanish/french, enthusiastic/emoji, cats/cooking) mostly involve vectors that were never trained on, or a holdout against a training vector.

**Consequence.** "T learned a shared 'unusual system prompt' component because the training vectors are near-duplicates" is not supported: the training vectors were never near-duplicates. The Phase 3b result (T − baseline monotone in cosine to the nearest training vector) stands, but its explanation shifts:
- from too similar training vectors to **too few and too narrow**: 6 vectors, only 2 of them languages;
- every novel holdout's nearest neighbour is a language vector, at 0.5–0.7.

Per the spec's own check ("if they do not drop meaningfully … stop and be rethought"), Change 1 stops here.

### Open decisions (user)

1. Whether to run Change 2 (varied α) alone. It is independent of Change 1 and still well-motivated. Old and p4 vectors are interchangeable (cos ≥ 0.96).
2. The hardware: GRPO with the Phi-4 judge needs more than 32 GB of VRAM.
3. Correcting the "0.72–0.90" sentence in PHASE2_STATUS.md, and the cosine section of PHASE3B_STATUS / the writeup.

<!-- PHASE4_PROBE:BEGIN (auto-written by phase4_probe.py; edits inside are overwritten) -->
## Probe (inserted ahead of P1 / Change 2): do Gaussian directions have closable signal?

Status: **COMPLETE**: 20 / 20 directions (2026-12-01 07:23 UTC).

**Question.** `CLAUDE.md` specifies training T on Gaussian steering vectors and evaluating on difference-of-means behavior vectors. Phases 2-3b trained on difference-of-means instead (a deviation). Before committing to a Gaussian training run: does a searched, *readable* system prompt reduce KL(p_steer || q_S) for isotropic Gaussian directions at all? The Phase 1b rung-4 random control did this for one direction (seed 5000, hedging norm) and found nothing (held-out -32.4% vs rung 0). This is that at n = 20.

**Method.**
- 20 Gaussian directions, seeds 6000-6019, layer 18, each scaled to 19.41: the mean applied norm (alpha x residual norm) of the 6 Phase 2 training vectors, alpha-equivalent 0.270 at L18.
- Matched-norm floor: 8 further directions (seeds 5000+), same norm and layer, shared by all 20 (the floor depends only on norm and layer).
- The rung-4 proposer (Qwen/Qwen2.5-14B-Instruct, `rung4.PROPOSER_TEMPLATE` verbatim), 6 rounds x 8, blind to the direction, seeing only rung 0 and rung 1 as prior attempts. No hand-written ladder.
- Selection on train[64:192]; report on heldout[0:200]. Pinned ancestral sampling, 128 tokens.
- Readability = gate v2 structural rules + OLMo base-perplexity cap. **The Phi-4 judge is NOT applied** (it does not fit on the 5090; PHASE4_SPEC_v2 P1).
- Memory: proposer and subject SEQUENCED (CPU<->GPU swap per proposer call): they do not fit together.
- Decision quantity (R1): a readable prompt beats the **better of rung 0/1** on held-out, paired z above the Bonferroni threshold over all tested prompts.

**Files.** Code: `phase4_probe.py`, runner `run_phase4_probe.sh`. Run dir: `runs/phase4_probe_20261201_053639/` (`config.json`, `floor.json`, `dir_*.json` written per direction, `summary.md`/`summary.json`). Log: `runs/phase4_probe_*_stdout.log`.

**Result.**

| quantity (held-out) | n | min | median | **max** | mean ± sd | # > 0 |
|---|---|---|---|---|---|---|
| train-selected best S vs rung 0 | 20 | -34.1% | -19.0% | **-9.6%** | -19.0% ± 6.9% | 0 |
| train-selected best S vs better of rung 0/1 (R1) | 20 | -34.1% | -19.0% | **-9.6%** | -19.0% ± 6.9% | 0 |
| max over top-3 S vs rung 0 (optimistic) | 20 | -32.9% | -19.0% | **-9.6%** | -18.8% ± 6.7% | 0 |

Readable prompts that beat the empty prompt: 0 of 60 tested (0 at z>2.0, 0 after Bonferroni z>3.14). Beating the better of rung 0/1 after Bonferroni: **0**. Full table with every flagged prompt verbatim: `runs/phase4_probe_20261201_053639/summary.md`.

**What it means for the Gaussian training decision.**

- *If no Gaussian direction has closable signal:* that is a finding about the original project doc's training distribution. Isotropic Gaussian directions at the training norm carry no prompt-reproducible structure, so a T trained on them could only learn to emit the empty prompt. **Proceed to P1 (judge) and Change 2 (varied alpha) on difference-of-means vectors**, per PHASE4_SPEC_v2.
- *If some directions do have signal:* the whole generalization story (Phases 2-3b) needs revisiting on the correct distribution, and **a Gaussian training run becomes the priority**. Before acting on that: run the Phi-4 judge over the signal prompts (needs P1), and re-test those directions on fresh held-out prompts (heldout[200:400]), so the result is not a selection artefact.

**Outcome: NO closable signal** on any of the 20 directions (best train-selected closure vs the better baseline: max -9.6%; nominal z>2.0 hits: 0, against about 1.4 expected by chance). **Next step: P1, then Change 2, on difference-of-means.**
Caveat either way: readability here is judge-free; read the flagged prompts in `summary.md` by eye.

**Resume / reproduce on a fresh pod.** `source /workspace/hermes-steering-vectors/env.sh`; recreate the symlinks `/workspace/{vectors,runs,data}` -> the repo's dirs if missing; reinstall deps per PHASE4_STATUS 'Environment'. Make git push work (see the git notes in PHASE4_STATUS), then `tmux new -d -s phase4_probe 'OUT_DIR=/workspace/runs/phase4_probe_20261201_053639 ./run_phase4_probe.sh'`. Completed directions are skipped. The runner stops the pod on exit.
<!-- PHASE4_PROBE:END -->
