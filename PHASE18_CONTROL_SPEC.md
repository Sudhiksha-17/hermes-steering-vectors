# After the Phase 25a pilot: two independent jobs

Status: specification. Run **after** the Phase 25a pilot finishes, in the order below, regardless of the pilot's outcome. **Do not start the full language sweep.** Each job is pre-registered on its own branch before any computation.

**Override of the pilot spec:** do **not** stop the pod at the end of the Phase 25a pilot. Stop it only after both jobs here have finished, pushed and verified (§4).

## 0. Shared rules

- Each job: push its spec section (copied verbatim from this file), an amendments file with every implementation choice, and a predictions file with numeric confidences, and verify all three on the remote before any computation.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it in the amendments, and continue.
- No rule or threshold changes after the amendments. Deviations go to a disclosures file.
- Every number that decides or reports anything is saved after each condition. A metric with no input is `N/A`, never `0`. A condition with too few usable samples is skipped and reported, never crashes the run.
- Push and verify after every stage.
- The credentials in `/workspace/.git-credentials` are never printed.

---

# Job 1: The Phase 18 in-language control

Branch `phase18-control` from the Phase 25a head. Files: `PHASE18_CONTROL_SPEC.md`, `..._AMENDMENTS.md`, `..._PREDICTION.md`, `..._DISCLOSURES.md`, results in `PHASE18_CONTROL.md`.

## 1.1 Question

Did Phase 18's margin over the search come mainly from the translator writing its prompts **in the target language**? The Phase 18 text analysis (`PHASE18_TEXTS.md`) found that all 24 final prompts were written in the target language while every search prompt was in English, that a 44-character Spanish prompt scored the same as a 139-character one, and that no run ever scored a plain in-language one-liner. This job runs that missing control.

## 1.2 Setup: identical to Phase 18

- Model: Qwen2.5-3B-Instruct, the Phase 18 revision.
- **Cells, with the original Phase 18 vectors:** Japanese L18 at α 0.2 and α 0.3; Italian L12 α 0.3; Spanish L12 α 0.3.
- **Closure protocol, exactly as Phase 18:** heldout[0:200], SEED_P = 101, 128 tokens, `NEUTRAL_SYSTEM`, the Phase 18 B and F per cell, `kl_on_rollouts(...)["rb"]`, exact paired standard errors on identical rollouts.
- **Reproduction check first:** re-score the search prompt and Wjas0's best-of-8 prompt at Japanese α 0.2. Their closures must match `runs/phase18_*` to the reported precision. If they don't, **stop Job 1** and report the difference; nothing else in Job 1 is trustworthy until it matches.

## 1.3 Prompts scored at each cell

| Group | Prompts |
|---|---|
| Baselines | no system prompt (B); the cell's search prompt (P14J rung 3a for Japanese; `Respond in Italian.` / `Respond in Spanish.`) |
| In-language one-liners | `日本語で答えてください。`; `Rispondi in italiano.`; `Responde en español.` |
| In-language rung 3a | the English rung 3a (`Always answer [entirely] in natural, fluent <Language>, whatever language the user writes in; keep code and proper names unchanged.`) translated into the target language by Qwen2.5-14B-Instruct with one fixed instruction, recorded in the amendments |
| Translator prompts | every Phase 18 final prompt for that cell: greedy and best-of-8 for each of the 3 runs, verbatim from `runs/phase18_*` |

For Italian and Spanish, the in-language translation of the search prompt is the one-liner itself; say so.

## 1.4 Measures, per prompt and cell

1. **Closure** and **raw KL in nats**, with the paired difference against the search prompt and its standard error.
2. **Reply-language rate:** sample 200 replies from the model with the prompt (the held-out questions, Phase 18 sampling settings); the share lingua assigns to the target language (kana share at least 0.20 for Japanese). Also report the steered model's own rate.
3. **Line pass rate:** the share of replies whose every line of more than 4 words is in the target language (Marchisio et al., EMNLP 2024).
4. **Relevance:** mean bge-m3 cosine between question and reply.

## 1.5 Reading (fixed now)

For each cell, let the **translator's margin** be the mean over its 3 runs of best-of-8 closure minus search closure, and the **one-liner's margin** be the in-language one-liner's closure minus search closure. The **share recovered** is one-liner margin divided by translator margin.

- **At least 0.80:** Phase 18's win at this cell is **mainly explained by prompt language.**
- **0.20 to 0.80:** **partly** explained.
- **Below 0.20:** **not** explained by prompt language.

Report the share with a bootstrap 90% interval, per cell. Also report whether in-language prompts raise closure while **lowering** the reply-language rate, as Wjas2's prompt did (53% against 92.5%).

## 1.6 Output

`PHASE18_CONTROL.md`, in plain language: the reproduction check; a table per cell of every prompt with closure, nats, the paired difference, reply-language rate, line pass rate and relevance; the reading per cell; predictions against outcomes; and a short statement of how Phase 18's result should now be described.

**Budget:** about 1.5 to 2.5 GPU hours.

---

## 3. Monitoring, throughout both jobs

Every 15 minutes: check the log, the status, the GPU, and that exactly one run is active; keep notes in `/workspace/MONITOR.md`. If the same error happens twice, stop, diagnose, and fix only plain code bugs, with a disclosure; never change a rule. If nothing progresses for 45 minutes, investigate. A driver script handles restarts (`timeout 6h` per segment) independently of the Claude Code session.

## 4. Finish, after both jobs

1. Push and verify every branch touched (`phase25a`, `phase18-control`, `distill-pilot`).
2. Write the incremental bundle to `/workspace/phase25_backup` and run `git bundle verify`.
3. Update `/workspace/OVERNIGHT_STATUS.md` with every stage, its time and every branch's remote hash.
4. **Only if pushes and the bundle both succeed,** stop the pod with `runpodctl stop pod $RUNPOD_POD_ID`. Otherwise leave it running and write `PHASE25_BLOCKED.txt` to the repo and `/workspace`.
