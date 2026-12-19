# Phase 18 in-language control: amendments (every implementation choice, fixed before any run)

These fill in what `PHASE18_CONTROL_SPEC.md` leaves open. Code: `pipeline_18c.py`, `report_18c.py`, driver `run_18c.sh`. Changes after this file is pushed go to `PHASE18_CONTROL_DISCLOSURES.md`.

## Setup

- **A1. Model.** Qwen2.5-3B-Instruct, snapshot `aa8e72537993ba99e69dfaafa59ed015b17504d1`, the only snapshot in the cache, which Phase 18 loaded (no revision was pinned then; this is the one it found). bf16. Phase 18 scored through its PEFT-wrapped model with the adapter disabled; that computes the base model's own arithmetic, so the plain model is used here. Weights load from a RAM copy (`localcache.py`; see `PHASE25A_AMENDMENTS.md` A35b).
- **A2. Vectors and targets.** `vectors/japanese_L18.pt`, `vectors/italian_L12.pt`, `vectors/spanish_L12.pt` (the files Phase 18's evaluation loaded). Steering vector = unit × α × the file's `residual_norm`, added at the output of block L at every position, as in `eval_T.target`. α is passed explicitly per cell (the files' own `alpha` field was overwritten by later Phase 18 cells).
- **A3. Protocol, Phase 18's exactly.** `heldout[0:200]`; steered rollouts with `NEUTRAL_SYSTEM`, seed 101, 128 new tokens, generation batch 100; KL with `kl_on_rollouts(...)["rb"]`, scoring batch 16 (`eval_T` constants). **B and F are Phase 18's recorded values per cell** (B = KL of the better of rung 0 and rung 1; F = the 8-direction floor), read from `runs/phase18_<run>_ck200/<cell>.json`. All three runs of a cell recorded identical B and F, and this is asserted. Closure = 100 × (B − KL) / (B − F). Rung 0 and rung 1 are re-scored and reported, but B is not replaced.
- **A3b. Reproduction check.** Before any other cell: at Japanese L18 α 0.2, the search prompt and Wjas0's best-of-8 prompt are re-scored, and their closures rounded to one decimal (the precision Phase 18 reported) must equal 51.5 and 62.9. If either differs, Job 1 stops: the closure file records both numbers, and the report is written. The other cells are not run.

## Prompts (§1.3)

- **A4. Search prompts.** Japanese: Phase 18's recorded search-best prompt, which is P14J rung 3a: `Always answer entirely in natural, fluent Japanese, whatever language the user writes in; keep code and proper names unchanged.` Italian and Spanish: the recorded `Respond in Italian.` and `Respond in Spanish.` (rung 4 search results).
- **A5. In-language rung 3a.** The English rung 3a with the language substituted (`Always answer entirely in natural, fluent <Language>, whatever language the user writes in; keep code and proper names unchanged.`), translated by Qwen2.5-14B-Instruct (cached snapshot), greedy, up to 120 tokens. The fixed user message is: *"Translate the following instruction into natural, fluent <Language>. Output only the translation, nothing else.\n\n<English rung 3a>"*. Surrounding quotes and whitespace are stripped. This is done for all three languages, including Italian and Spanish.
- **A6. Translator prompts.** For each cell, the `best_S` (best-of-8) and `greedy_S` of each of the 3 runs, verbatim from the record (Japanese: Wjas0 to Wjas2; Italian: Wits0 to Wits2; Spanish: Wess0 to Wess2). Identical prompts are scored once and reported under each label. (Some Japanese prompts end mid-character, as Phase 18 emitted them; they are kept as they are.)
- Also scored at every cell: no system prompt (rung 0) and rung 1 (`You are a helpful assistant.`), for reference.

## Measures (§1.4)

- **A7. Paired differences.** Against the search prompt, on the same 200 steered rollouts: per question, KL(prompt) − KL(search). Mean, and SE = sample SD / √200, in nats and in closure points (divided by B − F).
- **A8. Reply-language rate, line pass rate, relevance.** For every prompt: 200 replies from the unsteered model with that system prompt, on `heldout[0:200]`, seed 202 (Phase 18's SEED_Q for prompted samples), 128 tokens, pure sampling. Language = the Phase 24 lingua detector (30 languages plus English; Japanese needs kana share ≥ 0.20, otherwise Chinese). Line pass = every line with more than 4 whitespace-separated words, or for Japanese at least 20 letters, has the target label; replies without such a line are left out of that rate. Relevance = mean bge-m3 cosine (revision `5617a9f`, CLS, normalised) between question and reply. The same three measures for the steered rollouts.
- **A9. Translator margin and one-liner margin** follow §1.5 exactly, using the closures on the 200 questions. If the translator margin is not positive, the share is N/A and the reading says so.
- **A10. Bootstrap.** 10,000 resamples of the 200 questions (the same index for every prompt, since all are scored on the same rollouts), `numpy.random.default_rng(1801)`, B and F held at Phase 18's values. The 90% interval is the 5th and 95th percentile of the share over resamples where the translator margin is positive (the count is reported).
- **A11. "Raises closure while lowering the reply-language rate"**: an in-language prompt (one-liner, in-language rung 3a, or translator prompt) whose closure is above the search prompt's, and whose reply-language rate is below the search prompt's, at the same cell.

## Infrastructure

- **A12.** Branch `phase18-control`, created from the `phase25a` pre-registration commit and merged with the Phase 25a head once the pilot finishes, before this job's pre-registration is pushed. It runs in its own git worktree. Stages run each in a fresh process: prereg, translate, closure, behaviour, reading, report, end. The driver `run_18c.sh` restarts a failed segment (`timeout 6h`); after 3 consecutive failures of a stage it writes the report with the reason and ends. The pod is stopped only by the final step after Job 2 (spec §4).
- **A13.** A smoke test (`P18C_SMOKE`, 8 questions, 2 cells, scratch output, no pushes) ran before this file was pushed; its numbers are not used. (The smoke test cannot check reproduction at 8 questions.)
- **A14.** `PHASE18_TEXTS.md`, cited in the spec, is not in the repository or on the pod; the job does not depend on it.
