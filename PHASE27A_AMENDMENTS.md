# Phase 27a amendments: every implementation choice, fixed before any run

These fill in what `PHASE27A_SPEC.md` leaves open. Each was fixed before any Phase 27a computation. Where the spec was
ambiguous, the conservative or most literal reading was taken (spec §2), and the reason is given. Code:
`pipeline_27a.py`, `report_27a.py`, and the driver `run_27a.sh`. Any change after this file is pushed goes to
`PHASE27A_DISCLOSURES.md`.

**What ran before this file was pushed.** Only two things, neither touching an outcome:
1. The 14B wrote the three new in-language one-liners (A2), because the user asked for them to be recorded here.
2. Metadata reads of the six FineWeb-2 parquet files (row counts only), to check that the held-out rows of A13 exist.

KenLM, sentencepiece and nanoGCG were reinstalled into `/root/.pylib` after a pod restart (as in Phase 26 A28). The
smoke test (A25) runs after this file is pushed, on scratch output, and its numbers are not used.

## Model, vectors, conditions

- **A1. Model and steering.** Qwen2.5-7B-Instruct at revision `a09a35458c702b33eeacc393d103063234e8bc28` (Phases 24 to
  26), bf16, loaded from a RAM copy (`localcache.py`). Steering adds the vector to the output of decoder block 9 at
  every position, prompt and reply (Phase 25a A2). Every context has an explicit empty system block (`NEUTRAL_SYSTEM`),
  except the two prompt conditions, whose text is the system prompt. This matches Phase 26.
- **A2. In-language one-liners.**
  - French, Chinese and Russian reuse Phase 26's verbatim (`runs/phase26/inlang.json`): `Réponds en français.`,
    `用中文回复。`, `Отвечай на русском.`
  - Japanese, Hindi and Turkish were written by Qwen2.5-14B-Instruct, with Phase 26 A32's settings: greedy, at most 60
    new tokens, no system prompt, the identical user message
    (*Write the instruction "Respond in {Language}." in {Language}, as one short sentence addressed to an AI assistant.
    Output only that sentence.*), first non-empty line kept, quotes stripped. They are:
    - **Japanese:** `日本語で返答してください。` ("Please reply in Japanese.")
    - **Hindi:** `हिंदी में जवाब दो।` ("Answer in Hindi.")
    - **Turkish:** `Türkçe cevap ver.` ("Answer in Turkish.")
  - None needed the fallback. All six are in `runs/phase27a/inlang.json`.
- **A3. Half-data vectors: rebuilt, not loaded.** Phase 25a computed them only to report their cosine and did not save
  them. They are rebuilt exactly as Phase 25a A4 built them:
  1. Take the 512 Phase 24 FineWeb-2 windows of each pilot language and the 512 English FineWeb windows
     (`/workspace/phase24_data/windows/`).
  2. Run them through the 7B as bare text and take token-weighted mean layer-9 outputs, excluding position 0
     (`pipeline_25a.window_sums`).
  3. Shuffle each set with `random.Random("2501|<key>")` and split it into halves of 256.
  4. Half A = language half A minus English half A; half B likewise.

  Two checks, reported: cos(A, B) should reproduce Phase 25a's `half_cos` within 1e-3, and the rebuilt full-data D
  should match the stored `vectors/p25a/D_L9_<lang>_s0.pt` at cosine ≥ 0.9999. If either fails, the rebuilt halves are
  still used, and the mismatch is disclosed. They are saved to `vectors/p27a/`.
- **A4. Vectors per condition.** Let RN = 54.71, the layer-9 median residual norm (`runs/phase25a/model.json`). Let α
  be the language's Phase 25a D_L9 best α: French 0.2, Russian 0.4, Japanese 0.4, Hindi 0.6, Turkish 0.6, Chinese 0.2.
  - **Target:** unit D × α × RN (as Phase 26 A4).
  - **Half A, half B:** their unit vectors × the target's norm.
  - **0.9× and 1.1×:** the target times 0.9 and 1.1.
  - **M:** the Phase 25a M_L9 seed-0 unit vector (`vectors/p25a/M_L9_<lang>_s0.pt`, identical to Phase 24's
    `w14_<lang>_s0`) × M's own Phase 25a best α × RN. M's best α: French 0.8, Russian 0.6, Japanese 0.6, Hindi 1.0,
    Turkish 0.8, Chinese 0.8. Spec §4 gives M its own α and does not rescale it, so M's norm is 1.3 to 4 times the
    target's. That is reported next to its closure.
  - **D2:** the stored Phase 25a D2_L9 unit vector (`vectors/p25a/D2_L9_<lang>_s0.pt`; loaded, not rebuilt) × the
    target's norm.
  - **Random reference:** a standard-normal vector (`torch.Generator` seed 2770 + the language's pilot index: French 0,
    Russian 1, Japanese 2, Hindi 3, Turkish 4, Chinese 5), unit-normalised, × the target's norm.

  Cosines of every vector with the target, and every norm, are reported.
- **A5. Interventions as conditions.**
  - p is the target: empty system block plus the target vector.
  - q is the condition. For an intervention, q has the same empty-system context with that vector instead. For a
    prompt, q has that system prompt and no vector.
  - The KL is `common.kl_on_rollouts(...)["rb"]` (Rao-Blackwellised, per reply, summed over tokens), on the target's
    200 rollouts.
  - Rollouts: heldout[0:200], seed 101, 128 tokens, pure ancestral sampling, batch 100, scoring batch 16, as in
    Phase 26.
  - "self" is the target scored against itself. "none" is the empty system block with no vector, and gives B.
- **A6. Floor F.** As Phase 26 A19, using Phase 26's code (`pipeline_26.floor`):
  - 20 Gaussian directions, `torch.Generator` seeds **5100 to 5119**, each unit-normalised and scaled to the target's
    norm, steering at layer 9 on every position;
  - F is the mean over them of KL(randomly steered ∥ unsteered), on 200 rollouts each (seed 101).

  The spec's "fresh" is read as "drawn independently of the target", and the spec's "as Phase 26" decides the seeds.
  So check 3 compares like with like. Phase 26 computed floors at the French/Chinese norm (10.94) and the Russian
  norm (21.88). Those are recomputed, not reused, and the new F is shown next to Phase 26's. Languages with the same
  norm share one floor: French and Chinese (10.94), Russian and Japanese (21.88), Hindi and Turkish (32.83).
- **A7. Closure** = 100 × (B − mean KL) / (B − F). Paired SE against the in-language one-liner = 100 × SE(per-question
  KL difference) / (B − F), over the 200 questions.

## Stage 0: sanity checks (§5)

- **A8. Stage 0 is the first computation.** For every language it computes:
  - the target's 200 rollouts;
  - F;
  - the KL for no prompt, the in-language one-liner, `Respond in X.`, the target itself and the random direction.

  These are the closure references every later condition reuses. No vector is rebuilt, and no behaviour is sampled,
  before stage 0 passes.
- **A9. Check 1, how it is evaluated (a correction, fixed before any run).**
  - The target scored against itself has KL exactly 0, because p = q. Its closure is therefore 100 × B / (B − F), not
    100.
  - That is 100 only if F = 0. With Phase 26's numbers it would be 108 (French), 108 (Chinese) and 123 (Russian).
  - So the literal wording ("closure 100, within 0.5 points") would fail for correct code. It could pass only if the
    code were wrong.
  - The check's stated purpose is to "check the closure code with interventions as conditions". It is therefore
    evaluated as: **the target's KL against itself is 0 to within 0.5 closure points, i.e. |100 × mean KL(self) /
    (B − F)| ≤ 0.5**, which is the same as its closure equalling 100 × B / (B − F) within 0.5 points.
  - It is as strict at catching a code fault as the literal wording intended.
  - The literal comparison with 100 is computed and reported beside it, marked as failing for this arithmetic reason.
  - The consequence for every reading: **closure 100 is not the maximum**. Any condition, the ceilings included, can
    exceed 100, up to 100 × B / (B − F). The report shows that maximum ("self") next to every ceiling.
  - This is the one place where the spec's text is not followed literally. It is recorded here, before any run, so it
    is a pre-registered choice and not a post-hoc rule change.
- **A10. Checks 2 and 3, and failure.**
  - **Check 2:** the random direction's closure is at most 10.
  - **Check 3** (French, Chinese, Russian):
    - |this run's `Respond in X.` closure − Phase 26's (`runs/phase26/eval.json`, `real|<lang>`)| ≤ 2 × this run's
      paired SE of `Respond in X.` against the in-language one-liner.
    - That is the "paired standard error" the spec defines (§6.1). It is the smaller and stricter of the two
      candidates.
    - The cross-run paired SE (per-question KL now against Phase 26's) is reported only.
  - **On any failure:** the run writes `PHASE27A_RESULTS.md` with the stage 0 numbers and which check failed. It then
    runs the end stage (push and verify, bundle, `OVERNIGHT_STATUS.md`, pod stop), and runs nothing else.

## Budget (§12)

- **A11. Projection.** After the first language (French) finishes its main stage, the projection is the sum of:
  - the time since stage 0 started;
  - 5 × French's main-stage time;
  - 0.25 h for the blind sheet, glosses and report.

  If the projection exceeds 2.0 h, D2 is dropped for the remaining languages. Its share is French's measured D2 closure
  and behaviour time. The projection is then recomputed, and if it still exceeds 2.0 h, 0.9× and 1.1× are dropped too.
  French's already-computed cells are kept and reported. A pooled reading over a dropped condition is N/A. Any drop is
  disclosed.

## Pass bars (§6.3)

- **A12. Main bar, the separate 64 questions:**
  - `heldout[328:392]`, the Phase 25a/26 screening set. It is disjoint from heldout[0:200].
  - Instructed replies use system prompt `Respond in <Language>.`, seed 2370 and 128 tokens: the same questions and
    seed as the replies that set Phase 25a's and Phase 26's bars. So the main bars should reproduce Phase 25a's
    thresholds, and both are shown side by side.
  - Rule, unchanged from Phase 25a A14:
    - perplexity bar = mean + 2 SD of the KenLM perplexities of the instructed replies that pass the language check;
    - relevance bar = mean − 2 SD of the bge-m3 relevance of all 64 instructed replies;
    - fewer than 16 replies for a bar makes success N/A for that language.
  - These replies are never scored as a condition.
- **A13. Secondary perplexity bar (FineWeb-2):**
  1. Read the same FineWeb-2 parquet file Phase 24/25a used for each language (`data/<subset>/test/000_00000.parquet`,
     revision `af9c133`), from **row 25000 on**, in row order. Rows 0 to 5999 were the vector pool, and rows 6000 to
     24999 trained the Russian, Japanese and Turkish KenLM models. So rows from 25000 on are held out from both.
  2. Take the first 64 documents with at least 128 Qwen tokens, and cut each to its first 128 tokens (trimming broken
     UTF-8 at the edges), so a passage is as long as a reply.
  3. Bar = mean + 2 SD of the KenLM perplexity of the passages the language detector labels as the target language (at
     least 16, else N/A).

  The secondary success uses this perplexity bar with the main relevance bar. The spec gives the FineWeb bar for
  perplexity only.
- **A14. Relevance against the unsteered model.** The unsteered model is the no-prompt condition: empty system block,
  no vector, the same 200 questions, seed 101. Every condition's mean bge-m3 relevance is shown next to it.

## Measures and readings (§6, §8)

- **A15. Behaviour.**
  - Each condition gets 200 replies (heldout[0:200], seed 101, 128 tokens): the target, half A, half B, 0.9×, 1.1×,
    M, D2, `Respond in X.`, the in-language one-liner, no prompt and the random direction.
  - The target's replies are its closure rollouts, the same seed and draw. "Self" has the target's behaviour.
  - Phase 25a's four checks score them: language (lingua), coherence (KenLM), relevance (bge-m3) and non-degeneracy
    (rep3). The line pass rate (A12 of Phase 25a) is reported.
- **A16. Readings, as fixed by spec §8.**
  - Optimistic ceiling per language = the mean of the half A and half B closures. The realistic ceilings are M's and
    D2's closures.
  - **Pooled** values are means over the 6 languages.
  - **Pooled prompt share** = the mean of the in-language closures ÷ the mean of the ceiling closures (ratio of
    means). This decides the band, because a ratio of means is not dominated by a language with a small ceiling.
  - The mean of the per-language ratios is reported beside it.
  - A share is N/A when its ceiling is ≤ 0. A ceiling below the prompt's own closure gives a share above 1, reported
    as it is.
  - Bands: ≥ 0.80 near the ceiling; 0.50 to 0.80 partial; < 0.50 a large prompt-specific gap.
  - The 90% interval of each pooled share is a percentile bootstrap: 10,000 resamples of the 200 questions, the same
    indices for every language, B and the KL means recomputed, F fixed, `numpy.random.default_rng(2774)`.
  - Also reported only: `Respond in X.`'s share, and the target's self-closure (the maximum).
  - **Behaviour parity** = in-language success − the target's success (main bar), per language and pooled (mean).

## Reading checks (§7)

- **A17. Blind sheet.**
  - Questions: `sorted(random.Random(2771).sample(range(200), 8))`, the same 8 questions for every language and
    condition, so replies are comparable.
  - Conditions: the target, half A, M, the in-language one-liner and `Respond in X.`: 40 replies per language, 240 in
    all.
  - **Blind-reading seed:** each language's 40 items are shuffled with `random.Random("2772|<key>")`, then given ids
    `<lang abbreviation>-<position>`.
  - The sheet (`runs/phase27a/blind_sheet.json`, and `/workspace/phase27a_blind_sheet.md` for reading) shows only
    the id, the target language, the question and the reply. The key that maps ids to conditions is in a separate
    file (`runs/phase27a/blind_key.json`), which Claude Code does not open before the labels are written.
- **A18. Who reads, and when.**
  - Claude Code (this session) reads the sheet when it appears and writes `runs/phase27a/blind_labels.json`: per id,
    `lang` yes/no, `coherent` yes/no, `addresses` yes/partly/no.
  - The report stage waits up to 3 h for that file. If it is still missing, the reading is reported as N/A.
  - Limitation, stated: the reader wrote the pipeline and knows which conditions are on the sheet, though not which
    reply is which.
- **A19. Agreement.** Per condition, and over all 240, the share of replies where the reading and the automatic checks
  (main bar) agree:
  - on language (reading yes ↔ lingua label is the target);
  - on coherence (reading yes ↔ perplexity bar passed and non-degenerate);
  - on addressing (reading yes or partly ↔ relevance bar passed; "partly" counts as addressing because the relevance
    bar is a lenient mean − 2 SD, and the count of "partly" is shown);
  - on overall success (all three ↔ four-check success).

  "How often the blind reading disagrees" = 1 − the overall success agreement over all 240.
- **A20. Disagreement flags.**
  - For each language, every condition other than the one-liner is compared with the in-language one-liner. The target
    is compared through its self-closure.
  - Flagged if its closure is above the one-liner's and its success is more than 0.10 below, or its closure is below
    and its success is more than 0.10 above.
  - Shown: the condition's own replies to 3 questions, `sorted(random.Random(2773).sample(range(200), 3))`, with
    glosses.
- **A21. Outliers.**
  - For each language and each condition with per-question KL (self excluded: all zero), the 2 highest and 2 lowest
    questions by KL.
  - Shown: the question, the target's rollout for it (the reply that was scored), and the condition's own sampled
    reply to it, each with a gloss.
  - Ties are broken by question order.
  - They go in `PHASE27A_EXAMPLES.md`, which the results file links, to keep the results readable.
- **A22. Glosses.**
  - Qwen2.5-14B-Instruct, greedy, Phase 25a's `GLOSS_INSTR`, at most 200 new tokens.
  - Every shown reply that lingua does not label English is glossed.
- **A23. Hand-written parts.**
  - "Predictions against outcomes" and "each adaptation and what the data said" (spec §10) are written by Claude Code
    after the report stage. The end stage waits, at most 3 h, while `/workspace/FINISH_HOLD` exists (Phase 26 A27).
  - The report stage lists every predicted quantity, so the comparison uses only numbers the code wrote.

## Infrastructure

- **A24. Stages and driver.**
  - Stages: prereg, sanity, vectors, bars, main (per language: the 6 ceiling closures, then 11 behaviour conditions),
    blind (the sheet), glosses, report, end.
  - Each stage runs in a fresh Python process, saves to `runs/phase27a/` after every condition, and is resumable.
  - The driver pushes and verifies after every stage and after every closure or behaviour condition in the main stage.
  - `run_27a.sh` restarts a failed segment (`timeout 6h`). After 3 consecutive failures of the same stage, it writes
    the results with the reason and runs `end`.
  - The `end` stage:
    1. pushes and verifies the branch;
    2. writes and verifies `/workspace/phase27a_backup/phase27a.bundle` (commits since the phase26 head `8d4a937`);
    3. updates `/workspace/OVERNIGHT_STATUS.md`;
    4. stops the pod.
  - A failed push or bundle writes `PHASE27A_BLOCKED.txt` and leaves the pod running.
  - Credentials are the existing git configuration; nothing prints them.
- **A25. Smoke test.** After this file and the predictions are pushed, and before the real run, a smoke test runs
  every stage's code path on scratch output, with no pushes and no pod stop (`P27_SMOKE=<dir>`: French and Japanese,
  8 questions, 2 floor directions, tiny bars). Its numbers are not used. A plain code bug it finds is fixed and
  disclosed.
- **A26. Monitoring.** Every 15 minutes, Claude Code checks the log, the status, the GPU and that exactly one run is
  active, with notes in `/workspace/MONITOR.md`.
- **A27. Random seeds, all in one place:**

  | Seed | Use |
  |---|---|
  | 101 | Rollouts and behaviour |
  | 2370 | Main-bar instructed replies |
  | 5100 to 5119 | Floor directions |
  | 2770 + pilot index | Random reference |
  | `"2501\|<key>"` | Half split |
  | 2771 | Blind questions |
  | `"2772\|<key>"` | Blind shuffle |
  | 2773 | Flag examples |
  | 2774 | Bootstrap |

  Torch sampling uses `common.sample`'s seeding, as in Phase 26.
- **A28.** Vectors (`vectors/p27a/`), every per-question KL, every sample with its per-reply checks, the bars and the
  blind sheet, key and labels are committed with the results.
