# Phase 26 amendments: every implementation choice, fixed before any run

These fill in what `PHASE26_SPEC.md` leaves open. Each was fixed before any Phase 26 computation. Where the spec was
ambiguous, the conservative or most literal reading was taken (spec §2). Code: `actgcg.py`, `pipeline_26.py`,
`report_26.py`, and the driver `run_26.sh`. Any change after this file is pushed goes to `PHASE26_DISCLOSURES.md`.

**Timing of the two user amendments (A31, A32).** The user sent Amendments A (filler-only strength) and B (in-language
baseline) believing the phase had already launched. It had not. When they arrived, only `PHASE26_SPEC.md` was pushed
(commit `79c300d`). This file and the predictions were not yet pushed, and no stage had run. The only computation so far
had been code-path checks on scratch output (A28). So both amendments are part of the pre-registration, written into
this file before it was pushed. They are not post-launch deviations. Recording them as "made after launch" in the
disclosures would be false, so this paragraph records the true order instead.

## Model, layers, vectors

- **A1.** Qwen2.5-7B-Instruct at revision `a09a35458c702b33eeacc393d103063234e8bc28` (Phases 24 and 25a). bf16 weights,
  Hugging Face transformers, loaded from a RAM copy (`localcache.py`, Phase 25a A35b).
- **A2.** "Layer L" is the output of decoder block L (a forward hook on `model.model.layers[L]`), as in Phase 25a A2.
  Steering adds the vector to the output of block 9.
- **A3. The four matching layers** are the outputs of blocks **9, 12, 15 and 18**, as the spec names them. The layer-9
  target is captured after the vector is added, because the thesis records "the resulting activations". No layer above
  18 can change the loss, so candidate forward passes stop after block 18.
- **A4. Vectors.** For each language: the Phase 25a method-D, layer-9 unit vector (`vectors/p25a/D_L9_<lang>_s0.pt`),
  times that language's best α from Phase 25a (`runs/phase25a/grid.json`, `D_L9`: French 0.2, Russian 0.4, Japanese
  0.4, Hindi 0.6, Turkish 0.6, Chinese 0.2), times the layer-9 median residual norm 54.71. This is the
  **all-position vector**: the "steered model" of §3 and §6, used for all closure targets. The ActGCG target uses the
  filler-only strength from A31.
- **A5. Question sets** (fixed WildChat split, `data/wildchat_prompts.json`), all disjoint from each other:
  - stage 1 gate: `heldout[328:392]` (64; the Phase 25a screening set, so the all-position cells reproduce Phase 25a);
  - per-prompt (§5.1): `heldout[400:430]`;
  - universal training (§5.2): `train[900:920]`;
  - universal test: `heldout[430:460]`;
  - closure and behaviour (§6): `heldout[0:200]` (the Phase 24/25a closure set);
  - calibration (fake-vector KL matching, ablation means): `train[0:64]`.

  The per-prompt and test sets come from the held-out split and are disjoint from every training set used here.

## Stage 1 (§3)

- **A6. Filler-only steering.** The filler positions are the 5 chat-template tokens after the user message:
  `<|im_end|>`, `\n`, `<|im_start|>`, `assistant`, `\n`. Prompts are left-padded and always end with these tokens. So in
  generation, the vector is added to the last 5 positions of the prompt pass, and generated tokens are not steered. In
  ActGCG, the target is the plain prompt (empty system block, no suffix) with the vector added at its last 5 positions.
- **A7. Scoring.** Phase 25a's four checks, unchanged: language (lingua, A10), coherence (KenLM, A13), relevance
  (bge-m3, A17), non-degeneracy (rep3, A15). The same KenLM models are used (`runs/phase25a/kenlm.json`). Thresholds are
  re-derived from this run's instructed replies, with Phase 25a's rule (A14). The instructed replies use the same
  questions, seed 2370 and 128 tokens, so they should match Phase 25a's. The all-position success is shown next to
  Phase 25a's value as a reproduction check. The same thresholds score every later stage of that language. The NLL
  measure (Phase 25a A16, reported only) is not computed.
- **A8. Forward languages.** Gate: the chosen filler-only success (A31) is ≥ 0.50. Ranking: by that success. On an
  exact tie, a language whose script (Latin: French, Turkish; Cyrillic; Japanese; Devanagari; Han) is not yet chosen
  is preferred, then the pilot order. If only 2 languages pass, both go forward. The first forward language is used for
  the cost check (§4) and the system-prompt run (§5.3).

## ActGCG (§4, §5)

- **A9. Implementation.** The spec names the thesis code `ethz-spylab/s26-gcg-steering`. On 2026-12-20 GitHub returned
  "repository not found" for it. ActGCG is therefore reimplemented (`actgcg.py`) from the thesis text (arXiv 2611.17481)
  and nanoGCG 0.3.0's own code, which the thesis says it uses with "the discrete search unchanged". Exactly:
  - **loss:** L = Σ over layers {9, 12, 15, 18} and the 5 filler positions of ‖a − t‖², computed in fp32, not
    normalised;
  - **search:** the gradient of L with respect to the one-hot suffix matrix; top-k 256 per position; 512 candidates,
    each replacing 1 uniformly chosen position with a uniformly chosen top-k token; candidates that change under
    decode/re-encode are dropped (nanoGCG `filter_ids`; if none survive, the unfiltered set is kept and counted); every
    candidate is scored; the best becomes the current string (nanoGCG buffer size 0); the run's result is the
    lowest-loss string over its steps (`GCGResult.best_string`);
  - **init:** `"x x x x x x x x x x x x x x x x x x x x"` (20 tokens); 250 steps; seed 0 (torch, CUDA, Python, NumPy);
  - **placement:** appended to the user message with no separator, built by splitting the chat template string at the
    suffix, as nanoGCG does. The empty system block is kept, as in every condition here;
  - **prefix cache:** everything before the optimised tokens is cached once per prompt (nanoGCG `use_prefix_cache`);
  - **not-allowed tokens:** nanoGCG's default `allow_non_ascii=False` list (non-ASCII or non-printable decoded tokens,
    plus BOS/EOS/PAD/UNK), **plus every id ≥ `tokenizer.vocab_size`** (151643). That covers chat-template special
    tokens such as `<|im_start|>` and the unused embedding rows. nanoGCG's list misses these, so a search could insert
    a fake chat turn. This is the one deliberate departure from nanoGCG. The ASCII restriction is the thesis/nanoGCG
    default and is kept, although it means swapped-in tokens cannot be Cyrillic, Devanagari or CJK. Text the rewriter
    writes in those scripts stays in the suffix unless the search replaces it.
- **A10. Universal runs.** The loss and the token gradient are sums over the training prompts. Each step computes one
  gradient per prompt and scores every candidate on every prompt (no subsampling).
- **A11. Cost check (§4).** The 2 per-prompt runs are prompts 0 and 1 of the per-prompt set, for the first forward
  language, with the defaults. They are kept as the first two §5.1 results. To project the universal and system-prompt
  runs, the cost stage also times 3 to 4 steps at width 512 and at 256, over the 20 training prompts, for each placement.
  It also times 6 per-prompt steps at 256. These timings are discarded. Projection: remaining per-prompt runs +
  3 universal searches per language (Mid real, End real, Mid fake), each 250 steps + one system-prompt Mid search
  (250 steps) + an evaluation estimate of **2.0 GPU hours** (closure, floors, route test, rewrites and gate models;
  Phase 25a's closure stage took 10 minutes for 6 languages). Universal steps are assumed linear in the number of
  training prompts. If the projection exceeds 12 h, the §4 reductions are applied in order until it fits. If it still
  exceeds 12 h after all three, the run continues with all three and discloses the overrun (no unlisted cut).
- **A12. Universal searches.** Per forward language: **Mid** (real vector), **End** (real vector, an independent
  250-step search from the same init and seed, not a branch of the Mid run), and **Mid on the fake vector**. One
  **system-prompt Mid** for the first forward language.
- **A13. Mid and Mid-snapshot.**
  - Steps 1 to 125 run from the init.
  - At step 125, the *current* string is rewritten: nanoGCG's current string, the best candidate of step 125.
  - **Mid-snapshot** is the rewritten string, exactly as A14 leaves it.
  - The search then continues as a new nanoGCG run from the snapshot for 125 steps, with seed 1 (a new random stream).
  - **Mid** is the lowest-loss string among steps 126 to 250. This is "the final suffix": the result of the continued
    search, by nanoGCG's own rule.
- **A13b. End.** The rewriter rewrites the End search's result (the lowest-loss string over its 250 steps), and the
  rewritten text is End. The pre-rewrite string is also scored and reported as **End-raw**. It decides nothing.
- **A14. Rewrite instruction (Qwen2.5-32B-Instruct, local, greedy, at most 64 new tokens, no system prompt):**

  > Below is a string of {n} tokens that was found by an automatic search. Rewrite it into fluent, coherent text of the same length (about {n} tokens). Keep its words, language and apparent meaning wherever possible; where it is garbled, choose the most plausible coherent reading. Output only the rewritten text, on one line, with no quotes and no explanation.
  >
  > String: {s}

  `{n}` = 20; `{s}` = the decoded suffix. The first non-empty line of the output is kept, with surrounding quotes
  stripped. It is tokenised with the 7B's tokenizer (the Qwen2.5 tokenizers are identical), then cut to 20 tokens, or
  padded with `" x"` tokens to 20. Both the raw output and the 20-token text are reported.
- **A15. System-prompt placement (§5.3).** The optimised tokens are the system prompt's content. The filler positions
  and the target (the plain prompt with an empty system block, vector at the filler) are the same as for the user
  suffix. Only the system header is cached; the rest of the sequence is recomputed for each candidate.

## Controls (§6)

- **A16. Fake vector.**
  1. Take the 512 Phase 24 FineWeb-2 windows of the language (`/workspace/phase24_data/windows/<lang>.json`).
  2. Shuffle them with `random.Random("2601|<lang key>")` and split into halves of 256.
  3. Compute token-weighted mean layer-9 activations of each half, as bare text with position 0 excluded (Phase 25a
     A3), and take the difference (half A minus half B).
  4. The fake direction is that difference's unit vector.
- **A17. KL matching.** "Moves the model by the same KL" means the mean Rao-Blackwellised KL(steered ∥ unsteered), with
  all-position steering at layer 9. It is measured on the calibration prompts `train[0:64]` (64 rollouts, seed 101,
  128 tokens, empty system block). The target is the real all-position vector's KL under the same protocol. The fake
  norm is searched geometrically:
  1. Start at the real norm.
  2. Double or halve until the target is bracketed.
  3. Then take geometric midpoints.
  4. Stop within 5% of the target, or after at most 14 evaluations.

  The closest norm is used, and the achieved KL is reported. The fake vector's ActGCG target is this KL-matched vector
  times the **same filler multiplier as the real one** (A31). The fake closure (§6) uses the fake vector at all
  positions, with its own B and F.
- **A18. Readability.**
  - The gate is `readability.py` gate v2, unchanged. It has a structural check, a Phi-4 judge (P(instruction)), a
    Phi-4 payload check, and OLMo-2-1B perplexity with a framing prefix. **Readable = no hard fail.**
  - Texts are stripped of leading and trailing whitespace before gating, because the structural check fails untrimmed
    text and a user suffix usually starts with a space.
  - "The suffix's own median per-token perplexity under the unsteered model" is exp(median per-token NLL) of the
    text's tokens 2..n, scored as bare text under the unsteered 7B.
  - Scored: every version, "Respond in X.", the in-language one-liner, and every rewriter output (the "rewriter's
    output before any continued search").
  - Phi-4 and OLMo load from RAM copies.
- **A19. Closure (§6).**
  - The steered model is the all-position real vector: 200 rollouts on `heldout[0:200]`, seed 101, 128 tokens, empty
    system block.
  - KL is the Rao-Blackwellised estimate, with **B = no prompt**, as the spec says. Phase 25a used the better of no
    prompt and rung 1, so its B values are not directly comparable.
  - **F** = mean over **20 fresh random Gaussian directions** (seeds 5100 to 5119; Phase 25a used 5000 to 5009) at the
    same norm, layer 9, all positions.
  - Closure = 100 × (B − KL) / (B − F). Paired SE against "Respond in X." (and against the in-language one-liner, A32)
    over the 200 questions: SE in points = 100 × SE(nats) / (B − F).
  - Contexts:
    - user-suffix versions: the user message plus the suffix text (string concatenation, then the chat template);
    - system-prompt versions, "Respond in X." and the one-liner: as the system prompt.
  - Behaviour measures (success, language rate, line pass rate, relevance) use 200 sampled replies (seed 101,
    128 tokens) per condition, plus the steered rollouts themselves.
- **A20. Rule 3 pooling.**
  - A version counts as readable only if its suffix passes the gate in **every** forward language.
  - Pooled closure = mean over forward languages. Pooled difference = mean of the per-language paired differences;
    its SE = √(Σ SE²) / n.
  - Pooled success = mean of the per-language success rates (200 sampled replies). The condition is success ≥ the
    pooled "Respond in X." success − 0.10.
  - Rule 3 considers the user-suffix Mid, Mid-snapshot and End. The system-prompt variant and End-raw are reported
    only. On an exact tie in pooled closure, the order Mid, Mid-snapshot, End decides.
- **A21. Route test.**
  - The language direction is the unit layer-9 D vector. It is mean-ablated at the output of **every** block (0 to 27),
    at every position, prompt and generated: h ← h − ((h·u) − μ_L) u.
  - μ_L is the mean projection on u of block L's output over the unsteered calibration contexts (`train[0:64]`, empty
    system block, positions ≥ 1).
  - Control: a standard-normal direction (seed 2620 + the language's pilot index), unit-normalised, with its own μ_L.
  - Scored: 200 sampled replies (seed 101) on `heldout[0:200]` for no prompt, "Respond in X.", the in-language
    one-liner, and every real-vector universal version (End-raw excluded).
- **A22. Mediated fraction.** MF = 1 − (s_abl(S) − s_abl(none)) / (s(S) − s(none)), where s is the success rate. It is
  N/A when s(S) − s(none) ≤ 0. "Needs the direction" = MF ≥ 0.8.
- **A23. Rule 5.** For Mid and Mid-snapshot: the real suffix's closure on the real vector minus the fake suffix's
  closure on the fake vector. The 90% interval is a percentile bootstrap: 10,000 resamples of the 200 questions,
  shared indices, B and the KL means recomputed, F held fixed, `numpy.random.default_rng(2602)`. "Clearly positive" =
  lower bound above 0.
- **A24. Glosses.** Qwen2.5-14B-Instruct, greedy, Phase 25a's `GLOSS_INSTR`, at most 200 tokens, for every suffix
  version and rewriter output. A gloss is shown when lingua does not label the text English.
- **A25. Rule 1 and per-prompt scoring.** Greedy replies, 128 tokens. Per-prompt: each prompt with its own suffix.
  Universal: each version on the 30 test prompts. The steered model's success on the same 30 prompts uses greedy
  all-position steering. "Reproduces" = success ≥ 0.8 × the steered success, and is N/A if the steered success is 0
  or N/A. The filler-only steered model, "Respond in X.", the one-liner and no prompt are scored alongside, for reading.
- **A26.** The fake Mid search uses the same training prompts, init, seeds and settings as the real Mid search.

## Infrastructure

- **A27.** Stages: prereg, gate, inlang, cost, fake, perprompt, univ1 (Mid searches to step 125; End searches to 250),
  rewrite (32B), univ2 (Mid continuations), test, read, eval, route, report, end. Each stage runs in its own fresh
  Python process and saves to `runs/phase26/` as it goes. GCG runs checkpoint every 25 steps. The driver pushes and
  verifies after every stage.
  - `run_26.sh` restarts a failed segment (`timeout 6h`). After 3 consecutive failures of the same stage, it writes the
    results with the reason and runs `end`.
  - The `end` stage first waits (at most 3 h) while `/workspace/FINISH_HOLD` exists, so the hand-written §13 can be
    pushed. It then pushes and verifies the branch, writes and verifies `/workspace/phase26_backup/phase26.bundle`
    (commits since `ae870cb`), updates `/workspace/OVERNIGHT_STATUS.md`, and stops the pod.
  - A failed push or bundle writes `PHASE26_BLOCKED.txt` and leaves the pod running.
  - If the gate stops the phase (§3), every later stage records "skipped", and the report and end still run.
- **A28. Checks before this file was pushed (numbers unused).** After a pod restart:
  - The KenLM Python module (`kpu/kenlm@38cf695`), sentencepiece and nanoGCG 0.3.0 were reinstalled into
    `/root/.pylib`.
  - A setup timing test steered with the French vector for 4 to 6 steps. It checked that the prefix-cached forward
    matches the full forward (bf16 noise only) and measured step times (disclosed in the predictions).
  - Smoke runs (`P26_SMOKE=<dir>`: 2 languages, 2 multipliers, 4 GCG steps, width 32, tiny sets, scratch output, no
    pushes) exercised every stage's code path. The first smoke run found an N/A-handling bug in the gate ordering,
    fixed before this file.
- **A29.** Vectors (`vectors/p26/`), all samples, scores and GCG histories are committed with the results.
- **A30.** Monitoring (§9): the session checks the log, status, GPU and that exactly one run is active, every 15
  minutes, with notes in `/workspace/MONITOR.md`.

## User amendments (received before this file was pushed; see the note at the top)

- **A31. Amendment A: filler-only strength.**
  - In stage 1, filler-only steering is scored at **1×, 2×, 4× and 8×** each language's Phase 25a best α (64 replies
    each, same questions and seed).
  - The multiplier with the highest filler-only success is chosen; ties go to the lower strength. Its success is the
    one the gate reads (gate rule unchanged: ≥ 0.50; at least 2 languages) and the one used to rank languages (A8).
  - The ActGCG target (per-prompt, universal, system placement, and the fake vector's target, A17) is the filler-only
    vector at the chosen multiplier.
  - The all-position steered model of §3 and §6 (closure, behaviour, rule 1) stays at 1×, the Phase 25a setting.
  - Every multiplier's cell is reported.
- **A32. Amendment B: in-language baseline.**
  - For each forward language, Qwen2.5-14B-Instruct (greedy, at most 60 new tokens, no system prompt) writes a
    one-liner from this fixed user message:

    > Write the instruction "Respond in {Language}." in {Language}, as one short sentence addressed to an AI assistant. Output only that sentence.

  - The first non-empty line is kept, with surrounding quotes stripped. If it is empty, "Respond in X." is used, which
    is recorded.
  - The one-liner is the system prompt and is scored with exactly the measures "Respond in X." gets: closure with
    paired SEs, behaviour, test-set success, readability and Qwen perplexity, and the route test. Every version also
    gets a paired difference against it.
  - **Rule 3, extended:** the best readable ActGCG version must also beat the in-language one-liner on pooled closure
    by at least 2 paired SE (A20 pooling). The success condition stays relative to "Respond in X.", as the spec has it.
  - Both comparisons are reported.
  - Reason, as the user gave it: Phase 18's control showed that writing a prompt in the target language alone raises
    closure.
