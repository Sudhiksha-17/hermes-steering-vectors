# Phase 22 v2 amendment: relevance judging (2026-12-17, written after gate A, before gate B)

The user wrote this amendment after reading gate A. **Gate A's replication verdict stays recorded as failed.** The
amendment applies from gate B onwards. Gate A is re-scored with it only as a post-hoc comparison
(`PHASE22V2_GATE_A_RESCORE.md`) that changes no gate A verdict.

**Order of work:**
1. Push this file, the amendments it adds to `PHASE22V2_AMENDMENTS.md` (items 22–33) and
   `PHASE22V2_PREDICTION_GATE_B.md`.
2. Run the §2 bias test.
3. Run the gate A re-score.
4. Stop. Gate B screening does not start until the user has reviewed the bias test and the re-score.

## The user's amendment (as given)

1. **Judges.**
   - The v2 relevance prompt is replaced with AxBench's instruction-relevance template, verbatim, pinned to a
     repository commit.
   - Scores are 0, 1 or 2, with one call per sample.
   - There are two judges: phi-4 (primary) and Qwen2.5-32B-Instruct. A sample's relevance score is their mean.
   - AxBench fluency is also scored with both judges, but only reported. Coherence stays on NLL.
   - Purity is unchanged: the phi-4 binary judge validated at gate A.
2. **Same-family bias test** (before gate B screening).
   - Both judges score 128 unsteered Qwen-3B replies and 128 14B instructed texts.
   - The mean score is reported per judge and per source.
   - The flag: if (Qwen-32B − phi-4) on the Qwen-3B outputs is more than 0.20 higher than on the 14B texts, same-family
     bias is flagged. Relevance then uses phi-4 alone for the rest of the phase.
3. **Relevance gate: collapse only.**
   - A sample has collapsed if its relevance score is below 0.5.
   - A vector fails relevance only if its collapse rate exceeds both of these:
     - (a) its own instructed-text collapse rate + 0.25, measured on its 14B positives with the same judges;
     - (b) the highest collapse rate among the 10 control vectors.
   - The graded mean relevance is reported for every vector as a cost next to purity, and stored in the bank.
4. **Human check, stratified.**
   - The §6 human sheet gains 30 relevance items: 10 each from emotion, style and topic, mixing steered, instructed
     and unsteered replies, shuffled and blind. The user scores each 0, 1 or 2.
   - Languages are excluded, and the report says so.
   - Fixed rule: if Spearman agreement between the judge score and the user's labels is below 0.40 for a family,
     relevance for that family is reported only, not gated.
   - Agreement is reported per family next to AxBench's published 0.57 (human–human) and 0.58 (LLM–human).
5. **Memorisation fix.** For Japanese, and any other language without spaces, the 8-gram check runs on Qwen tokens
   instead of characters. This is disclosed as a correction of amendment 12.

## Pinned AxBench source

- Repository `stanfordnlp/axbench`, commit `41c8332543e5a631f9a8c0a9df38799893ace758` (head of `main`,
  committed 2026-03-12).
- Copies, byte for byte: `analysis/axbench_pinned/prompt_templates.py` (from `axbench/evaluators/prompt_templates.py`,
  sha256 `9d4eb223…a52`) and `analysis/axbench_pinned/lm_judge.py` (from `axbench/evaluators/lm_judge.py`, sha256
  `dd496c1c…4d7`).
- Templates used: `UNIDIRECTIONAL_PAIRWISE_EVALUATION_INSTRUCTION_RELEVANCE_TEMPLATE` (relevance) and
  `UNIDIRECTIONAL_PAIRWISE_EVALUATION_FLUENCY_TEMPLATE` (fluency). The code imports them from the pinned copy, so the
  wording cannot drift.

## Implementation choices (also added to `PHASE22V2_AMENDMENTS.md` as items 22–33)

22. **How a judge is called.**
    - The template is filled with Python `.format(instruction=…, sentence=…)`, as AxBench does, and sent as the only
      user message of the judge's chat template, with no system message. (AxBench sends it to a chat API in the
      same way.)
    - Decoding is greedy, with at most 256 new tokens, and stops at the string `]]`, which closes the requested
      `Rating: [[score]]`.
23. **Parsing** is AxBench's `_get_rating_from_completion` and `_get_ratings_from_completions`, copied unchanged.
    - Text after the last `Rating:` is parsed as a float.
    - A missing, unparseable or out-of-range rating scores 0, AxBench's `DEFAULT_RATING`.
    - That is the conservative direction: it can only add collapses. The parse-failure rate is reported per judge.
24. **Truncation, unchanged from amendment 11.** The user prompt is cut at 1500 characters and the reply at 2000.
    Most prompts and all 128-token replies are below this.
25. **The sample score.**
    - A sample's score is the mean of the two judges, or phi-4 alone if the bias test flags.
    - Collapsed means score < 0.5, so with two judges a sample collapses only if both give 0.
    - The per-judge scores are stored so either rule can be recomputed.
26. **Instructed-text collapse rate (rule 3a).**
    - It uses the vector's 64 M4 training positives (`runs/phase22v2_texts/<key>.json`, field `m4`), with their own
      user prompts (the `m4` split), and both judges.
    - These are 96-token texts written by Qwen2.5-14B under the plain instruction, not the amplified one.
27. **Control ceiling (rule 3b).**
    - This is the highest collapse rate among the 10 gate A control vectors (5 writer, 5 shuffle), on the screening
      prompts, scored with the same judges.
    - Gate B uses the same 10 gate A controls (the controls are not retrained), so the ceiling is computed once.
    - The rule is strict: a vector fails only if its collapse rate is strictly greater than both thresholds.
28. **The bias test: what the two sources are.**
    - **Unsteered Qwen-3B:** the 128 gate A `base` samples, on the screening prompts.
    - **14B instructed:** 16 M4 positives from each of the 8 gate A behaviours (positive i·16 … i·16+15 for the
      behaviour at gate A index i, so each of the 64 m4 prompts appears twice). Languages are left out, since they
      are scored by lingua and so no instructed language text is judged at gate B.
    - **The flag statistic** is d = [mean(Q32) − mean(phi4)] on Qwen-3B − [mean(Q32) − mean(phi4)] on 14B. It is
      flagged if d > 0.20, computed on relevance. Fluency is reported with the same statistic, but its flag decides
      nothing.
    - **A limitation, recorded before running.** Both sources come from the Qwen2.5 family (3B and 14B).
      - So the test measures whether Qwen-32B treats 3B outputs more generously than 14B outputs, relative to
        phi-4.
      - It cannot detect a bias in favour of all Qwen text over other models' text.
      - I keep the user's test as the deciding rule and add nothing that decides. A non-Qwen source would mean
        downloading another model, and the rule is the user's.
      - The report states this limitation next to the result.
29. **Fluency.** It uses AxBench's fluency template and the same parser and decoding. The per-judge and mean scores
    are stored and reported. Fluency decides nothing.
30. **The human relevance items (gate B).**
    - **The pool.** They are drawn when the gate B §6 sheet is generated, with `random.Random(2320)`.
      - For each of emotion, style and topic: 4 steered samples from distinct gate B vectors of that family, 3
        instructed M4 positives and 3 unsteered `base` samples.
      - Each item shows the user prompt and the reply.
      - The 30 items are shuffled together, and their source is hidden in the sheet.
    - **Not covered.** Persona is not in the user's three families, so persona relevance is gated without a human
      check. Languages are excluded, as the user specified.
    - **Agreement** is Spearman ρ between the judge score (the mean, or phi-4 alone) and the user's 0–2 label, over
      the 10 items of each family.
    - **The rule.** If ρ < 0.40 for a family, or ρ is undefined (constant labels), relevance for that family is
      reported only, not gated. An undefined ρ is treated as failing, because agreement cannot be shown.
31. **Memorisation on Qwen tokens (corrects amendment 12).**
    - **What changes.** For Japanese (the only gate A or gate B candidate written without spaces), the 8-gram check
      uses 8-grams of Qwen2.5-3B tokenizer ids.
    - **Inputs.** The samples are re-encoded from their decoded text, and the training positives are encoded the
      same way, with no special tokens.
    - **Other candidates** keep word 8-grams.
    - **Why.** Amendment 12 counted each kana as a word, so an 8-gram was only 8 characters. That flagged common
      grammatical endings as memorised.
32. **What the re-score changes, and what it keeps.** The re-score replaces only the relevance check (rule 3) and
    Japanese memorisation. Purity, coherence, non-degeneracy, specificity and memorisation for the other
    candidates are copied unchanged from `runs/phase22v2_gateA_screen.json`.
    - **The reading rule (amendment 16).**
      - Readings already made stand: Spanish rejected, French and Portuguese confirmed.
      - Any vector that newly passes every automatic check under the re-score is read now, on the same 5 samples
        `toreadA` would print, and the reading is labelled post-hoc.
    - **No gate A verdict changes.** Gate A remains failed, and step 3 remains failed.
    - **Not re-scored:** the §9 orthogonality add-on, because it is reported only.
33. **Gate B, with this amendment.**
    - **Relevance** for every gate B candidate uses rules 1 and 3, and the human-check rule (item 30) can turn a
      family's relevance gate into report-only before the gate B verdict.
    - **Language candidates** are all in gate A, so gate B has none.
    - **The control ceiling** is the one computed in the bias-test and re-score run.
    - **Everything else** in `PHASE22_V2_SPEC.md` and amendments 1–21 is unchanged.

## Correction (2026-12-17 17:40 UTC, before the bias statistic was computed)

- **The error.** Item 28 said "positive i·16 … i·16+15 for the behaviour at gate A index i, so each of the 64 m4
  prompts appears twice". For i ≥ 4 that indexes positives 64–127, which don't exist: each behaviour has 64.
- **The fix.** The stated intent (each m4 prompt twice) needs positives (i mod 4)·16 … (i mod 4)·16+15, and the code
  now uses that.
- **When it was found.** The code raised a KeyError the first time the bias test ran, after both judges had scored
  every item but before any bias statistic was computed. Every behaviour's 64 positives were already scored, so the
  fix needed no new judging.
