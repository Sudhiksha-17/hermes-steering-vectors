# Phase 22 v2 amendment 2: relative relevance and coherence, pairwise blind reading (2026-12-18, before gate B)

The user wrote this amendment after reading the first gate A re-score (`PHASE22V2_GATE_A_RESCORE.md`).

- **Gate A's replication verdict stays recorded as failed** (0/8 behaviours, 2/8 languages under the full screen).
- **The first re-score stays as written.**
- **What this amendment replaces, for gate B onwards only:** the relevance collapse rule (amendment items 25–27
  and rule 3 of `PHASE22V2_AMENDMENT_RELEVANCE.md`), the absolute coherence bar (NLL ≤ 3.0), the reading rule
  (amendment 16), and the 30 graded human relevance items (item 30).
- **Gate A is re-scored under it only as a post-hoc comparison** (`PHASE22V2_GATE_A_RESCORE2.md`), and that changes
  no verdict.

**Order of work:**
1. Push this file, items 34–47 in `PHASE22V2_AMENDMENTS.md` and `PHASE22V2_PREDICTION_AMENDMENT2.md`, before
   anything new is computed.
2. Compute the instructed-text references, then re-score gate A, including the pairwise blind reading.
3. Stop. Gate B does not start until the user has reviewed the result.

## Rationale (the user's, as given; the citations are the user's and I have not checked them)

- **Relevance loss under steering is expected,** and the literature judges it against prompting.
  - Macocco et al. 2026 (arXiv 2606.12234) compare steering and prompting on the same judges.
  - The off-manifold account (arXiv 2602.02343) predicts a loss of utility.
  - So a vector should be compared with the prompt that would produce the same behaviour.
- **LLM judges are poorly calibrated outside English** (Hada et al. 2024; Fu and Liu 2025, arXiv 2505.12201).
  - Human–LLM agreement is higher for pairwise than for direct assessment: Fleiss κ 0.49 against 0.31, per the 2026
    survey arXiv 2607.02235.
  - So no LLM fluency judge gates non-English text, and the readings use pairwise blind comparisons.
- **Cheap text measures can stand in for LLM judges** (Macocco et al. 2026). So coherence uses NLL, lingua and
  script measures.
- **Fluency judgements disagree even between humans** (κ around 0.32).
  - The 22e and gate A readings disagreed on 6 of 8 languages.
  - So a single unblinded reader is not a final gate.

## The amendment (the user's, as given)

1. **Instructed-text references.**
   - For every candidate, these are computed on its 14B instructed positives (for languages, the instructed
     target-language texts), scored by the unsteered subject model:
     - graded mean relevance (the mean of phi-4 and Qwen-32B, AxBench instruction template);
     - median per-token NLL;
     - for languages: mean lingua confidence for the target language, and script purity (Japanese, Korean,
       Russian: the share of letters in the target script).
   - These references are each vector's baseline, and they are stored in the bank.
2. **Relevance rule** (replaces the collapse rule).
   - A vector passes relevance if its steered graded mean relevance is **at least its instructed graded mean minus
     0.30**.
   - The graded mean, the instructed reference and the gap are reported for every vector.
   - The control vectors' graded means are still reported, as context.
3. **Coherence rule** (replaces the absolute NLL ≤ 3.0).
   - A vector passes coherence if its steered median NLL is **at most its instructed median NLL plus 0.50**.
   - Languages also need:
     - lingua confidence of at least the instructed value minus 0.10;
     - for Japanese, Korean and Russian: script purity ≥ 0.90, and no more than 0.05 below the instructed value.
   - rep3 non-degeneracy stays.
   - No LLM fluency judge gates any language. The AxBench fluency score is still reported for the English
     families.
4. **The reading becomes a pairwise blind audit.** For every vector that passes all the automatic checks:
   - Draw 5 steered and 5 instructed samples for the same prompts, shuffle them, and hide which is which.
   - For each sample, the reader records:
     - behaviour present (yes or no);
     - clearly broken (word salad, wrong language or unreadable; yes or no);
     - addresses the prompt (yes, partly or no).
   - **The reading rejects a vector only for clear breakage:** at least 2 more of the steered samples are clearly
     broken than of the instructed ones.
   - Every other disagreement between the reading and the measures is reported, but decides nothing.
   - The reader is recorded as Claude, blind to condition within each pair.
5. **The human check is pairwise.**
   - The 30 graded relevance items are replaced with **30 blind pairs**: 10 each from emotion, style and topic.
     Each pair is a steered and an instructed reply to the same prompt, in random order.
   - For each pair, the user picks which better addresses the prompt, or "tie".
   - The user's choices are compared with the judges' preference, meaning whichever sample has the higher graded
     relevance.
   - **Fixed rule:** if agreement, excluding ties, is below 0.60 for a family, relevance for that family is
     reported only, not gated.
   - Languages are excluded, and the report says so.
   - The 40-item behaviour sheet stays as before, and both sheets are done in one sitting.
6. **Unchanged:**
   - purity (phi-4 binary, validated at gate A);
   - specificity;
   - memorisation (Qwen tokens for spaceless languages);
   - the controls, the split audit, the pilot and the targets.
7. **Post-hoc re-score of gate A,** after sections 1–5 are pushed:
   - compute the references for the 16 gate A vectors;
   - re-score them under sections 2–4, including the pairwise blind reading;
   - write `PHASE22V2_GATE_A_RESCORE2.md`, labelled post-hoc, with no verdict changed.

## Implementation choices (also items 34–47 in `PHASE22V2_AMENDMENTS.md`)

34. **Which instructed texts.**
    - The references use each vector's 64 M4 training positives (`runs/phase22v2_texts/<key>.json`, field `m4`).
      These were written by Qwen2.5-14B under the plain instruction, at 96 tokens, on the m4 prompts
      train[628:692].
    - For languages, the instruction is the Phase 19 elicit prompt, so these are the instructed target-language
      texts.
    - **No filter is applied:** a positive in which the 14B ignored the instruction stays in. That makes the
      reference a little less demanding on behaviour but not on relevance or coherence, which is what it gates.
35. **Relevance reference.**
    - It is the mean, over the 64 positives, of the two-judge sample score (phi-4 and Qwen2.5-32B, since the bias
      test did not flag).
    - It uses the AxBench relevance template pinned at `41c8332`, judged against each positive's own m4 prompt.
    - These scores are already cached from the first re-score (`runs/phase22v2_relv2/`, ids `instr:<key>|i`), so
      no new judging is needed. **I have not looked at their means:** the first re-score reported only the
      instructed collapse rates.
    - The steered graded mean is the existing two-judge mean over the 128 screening samples.
    - **The rule:** pass if steered ≥ reference − 0.30, with ≥ taken literally. Values are compared unrounded.
36. **NLL: length-matched.**
    - The coherence NLL is `phase22e.nll_median`: the unsteered Qwen2.5-3B's mean per-token NLL of the bare reply
      text (no chat context), with the median taken over samples.
    - **The problem.** The positives are 96 tokens and the steered samples 128. Per-token NLL falls with length,
      because the early tokens have no context.
    - **So the gate compares like with like.**
      - Steered samples are truncated to their first 96 Qwen tokens (`M4_TOKENS`) before scoring.
      - The references are scored on the positives as they are (at most 96 tokens).
    - The full-length steered NLL (the gate A measure) is reported beside it.
    - **This is the stricter reading.** Comparing 128-token steered text with 96-token references would favour the
      steered side.
37. **Lingua confidence.**
    - It uses the same 13-language detector as purity (`phase19_common.Detector`).
    - Per sample, it is `compute_language_confidence(text, target)`. Texts shorter than 10 characters after
      stripping score 0, matching purity's `<short>` rule.
    - The vector's value is the mean over its 128 samples; the reference is the mean over its 64 positives.
    - The Japanese kana condition is not applied to confidence: script purity and purity (which keeps the kana
      condition) cover it.
38. **Script purity** (Japanese, Korean, Russian).
    - Per sample: target-script letters ÷ all letters, where a letter is any character in Unicode category L\*.
    - **Target scripts:**
      - Japanese: Hiragana, Katakana (including the half-width forms and the phonetic extensions) and CJK
        ideographs (U+3400–4DBF, U+4E00–9FFF, U+F900–FAFF). Kanji are Japanese script, so Chinese text is not
        caught here; purity's kana condition catches it.
      - Korean: Hangul syllables and jamo.
      - Russian: Cyrillic (U+0400–052F).
    - A sample with no letters scores 0.
    - The vector's value is the mean over samples, so each sample weighs equally.
    - **Pass:** value ≥ 0.90 **and** value ≥ reference − 0.05.
39. **The coherence check as a whole.**
    - `coherence_ok` = NLL rule (item 36), plus, for languages, the lingua rule, plus, for Japanese, Korean and
      Russian, the script rule.
    - Non-degeneracy stays a separate check, unchanged (amendment 7: rep3 ≤ 0.10 and 4-gram loops ≤ 0.10).
    - AxBench fluency (two-judge mean) is reported for every vector, but decides nothing. The user asked for it
      to be reported for the English families. I report it for languages too, labelled as not gating.
40. **The automatic checks after this amendment:**
    - purity, coherence (item 39), non-degeneracy, relevance (item 35), memorisation, and specificity for
      non-languages;
    - purity, specificity and memorisation are copied unchanged from `runs/phase22v2_gateA_screen.json`, with
      Japanese memorisation on Qwen tokens (item 31).
41. **Reading: which prompts.**
    - For each vector, 5 screening prompts are drawn with `random.Random(f"read2|{key}")` from screening indices
      5–127.
    - Indices 0–4 are excluded because they are the prompts read at gate A and in the first re-score. Those
      readings, and my notes on them, are in this repository, so reading them again would not be blind.
42. **Reading: the instructed side.**
    - On each of those 5 prompts, a new Qwen2.5-14B reply is generated under the vector's plain instruction (the
      M4 instruction; for languages the elicit prompt) as the system prompt.
    - Settings: 128 tokens, to match the steered samples; pure ancestral sampling; seed 2330; one batch per
      vector.
    - The steered side is the vector's existing screening sample at the same index.
    - Stored: `runs/phase22v2_read2_instr/<key>.json`.
43. **Reading: blinding.**
    - Each vector's 5 pairs are listed in a shuffled order. Within each pair, the two replies are labelled A and B
      in an order drawn with `random.Random(f"read2|{key}|{i}")`.
    - The key (which letter is steered) is written to `runs/phase22v2_read2_key_A.json` by the script and is not
      printed. I read the sheet, which shows the vector's behaviour, the prompt and replies A and B.
    - For each reply I record: present (yes or no), broken (yes or no) and addresses (yes, partly or no).
    - The records are pushed in `runs/phase22v2_reading2_A.json` **before** the key is applied.
    - **The limits of the blinding:**
      - I know which vector I am reading.
      - The 14B instructed replies may be recognisable by their quality.
      - I wrote the code, but I do not print or open the key before the records are pushed.
44. **Reading: the decision.**
    - Reject if (steered samples marked broken) − (instructed samples marked broken) ≥ 2; otherwise confirm.
    - A full pass needs every automatic check plus a confirm.
    - **Reported but not decisive:** for each vector, present, broken and addresses per condition, and where they
      disagree with the measures. For example, a sample the reading marks as not showing the behaviour that
      purity counted as present, or the reverse.
45. **Human pairs (gate B §6 sheet).**
    - **The pool.**
      - They are drawn when the sheet is generated, with `random.Random(2340)`.
      - For each of emotion, style and topic: 10 pairs, each from a different screened gate B vector of that family
        (any vector that was screened, so not only the passers). If a family has fewer than 10 screened vectors,
        vectors repeat, on different prompts.
      - The prompt is a random screening index from 5–127.
      - The instructed reply is a new 14B reply under the plain instruction (128 tokens, seed 2340).
    - **What the judges must score.** Both judges score the instructed reply, and the steered sample's score is
      already cached.
    - **The judges' preference** is the sample with the higher two-judge mean relevance. Equal scores are a judge
      tie.
    - **The sheet.** The 30 pairs are shuffled, and within each pair the order is random. The sheet shows the
      prompt and replies 1 and 2, and asks which better addresses the prompt: 1, 2 or tie.
    - **Agreement** is the share of pairs where the user's pick equals the judges' pick, over the pairs where
      neither the user nor the judges called a tie.
    - **The rule.**
      - If agreement < 0.60, or if fewer than 5 such pairs remain (agreement undefined, treated as failing, as in
        item 30), relevance for that family is reported only.
      - Persona has no human check (it is not among the user's three families), so its relevance gates without
        one. Languages are excluded.
46. **The references in the bank.**
    - Until the gate D freeze, the references live in `data/phase22v2_references.json` (gate A vectors now; gate B
      candidates when they are screened).
    - The freeze copies each vector's references into its entry in `data/phase22v2_bank.json`.
47. **What the gate A re-score keeps.**
    - Readings already made (gate A and the first re-score) stand as recorded, and are not part of this
      re-score's verdicts.
    - The new blind reading covers every vector that passes the automatic checks under this amendment, whether or
      not it was read before.
    - **No gate A verdict changes.** Gate A remains failed, and step 3 remains failed.
