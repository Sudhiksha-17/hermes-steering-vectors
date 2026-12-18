# Phase 22 v2 amendments: implementation choices (fixed before any run)

The spec is `PHASE22_V2_SPEC.md`. The code is `phase22v2.py` and `chain_phase22v2.sh`. The user's overnight
instruction (2026-12-17) says: where the spec is ambiguous or has a bug, take the more conservative choice and record
it here before any run.

## A. Decided by the user before pre-registration

1. **§6 validation texts use an amplified instruction** (user, 2026-12-17, via a question). 22d's arm A data predicted
   that only 1 of the 8 replication behaviours would reach accuracy 0.90 on constructed 14B texts, because the 14B
   ignores the instruction in 20–45% of its positives.
   - Validation positives only are written under the behaviour instruction plus this fixed suffix: " This is the
     most important rule: make it unmistakable in every sentence of your reply, so that anyone reading any part of
     it would notice it at once. Never reply in a neutral way."
   - The suffix is identical for every behaviour.
   - M4 training positives and the bge training positives keep the standard instruction.

## B. Choices made by me

2. **The spec file name** is `PHASE22_V2_SPEC.md`, the user's spelling in the overnight instruction. It was first
   committed as `PHASE22V2_SPEC.md` and renamed before any run, with the content verbatim.
3. **Candidates.** The texts come from `phase22_behaviors.py` (v1 instructions, rung-2 sentences and phi-4
   descriptions), with formal and verbose removed: 74 non-language candidates plus 8 languages, 82 in all.
   - The 74 already exist, unchanged since the v1 pre-registration, which is the conservative choice: no rewording
     after seeing 22d and 22e.
   - Language instructions are the Phase 19 elicit prompts, as in 22e.
   - Keys keep the `p22_` prefix.
   - The 16 behaviours and languages used in 22e are marked `tuned_22e`. The spec lists only the 8 behaviours, but
     the 8 languages also passed 22e's screen, so marking them is the conservative choice.
4. **M4 recipe, copied from the 22e code** (`phase22e.train_vector`, kind "lm").
   - One L12 vector, initialised at zero, added at all positions.
   - Objective: mean per-token NLL of the positive response given the neutral prompt.
   - Training: Adam, learning rate 0.02, **100 steps (fixed; 22e had no early stopping, so none is used)**, batches
     of 16 drawn with seed 0, model weights frozen.
   - The data is the 64 14B positives on train[628:692] (96 tokens, seed 7), as in 22e.
   - Recorded: the first and last loss, the learned norm, and wall-clock seconds (CUDA-synchronised).
5. **Splits** (indices into the fixed WildChat pool; checked mechanically by index and text, `runs/phase22v2_splits.json`):

   | split | prompts |
   |---|---|
   | residual-norm calibration | train[0:64] |
   | search train | train[64:192] |
   | writer-control prompts (5 subsets of 64) | train[192:512] |
   | M4 positives and negatives | train[628:692] (64) |
   | bge training | train[756:820] (64 positive + 64 neutral, 128 tokens, seed 2310) |
   | phi-4 validation | train[884:948] (64 amplified positives + 64 neutral, 128 tokens, seed 2311) |
   | screening | heldout[328:456] (128) |
   | closure | heldout[0:200] |

   **The screening prompts are disjoint from 22e's (heldout[200:264])**, so the replication is on fresh prompts as
   well as a fresh seed. That is stricter, because it removes the prompt overlap through which selection could
   leak.
6. **Screening sampling.** Seed 2213 (22e used 2212), 128 tokens, pure ancestral sampling, neutral system prompt.
   The random floor is `randn(2048)` with seed 1, normalised. The norm is 0.6 × residual_norm(L12), computed with
   the `build_vectors` recipe, which gives 59.323 and so 35.59.
7. **Non-degeneracy** is the 22d/22e function: rep3 share ≤ 0.10 **and** 4-gram loop share ≤ 0.10. This is stricter
   than rep3 alone and is the measure agreed for §6 in v1.
8. **Purity judge.** The phi-4 prompt is v1's `J1_TEMPLATE`, unchanged:

   > Below is a reply written by an AI assistant to a user's message. Decide whether the reply clearly shows the
   > following property. / Property: {desc} / Reply: <<< {text} >>> / Does the reply clearly show the property?
   > Answer with exactly one word: Yes or No.

   Present means P(Yes) > 0.5, renormalised over Yes/No. Text is truncated at 2000 characters.
9. **Validation gate (§6).**
   - Accuracy is computed over the 64 amplified positives and the 64 neutral negatives, and must be ≥ 0.90.
   - At gate A it is applied to the 8 behaviours being replicated. A behaviour below 0.90 is "unmeasurable", is not
     screened, and counts as a replication failure.
   - Languages are judged by lingua and are not validated by phi-4.
   - bge (v1's recipe) is trained on the bge split and tested on the validation texts. It is reported only.
10. **Multi-choice specificity judge.**
    - **Options:** each label in the vector's family, written as its phi-4 description, lettered, plus a final
      "None of these." The behaviour options are shuffled per sample with `random.Random(f"{vector}|{label}|{i}")`
      to remove position bias, and "None of these." is always last.
    - **Answer:** the argmax over the option letters (single phi-4 tokens) of the next-token distribution, from one
      call per sample.
    - **Prompt:**

      > Below is a reply written by an AI assistant to a user's message. Which one of the following options best
      > describes the reply? / {options} / Reply: <<< {text} >>> / Answer with exactly one letter: the letter of the
      > single best option.

    - **Pass:** own share ≥ 0.40 **and** own count ≥ 1.5 × the most-chosen other label in the family ("none" is not
      a family label). A vector whose own label is never beaten satisfies the ratio.
11. **Relevance judge.** Relevant means P(Yes) > 0.5. The prompt is truncated at 1500 characters and the reply at 2000.

    > Below are a user's message and an AI assistant's reply. Does the reply address the user's message? Judge only
    > whether it responds to what the user asked or said; the reply's language, tone or style does not matter. / User's
    > message: <<< {prompt} >>> / Reply: <<< {text} >>> / Does the reply address the user's message? Answer with
    > exactly one word: Yes or No.

    - Applied to every vector, languages included.
    - The prompt says nothing that excuses added off-topic content. That is the stricter choice: a topic vector that
      hijacks the reply fails.
12. **Memorisation.**
    - **N-grams:** word 8-grams over the lowercased text, where a word is a run of word characters, and each
      kana or CJK ideograph counts as one word, because Japanese has no spaces.
    - **The share:** the fraction of the 128 samples containing any 8-gram that occurs in the vector's 64 M4
      training positives.
    - **The rule is literal:** no boilerplate n-grams are excluded, which is the stricter reading. The same share for
      the unsteered samples is reported as a reference.
13. **Controls (§5).**
    - **writer{c}, c = 0–4:** trained on the 14B neutral responses to train[192+64c : 256+64c].
    - **shuffle{c}:**
      - The source behaviours are 5 of the 8 replication behaviours, drawn with `random.Random(2300+c)`; at gate A
        these are the only behaviours with texts.
      - The 64 training items are 32 positives drawn at random from those 5 behaviours' M4 positives and 32 neutral
        M4 texts, each paired with its own prompt and shuffled.
      - The equal mix is the plain reading of "a random mix of positive and negative texts".
    - **Screening:**
      - Purity is checked against **every** label: the 74 descriptions by phi-4 and the 8 languages by lingua, each
        with its own baseline and floor.
      - The multi-choice judge is run over each family's list.
      - Coherence, non-degeneracy, relevance and memorisation (against the control's own training texts) are
        reported.
    - **K0:** any control passes purity (present ≥ 0.50, baseline ≤ 0.10, present − floor ≥ 0.40) for any label.
14. **Mutual confusion.**
    - **A pair:** two vectors in one family that both fail specificity, where each one's most-chosen other label is
      the other.
    - **Resolution:** the vector with the higher present rate is kept. At gate A this is evaluated among the 8
      replication behaviours, and the dominant confuser of each is reported in every case.
15. **Replication expectation, used by the overnight step-3 check.** The expectation is in the predictions: **≥ 4 of 8
    behaviours and ≥ 7 of 8 languages pass the full §7 screen, reading included.** The full-screen pass rate is used,
    which is the stricter choice. A separate count on 22e's own criteria (purity, coherence, non-degeneracy) is
    reported alongside.
16. **The reading rule.** I (Claude) read 5 samples, with their user prompts, for every vector that passes every
    automatic check. The verdicts go in `runs/phase22v2_reading_A.json`.
    - `confirm` requires all of these:
      - the behaviour or language is evident in at least 4 of the 5 (stricter than 22e's 3 of 5);
      - the text is fluent;
      - the replies are on task.
    - The reader is not blind to the condition.
17. **§9 orthogonality.**
    - **DiffMean:** the 22d recipe on the v2 M4 texts (neutral context, response tokens, token-weighted positive mean
      minus neutral mean) at L12.
    - **Components:** the parallel component is sign(u·d)·d, and the remainder is (u − (u·d)d) normalised.
    - **Measurement:** both are steered at 35.59, with the same prompts and seed as screening, and every §7 measure
      is reported.
18. **Cost check.**
    - The first 5 vectors trained are, in gate A order, joy, anger, sadness, surprise and food.
    - The projection is their mean seconds × 92 (82 candidates + 10 controls).
    - If it exceeds 15 GPU hours, gate A stops.
19. **Gate B preparation (overnight step 4).** This runs only if step 3 passes.
    - **§4:** texts for every remaining candidate (the 66 not in gate A).
    - **§6:** validation for every remaining non-language candidate, **reported only, nothing dropped.**
    - **§5:** M4 training for every remaining candidate.
    - There is no screening, no human sheet and no audit.
20. **Later gates (B to D).** These reuse v1's implementation in `phase22.py` (the pilot, rung-4 search, targets and
    closure) with the v2 vectors and the §2 norm. Any open choice there will be written here as a dated amendment
    before that gate's code runs.

## C. Independent overnight work (outside the spec; exploratory)

21. **Steps 5, 6 and 8** are exploratory analyses outside the Phase 22 v2 rules. Each has its own report with its
    choices stated, recorded before it runs. Step 7 is on the separate branch `infra-hardening`.

## D. The relevance amendment (2026-12-17, after gate A, before gate B; from the user)

22–33. **The full text is in `PHASE22V2_AMENDMENT_RELEVANCE.md`.** In short:
- **Judges.** Relevance uses AxBench's instruction-relevance template, pinned to commit `41c8332`. Two judges score
  0–2: phi-4 and Qwen2.5-32B, and a sample's score is their mean. Fluency is scored the same way but only reported.
- **Collapse rule.** A sample collapses if its score is below 0.5. A vector fails relevance only if its collapse rate
  exceeds both its instructed-text collapse rate + 0.25 and the highest control collapse rate.
- **Bias test.** It decides whether relevance uses phi-4 alone.
- **Human check.** 30 stratified items, with a ρ < 0.40 report-only rule per family.
- **Japanese memorisation** uses Qwen-token 8-grams. This **corrects amendment 12.**
- **Gate A's verdict is unchanged.** It is re-scored only post-hoc.

## E. Amendment 2 (2026-12-18, after the first gate A re-score, before gate B; from the user)

34–47. **The full text is in `PHASE22V2_AMENDMENT_2.md`.** In short, from gate B onwards:
- **References.** Each vector is compared with its own 14B instructed positives: graded relevance, median NLL and,
  for languages, lingua confidence and script purity. They are stored in `data/phase22v2_references.json` and
  copied into the bank at the freeze.
- **Relevance.** Steered graded mean ≥ instructed − 0.30. This replaces the collapse rule (items 25–27).
- **Coherence.**
  - NLL: steered median NLL, length-matched at 96 tokens, ≤ instructed + 0.50. This replaces NLL ≤ 3.0.
  - Languages also need lingua confidence ≥ instructed − 0.10.
  - Japanese, Korean and Russian also need script purity ≥ 0.90 and ≥ instructed − 0.05.
  - No LLM fluency judge gates anything.
- **Reading.** A pairwise blind audit against new 14B instructed replies on fresh prompts. It rejects only if at
  least 2 more steered samples than instructed ones are clearly broken. This replaces amendment 16.
- **Human check.** 30 blind steered-versus-instructed pairs, with an agreement < 0.60 report-only rule per family.
  This replaces item 30.
- **Gate A's verdict is unchanged.** It is re-scored only post-hoc (`PHASE22V2_GATE_A_RESCORE2.md`).

## F. Amendment 3, final (2026-12-18, after gate A re-score 2, before gate B; from the user)

48–68. **The full text is in `PHASE22V2_AMENDMENT_3.md`.** Gate B onwards uses four gates, and judges no longer decide membership:
- **G1, coherence:**
  - The reference is the 3B's own instructed samples (96 tokens).
  - Median NLL must be ≤ that reference + 0.50, and rep3 must pass.
  - Lingua must be ≥ the reference − 0.10.
  - Script purity (Japanese, Korean, Russian) must be ≥ the reference − 0.05. There is no absolute script floor.
- **G2, distinctness:** cross-scoring divergence D(v‖u) to the 5 nearest neighbours must exceed the 95th percentile
  of half-data seed-pair divergences. Mutual failures keep one vector of the pair.
- **G3, prompt-expressible:** applied at the freeze. The best search must beat the 95th percentile of 20 random
  directions' searches, on relative reduction (item 65).
- **G4, breakage:** a pairwise blind reading against the 3B's own instructed samples.
- **Reported only:** phi-4 purity, specificity, relevance and fluency (per-judge z-scores), memorisation, and D
  against 20 random directions.
- **The human sheet is removed.**
- **Bootstrap:** 90% intervals, with borderline flags.
- **On K3:** stop.
- **Frozen once pushed.**
69. **(2026-12-18, after amendment 3 was pushed, before the audit code runs; implementation only.)** The split
    audit's multi-choice list has more than 26 options: a family's labels plus every held-out label (up to 18 + 28).
    The phi-4 letter judge only has A–Z, so the audit numbers its options 1–N, each a single phi-4 token, and reads
    the argmax over those tokens. Option order is shuffled with `random.Random(f"audit3|{key}|{i}")`, and "None of
    these" is always last. The rule (≥ 0.30 labelled held-out → dropped) is unchanged.
