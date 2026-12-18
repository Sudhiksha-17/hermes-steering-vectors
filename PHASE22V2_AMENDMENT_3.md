# Phase 22 v2 amendment 3 (final): judge-free bank screening, then gate B (2026-12-18)

The user wrote this amendment after reading the gate A re-score 2 (`PHASE22V2_GATE_A_RESCORE2.md`).

- **Gate A's verdict and both re-scores stay as written.** Gate A is not re-scored under this amendment.
- **What it replaces:** the v2 screening rules (spec §7, amendment items 22–33 and 34–47) for gate B onwards.
- **Frozen once pushed.** After this file is pushed, the screening rules are frozen for the rest of Phase 22 v2,
  whatever gate B shows.
- **Where the details are:** the user's text is in parts 1–8 below. My implementation choices are items 48–68,
  fixed here before anything new is computed.

## Rationale (the user's, as given; the citations are the user's and I have not checked them)

- **The translator's success criterion is KL closure, not semantic labels.**
  - The bank needs vectors that:
    - do something specific;
    - don't break the text;
    - are distinct from each other;
    - have a prompt equivalent.
  - All four can be measured from the model, without judges.
- **KL magnitude is not evidence of a real vector.**
  - Mashayekhi et al. (BlackboxNLP 2026): at coefficient 10, 9 of 20 fresh random-vector realisations had higher
    mean normalised KL than the steering vector. A single stored random realisation was unrepresentative.
  - So the tests compare where the distribution moves, not how far, and every random baseline uses about 20
    fresh directions.
- **A large shift can be degenerate flattening rather than structured redistribution** (Jafari et al. 2026,
  arXiv 2602.01716). So a coherence gate stays.
- **LLM judges agree on rankings but not on absolute levels.**
  - Two distinct judges had a raw Krippendorff's α of 0.23, and 0.85 after z-scoring (Jafari et al. 2026).
  - So judges stop deciding membership and are reported as descriptions.
- **A steering vector may not correspond to its intended concept** (Tan et al. 2024). So family labels are recorded
  as provenance: which texts the vector was trained on.

## The amendment (the user's, as given)

1. **Reference: the 3B under the instruction.**
   - The instructed reference is the 3B itself, prompted with the behaviour instruction:
     - on the same prompts;
     - at matched length (96 tokens);
     - with the same sampling settings as the steered samples.
   - All references are computed on it.
2. **Gates.** A vector enters the bank only if it passes all four.
   - **G1. Coherence (not just noisier text).**
     - Steered median NLL is at most the 3B instructed median NLL plus 0.50, at matched length.
     - rep3 non-degeneracy passes.
     - Japanese, Korean and Russian: script purity no more than 0.05 below the 3B instructed value.
     - All languages: lingua confidence at least the instructed value minus 0.10.
     - No absolute script floor.
   - **G2. Distinct from its neighbours.**
     - For each candidate, train a second M4 vector on the same behaviour, with a different seed and a disjoint half
       of its training positives. The divergence between a vector and its own retraining is the noise reference.
     - Cross-scoring divergence: D(v‖u) is the mean, over 64 samples from the model steered by v, of the per-token
       log-probability under v minus under u. That is a Monte Carlo estimate of KL(v‖u) on outputs.
     - Compute D(v‖u) for each of v's 5 nearest bank neighbours by unit-vector cosine.
     - The reference is the 95th percentile of D between seed pairs (each vector against its own retraining), over
       all candidates.
     - v passes G2 if D(v‖u) exceeds the reference for every one of its 5 neighbours.
     - **Mutual failures:** if v and u fail against each other, keep the one with the larger mean D against its
       other neighbours, and drop the other as redundant. Report every pair.
   - **G3. Prompt-expressible beyond random** (applied at the freeze, after the search).
     - Run the full rung-4 search, with the proposer chosen at gate C, on 20 fresh random directions at the §2 norm
       (seeds fixed in the amendment). Their best closures form the random null.
     - v passes G3 if its best search closure exceeds the 95th percentile of the random null.
     - Vectors that fail are kept in a separate "no prompt equivalent" set, counted and reported. They are a
       result, not discarded data, and are candidates for the out-of-distribution test in Phase 23.
   - **G4. No clear breakage (pairwise blind reading).**
     - For every vector that passes G1 and G2: 5 steered and 5 3B-instructed samples for the same prompts, shuffled
       and unlabelled.
     - Reject only if at least 2 more steered than instructed samples are clearly broken (word salad, wrong
       language, unreadable).
     - Record a guess of which sample is steered in each pair, and report how often it was right.
3. **Reported, not gating.**
   - For every vector, report and store:
     - phi-4 purity (present rate against baseline and random floor);
     - the multi-choice specificity distribution;
     - graded relevance against the 3B instructed reference;
     - AxBench fluency (English families);
     - the 3B instructed present rate;
     - memorisation;
     - D against about 20 random directions.
   - Where judges are compared across vectors, use z-scored values per judge. No judge output decides membership.
4. **Unchanged:**
   - the controls (reported; any control passing G1 to G3 is flagged in the report);
   - the split audit (geometric and behavioural, as before);
   - the held-out persona family with the topic fallback;
   - the proposer pilot, target eligibility, the freeze and the review gates.
5. **No human labels.** The human label sheet is removed from Phase 22 v2. A human check, if any, happens later on
   the translator's outputs, not on the bank.
6. **Noise.**
   - Bootstrap 90% intervals for every gating quantity: the NLL gap, each D against its reference, and the closure
     against the random null.
   - Verdicts use point estimates.
   - Any vector whose interval crosses a bar is flagged borderline in the gate reports and the bank.
7. **If gate B returns K3:** stop and report. No rule changes and no proposed threshold changes. The user decides
   the next step.
8. **Order of work.**
   1. Push and verify this amendment and updated predictions for gates B to D:
      - the G1 and G2 pass rates per family;
      - the size of the random null;
      - the expected G3 pass rate.
   2. **Gate B**, for all 66 remaining candidates and the 16 gate A vectors:
      - §4 texts;
      - M4 training (two seeds per candidate);
      - §1 references;
      - G1, G2 and G4;
      - the reported measures;
      - the split audit.

      The gate A vectors are re-screened here as ordinary gate B members on fresh samples. Their gate A verdict is
      unchanged.
   3. Write `PHASE22V2_GATE_B.md`, with:
      - pass counts per gate and family;
      - the seed-pair reference;
      - all mutual-failure pairs;
      - borderline flags;
      - the reported measures;
      - whether the persona fallback triggers.
   4. Push, verify, update the bundle, leave the pod running, and stop. Do not start gate C.

## Implementation choices (items 48–68; mine, fixed before any gate B computation)

### Samples and references

48. **Fresh steered samples.**
    - Who: every one of the 82 candidates, the 10 controls and the unsteered model.
    - Prompts: the same 128 screening prompts as before (heldout[328:456]).
    - Settings: **seed 2350** (gate A used 2213), 128 tokens, the §2 norm (35.59), all positions, neutral system
      prompt, pure ancestral sampling.
    - The raw token ids, including EOS when one is produced, are kept for D.
    - Files: `runs/phase22v2_gateB/samples/`.
49. **The 3B instructed reference (part 1).**
    - Model: Qwen2.5-3B-Instruct, unsteered, with the candidate's instruction as the system prompt, in place of the
      neutral one. Languages use their Phase 19 elicit prompt, as before.
    - Settings: the same 128 prompts, the same seed 2350, the same pure ancestral sampling, **96 tokens**.
    - **Controls** have no instruction. Their reference is the unsteered 3B with the neutral system prompt (also 96
      tokens, seed 2350): the writer controls were trained on neutral texts, and the shuffle controls on a neutral
      mix.
    - Storage: the references go in `data/phase22v2_references_3b.json`, and the freeze copies them into the bank.
      The 14B references in `data/phase22v2_references.json` stay as recorded (gate A re-score 2 only).
50. **Matched length (G1).**
    - Every G1 text measure (NLL, lingua, script) is computed on steered samples truncated to their first 96 tokens,
      against the 96-token instructed samples.
    - NLL is `phase22e.nll_median`: bare decoded text, median over samples, as in every earlier screen.
    - Lingua confidence and script purity are the amendment 2 functions (items 37–38), unchanged:
      - lingua uses `compute_language_confidence`, and texts under 10 characters score 0;
      - script purity is the share of Unicode letters in the target script, with 々 and 〆 included for Japanese.
    - rep3 non-degeneracy is the unchanged Phase 19/22 measure, on the full 128-token steered ids.
    - "Languages" means the 8 language candidates. Non-language vectors are not lingua-checked.

### M4 training and G2

51. **The bank vector and its seed pair.**
    - **The bank vector is unchanged:** the M4 recipe of spec §2 (all 64 positives, batch-order seed 0). The gate A
      vectors are reused as trained.
    - **"Two seeds per candidate":** two further half-data vectors per candidate.
      - **A:** positives 0–31, batch-order seed 1.
      - **B:** positives 32–63, batch-order seed 2.
      - Each uses the same steps, learning rate and batch size; the initialisation is zero, so the seed changes only
        the batch order.
    - **The seed-pair divergence is D(A‖B):** two retrainings on disjoint halves with different seeds.
    - **Why not the bank vector against one half-vector:** the half's data is contained in the bank vector's, so
      that pair is not disjoint, and its D would understate retraining noise.
    - **The cost of this choice:** half-data vectors are noisier than full-data ones, so this reference is, if
      anything, high, which makes G2 harder to pass. I chose the conservative side on purpose.
    - **Sensitivity (reported, not gating):**
      - D(bank‖A) and D(bank‖B) for every candidate;
      - the G2 outcome under the 95th percentile of D(bank‖A).
52. **The D estimator.**
    - Samples: v's first 64 fresh screening samples (prompts screen[0:64]); for A, 64 samples from A on the same
      prompts and seed.
    - Context: the neutral chat template.
    - Tokens: the generated tokens, including EOS when produced.
    - Per sample: the mean over tokens of log p_v(y_t) − log p_u(y_t), each with its vector at the §2 norm on all
      positions.
    - D is the mean over the 64 samples.
53. **Neighbours.**
    - The pool is the 5 nearest by unit-vector cosine among the 82 candidates: every family and both splits,
      whatever their other gates show. The bank does not exist until the freeze, so the candidate pool stands in
      for it, and the result does not depend on processing order.
    - Controls get their 5 nearest candidates from the same pool.
54. **G2 verdict and mutual failures.**
    - v fails against u if D(v‖u) ≤ reference.
    - When v fails against u, D(u‖v) is also computed, even if v is not among u's 5 nearest.
    - **A mutual failure** is when both directions fail.
    - **The winner** is the vector with the larger mean D over its other nearest neighbours (its 5 nearest, minus
      the partner). It is excused that failure; the loser is "redundant".
    - **One-sided failure:** when only v fails against u, v fails G2.
    - **v passes G2** if every one of its 5 neighbours either exceeds the reference or is a mutual pair that v won.
      Pairs are resolved independently.
    - Every failing pair is reported, with both D values.

### G4 reading

55. **The blind reading.**
    - Who: every vector that passes G1 and G2.
    - Prompts: 5 drawn with `random.Random(f"read3|{key}")` from screening indices 5–127.
    - Each pair: the steered sample truncated to 96 tokens, so length does not reveal it, and the 3B instructed
      sample.
    - Order: pair order and A/B position come from seeded RNGs. The key is written to a file and not printed.
    - Records: per sample, broken (yes/no), behaviour present and addresses the prompt. Per pair, my guess of which
      is steered.
    - The readings are pushed before the key is applied.
    - Reject only if steered broken − instructed broken ≥ 2.
    - The reader is Claude.

### Reported measures

56. **What is reported, and on what.**
    - **Random directions:** 20 Gaussian directions, `torch.Generator().manual_seed(s)` for s = 3000–3019, at the
      §2 norm.
    - **Random floor for phi-4 purity:** pooled from 32 samples per direction. Direction j uses screening prompts
      32·(j mod 4) to 32·(j mod 4)+31, seed 2350, 128 tokens.
    - **D against random:** D(v‖r_j) against the same 20 directions, reported as mean, minimum, and the share above
      the seed-pair reference.
    - **phi-4 present rate:** on the steered samples, the unsteered samples, the pooled random floor and the 3B
      instructed samples.
    - **Multi-choice specificity:** over the vector's family, as before.
    - **Graded relevance and AxBench fluency:** phi-4 and Qwen2.5-32B, at commit `41c8332`.
      - Relevance is scored on both the steered and the instructed samples. Fluency is scored on English families
        only.
      - Both sides are at 96 tokens.
      - Cross-vector comparisons use per-judge z-scores (across all vector and reference items of that judge and
        task).
    - **Memorisation:** word 8-grams, and Qwen-token 8-grams for Japanese (relevance amendment).
    - **§6 validation** of the 66 remaining non-language candidates: run and reported.
      - **The K3 clause "phi-4 fails validation for a whole family" is reported but does not trigger,** because
        phi-4 no longer decides anything.
57. **Controls.**
    - G1 is against the unsteered reference (item 49); G2 is against their nearest candidates.
    - A control passing G1 and G2 is flagged.
    - Purity against every label is still computed and reported.
    - **The purity clause of row K0 becomes a flag** under part 3. The placeholder-target clause of K0 stays.

### Audit, fallback and rows

58. **Within-family cosine redundancy** (spec §8, cosine > 0.85, decided by purity) is superseded by G2. The cosines
    are still reported.
59. **The split audit**, unchanged as the user asked, runs on the training vectors that pass G1, G2 and G4.
    - **Geometric:** any held-out-to-training cosine > 0.70 drops the training vector.
    - **Behavioural:** the multi-choice judge on each training vector's first 32 fresh steered samples.
      - The list is its family's labels, plus every held-out label, plus "none". Languages get the held-out labels
        plus "none".
      - Labelled held-out in ≥ 0.30 of samples → dropped.
    - **This is the one place a judge still changes membership.** It moves vectors off the training side; the user
      kept it unchanged explicitly, and the report says so.
60. **Fallback.** If fewer than 6 persona vectors pass G1, G2 and G4, the 6 fallback topics move to held-out before
    the audit: mythology, gardening, film, mountains, cars and fashion (those that survived).
61. **Rows at gate B.**
    - Count: survivors of G1, G2, G4 and the audit. G3 comes later, and can only lower the count.
    - **K3** (stop and report) if fewer than 35 survive, or fewer than 6 are held out even with the fallback.

### Noise

62. **Bootstrap.** 1000 resamples, seed 2360, percentile 90% intervals.
    - **NLL gap:** steered and instructed samples resampled independently; the interval is of the median
      difference.
    - **Lingua and script gaps, and the rep3 share:** the same.
    - **D − reference:**
      - v's 64 per-sample values are resampled;
      - the reference is recomputed on a resample of the candidates' seed-pair D values.
    - **G3:**
      - v's statistic is resampled over the 200 heldout prompts;
      - the null's 95th percentile is resampled over the 20 directions.
    - Borderline: the interval crosses the bar. Verdicts use the point estimate.

### G3, fixed now and applied at the freeze

63. **Null directions:** seeds 3100–3119 (`torch.Generator().manual_seed(s)`, `randn(2048)`), at the §2 norm. They
    are disjoint from the reported-measure directions (3000–3019).
64. **Null search:**
    - The full rung-4 search with gate C's proposer, as for a bank vector: 48 proposals, train[64:192], train-KL
      selection, gate v2 feedback.
    - The proposer never sees which behaviour a vector encodes (rung4.py), so it is equally blind for the null.
    - A random direction has no rung 2. Its best is the rung-4 proposal with the lowest train KL among those passing
      the §11 target filters.
65. **The closure statistic for G3** is the relative reduction 100·(B − KL_best)/B on heldout[0:200]. B is the
    vector's own min(rung 0, rung 1) KL, and KL_best is the heldout KL of its best target.
    - **Why not 100·(B − KL)/(B − F):** that closure is undefined for the null. A random direction's own B is
      itself a draw from the distribution F averages, so B − F is near zero and of either sign.
    - **This departs from the wording "best search closure".** I judged it necessary to make G3 computable. The
      F-based closure is still reported for every bank vector.
    - v passes G3 if its statistic exceeds the 95th percentile (`numpy.percentile`, linear) of the 20 null values.
66. **No prompt equivalent.** Vectors that fail G3 go to `no_prompt_equivalent` in the bank file, with their search
    records. They are counted per family and are not targets.

### Bookkeeping

67. **Order inside gate B:**
    1. texts and validation (14B, phi-4);
    2. training of the A and B vectors (and M4 for the 66);
    3. samples (steered, instructed, A, random);
    4. G1;
    5. D and G2;
    6. the reported judges;
    7. the reading sheet, my blind reading pushed, then unblinding;
    8. fallback and split audit;
    9. report.

    Every stage pushes and verifies; `PHASE22V2_BLOCKED.txt` on failure.
68. **Code:** `analysis/gateB.py`. It uses the unchanged helpers in `phase22v2.py`, `analysis/amendment2.py` and
    `analysis/relevance_v2.py`. `phase22e.train_vector` gains a `seed` argument whose default (0) reproduces every
    existing vector.
