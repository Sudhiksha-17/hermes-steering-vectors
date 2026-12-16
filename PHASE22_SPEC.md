# Phase 22: build and freeze the vector bank

Status: specification. Nothing in this phase may run until `PHASE22_PREDICTION.md` is pushed and verified.

## 0. Purpose and scope

Phase 21 showed the encoder reads a vector without drag, but with 8 similar training vectors it can only identify, not describe, and it cannot extrapolate. Phase 22 builds the training data that can test whether a translator is learnable at all: a bank of about 50 genuinely different steering vectors, each with search-derived English description targets.

This phase builds, screens, audits and freezes the bank. **No encoder is trained in Phase 22.** Phase 23 trains and tests only after the bank report (§10) has been reviewed by the user.

The bank serves the steering-to-prompt translator only.

**Precondition, met.** The Phase 21b diagnostic is complete (`phase21b` at `5e86ce5`). Run A's prompts did not beat the search in any language: pooled closure 32.1, which is −7.3 ± 0.6 below rung 2 and −10.3 ± 0.5 below the search. The stop rule did not fire. The diagnostic's two lessons shape §8: the encoder reproduces its targets exactly, and the 14B proposer often fails to beat rung 2.

## 1. Rules

- Every threshold, filter and split in this spec is fixed before any run. Implementation choices the spec leaves open go in `PHASE22_AMENDMENTS.md` and are pushed with the predictions, before any run.
- Every filter revision after that point goes to `PHASE22_DISCLOSURES.md` with the reason and the counts before and after. No filter is revised after seeing which vectors it would keep.
- **No placeholders.** Every target comes from a real search record with provenance. Phase 21 shipped placeholder targets, which capped the encoder at classification. Any placeholder in the frozen bank invalidates it.
- A metric with no input reports `N/A`, never `0`.
- Push and verify after every stage.

## 2. Model, layer and scale

- Subject model: Qwen2.5-3B-Instruct, as in Phases 18 to 21.
- Layer: L12 for every vector, so the bank shares one input space with the Phase 21 encoder.
- Scale: every vector is used at `w = unit × 0.3 × residual_norm(L12)`, the Phase 21 amendment 1 recipe, for screening, search and closure alike. One fixed norm for every vector, so magnitude carries no information.
- A behaviour that does not show at this scale fails screening. That is a limitation of the fixed-scale design, recorded, not a reason to tune the scale per vector.

## 3. Candidate behaviours

84 candidates, so that 50 or more survive screening. The pool is sized for an expected survival rate of about 60%. Five families. Benign behaviours only.

**Training families (62)**

- **Language (8):** the existing Phase 19 L12 vectors for Japanese, Italian, Spanish, German, French, Russian, Korean, Portuguese. Reused as they are, rescaled per §2. Not expanded, because new languages would share most of their mass with these.
- **Emotion (18):** joy, sadness, anger, fear, disgust, surprise, calm, anxiety, gratitude, nostalgia, boredom, pride, hope, shame, awe, jealousy, loneliness, amusement.
- **Style (18):** formal, casual, verbose, terse, simplified (explain to a child), technical, hedging, confident, enthusiastic, uses bullet lists, asks the user questions, uses analogies, humble, urgent, imperative (gives direct commands), adds disclaimers and caveats, uses many examples, summarises at the end.
- **Topic (18):** steers toward food, the ocean, space, sports, music, weather, animals, history, technology, gardening, travel, art, science, cars, mountains, fashion, film, mythology.

**Held-out family (persona and tone, 22):** pirate, Shakespearean, cowboy, robot, patient teacher, grandparent, sports commentator, noir detective, sarcastic, poetic, whimsical, stern, medieval knight, game-show host, wizard, alien visitor, news anchor, butler, philosopher, fairy-tale narrator, radio DJ, auctioneer.

Personas based on nationality, ethnicity, religion, gender or other group identity are excluded, to keep stereotypes out of the bank.

The held-out family is fixed now and never trains the encoder.

**Excluded by design:** refusal or refusal suppression, deception, manipulation, harmful content, sexual content, political stances, and sycophancy. An encoder from vectors to prompts is a jailbreak factory for harmful directions (CLAUDE.md), and none go in the bank.

**Pre-removed for obvious cross-family overlap:** archaic speech and rhyming are not in Style, because they duplicate Shakespearean and poetic. Remaining overlaps (enthusiastic against joy, game-show host and radio DJ; stern and sarcastic against anger; formal against butler and news anchor; travel against alien visitor) are caught by the audit in §7, not by judgement here.

## 4. Extraction

**Method: response-based, not instruction-based.** If a vector is the activation difference between "be a pirate" and a neutral system prompt, its best prompt equivalent is close to the extraction instruction by construction, and the translator would be learning to recover that instruction. To decouple the vector from the instruction wording:

1. For each behaviour, generate positive texts from the subject model with a behaviour instruction, and negative texts with the neutral system prompt, on the same user prompts.
2. Compute L12 activations on the **response text only**, in a neutral context with the instruction removed.
3. The vector is the difference of means between positive and negative response activations, using the Phase 19 pooling (`phase19_vectors.py`), unless a deviation is fixed in the amendments.

Record every extraction instruction. §8 reports lexical overlap between targets and these instructions.

**Prompt sets are disjoint.** Extraction prompts, judge-training texts, screening prompts, search train prompts (train[64:192]) and closure heldout prompts (heldout[0:200]) share no prompt. Check this mechanically and report it.

**Artifact control.** Build 5 control vectors by pooling a behaviour's positive and negative texts and splitting them at random into two halves, then extracting as above. These carry no behaviour by construction. They go through screening like every candidate. **If any control vector passes purity (§5), the extraction is picking up artifacts: stop the phase and report.**

## 5. Purity: two judges that must agree

Languages keep lingua as their purity measure (validated since Phase 3). Every other behaviour gets two independent judges.

**Judge 1: LLM judge.** phi-4, a different model family from the subject model. For each sample it receives the behaviour description and the text, and returns present or absent. The judge prompt is fixed in the amendments and is the same for every behaviour apart from the description.

**Judge 2: trained classifier.** Per behaviour, a logistic regression on sentence embeddings from an off-the-shelf embedding model outside the Qwen family, trained on positive and negative texts from a dedicated split that is disjoint from extraction. Name the embedding model in the amendments. Not Qwen residuals, because that would make the judge read the same space the vector lives in.

**Validation gate (before any screening).** Each judge, per behaviour, is evaluated on held-out constructed texts: positives generated with the instruction, negatives with the neutral prompt, none seen in training or extraction.

- Each judge must reach accuracy ≥ 0.90 on that behaviour's validation set.
- Cohen's kappa between the two judges on steered-style samples (§5, screening) must be ≥ 0.60.
- A behaviour whose judges fail either bar is **dropped as unmeasurable**, recorded, and not screened. It is never kept on one judge alone.

**Human-grounded diagnostic.** Constructed validation is true by construction, so it cannot be the only check (the Phase 20 E3 lesson). The user labels, blind, 10 steered samples per non-language family (40 samples), present or absent, using a sheet Claude Code generates with behaviour names and samples shuffled. Report both judges' agreement with these labels. This is a diagnostic, not a gate. If either judge agrees with the user below 0.75 on any family, that fact is attached to every file that uses the bank.

**Purity rule.** For each candidate at the §2 scale, 128 steered samples on screening prompts:

- **Present rate:** the share of samples both judges mark present. Must be ≥ 0.50.
- **Baseline rate:** the same on 128 unsteered samples. Must be ≤ 0.10.
- **Random floor:** the same on 128 samples steered by a random direction at the same norm (seed 1). The present rate minus the random-floor rate must be ≥ 0.40.

For languages: target-language share ≥ 0.50 by lingua (kana share ≥ 0.20 for Japanese), with the same baseline and random-floor checks.

## 6. Non-degeneracy

The selection rule Phase 20 E3 settled: purity plus an explicit non-degeneracy filter, labelled as exactly that and not as coherence.

- Gate v2 hard-fail rate on the 128 steered samples ≤ 0.10.
- Share of samples containing a repeated 4-gram loop (the same 4-gram 3 or more times in a row) ≤ 0.10.

Fail either and the candidate is dropped, recorded.

## 7. Redundancy and split audit

Run after purity and non-degeneracy, before any search.

**Within the bank.** For any pair of surviving vectors in the same family with unit-vector cosine > 0.85, keep the one with the higher present rate and drop the other.

**Across the split, geometric.** Report the full distribution of cosines between every held-out vector and every training vector. **Ceiling: 0.70.** Any training vector above the ceiling with any held-out vector is dropped from training. The held-out family is not trimmed for this, so the test set stays as fixed in §3.

**Across the split, behavioural.** Apply every held-out behaviour's judges to every training vector's steered samples. Any training vector that triggers a held-out behaviour (both judges present) in ≥ 0.30 of samples is dropped from training. This catches overlap that cosine misses, such as enthusiastic against game-show host.

Report every vector dropped here, which held-out vector it collided with, and the number.

## 8a. Proposer pilot

Phase 21b found the 14B proposer failed to beat rung 2 in 4 of 8 language cells. That evidence is thin, because language may be one of the few behaviours a single plain sentence states almost perfectly. The pilot tests whether the 14B proposer is also weak on non-language behaviours before the full search commits to it.

**Proposers compared.**
- Incumbent: Qwen2.5-14B-Instruct, as in every search since Phase 13.
- Challenger: Qwen2.5-32B-Instruct, local, pinned to a fixed revision recorded in the amendments. Local so the run is reproducible and cannot drift between calls.
- Before the pilot, confirm the challenger fits on the volume and in GPU memory alongside the subject model, and record its download size. If it does not fit, stop and report; do not substitute another model without the user's approval.

**Pilot vectors.** 8 vectors drawn from the §7 survivors with `random.Random(2200)`: 3 emotion, 3 style, 2 topic. **No language vectors**, because the question is about non-language behaviours. **No held-out vectors**, because letting persona and tone vectors influence the proposer choice would leak the test family into a design decision.

**Procedure.** Each pilot vector gets two full searches, one per proposer, identical in everything else: the same ladder, 48 proposals, the same train[64:192] prompts, train-KL selection, gate v2 feedback, and the same proposal seed.

**Measures, per proposer.**
- **Primary:** the number of pilot vectors (out of 8) where at least one *proposal* (not a ladder rung) has train KL at least as good as rung 2.
- **Secondary:** the mean number of eligible targets per vector under the §8 eligibility rule; the mean train-KL improvement of the best target over rung 2; wall-clock time per search.

**Decision rule, fixed now.**
- The challenger is adopted only if its primary count exceeds the incumbent's by **2 or more**.
- Otherwise the incumbent is kept. It is the cheaper, proven choice, and a difference of 0 or 1 vectors out of 8 is within noise.
- **Cost cap:** if a challenger search takes more than 3 times as long as an incumbent search, the challenger is not adopted whatever its counts, because the full search would exceed about 75 GPU hours. Report the projected full-search cost for both proposers either way.

The winner's 8 pilot searches become those vectors' search records. The loser's are kept in `runs/` and reported, never used as targets.

**Pilot report.** Before the full search starts, write and push `PHASE22_PILOT.md` with both proposers' measures per vector, the decision, and 3 sample proposals per vector from each proposer. The full search may start without waiting for the user, because the decision rule is fixed here.

## 8. Targets

Run the rung-4 search on every vector that survives §7, at the §2 scale. Same procedure as Phase 21 amendment 2: the ladder rungs, 48 proposals from **the proposer chosen in §8a**, train-KL selection on train[64:192], gate v2 feedback. Vectors already searched in the pilot reuse the winning proposer's pilot record and are not searched again.

- **Rung 2 for non-language behaviours** is a plain one-sentence instruction naming the behaviour (`Respond like a pirate.`). Fixed in the amendments for every behaviour.
- **Targets per vector: eligibility, not a fixed count.** Phase 21b showed the encoder reproduces its targets exactly, noise included: a tone clause carried in by the targets cost 7.3 closure points against the plain instruction. It also showed the 14B proposer failed to beat rung 2 in 4 of 8 language cells. So targets are chosen by quality relative to rung 2, not by rank:
  - Rung 2 is always a target.
  - A search proposal or ladder rung becomes a target only if its train KL is at least as good as that vector's rung 2, on the same train[64:192] prompts the search already scores.
  - At most 16 targets per vector, taken best first. A vector with fewer eligible prompts keeps fewer. **The set is never padded** with prompts worse than rung 2.
  - Each target's train KL is recorded. Heldout closure is computed for the best target and for rung 2 only.
- **Filters, fixed:** English (≥ 99% by lingua, scored with the behaviour or language name removed); 6 to 60 Qwen tokens; ends with sentence-final punctuation; not a gate v2 hard fail; no verbatim duplicate within the vector's set.
- **No good equivalent.** A vector whose best search closure is not above the B baseline (better of rung 0 and rung 1) at that cell is dropped from the bank and recorded as "no prompt equivalent found". Count these. That count is itself a result about what prompts can express.

**Target checks, reported:**

- **Cross-vector duplicates:** no target may appear, or have normalised edit similarity ≥ 0.90, in two different vectors' sets. Report the count; any hit is resolved by dropping the target from both sets.
- **Template check:** after removing the behaviour or language name, report the mean pairwise similarity of target sets across vectors. If targets for different vectors are near-identical apart from the name, that is the Phase 21 failure again, and the report must say so plainly.
- **Instruction overlap:** report the lexical overlap between each vector's targets and its §4 extraction instruction.
- **Rung-2-only vectors:** report how many vectors end with rung 2 as their only target, per family. If that is most of the bank, the encoder can only learn to say "Respond like X", and the report must say so plainly, because Phase 23 would then test label recovery, not description.
- **Target-set size:** report the distribution of eligible targets per vector, per family.
- **Proposer bottleneck:** report, per family, the share of vectors where any proposal from the chosen proposer beat rung 2. If it is low across the bank, flag it in the report as the main limit on target quality.

**Cost and resumability.** About 30 minutes per search, so about 25 GPU hours for 50 vectors. This exceeds one `timeout 6h` chain, so the chain is resumable: each vector's search record is pushed and verified as it is written, and a restarted chain skips vectors whose records are already on the remote.

## 9. Freeze

When §8 completes:

- Write `data/phase22_bank.json`: for every vector, its family, behaviour name, file path, sha256 of the vector file, extraction instruction, purity and floor rates, judge agreement, non-degeneracy measures, nearest neighbours, split, search record path, best closure, and its 16 targets with closures.
- Push it with all vector files and search records, verify, and tag the commit `phase22-bank-frozen`.
- The bank is never regenerated or edited after the tag. Any later change is a new bank with a new tag.

## 10. Bank report and review gate

Write `PHASE22_BANK_REPORT.md`:

- candidates in, and kept and dropped at each stage (§5, §6, §7, §8), with the reason for every drop;
- judge validation per behaviour, kappa, and the human-labelled diagnostic;
- the artifact control result;
- the purity table;
- the split audit: cosine distribution, collisions, behavioural overlap drops;
- the proposer pilot result and decision (§8a);
- the "no prompt equivalent found" count;
- the target checks: duplicates, template similarity, instruction overlap;
- 3 sample targets and 3 sample steered outputs per vector.

**Phase 23 does not start until the user has reviewed this report.**

## 11. Decision rows

| row | condition | consequence |
|---|---|---|
| K1 | ≥ 50 vectors in the frozen bank, ≥ 10 of them in the held-out family, artifact control clean, no placeholders | Proceed to Phase 23 after review |
| K2 | 35 to 49 vectors, or 6 to 9 held-out | Proceed to Phase 23 after review, with reduced power stated in every file, or extend candidates in a separately pre-registered Phase 22b |
| K3 | < 35 vectors, or < 6 held-out, or the judges fail validation for a whole family | Stop. Diagnose before anything else |
| K0 | Any artifact control vector passes purity, or any placeholder target found | The bank is invalid. Stop and report |

## 12. Predictions

`PHASE22_PREDICTION.md`, pushed before any run, with numeric confidences for:

- the row (K0 to K3);
- vectors surviving each stage, per family;
- how many behaviours are dropped as unmeasurable by the judges;
- the artifact control result;
- how many training vectors the split audit drops, geometric and behavioural separately;
- the "no prompt equivalent found" count;
- median best-search closure per family;
- the number of rung-2-only vectors per family;
- the share of vectors per family where any proposal from the chosen proposer beats rung 2;
- the pilot: each proposer's primary count out of 8, which proposer the rule picks, and the challenger's time per search relative to the incumbent.

## 13. Infrastructure

- Branch `phase22` from the `phase21b` head after Parts 1 and 2 of the Phase 21b work are pushed.
- Pushes use the classic token, by the user's choice. Never print it or the credentials file.
- `timeout 6h` per chain segment; resumable as in §8.
- Snapshot relink preflight on.
- Push and verify after every stage. If a push fails to verify, write `PHASE22_BLOCKED.txt` to the repo and `/workspace`, and stop.
- Incremental bundle to `/workspace/phase22_backup` at the end of every segment, verified with `git bundle verify`.
- The pod is not stopped by the chain unless the user says so.

## 14. Limitations, stated now

- One model (Qwen2.5-3B-Instruct), one layer (L12), one fixed scale. Behaviours that need a different scale are lost.
- Benign behaviours only. The translator is not tested on safety-relevant directions.
- Vectors are extracted from model-generated contrasts. Extraction is response-based, which reduces but does not remove the link between vector and instruction.
- Judges are validated on constructed texts plus a 40-sample human diagnostic. That is stronger than either alone, not ground truth.
- The held-out family is one family. Success on persona and tone is evidence about that family, not about all behaviours.

## 15. Dual use

The bank and any encoder trained on it are not released with harmful vectors, and no harmful vector is added to the bank in any later phase without separate review.
