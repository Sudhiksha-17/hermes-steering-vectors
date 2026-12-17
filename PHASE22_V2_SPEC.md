# Phase 22 v2: build and freeze the vector bank with trained vectors

Status: specification. Nothing may run until `PHASE22V2_PREDICTION.md` is pushed and verified. Branch `phase22v2` from `phase22e` (`2dc9a8b`).

## 0. Why v2

- **Phase 22 v1 stopped at K3.** Qwen-3B often ignored behaviour instructions, and difference-of-means vectors did not steer at the fixed scale.
- **Phase 22d** showed that DiffMean vectors either do nothing (α ≤ 0.6) or break the text (α ≥ 1.0). Only language steered coherently.
- **Phase 22e** found one working setting: vectors trained with the language-modelling objective on 14B-written positives (M4), steered at L12, α0.6, all positions. 8 of 8 behaviours (excluding formal and verbose) and 8 of 8 languages passed coherently, and every pass was read.

v2 builds the bank on that method. It also adds controls for five alternative readings of the 22e result:

1. M4 is a small fine-tune rather than an interpretability direction (a framing question, §15);
2. it learned the 14B writer's style rather than the behaviour (§5, controls);
3. the judge reads surface cues rather than distinct behaviours (§6, §7 specificity);
4. 22e selected the best of many cells on the same behaviours (§7, replication);
5. coherent text is not the same as on-task text (§7, relevance).

This phase builds, screens, audits and freezes the bank. **No encoder is trained.** Phase 23 starts only after the user reviews the bank report.

## 1. Rules

- Every threshold, filter and split here is fixed before any run. Implementation choices the spec leaves open go in `PHASE22V2_AMENDMENTS.md`, pushed with the predictions.
- Filter revisions after that point go to `PHASE22V2_DISCLOSURES.md` with the reason and counts before and after. No filter is revised after seeing which vectors it keeps.
- **Reading rule.** No pass is accepted until samples are read. For every vector that passes §7, read 5 samples. If the reading rejects it, the reading decides, and both are reported.
- **No placeholders.** Every target comes from a real search record with provenance.
- A metric with no input reports `N/A`, never `0`.
- Push and verify after every stage.

## 2. Model, method and scale

- **Subject model:** Qwen2.5-3B-Instruct.
- **Method: M4, exactly as in 22e.** A single L12 vector trained by gradient descent to raise the likelihood of the 14B-written positive responses given the neutral prompt. Hyperparameters, steps and stopping rule are copied from the 22e code and recorded in the amendments; they do not change per vector.
- **Every vector uses M4, languages included,** so the bank shares one construction method. The Phase 19 DiffMean language vectors are not reused.
- **Scale:** the unit direction at `0.6 × residual_norm(L12) = 35.6`, all positions, for every vector, in screening, search and closure. One norm, so magnitude carries no information. A behaviour that does not show at this norm fails screening; the norm is not tuned per vector.

## 3. Candidates

**Training families (60)**

- **Language (8):** Japanese, Italian, Spanish, German, French, Russian, Korean, Portuguese.
- **Emotion (18):** joy, sadness, anger, fear, disgust, surprise, calm, anxiety, gratitude, nostalgia, boredom, pride, hope, shame, awe, jealousy, loneliness, amusement.
- **Style (16):** casual, terse, simplified (explain to a child), technical, hedging, confident, enthusiastic, uses bullet lists, asks the user questions, uses analogies, humble, urgent, imperative, adds disclaimers and caveats, uses many examples, summarises at the end. **Formal and verbose are dropped:** their judges fire on 66% and 44% of unsteered replies (22d), so purity cannot be measured.
- **Topic (18):** food, the ocean, space, sports, music, weather, animals, history, technology, gardening, travel, art, science, cars, mountains, fashion, film, mythology.

**Held-out family (22): persona and tone.** Pirate, Shakespearean, cowboy, robot, patient teacher, grandparent, sports commentator, noir detective, sarcastic, poetic, whimsical, stern, medieval knight, game-show host, wizard, alien visitor, news anchor, butler, philosopher, fairy-tale narrator, radio DJ, auctioneer. Untouched by any tuning in 22d or 22e.

**Fallback held-out set, fixed now.** If fewer than 6 persona vectors survive §7, these 6 topics move from training to held-out before any search: **mythology, gardening, film, mountains, cars, fashion.** None was used in 22d or 22e. This is a within-family test and weaker than a family hold-out; the report must say so if it triggers.

**Behaviours used in 22e tuning** (joy, anger, sadness, surprise, food, space, ocean, enthusiastic) stay in training, and are marked in the bank.

**Excluded:** personality traits (they overlap the training families directly), refusal or refusal suppression, deception, manipulation, harmful content, sexual content, political stances, sycophancy, and personas based on nationality, ethnicity, religion, gender or other group identity.

## 4. Texts and prompt sets

- **Writer:** Qwen2.5-14B-Instruct. For each behaviour, positive texts (behaviour instruction) and negative texts (neutral system prompt) on the same user prompts.
- **Splits per behaviour,** mechanically disjoint and checked: M4 training positives; judge-validation texts; screening prompts; search train prompts (train[64:192]); closure heldout prompts (heldout[0:200]). Report the check.
- Counts per split are fixed in the amendments.

## 5. Vectors and controls

**Training.** Train one M4 vector per candidate. Record steps, final loss and wall-clock time for each.

**Cost check first.** Train the first 5 vectors, project the total time for all candidates and controls, and write it to the chain log. If the projection exceeds 15 GPU hours, stop and report before continuing.

**Control vectors, trained with the identical recipe:**

- **Writer-style controls (5):** each trained on 14B *neutral* responses only, on 5 different prompt subsets. These test whether M4 learns the writer's style.
- **Shuffled-label controls (5):** each trained on a random mix of positive and negative texts drawn from 5 behaviours. These test whether training on a muddled target still yields something a judge accepts.

Controls go through the full §7 screen against **every** behaviour label, using the multi-choice judge (§6). **If any control passes purity for any behaviour, row K0: stop and report.** If controls pass coherence but nothing else, that is expected and is reported.

## 6. Judges

- **Purity judge: phi-4.** For each sample it receives a behaviour description and the text, and returns present or absent. The prompt is fixed in the amendments.
- **Validation gate.** Before screening, phi-4 is evaluated per behaviour on held-out constructed 14B texts. Accuracy must be ≥ 0.90, or the behaviour is dropped as unmeasurable, recorded, and not screened.
- **bge classifier:** trained per behaviour on a dedicated split and reported alongside phi-4. It does not decide.
- **Multi-choice specificity judge: phi-4.** For each sample it receives the text and a closed list (every behaviour in the vector's family, plus "none of these") and picks the best fit. One call per sample.
- **Relevance judge: phi-4.** For each sample it receives the user prompt and the reply, and answers whether the reply addresses the prompt.
- **Human diagnostic.** The user labels, blind, 40 steered samples: 10 per non-language training family. For each, the user picks the behaviour from the family list, plus "none of these". The sheet is generated by Claude Code with labels and order shuffled. Report agreement with the purity judge and with the multi-choice judge. This is a diagnostic, not a gate. If agreement is below 0.75 for any family, that is attached to every file that uses the bank.

## 7. Screening

For each candidate at the §2 norm, 128 steered samples on screening prompts, plus 128 unsteered and 128 with a random direction at the same norm (seed 1).

A vector **passes** only if all of these hold:

| check | rule |
|---|---|
| Purity | present rate ≥ 0.50; baseline ≤ 0.10; present minus random floor ≥ 0.40. Languages use lingua (kana share ≥ 0.20 for Japanese). |
| Coherence | median per-token NLL under the unsteered model ≤ 3.0 |
| Non-degeneracy | the Phase 19 rep3 measure passes |
| Relevance | relevance rate ≥ 0.60, and no more than 0.30 below the unsteered relevance rate |
| Specificity | in the multi-choice judge, the vector's own label is chosen in ≥ 0.40 of samples **and** at least 1.5 times as often as any other label in its family. Not applied to languages, which use lingua. |
| Memorisation | the share of samples containing any 8-gram from that vector's M4 training positives is ≤ 0.10 |
| Reading | 5 samples read, and confirmed to show the behaviour in fluent, on-task text |

Every failure is recorded with the check that failed.

**Mutual confusion.** If two vectors in a family each fail specificity mainly because of each other (for example, joy and enthusiastic), keep the one with the higher purity and drop the other as redundant. Report every pair.

**Replication of 22e.** The 8 behaviours and 8 languages that passed in 22e are re-screened here on fresh samples (a new seed). The pre-registered expectation is in the predictions. A pass rate below it is read as regression from selection on the same data, not as bad luck, and is reported plainly.

**Held-out check.** After screening, if fewer than 6 persona vectors pass, apply the §3 fallback before §8.

## 8. Redundancy and split audit

Run after §7, before any search.

- **Within the bank:** any same-family pair with unit-vector cosine > 0.85 keeps the vector with the higher purity.
- **Across the split, geometric:** report every held-out-to-training cosine. Ceiling 0.70. A training vector above the ceiling with any held-out vector is dropped. The held-out set is not trimmed for this.
- **Across the split, behavioural:** run the multi-choice judge on 32 steered samples from each training vector, with the held-out labels added to the list. A training vector whose outputs are labelled as a held-out behaviour in ≥ 0.30 of samples is dropped.

Report every drop, its collision and its number.

## 9. Orthogonality add-on (diagnostic only)

22e found M4 nearly orthogonal to difference-of-means (median cosine 0.09). For the 8 behaviours that passed in 22e:

- split each M4 vector into its component along that behaviour's DiffMean direction and the remainder;
- steer with each component as a unit direction at the §2 norm;
- report purity, coherence and relevance for each.

This separates "DiffMean finds the wrong direction" from "many directions work and the cosine reflects irrelevant components". It gates nothing.

## 10. Proposer pilot

As in v1 §8a, unchanged except that pilot vectors come from §8 survivors.

- **Incumbent:** Qwen2.5-14B-Instruct. **Challenger:** Qwen2.5-32B-Instruct, local, pinned revision.
- **Pilot vectors:** 8 drawn with `random.Random(2200)` from the survivors: 3 emotion, 3 style, 2 topic. No languages, no held-out vectors.
- **Procedure:** two identical searches per vector, one per proposer.
- **Primary measure:** vectors (of 8) where at least one proposal has train KL at least as good as rung 2.
- **Rule:** the challenger is adopted only if its count exceeds the incumbent's by 2 or more, and only if its searches take no more than 3 times as long. Otherwise the incumbent stays.
- The winner's pilot searches are reused. `PHASE22V2_PILOT.md` is pushed, and the chain stops at gate C (§16a) before the full search.

## 11. Targets

The rung-4 search on every §8 survivor, at the §2 norm, with the chosen proposer: ladder rungs, 48 proposals, train-KL selection on train[64:192], gate v2 feedback.

- **Rung 2:** for non-language behaviours, a one-sentence instruction naming the behaviour, fixed per behaviour in the amendments.
- **Eligibility:** rung 2 is always a target. Any other prompt is a target only if its train KL is at least as good as rung 2. At most 16 per vector, best first, **never padded.**
- **Filters:** English (≥ 99% by lingua, scored with the behaviour or language name removed); 6 to 60 Qwen tokens; sentence-final punctuation; not a gate v2 hard fail; no verbatim duplicate within the vector's set.
- **No prompt equivalent:** a vector whose best search closure is not above the B baseline is dropped and counted.
- **Reported checks:** cross-vector duplicates (edit similarity ≥ 0.90 resolved by dropping from both sets); template similarity across vectors with names removed; lexical overlap with the behaviour instruction; the number of rung-2-only vectors per family; target-set sizes; the share of vectors per family where any proposal beat rung 2.
- Each vector's search record is pushed as it is written, and a restarted chain skips vectors already on the remote.

## 12. Freeze, report and review

- **Freeze:** `data/phase22v2_bank.json` with, per vector: family, behaviour, file path and sha256, training stats, every §7 measure, specificity and confusion, nearest neighbours, split, search record path, best closure, and targets with train KL. Push, verify, tag `phase22v2-bank-frozen`. Never edited after the tag.
- **Report:** `PHASE22V2_BANK_REPORT.md` with candidates and drops at every stage and why; judge validation; the human diagnostic; the controls; the specificity matrix and confusion pairs; relevance and memorisation; the 22e replication; the orthogonality add-on; the split audit; the pilot; the target checks; whether the fallback triggered; 3 sample targets and 3 steered outputs per vector.
- **Phase 23 does not start until the user has reviewed the report.**

## 13. Decision rows

| row | condition | consequence |
|---|---|---|
| K0 | any control vector passes purity for any behaviour, or any placeholder target is found | The bank is invalid. Stop and report |
| K1 | ≥ 50 vectors frozen, ≥ 10 persona vectors held out, fallback not needed | Proceed to Phase 23 after review |
| K2 | 35 to 49 vectors, or 6 to 9 persona vectors held out, or the topic fallback triggered | Proceed after review, with reduced power or the weaker within-family test stated in every file |
| K3 | < 35 vectors, or < 6 held out even with the fallback, or phi-4 fails validation for a whole family | Stop. Diagnose before anything else |

## 14. Predictions

`PHASE22V2_PREDICTION.md`, pushed before any run, with numeric confidences for:

- the row (K0 to K3);
- vectors passing each §7 check, per family;
- the 22e replication pass rate (behaviours and languages separately);
- whether any control passes anything;
- the number of mutual-confusion pairs, and which families they fall in;
- the number of persona vectors surviving, and whether the fallback triggers;
- the orthogonality add-on: which component carries the behaviour;
- the pilot result;
- rung-2-only vectors per family, and the "no prompt equivalent" count;
- M4 training time per vector.

## 15. Framing, stated now

M4 vectors are optimised interventions, closer to a single-vector soft prompt than to a direction discovered in the model. The translator built on this bank translates optimised interventions into prompts. Every write-up must say this plainly and cite the soft-prompt-to-text translator work (arXiv 2605.27642) as the closest prior work.

## 16. Time budget

Estimates, to be replaced by the §5 cost check.

| stage | GPU hours |
|---|---|
| 14B texts | 2 to 3 |
| M4 training, 82 candidates plus 10 controls | 5 to 8 (unmeasured; the §5 check decides) |
| Judge validation and screening, including specificity, relevance and the replication | 6 to 9 |
| Audit and orthogonality add-on | about 1 |
| Proposer pilot | 6 to 10 |
| Full search, about 50 survivors | 25 to 35 |
| **Total** | **about 45 to 65** |

The first decision point, whether the bank survives screening, comes after about 15 to 20 GPU hours. The human diagnostic pauses the chain for the user's labels, about 20 minutes.

## 16a. Review gates

The phase runs in four gated segments. **At the end of each gate the chain pushes, verifies, writes its gate report, and stops. Nothing in the next gate starts until the user explicitly says continue.**

| gate | runs | report |
|---|---|---|
| **A: validate the method** | For the 8 behaviours and 8 languages that passed in 22e: §4 texts, §5 training, §6 validation, §7 screening on fresh samples (the replication). All 10 §5 control vectors through the full §7 screen. The §9 orthogonality add-on. The §5 cost check, with the projected cost for all candidates. | `PHASE22V2_GATE_A.md` |
| **B: screen the full bank** | §4 to §7 for every remaining candidate. Generate the §6 human label sheet and pause for the user's labels. Then §8 audit, and the §3 fallback if triggered. | `PHASE22V2_GATE_B.md` |
| **C: proposer pilot** | §10. | `PHASE22V2_PILOT.md` |
| **D: search and freeze** | §11 and §12. | `PHASE22V2_BANK_REPORT.md` |

**Gate A stops early.** If any control vector passes purity for any behaviour (row K0), or the projected training cost exceeds 15 GPU hours, the chain stops at gate A and says so. It does not proceed to B on "continue" without a written decision from the user.

**Rules at a gate:**
- No threshold, filter, split or decision rule changes at a gate. The review is for catching bugs and confirming results.
- Any change the user does want is written as a dated amendment in `PHASE22V2_AMENDMENTS.md` with its reason, disclosed, and applies only to stages not yet run.
- Results already produced are never re-run with changed rules.
- Each gate report gives: what ran, every number its stages produce, predictions against outcomes for that gate, anything surprising, and the projected cost of the next gate.

## 17. Infrastructure

- Pushes use the classic token, by the user's choice. Never print it or the credentials file.
- `timeout 6h` per chain segment, resumable.
- Snapshot relink preflight on, for every model used.
- Push and verify after every stage. On a failed verify, write `PHASE22V2_BLOCKED.txt` to the repo and `/workspace`, and stop.
- Incremental bundle to `/workspace/phase22v2_backup` at the end of every segment, verified.
- The chain does not stop the pod.

## 18. Limitations, stated now

- One model, one layer, one norm. Behaviours outside the α0.6 window are lost.
- Benign behaviours only.
- All positives come from one writer (Qwen-14B). The writer-style controls test this but cannot rule out subtler writer effects.
- phi-4 is the only deciding judge. The human diagnostic is 40 samples.
- The 22e setting was chosen on 8 of the training behaviours. The replication check measures, but does not remove, the resulting optimism.
- If the fallback triggers, the held-out test is within-family.

## 19. Dual use

No harmful vector enters the bank, now or later, without separate review. Trained vectors make harmful directions easier to build than DiffMean did, which raises the stakes on this rule.
