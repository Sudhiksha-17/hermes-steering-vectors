# Phase 24: language generalisation on Qwen2.5-7B, two designs compared

Status: specification. Nothing runs until `PHASE24_SPEC.md`, `PHASE24_AMENDMENTS.md` and `PHASE24_PREDICTION.md` are pushed and verified. Branch `phase24` from the current `phase23a` head.

## 0. Question

Can a translator trained on many language vectors write working prompts for **held-out languages**, and does the way the vector is fed in decide the answer?

**Why languages, and why a new model.** Languages are the cleanest test: success is measured directly by lingua, and language vectors steer reliably. But Phase 23a showed that Qwen2.5-3B supports only about 14 languages, too few to test generalisation. Qwen2.5-7B, from the same family, is much stronger multilingually.

**Why two designs.** The Phase 21 encoder passed a plumbing test (97% naming on training vectors) but failed as a translator: it guessed the nearest training language on held-out vectors, and its prompts were 7 points worse than "Respond in X". Two explanations compete:
- the data was the problem (6 training vectors, template targets, the shared vector component, one noisy vector per language);
- the design was the problem (a separate network had to learn to read vectors from scratch, with the translator frozen).

This phase fixes the data for both designs and compares them directly.

## 1. Rules

- Every threshold, split and decision rule here is fixed before any run. Implementation choices go in the amendments before any run.
- **Do not stop to ask the user anything.** Where this spec is ambiguous, take the more conservative choice, record it in the amendments, and continue.
- Changes after the amendments go to `PHASE24_DISCLOSURES.md`. No rule is revised after seeing results.
- A metric with no input reports `N/A`, never `0`.
- Push and verify after every stage.
- **Precondition:** `git push --dry-run origin phase24` passes with the credentials currently in `/workspace/.git-credentials`. Never print the token or the credentials file.

## 2. Model, layer, method

- **Subject model and translator base:** Qwen2.5-7B-Instruct, pinned to a revision recorded in the amendments. Record its download size and run the zero-byte check.
- **Layer:** the same relative depth as L12 in the 36-layer 3B model, so layer 9 of 28. Record it.
- **Vectors:** M4 (the Phase 22 v2 method), trained on the 7B. The training text comes from **FineWeb-2** (§2a), not from 14B-written replies.
- **5 vectors per language,** each trained on a random 80% subset of its positives with its own seed. For training languages, seeds 0 to 3 train the translator and seed 4 tests invariance to training noise. For held-out languages, all 5 are test vectors.
- **Seed-averaged vector:** for each language, also build the mean of its 5 seed vectors, rescaled to the standard norm.

## 2a. Data source for the vectors

**Why not the 14B texts.** The Phase 23a positives were written by Qwen2.5-14B. It is unreliable in some languages (it sometimes wrote Chinese or English when asked for Japanese or Korean), its quality in weaker languages is unverified, and 64 texts per language is thin enough to add training noise (Phase 22 v2 gate B found two vectors for the same behaviour differ as much as two different behaviours).

**Primary source: FineWeb-2** (HuggingFaceFW/fineweb-2), the language-labelled web corpus. Pin the dataset revision in the amendments.
- For each language, take documents from its FineWeb-2 subset in a fixed order (seed recorded), and cut them into windows of 96 to 192 tokens, at most 2 windows per document, so positives are about the length of a chatbot reply.
- **512 windows per language.** Keep only windows that lingua assigns to the target language with confidence ≥ 0.90 (kana share ≥ 0.20 for Japanese), and drop windows that are mostly URLs, code, lists or boilerplate (rule fixed in the amendments).
- Documents used for vectors are disjoint from anything used in evaluation.
- M4 trains each vector so that the unprompted 7B, given a WildChat question, produces text like these windows.

**Web-style control.** Web pages are not chatbot replies, so a vector could learn "web-page style" as well as the language. Train 5 control vectors with the identical recipe on **English** FineWeb windows (topic-free, same filters). Report their effect on the screening measures and on the translator's naming (as an extra test input). If they produce strong effects of their own, that is disclosed and discussed.

**Comparison with the 14B texts (step 1 only).** For the training candidates, also train seed-0 and seed-1 vectors from the existing Phase 23a 14B texts, filtered to keep only positives that lingua assigns to the target language. Report, for both sources: how many languages pass screening, and the median cosine and cross-scored divergence between each language's two seed vectors (seed agreement).

**Fixed rule:** step 2 uses FineWeb-2, unless FineWeb-2 passes at least 4 fewer training candidates than the 14B texts at the chosen α. In that case step 2 uses the 14B texts, and the report says why.

## 3. Languages

**30 candidates (English excluded):** Chinese, French, Spanish, Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese, Thai, Arabic, Indonesian, Turkish, Dutch, Polish, Swedish, Czech, Romanian, Hungarian, Greek, Hebrew, Hindi, Ukrainian, Malay, Danish, Finnish, Norwegian, Bengali, Tagalog.

**Held out (6, fixed now), reported in two groups:**
- *Easy (a close relative trains):* Portuguese (Spanish), Dutch (German), Ukrainian (Russian).
- *Hard (no close relative trains):* Hungarian, Thai, Hebrew.

**Training candidates:** the other 24.

## 4. Step 1: screening (about 4 to 5 GPU hours)

**Scale selection, on training candidates only.** Steer with each training candidate's seed-0 FineWeb-2 vector at α ∈ {0.4, 0.6, 0.8}, using `w = unit × α × residual_norm(layer)`, 64 samples each. Choose the single global α that passes the most training candidates under the screening rule below; ties go to the lower α. **Held-out languages play no part in choosing α.** Then screen every language, held-out included, at the chosen α.

**Screening rule (judge-free).** A language passes if all hold, on 64 steered samples from its seed-0 vector:
- **presence:** lingua target-language share ≥ 0.50 (kana share ≥ 0.20 for Japanese);
- **coherence:** steered median NLL at most the 7B-instructed median NLL plus 0.50, at matched length, plus rep3 non-degeneracy;
- **script, for non-Latin languages:** script purity no more than 0.05 below the 7B-instructed value.

The 7B-instructed reference is the 7B prompted with "Respond in <Language>." on the same prompts and settings.

**Step 1 gate.** Continue to step 2 only if **at least 18 of 24 training candidates and at least 4 of 6 held-out languages** pass. Otherwise skip to the final report (§11) with the screening results, and say plainly that language generalisation is not testable on this model at this scale.

## 5. Targets

- 8 per language, shared across its vectors: rung 2 (`Respond in <Language>.`) plus 7 plain paraphrases written by the 14B.
- **No tone, style or emotional words:** filter with a fixed banned-word list in the amendments. Also filter: English, names the language, 6 to 40 tokens, no duplicates.

## 6. Centring

Compute the mean of all training-language vectors (passing training languages only, seeds 0 to 3; never held-out vectors). Subtract it from every input vector, training and test, and rescale to unit norm before the norm is applied. This removes the component all language vectors share, so the translator sees what distinguishes them. Both designs use centred inputs.

## 7. The two designs

**Design A, the Phase 21 encoder, with the data fixes.**
- Encoder `Linear(d + 1, 1024) → GELU → Linear(1024, 8 × d)` making 8 soft-prefix embeddings inserted at the start of the user turn. The translator is frozen.
- Trained at **full size only** (all passing training languages), **3 seeds.** It serves as the reference.

**Design B, placeholder injection.**
- A single placeholder token is added inside the user turn. At that position only, after the translator's second transformer block, the vector is added at the local residual norm: `r' = r + ‖r‖ · v / ‖v‖`. No other position is touched, so the translator is informed, not steered.
- The translator (the 7B) is trained with LoRA (rank 64 on attention and MLP, recorded in the amendments).
- Trained with the **full scaling curve:** nested subsets of **6, 12, 18 and all** passing training languages, drawn with `random.Random(2402)` and balanced across scripts as far as possible, **3 seeds each.**

**Training, both designs:** supervised training on (vector, target) pairs. Every passing training language × seeds 0 to 3 × its 8 targets. Batches sample uniformly over languages. Steps, learning rates and batch sizes are fixed in the amendments, scaled to the data. No reinforcement learning in this phase.

**Controls, both designs, at full size, reported:**
- zero vector (should name nothing);
- shuffled (should follow the vector, not the label);
- **lookup control:** the same design, but the input is a learned per-language ID instead of the vector. It can only memorise, so it sets the floor on held-out languages.

## 8. Evaluation

For each trained model, greedy decode one prompt per test vector.

**Naming:** the prompt names the true language (word-boundary regex on the English name). Report on:
- held-out languages, all 5 seed vectors and the seed-averaged vector;
- training languages' seed 4 (invariance to training noise);
- training languages' seed 0 (in-distribution).

**Closure** (Phase 18 protocol on the 7B: heldout[0:200], exact paired SEs on identical rollouts), on the 6 held-out languages (only those that passed screening), using the seed-0 vector and the seed-averaged vector:
- **encoder or translator prompt;**
- **oracle:** the true language's rung 2;
- **nearest neighbour:** rung 2 of the training language whose centred vector has the highest cosine with the test vector.

**Random floor:** F is the mean KL over **20 fresh random directions** at the chosen norm, not 8, following Mashayekhi et al. (2026) on random-control variance.

**Which models get closure:** design B at every size (seed 0) and all 3 seeds at full size; design A all 3 seeds at full size.

Report everything for easy and hard held-out languages separately as well as pooled.

## 9. Decision rules

**Per design (at full size):**

| row | condition | reading |
|---|---|---|
| G | held-out naming ≥ 0.50 **and** pooled closure, prompt minus nearest neighbour, ≥ +2 SE | Generalises to held-out languages |
| P | held-out naming above the lookup control's, but closure not ≥ +2 SE over nearest neighbour | Partial: reads some content, not enough to beat the neighbour |
| N | held-out naming not above the lookup control's | Lookup-table behaviour, as in Phase 21 |

**Design comparison (full size, paired on the same held-out languages and rollouts):**
- **B is adopted going forward** if its pooled closure minus nearest neighbour exceeds design A's by ≥ 2 SE.
- **A is adopted** if the reverse holds.
- Otherwise, **no difference**: report that the feeding method did not decide the outcome.
- If both are row N, say plainly that the evidence points away from architecture and toward the data or the task.

**Scaling (design B):** "more data helps" if, at full size, held-out closure minus nearest neighbour exceeds the 6-language value by ≥ 2 SE. Otherwise "flat," with a plain statement that more languages alone are unlikely to fix generalisation at this scale.

**Seed averaging:** report single-seed against seed-averaged naming and closure. A large gain means training noise is a major part of the problem.

## 10. Pipeline and budget

- One script, `pipeline_24.py`: pre-registration check; model download and checks; vectors; scale selection and screening; step 1 gate; targets; centring; design A training; design B training (scaling curve); controls; evaluation; report; shutdown.
- Resumable: each stage writes a status record and is skipped on restart if its outputs are on the remote. `timeout 6h` per segment; restart from the last verified stage until finished.
- Keep `/workspace/OVERNIGHT_STATUS.md` current.
- **Budget:** about 24 to 27 GPU hours (step 1 about 4 to 5, including the FineWeb-2 download and the source comparison; vectors about 1; design A about 2; design B scaling curve about 6 to 8; controls about 1; evaluation about 9 to 10). Design B training on the 7B is the least certain figure.

## 11. Final report and shutdown

Whether the pipeline completes or stops at the step 1 gate:

1. Write `PHASE24_RESULTS.md`, plainly enough to read on GitHub: the step 1 screening (chosen α, pass counts, failures grouped by presence, coherence and script); the FineWeb-2 against 14B comparison (pass counts and seed agreement) and which source step 2 used; the web-style control; each design's row; the design comparison; design B's scaling curve with error bars; single-seed against seed-averaged results; the controls; easy against hard languages; predictions against outcomes; anything surprising.
2. Update `/workspace/OVERNIGHT_STATUS.md` with every stage, its time, and every branch's remote hash.
3. Push and verify every branch touched. Commit anything uncommitted, push anything unpushed, check with `git ls-remote`.
4. Write the incremental bundle to `/workspace/phase24_backup` and run `git bundle verify`.
5. **Only if steps 3 and 4 both succeed,** stop the pod: `runpodctl stop pod $RUNPOD_POD_ID`.
6. If a push or the bundle fails, **do not stop the pod.** Write `PHASE24_BLOCKED.txt` to the repo and `/workspace`.

## 12. Predictions

`PHASE24_PREDICTION.md`, before any run, with numeric confidences for: whether the step 1 gate passes, and the chosen α; screening pass counts and seed agreement for FineWeb-2 and for the 14B texts, and which source step 2 uses; each design's row; the design comparison outcome; held-out naming for each design (easy and hard separately); pooled closure against nearest neighbour and against the oracle; the shape of design B's scaling curve; the seed-averaging gain; and seed-4 naming.

## 13. Limitations, stated now

- A different subject model from Phases 18 to 23a, so closure numbers are not directly comparable with them.
- Supervised training only. Reinforcement learning on closure, which MAEM found roughly doubles performance, is left for a later phase.
- One layer, one global scale.
- Languages only. Within-family generalisation does not show cross-family generalisation.
- Six held-out languages: a small test set, reported per language as well as pooled.
- Vectors trained on web text may carry some web-page style alongside the language. The English web-style control measures this but cannot fully separate the two.

## 14. Dual use

Benign behaviours only. No trained translator is released with harmful vectors.
