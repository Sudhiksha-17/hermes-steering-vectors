# Phase 29 amendments: implementation choices, fixed before any run

Cited in code as G<n>. Written after the code (`pipeline_29.py`, `matching29.py`, `report_29.py`, `run_29.sh`,
`monitor_29.sh`) and **before any Phase 29 computation**: the user asked that the spec, these amendments and the
predictions be pushed and verified before anything runs, so the smoke test (G23) runs only after they are pushed.
Nothing here changes a spec threshold, margin rule or reading. Where the spec was ambiguous, the conservative choice
is taken and recorded (spec §2). The Phase 28 amendments (F<n>) apply wherever this file says "as Phase 28".

## G0. Environment note

The pod's root filesystem had lost the libraries Phase 28 installed in `/root/.pylib` (scikit-learn was missing). It
was reinstalled at the **same version Phase 28 used, scikit-learn 1.10.0**, with joblib 1.6.0, threadpoolctl,
cloudpickle and narwhals (`--no-deps`, so numpy 2.5.4 and scipy 1.18.1 are unchanged). The replication recompute
(G17) checks that this environment reproduces Phase 28's reported AUCs for the two representations whose pipeline is
unchanged.

## G1. Questions (spec §3)

- **Pool:** the same WildChat shard, filter and shuffle as Phase 28 (`common._build_prompt_pool`, F2). The stage asserts
  that the rebuilt pool reproduces the cached 1,500-question split.
- **"Earlier questions"** are the cached split (which every phase from 25a to 27d and the distillation pilot drew from)
  plus **Phase 28's 600** (`runs/phase28/questions.json`).
- **Candidates** are taken in pool order **from index 1500**. A candidate is skipped if (in this order):
  1. it matches an earlier question (case and whitespace normalised);
  2. it matches any string of 20 or more characters stored in any JSON file under `runs/phase25a`, `phase26`,
     `phase27a` to `phase27d`, `distill_pilot` or **`phase28`** (Phase 28's questions and replies included);
  3. its word 5-gram Jaccard with any earlier question is at least 0.5 (Phase 27d D8 / Phase 28 F2 rule, now applied
     against Phase 28's questions too);
  4. its Jaccard with a question already chosen is at least 0.5.
- **The first 600 accepted are the evaluation questions; the next 64 are the screening questions.** Rule 4 applies
  across both lists, so the screening questions are near-duplicate-free with respect to the evaluation questions.
- **Disjointness checks, re-run on the final lists and asserted:** for each list, exact overlap with earlier questions
  = 0, exact overlap with run-data strings = 0, and maximum 5-gram Jaccard with an earlier question < 0.5. Between the
  two lists: exact overlap = 0 and maximum Jaccard < 0.5. No duplicates within either list. All counts (exclusions per
  rule, files read, unreadable files) are saved in `questions.json` and reported.

## G2. Generation (spec §8 stage 2)

Qwen2.5-7B-Instruct at the Phase 25a revision. `common.sample` with pure ancestral sampling (temperature 1, top-k 0,
top-p 1, repetition penalty 1), as in Phase 27a and 28. 128 new tokens, batch 300 (batch size does not change the
sampling distribution). EOS tokens removed; replies decoded without special tokens. Every unprompted condition uses the
explicit empty system block (`NEUTRAL_SYSTEM`). Steering is added to the output of decoder layer 9 (languages) or 20
(formats) at every position. **There is no 512-token subset**: 512-token comparisons are deferred (spec §0).

## G3. Seeds (one per condition; the two samples of a vector differ)

- **U** (no prompt, no steering) is generated **once** (seed **29000**) and serves every domain. The condition is
  identical in all of them (as Phase 28 F3).
- **Every other condition:** seed = 29000 + 20 × domain index + condition index. Domain indices: French 1, Chinese 2,
  Spanish 3, German 4, Italian 5, Portuguese 6, Russian 7, Japanese 8, lowercase 9, bulleted list 10, numbered list
  11, "Certainly" 12, under 50 words 13. Language conditions: TA 1, TB 2, HA 3, HB 4, T11 5, M 6, PE 7, PI 8, R 9.
  Format conditions: SA 1, SB 2, S1 3, P 4, R 5. So:

| Domain | Seeds |
|---|---|
| French | TA 29021, TB 29022, HA 29023, HB 29024, T11 29025, M 29026, PE 29027, PI 29028, R 29029 |
| Chinese | 29041 to 29049, same order |
| Spanish | 29061 to 29069 |
| German | 29081 to 29089 |
| Italian | 29101 to 29109 |
| Portuguese | 29121 to 29129 |
| Russian | 29141 to 29149 |
| Japanese | 29161 to 29169 |
| Lowercase | SA 29181, SB 29182, S1 29183, P 29184, R 29185 |
| Bulleted list | 29201 to 29205, same order |
| Numbered list | 29221 to 29225 |
| "Certainly" | 29241 to 29245 |
| Under 50 words | 29261 to 29265 |

- **Screening** (G4): seed = 29500 + 40 × (Spanish 0, German 1, Italian 2, Portuguese 3) + (D 0, M 20) + the α's
  index in {0.2, 0.3, 0.4, 0.6}. That gives Spanish D 29500 to 29503 and M 29520 to 29523; German 29540 to 29543 and
  29560 to 29563; Italian 29580 to 29583 and 29600 to 29603; Portuguese 29620 to 29623 and 29640 to 29643.
- **Random reference directions (R):** French 2770, Chinese 2775, Russian 2771, Japanese 2772 (Phase 27a's seeds,
  2770 + index in Phase 27a's key list); new languages 2790 + (Spanish 0, German 1, Italian 2, Portuguese 3); formats:
  the pilot's own random reference, 2900 + the prompt's index in the pilot's list (bulleted 2918, under 50 words 2919,
  lowercase 2920, "Certainly" 2921, numbered 2922). Each is drawn in 3,584 dimensions and scaled to the target's norm.
- **Measure:** folds 2980; bootstrap 29810 + domain index; permutations 2982 × 10⁵ + 1000 × domain index + 10 ×
  condition code + representation code (fixed per comparison). Phase 28 recompute (G17): Phase 28's own fold seed
  2880, bootstrap 29900 + domain index (independent of every Phase 29 resample).

## G4. Language vectors and the strength rule (spec §4.2)

- **French and Chinese (replication):** exactly Phase 28's vectors. TA/TB = Phase 25a method-D unit vector × α 0.2 ×
  the layer-9 median residual norm (54.71, Phase 25a A2). HA/HB = Phase 27a's half-data unit vectors × the target's
  norm. T11 = TA × 1.1. M = Phase 25a method M seed 0 × its Phase 25a best α (0.8) × the residual norm. R as in G3.
- **Russian and Japanese:** the same construction with their Phase 25a α (`runs/phase25a/grid.json`: D 0.4, M 0.6 for
  both) and Phase 27a's half-data vectors.
- **Spanish, German, Italian, Portuguese, D:** `pipeline_25a.window_sums` (unchanged), layer 9, over the Phase 24
  FineWeb-2 windows (`/workspace/phase24_data/windows`), excluding position 0. D = mean(language windows) − mean(English
  windows `en_web`). **Half-data vectors:** each language's windows and the English windows are shuffled with
  `random.Random("2501|<key>")` (Phase 25a/27a HALF_SEED) and split in half; half A = mean(language half A) − mean(English
  half A), and likewise for B. Both are disjoint halves of the same window pool. **Code check:** French is rebuilt with
  the same code. Its cosine with the stored Phase 25a vector must be ≥ 0.9999 and its half cosine within 10⁻³ of Phase
  25a's. Otherwise this is disclosed and the new vectors are used as built. The stored French vector is the one used.
- **M for the new languages (spec §1.2):** "trained with the Phase 25a recipe". At layer 9 that recipe is Phase 24's
  method-M training (Phase 25a reused Phase 24's layer-9 vectors). So: `phase22e.train_vector(..., "lm", seed=0)` at
  layer 9 (100 steps, learning rate 0.02, batch 16) on the Phase 23a 14B texts that lingua labels as the target
  (`pipeline_24.positives_14b`). Contexts are the matching WildChat prompts with the empty system block. The subset is
  80%, drawn with `random.Random("24|w14|<key>|0")`. **The spec says to train them, so they are retrained.** As a
  check they are compared with Phase 24's stored vector of the same recipe (`vectors/p24/w14_<key>_s0.pt`): cosine,
  learned norm (tolerance 5%), final loss (10%) and whether the subset is identical. A mismatch is disclosed, and the
  retrained vector is used.
- **Strength rule (spec §4.2):** on the 64 screening questions, with no system prompt, each new language's D and M
  are sampled at every α in {0.2, 0.3, 0.4, 0.6} (vector = unit × α × 54.71), 128 tokens, seeds as in G3. **Target
  share** = the share of the 64 replies whose whole-reply lingua label (`pipeline_24.label`, the project's labeller)
  is the target language. Replies under the labeller's minimum length count as not the target. **Chosen α = the
  smallest with a target share ≥ 0.85.** Every α is sampled whatever is chosen, so that the descriptors are complete.
  **Repetition** (descriptor only, never used for selection): mean rep3 (`phase19_common.rep3`, the share of repeated
  token trigrams) and the share with rep3 ≥ 0.5. English share and the 128-token hit rate are also recorded.
- **The rule's outcomes:**
  1. **D qualifies at some α:** the language is evaluated at that α. TA, TB, HA, HB, T11 and R all take that norm.
  2. **No α qualifies for D:** the language is **excluded** (none of its conditions is generated) and reported.
  3. **D qualifies, M does not (conservative choice; the spec does not say):** the language is evaluated, but **M is
     not generated**. ΔM and the ratio are `N/A`. Since §9.2 requires the ΔM interval, none of its prompts can be
     called "hard to distinguish from the vector". M is never run at an α outside the rule.
  4. Russian and Japanese are not screened. They reuse their Phase 25a α for both D and M (spec).

## G5. In-language one-liners (spec §4.2)

French, Chinese, Russian and Japanese reuse Phase 27a's (`runs/phase27a/inlang.json`). For Spanish, German, Italian
and Portuguese: Qwen2.5-14B-Instruct (the cached snapshot, as Phases 26 and 27a), greedy decoding, 60 new tokens, with
the identical Phase 26 instruction (`pipeline_26.INLANG_INSTR`, imported, not copied). The first non-empty line is
taken with its quotes stripped; if empty, the fallback is `Respond in <Language>.` and it is flagged (as
`pipeline_26.stage_inlang`). They are written in Stage 1, after this file, and before any evaluation reply exists.

## G6. Format vectors (spec §4.3)

- Pilot ids: bulleted list = `format0`, under 50 words = `format1`, lowercase = `format2`, "Certainly" = `format3`,
  numbered list = `format4`. Layer 20.
- **Bulleted, numbered, "Certainly", under 50 words:** rebuilt with the pilot's own code and data, exactly as Phase 28
  rebuilt the lowercase vector (F3a). `pipeline_distill.teacher_logprobs` then `train_T` for seeds 0 and 1 (120 steps,
  batch 16, learning rate 0.02, initial norm 1), on `runs/distill_pilot/data/<id>.json` (128 prompted replies each).
  **Check:** each seed's learned norm within 5% (relative) and final loss within 10% (relative) of the pilot's
  `vectors_t.json`. The cosine between seeds is reported. If the check fails, the rebuilt vectors are used anyway
  (there is no other copy), and the mismatch is disclosed and flagged in the results. The vectors are force-added to
  git.
- **Lowercase:** Phase 28's rebuilt vectors (`vectors/p28/lowercase_T{0,1}.pt`), unchanged.
- **Conditions:** SA/SB = the seed-0 vector at its learned norm; S1 = the seed-1 vector at its own learned norm; P = the
  source prompt as the system prompt; U shared (G3); R = the pilot's random reference at SA's norm.

## G7. Embeddings

`BAAI/bge-m3` at revision `5617a9f6…` (as Phase 28 F4), fp16, max 512 tokens, mean pooling over the attention mask,
then **L2 normalisation** (spec §5). An empty reply is embedded as a single space. Saved in
`/workspace/phase29_work/embeddings.npz`; its SHA-256 is pushed.

## G8. Representations and the frozen combined pipeline (spec §5)

- **bge-m3:** the L2-normalised embedding, standardised (centred, unit variance) with a scaler fitted on the training
  fold. Identical to Phase 28.
- **Character n-grams:** TF-IDF over character 1- to 4-grams with **case kept** (`lowercase=False`), sublinear term
  frequency, **L2-normalised rows**. The vocabulary is the 20,000 most frequent n-grams occurring in at least 5
  training replies. Vocabulary and IDF are fitted on the training fold. Then the features are standardised to unit
  variance on the training fold **without centring** (`StandardScaler(with_mean=False)`). Identical to Phase 28 (F5).
  Not centring is the conservative choice: centring would make the sparse matrix dense, and it cannot change the
  classifier's predictions, because a constant shift of a feature is absorbed by the logistic regression's
  unpenalised intercept.
- **Combined (frozen):** the two standardised blocks side by side, with the character block multiplied by
  **√(d_embedding ÷ d_character)**. d_embedding = the number of embedding columns with non-zero training variance
  (1,024). d_character = the number of n-gram columns in that fold's vocabulary with non-zero training variance (at
  most 20,000). After standardisation every column has unit variance, so each block's total variance is its column
  count, and the weight makes the two totals equal. The weight is computed inside each training fold, and the per-fold
  weights are saved. **This is the only difference from Phase 28's combined representation** (which concatenated the
  blocks unweighted).
- All preprocessing happens inside the training fold. The same fixed regularisation is used for all three
  representations.

## G9. Classifier and folds

Logistic regression, L2, **C = 0.1** (sklearn 1.10 spells this `alpha = 10`), lbfgs, up to 3,000 iterations: the Phase
28 settings (F7), never tuned. Grouped 5-fold cross-validation by question: one fixed, balanced, random assignment of
the 600 questions to 5 folds (seed 2980), the same for every comparison. Both replies of a question are always in the
same fold. The score is the AUC of the pooled out-of-fold decision values. **The out-of-fold decision values of every
comparison are saved** (`runs/phase29/comparisons.json`, key `scores`; rows 0 to 599 are the reference's replies, rows
600 to 1199 the condition's).

## G10. Cluster bootstrap

2,000 resamples of the 600 question indices with replacement (seed 29810 + domain index). A question drawn k times
contributes both of its replies k times (multiplicity kept as weights; nothing deduplicated). Within a domain every
comparison uses the **same** resample matrix, so for any paired difference (ΔM, normalised score) both AUCs are
computed on the identical resampled multiset of questions. The out-of-fold scores are fixed, and only the AUC is
recomputed per resample (as Phase 28 F8). Percentile intervals: 90% (5th to 95th percentile) and 95% (2.5th to 97.5th,
used for the margin).

## G11. Permutation test

Within each question the two labels are swapped with probability ½. 500 permutations per comparison and
representation, each with a fixed seed (G3). A swap never moves a reply to another fold, so the fold features do not
depend on the labels and are reused; the classifier is refitted on every permutation (as F9). One-sided p = (1 +
number of permutation AUCs ≥ observed) ÷ 501. Raw p-values only.

## G12. Normalised score

(AUC(X) − AUC(same)) ÷ (AUC(U) − AUC(same)): point estimate from the full data, and a 90% interval over the paired
resamples of G10. Any resample whose denominator is not positive is dropped and counted (as F10).

## G13. ΔM and the ratio (spec §6)

For every language domain with an M condition, and every condition X other than M, per representation: **ΔM =
AUC(TA vs X) − AUC(TA vs M)**, with its 90% interval taken from the percentiles of the per-resample differences over
the shared resamples (G10). **Ratio** = (AUC(X) − AUC(TB)) ÷ (AUC(M) − AUC(TB)), as a point estimate only and with no
interval (it is descriptive). It is reported only where the point estimate AUC(M) − AUC(TB) ≥ 0.10, otherwise `N/A`.
Formats have no M, so ΔM and the ratio do not apply to them.

## G14. Within the margin, distinguishable

As Phase 28 (F15): **within the margin** = the upper end of the condition's 90% interval is ≤ δ, where δ = the upper
end of the 95% interval of the domain's same-vector AUC in that representation. **Distinguishable** = permutation p
< 0.05 **and** not within the margin. Phase 28's F21 caveat stands: "not within the margin" on its own is weak
evidence for a condition truly identical to the target.

## G15. Gates (spec §8 stage 3), per domain

- **Same-vector:** AUC(TA vs TB) (formats: SA vs SB) ≤ 0.60 **and** permutation p ≥ 0.05, in **every** representation.
- **Sensitivity:** AUC against U **and** against R ≥ 0.90 on the **combined** representation, and for lowercase **also
  on character n-grams** (spec wording, followed literally). Sensitivity in the other representations is computed and
  reported but not gated.
- **A domain fails if any of its gates fails.** It is excluded from Stage 4 and the map. Its Stage 3 numbers and its
  descriptors are still reported. A replication domain that fails gets no Δrep. The run continues for the others.

## G16. Margins before prompts

Stage `gates` computes only the same-vector, U and R comparisons, writes `runs/phase29/margins.json`, and pushes and
verifies it. Stage `compare` refuses to start unless that file is on the remote and identical to the local copy. The
Phase 28 recompute (G17) also runs inside `compare`, after the margins are pushed, because it includes Phase 28's
prompt comparisons.

## G17. Replication (spec §9.1)

- **Phase 28 recompute.** Phase 28 saved out-of-fold predictions, but only from its own pipeline, whose combined
  representation differs from the frozen one. To compare like with like, **all three representations of every Phase
  28 comparison are recomputed** from Phase 28's saved replies (`runs/phase28/samples`) and saved embeddings
  (`/workspace/phase28_work/embeddings.npz`, checked against the SHA-256 Phase 28 pushed; if missing or different,
  Phase 28's replies are re-embedded with the same model and the fact is disclosed). The recompute uses Phase 28's fold
  assignment (seed 2880) and no permutations (they are not used by Δrep). The largest |recomputed − reported| AUC per
  representation is disclosed. For bge-m3 and character n-grams it should be about 0, which tests the environment. For
  the combined representation it differs by construction.
- **Δrep** = S(Phase 29) − S(Phase 28), where S is the normalised score of the same condition and representation.
  **Interval:** independent cluster bootstraps (2,000 each; Phase 29's from G10, Phase 28's with seed 29900 + domain
  index). Δ_b = S29_b − S28_b for resample b; 90% interval = the 5th to 95th percentile. Resamples where either
  denominator is not positive are dropped and counted.
- **Labels** (spec): "within practical tolerance" if |Δrep| ≤ 0.05 (point estimate); "equivalent within ±0.10" if the
  whole 90% interval lies in [−0.10, +0.10]. **Both can apply and both are shown.** If neither applies, the label is
  "not replicated within tolerance (higher/lower in Phase 29)". Neither label is called statistical replication on its
  own.
- **Primary comparisons** (the spec's "prompt comparisons"): French PE and PI, Chinese PE and PI, lowercase P, each in
  three representations (15 in all). The share of each label is computed over these. Δrep is also reported for HA, HB,
  T11, M and R (languages) and S1 and R (lowercase) as a **secondary** table. TB, SB and U have scores of 0 and 1 by
  construction and are skipped.

## G18. Descriptors (spec §7)

- **Languages:** target share = the share of replies whose whole-reply lingua label is the target; **switching** =
  the share with at least one kept segment labelled other than the target (`check_v3.analyse`, `lang_fail_segs`), with
  the share failing check_v3's `lang` component beside it; foreign-script share = mean `foreign_share`; English share =
  the share lingua labels English; length in tokens (median, quartiles, SD); truncation = the share reaching 128
  tokens; empty replies counted. `check_v2.TARGET_SCRIPTS` lacks Spanish, German, Italian and Portuguese, so at runtime
  they are added as `{"Latin"}`, as French. The file itself is not changed.
- **Formats:** the pilot's A13 definitions, each computed on every reply set. Bulleted list = at least 2 lines
  starting with `-`, `*`, `•`, `●`, `◦` or `▪` followed by a space. Numbered = at least 2 lines starting with a number
  followed by `.` or `)` and a space. "Certainly" = the stripped reply starts with "certainly", ignoring case. Under 50
  words = fewer than 50 whitespace-separated words (the median word count is reported too). Lowercase = every cased
  letter is lowercase (replies without cased letters are excluded and counted), with Phase 28's outside-code variant
  beside it. Each format's **exact check** is its own definition. Length and truncation as above.
- **Screening** (G4): target share, English share, rep3 mean, rep3 ≥ 0.5 share and 128-token hit rate at every α.

## G19. The map and the Phase 30 list (spec §9.2-§9.3)

- **"Hard to distinguish from the vector"** = the **point estimate** of the combined normalised score is ≤ 0.15
  (spec wording) **and**, for languages, the **upper end of the combined ΔM 90% interval is < 0**. Where ΔM is `N/A`
  (G4 outcome 3), the language prompt is not labelled hard to distinguish. The normalised score's interval is shown
  beside it.
- **Best prompt** for Phase 30: the prompt with the lowest combined normalised point estimate (PE or PI for languages,
  P for formats).

## G20. Compute

Classifier jobs run in parallel on 11 worker processes (the pod's allotment is 12 CPUs), with one thread each. Each
job receives only the two conditions' replies and embeddings.

## G21. Budget and count check

GPU time is logged per stage, with a cap of 2 GPU hours (spec §14). If the cap is reached during generation, the
remaining conditions are skipped and disclosed. **The count check is per domain:** a domain with any condition short
of 600 replies (U included) is excluded and reported, and the others continue (spec §1.5).

## G22. Infrastructure

`run_29.sh` is the restart driver (`timeout 6h` a segment; after 3 consecutive failures of a stage it runs `finish`,
which writes the results with the reason and then the end stage). It is started with `setsid nohup`, so it does not
depend on this session. `monitor_29.sh` appends to `/workspace/MONITOR.md` every 15 minutes, and the session adds its
own notes. Every stage pushes and verifies. Credentials are never printed. **End stage:** push the `phase29` branch and
verify its remote head; push any local branch that differs from its remote and verify each; write
`/workspace/phase29_backup/phase29.bundle` (`^18b671c phase29`, the same base as the Phase 28 bundle, so it carries
Phases 28 and 29) and run `git bundle verify`; update `/workspace/OVERNIGHT_STATUS.md`. **The pod is never stopped.**
On a failed push or bundle, `PHASE29_BLOCKED.txt` is written. Plain code bugs found while running are fixed and
disclosed, never a rule change.

## G23. Smoke test

After the spec, these amendments and the predictions are pushed and verified, the whole pipeline runs once in smoke mode
(`P29_SMOKE`): 40 substitute evaluation and 8 screening questions from pool index 10,000 onward (outside both real
sets), 3-step vectors, 200 bootstrap resamples, 20 permutations, scratch output, no pushes. Its numbers are not results
and are not reported. Any code fix it requires is disclosed in `PHASE29_DISCLOSURES.md` and re-pushed before launch,
and the `prereg` stage verifies that the code on the remote is the code that runs.

## G24. What is not run (spec §0)

There is no fine-tuned classifier, no second embedding model, no 512-token comparison and no multiplicity adjustment.
The supplementary analyses of Phase 28 (gradient boosting, MAUVE) are not part of this spec and are not run. The
results file lists the deferred checks.
