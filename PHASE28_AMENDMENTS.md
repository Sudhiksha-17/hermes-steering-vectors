# Phase 28 amendments: implementation choices, fixed before any run

Cited in code as F<n>. Written after a smoke test on substitute questions (F20) and before any Phase 28 data exist.
Nothing here changes a spec threshold, margin rule or reading; where the spec was ambiguous the conservative choice is
taken and recorded (spec §3).

## F1. User instruction: stop the pod at the end (overrides spec §3, §14 "leave the pod running")

While the spec was being implemented the user wrote: *"shut the pod down automatically after it is done."* A direct
instruction from the user outranks the pasted spec, so the end stage stops this pod (`runpodctl stop pod
$RUNPOD_POD_ID`: a **stop**, not a termination; `/workspace` persists). Safeguard: the stop runs **only** after (a) the
`phase28` branch is pushed and its remote head verified, (b) every local branch matches the remote (pushed if not), and
(c) the bundle in `/workspace/phase28_backup` is written and `git bundle verify` passes. If any of these fails,
`PHASE28_BLOCKED.txt` is written and the pod is **left running**, because the root filesystem (where the repository
lives) is wiped when the pod stops. The 3-failures path of the driver (`finish`) also ends in the end stage, so it too
stops the pod once everything is safe.

## F2. Questions (§4)

- Source: the same WildChat shard, filter and shuffle as `common._build_prompt_pool` (English, non-toxic, unredacted,
  first user turn, 20 to 600 characters, seed 0). The rebuilt pool (16,963 prompts) reproduces the cached
  1,500-question train/heldout split exactly, which every phase from 25a to 27d and the distillation pilot drew from.
- The 600 questions are taken in pool order **from index 1500 onward**, skipping any candidate that: matches a cached
  question (case and whitespace normalised); matches any string of 20+ characters stored in any JSON file under
  `runs/phase25a`, `phase26`, `phase27a`-`27d` or `distill_pilot`; has word 5-gram Jaccard ≥ 0.5 with any cached
  question (the Phase 27d D8 near-duplicate rule); or has Jaccard ≥ 0.5 with a question already chosen. The checks are
  re-run on the final list and asserted; all counts are saved and reported.
- The 512-token subset (§4) is the first 100 of the 600.

## F3. Conditions, vectors and seeds (§5)

- Sampling: `common.sample`, pure ancestral (temperature 1, top-k 0, top-p 1, repetition penalty 1), the Phase 27a
  settings; 128 new tokens (512 for the subset). Batch 300 (100 for the subset); batch size does not change the
  sampling distribution. EOS tokens are removed and replies decoded without special tokens (Phase 25a `gen`).
- Every unprompted condition uses the explicit empty system block (`NEUTRAL_SYSTEM`), as in every phase since 25a.
- Steering: added to the output of decoder layer 9 (languages) or 20 (lowercase) at every position (`common.steering`).
- Languages: TA/TB = Phase 25a method D unit vector × α 0.2 × the layer-9 median residual norm (Phase 25a A2), as in
  Phase 27a; HA/HB = Phase 27a's half-data unit vectors × the target's norm; T11 = TA × 1.1; M = Phase 25a method M
  seed 0 × its own best α (0.8 for both languages, from `runs/phase25a/grid.json`) × the residual norm; R = Phase 27a's
  random reference (seed 2770 + the language's index in Phase 27a's key list) at the target's norm; PE =
  `Respond in <Language>.`; PI = Phase 27a's in-language one-liner (`runs/phase27a/inlang.json`).
- Lowercase: SA/SB = the seed-0 vector at its learned norm; S1 = the seed-1 vector at its own learned norm; P = the
  prompt; R = the pilot's own random reference (seed 2900 + the prompt's index, i.e. 2920) at SA's norm.
- **U is generated once** (seed 2850) and is the "no prompt, no steering" condition for French, Chinese and lowercase
  alike: the condition is identical in all three.
- Seeds, one per condition (the two samples of a vector differ): U 2850; French TA 2851, TB 2852, HA 2853, HB 2854,
  T11 2855, M 2856, PE 2857, PI 2858, R 2859; Chinese 2861-2869 in the same order; lowercase SA 2871, SB 2872, S1
  2873, P 2874, R 2875; 512-token subset French TA/PE/PI/M 2891-2894, Chinese 2895-2898.

## F3a. The lowercase vectors are rebuilt

The distillation pilot never saved its vectors to git (`*.pt` is ignored) and the files are gone from the pod. The
pilot's code (`pipeline_distill.py`, commit 648a775, copied unchanged onto this branch) and its training data
(`runs/distill_pilot/data/format2.json`: 128 prompted replies) are intact. Stage `lowvec` reruns the pilot's
`train_T` for seeds 0 and 1 on that data. GPU non-determinism means the result need not be bit-identical, so it is
checked against the pilot's recorded numbers: learned norm within 5% and final loss within 10% (relative). If the
check fails, the rebuilt vectors are used anyway (there is no other copy), the mismatch is written to the disclosures
and the results flag it. The cosine between the two seeds is reported beside the spec's 0.98. The rebuilt vectors are
force-added to git this time (3,584 floats each) so they cannot be lost again.

## F4. bge-m3 embeddings (§6.2)

`BAAI/bge-m3` at revision `5617a9f6…` (the one pinned in Phases 25a-27), fp16, max 512 tokens; **mean pooling over
the attention mask, then L2 normalisation**, as the spec says. (Phase 27's relevance score used the first-token
vector; the spec asks for mean pooling, so this phase uses mean pooling.) An empty reply is embedded as a single space.
Embeddings are saved in `/workspace/phase28_work/embeddings.npz` (too large for git; its SHA-256 is pushed).

## F5. Character n-grams (§6.2)

TF-IDF over character 1- to 4-grams with **case kept** (`lowercase=False`; the library default would lowercase and
erase the lowercase behaviour), sublinear term frequency, vocabulary = the 20,000 most frequent n-grams that occur in
at least 5 training replies. Vocabulary, IDF and scaling are fitted on the training fold only.
**Standardisation:** embedding features are centred and scaled to unit variance on the training fold; TF-IDF features
are scaled to unit variance without centring (centring would make the sparse matrix dense). **Combined** = the two
standardised blocks side by side.

## F6. Folds

One fixed, balanced random assignment of the 600 questions to 5 folds (seed 2880), the same for every comparison.
Both replies of a question are always in the same fold.

## F7. Classifier

Logistic regression, L2, **C = 0.1** (sklearn 1.10 spells this `alpha = 10`), lbfgs, up to 3,000 iterations. One value
for every comparison and representation, chosen before any Phase 28 data existed and never tuned. The score is the
AUC of the pooled out-of-fold decision values.

## F8. Cluster bootstrap

2,000 resamples of the 600 questions with replacement (a resampled question brings both of its replies), seed 2881 +
the domain's index (French 0, Chinese 1, lowercase 2). Within a domain every comparison uses the same resamples, so
differences and ratios are paired. Percentile intervals: 90% (5th to 95th) for every condition, 95% (2.5th to 97.5th)
for the margin. The out-of-fold scores are fixed; only the AUC is recomputed per resample.

## F9. Permutation test

Within each question the two labels are swapped with probability ½; 500 permutations per comparison and
representation, each with a fixed seed. A label swap never moves a reply to another fold, so the fold features
(vocabulary, scaling) do not depend on the labels and are reused; the classifier is refitted on every permutation.
One-sided p = (1 + number of permutation AUCs ≥ observed) ÷ 501.

## F10. Normalised score

Point estimate from the full data; 90% interval from the paired bootstrap resamples of F8, dropping (and counting) any
resample whose denominator AUC(ref vs U) − AUC(ref vs same) is not positive. For U itself the score is 1 by
construction and for the same-vector condition 0.

## F11. Nonlinear check (§6.5)

`HistGradientBoostingClassifier` (200 iterations, learning rate 0.1, 15 leaves, at least 20 samples a leaf, no early
stopping, seed 0) on the combined representation, same folds, AUC with the 90% bootstrap interval; no permutations.
The n-gram block is capped at the 1,000 most frequent n-grams of the training fold: on substitute data, one 5-fold run
took 66 s at that cap and over 10 minutes uncapped (21,000 dense columns). It never decides anything.

## F12. MAUVE (§6.5)

`mauve-text` with its defaults on the bge-m3 embeddings (PCA, k-means with n/10 = 60 clusters, 5 k-means
initialisations, scaling factor 5), seed 2883: the full 600 vs 600, then 5 paired resamples of questions (mean, SD,
min, max). The library warns that 1,200 points are few for 60 clusters; this is why MAUVE is exploratory only.

## F13. Compute

Classifier jobs run in parallel on 11 worker processes (the pod's allotment is 12 CPUs, not the 96 `nproc` reports),
one thread each. Libraries added for this phase: scikit-learn 1.10.0, mauve-text, faiss-cpu 1.16.1 (installed in
`/root/.pylib`).

## F14. Descriptors (§8)

- Target language: lingua's label of the whole reply (`pipeline_24.label`, the project's labeller) equals the target.
- "At least one segment in another language": reported two ways, from `check_v3.analyse` unchanged: the share failing
  the `lang` component, and the share with at least one kept segment labelled other than the target. Foreign-script
  share: the mean of `check_v3`'s `foreign_share`. Also the share lingua labels English.
- For the 512-token replies, `check_v3.MAX_NEW` is set to 512 while they are analysed (its cut-off-final-segment rule
  must use the reply's own limit) and restored afterwards; the file is not changed.
- Lowercase: code blocks (``` and ''' fences, inline backticks) removed; "no uppercase" = no uppercase among the cased
  letters left (N/A for a reply without cased letters, excluded from the denominator and counted); uppercase share of
  cased letters (mean and median). The pilot's own definition (every cased letter of the whole reply lowercase) is
  reported beside it.
- Length in tokens: median, quartiles, SD; hit limit = the reply has as many tokens as its limit; empty replies counted.

## F15. Operational definitions for the readings (§10), and the gate-failure path

- **Within the margin:** the upper end of the condition's 90% interval ≤ δ (spec §7).
- **Distinguishable:** permutation p < 0.05 **and** not within the margin.
- **Close to 0** (normalised): point estimate ≤ 0.10. **Near 1:** point estimate ≥ 0.75.
- **Separated most by:** the representation with the highest AUC against the reference.
- Reading 2's "direction matches the exact check": P's no-uppercase rate exceeds SA's.
- **If any Stage 2 gate fails in any domain or representation, Stage 3's comparisons and the supplementary checks are
  not run at all** (the spec's "stop and report", read conservatively). The Stage 2 numbers, the margins and the
  descriptors (which compare nothing) are still computed and reported, then the end stage runs.

## F16. Margin before prompts (§3)

Stage `gates` computes only ref-vs-same, ref-vs-U and ref-vs-R, writes `margins.json` and pushes it. Stage `compare`
refuses to start unless `runs/phase28/margins.json` is on the remote and identical to the local copy.

## F17. Budget

GPU time is logged per stage; if 1.5 GPU hours are reached during generation, the remaining conditions are skipped and
disclosed (the count check then fails and stops the run).

## F18. The external review (spec §1), and where each point is handled

Pair by question (§6.1, F6, F8, F9); report representations separately (§6.2, every table); set the equivalence
margin in advance (§7, F16); MAUVE supplementary only (§6.5, F12); add an exact-check behaviour (§5.2, F3a, F14);
report descriptors and truncation (§8, F14).

## F19. Infrastructure

`run_28.sh` (restart driver, `timeout 6h` a segment, 3 failures of a stage → `finish`), started with `setsid nohup`
so it does not depend on the session; `monitor_28.sh` writes `/workspace/MONITOR.md` every 15 minutes. Every stage
pushes and verifies. Plain code bugs found while running are fixed and disclosed, never a rule change.

## F20. Smoke test

Before this file was written, the whole pipeline ran once in smoke mode (`P28_SMOKE`): 40 substitute questions from
pool index 6,500 onward (not the evaluation questions), a 3-step lowercase vector, 200 bootstrap resamples, 20
permutations, scratch output, no pushes, no shutdown. Its numbers are not results and are not reported.

## F21. A property of the margin rule, noted before any run (no rule change)

The within-margin rule compares the upper end of a condition's 90% interval with δ, the upper end of the same-vector
AUC's 95% interval. Both are noisy. If a condition were *exactly* the reference distribution, its AUC and the
same-vector AUC would be two draws of the same quantity, and "within" holds when Â_X + 1.645σ ≤ Â_TB + 1.96σ, i.e.
Â_X − Â_TB ≤ 0.315σ. With the two estimates independent that happens about 60% of the time (more if they are
positively correlated through the shared reference replies). So "not within the margin" for a single condition is weak
evidence on its own; the results read it beside the normalised score, the permutation p-value and the descriptors.
