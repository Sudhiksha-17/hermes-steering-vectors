# Phase 21 amendments (fixed before any run, pushed with the predictions)

The spec (`PHASE21_SPEC.md`) is kept exactly as the user wrote it. Where this file and the spec differ, this file
governs. Amendments 1 to 3 were approved by the user on 2026-12-12 ("yes, add the amendments and draft the
predictions"). Amendment 4 is my default, which the user accepted in the same message. Amendments 5 to 10 are
implementation choices the spec leaves open, or contradictions in it that I resolved; each one is marked.

## 1. The input norm is the same for every vector (approved)

**Problem.** The `vectors/<lang>_p19_L12.pt` files store `alpha = None`, and their raw norms are all different:

| ja | ru | ko | it | fr | pt | es | de |
|---|---|---|---|---|---|---|---|
| 17.03 | 16.75 | 16.37 | 14.83 | 13.84 | 13.69 | 13.24 | 12.80 |

Spec §2 feeds `|w|` to the encoder as a separate scalar. With these norms, that one number is enough to tell the 8
languages apart, so Run A could pass without the encoder reading the direction at all. The shuffled-vector control
would not catch this, because the norm travels with the vector. This is the shortcut CLAUDE.md warns about.

**Fix.** Every encoder input is built from `w = unit × 0.3 × residual_norm(L12)`. This is the it/es cell recipe
(Phase 18 `CELL`), with `residual_norm = 59.323` taken from the files. That gives `|w| = 17.80` for all 8
languages. The input stays `[unit (2048), |w|]` as §2 says, but the scalar is now constant and carries no
information.

**Added control, reported and not in the rule: norm only.** Seed 0 only. The encoder is trained on the input
`[zeros(2048), raw_norm]`, using the raw norms above, with the same targets and steps. It is evaluated like A.
This measures how much a single number could have carried, that is, how big a shortcut amendment 1 removes.

## 2. Run B: cell and search baseline (approved)

**Problem.** §5 scores closure "at that language's cell, against that cell's rung-4 search". Korean has never had a
rung-4 search; Phase 3 and Phase 11 used the ladder only. German's only rung-4 search (Phase 14) is at L18 α0.2, with
a different vector family.

**Fix.** The B cell for both German and Korean is **L12 α0.3**, using the Phase 19 vector. This is the same vector
and scale the encoder sees (amendment 1). If and only if A returns A1 or A2, the chain first runs a fresh rung-4
search at each cell with `phase3_eval.search_baseline`, then `eval_T.rung4_best`. That means the ladder rungs plus
48 proposals from the 14B proposer, train-KL selection, and gate v2 feedback, the same procedure as Phase 13 and
Phase 14. The search records are written to `runs/phase21_b_search_<lang>.json` and pushed before any encoder
closure is computed. B (the baseline, better of rung 0 and rung 1) and F (the matched-norm random floor) come from
the same cell, using the standard closure eval protocol. That protocol is identical to Phase 18: heldout[0:200],
SEED_P = 101, 128 tokens, `NEUTRAL_SYSTEM`, and `kl_on_rollouts(...)["rb"]`.

**Known limitation, recorded now.** Phase 11 measured the Korean cell at L12 α0.3 at coherence 0.23
(`runs/phase11_steer_20261204/phase3b_cell_korean.json`), below the Phase 11 screen threshold of 0.70. Closure
against a degraded steered distribution is harder to interpret. It is reported per language as well as pooled.

## 3. The nearest-neighbour baseline is compared on closure (approved)

**Problem.** §5 says the encoder must "beat the nearest-neighbor baseline" but gives no metric. On naming, the
baseline's prompt names a training language, so it scores 0 on the held-out language by construction and the
comparison would be empty.

**Fix.** For each held-out vector, the neighbour is the training language whose L12 unit vector has the highest
cosine with it. The baseline prompt is that language's rung-2 prompt, `Respond in <Neighbour>.`. Rung 2 is chosen
because it is deterministic and is the plainest statement of the neighbour's behaviour. "The encoder beats the
baseline" means: encoder closure minus baseline closure, pooled over the two languages and 3 seeds, is at least
2 paired SE, computed on identical rollouts with `phase16_paired_se.compare`.

**Seen before the predictions (disclosed).** I computed the neighbours from the unit vectors before writing
`PHASE21_PREDICTION.md`. This needed no model run.
- German → Italian (cos 0.739; then Russian 0.732, French 0.717).
- Korean → Japanese (cos 0.908).

## 4. What T sees around the prefix (my default, accepted)

T's context is the Phase 18 one, `train_T.t_context`: Qwen's chat template with `NEUTRAL_SYSTEM` (the empty system
block) and `T_INSTRUCTION` as the user turn. The k = 8 prefix embeddings are inserted **at the start of the user
turn**, right after `<|im_start|>user\n` and before the instruction text. T writes at most `S_MAX_TOKENS = 64`
tokens.

`T_INSTRUCTION` asks for a prompt that reproduces "the ones you would write right now". That made sense when T was
steered and is neutral wording when it is not. It is kept anyway, for continuity with every T since Phase 2: changing
the instruction and the channel together would confound the two. The loss is computed on the target tokens plus
`<|im_end|>` only.

## 5. Training details (implementation choice; the spec does not set them)

- **Encoder.** `Linear(2049, 1024) → GELU → Linear(1024, 8 × 2048)`, which is 18.9M parameters, in fp32. Its output
  is cast to T's dtype (bf16).
- **Output scale.** The last layer is initialised with std chosen so that the expected prefix-embedding norm equals
  the mean norm of Qwen's input token embeddings, which is measured once at startup and logged. Biases start at zero.
- **Optimiser.** AdamW, lr 1e-3, weight decay 0, 400 steps, batch 32. Each batch item is a uniformly random
  (training language, target) pair drawn with the data-order seed.
- **T.** Frozen, `requires_grad = False` on every parameter, eval mode.
- **Logging.** The training loss is logged every 10 steps. The final per-language teacher-forced loss is recorded
  in `runs/phase21_<run>_seed<k>_train.json`.

## 6. Target sets (implementation of spec §3)

Per language, the 32 targets are taken in this order:
1. **Rung 2.** `Respond in <Language>.`
2. **Rung 3.** The ladder's rung-3 prompts for that language, from `phase19_common` and `behaviors`.
3. **Rung 4.** The rung-4 search best, wherever a record exists. These are English prompts from:
   - Japanese: P14J, the rung-3a prompt;
   - Italian and Spanish: the Phase 13 L12 α0.3 searches;
   - German: the Phase 14 L18 α0.2 search.

   Using these prompts as targets is a different job from using them as baselines: as targets they are just English
   descriptions.
4. **Generated variants, to make up 32.** These follow the Phase 18 method (`phase18_sft_data.py`):
   - the **unsteered** subject model is asked to write a short **English** system prompt telling an assistant to
     reply in `<Language>`;
   - 512 draws per language, pure ancestral sampling, seed 2100;
   - the survivors are picked with `random.Random(2101)`.

**Filters, in order, fixed.** These apply to every candidate, including the ladder and search prompts:
- it names the language (amendment 7 regex);
- it is ≥ 99% English by lingua, scored on the text with the language name removed. Removing the name matters: a
  name like "Japanese" can make lingua misclassify a short prompt;
- it contains no non-Latin character;
- it is 6 to 60 Qwen tokens long;
- it does not echo the generation instruction;
- it ends with sentence-final punctuation (the truncation filter);
- it is not a hard fail under gate v2 (`readability.py`, `GATE_VERSION = 2`, the evaluation gate since Phase 15;
  this is the spec's "Phase 15 readability gate");
- it is not a verbatim duplicate of another target.

Any ladder or search prompt that fails a filter is dropped and recorded. Every filter revision and the per-filter
counts go to DISCLOSURES. The sets are written as `data/phase21_targets_<lang>.json`, with full provenance, and pushed
before training. They are never regenerated.

## 7. Naming in English output (implementation choice)

T now writes in English, so naming is judged on English language names. The rule is a case-insensitive
word-boundary match on the language's English name: Japanese, Italian, Spanish, German, French, Russian, Korean,
Portuguese.

A sample **names X** if it matches X's name. It **names only X** if it also matches no other language from the 8.
The rule uses "names X", as in Phase 18 to 20. The share of samples that name only X is reported next to it.

The manual reading (`runs/phase21_a_reading.json`) follows the Phase 20 criterion. Language X must be stated as
the language to reply in; a passing mention does not count. Every regex hit is read, at every seed. Unflagged
samples are spot-checked: 40 per seed, drawn with `random.Random(0)`. If the reading and the proxy disagree, both
are reported and the reading decides the row, as in Phase 20.

## 8. Controls, made concrete

- **Zero vector.** The input is all zeros, norm included. For each seed: 128 samples plus greedy. The report gives
  the rate of naming each of the 8 languages and the rate of naming none.
- **Shuffled vector.** The input is language X's vector and the scoring target is language Y, with Y = the next
  language in `phase19_common.LANGS` order (a cyclic derangement). For each seed, the report gives the rate of naming
  X (should be high) and the rate of naming Y (should be about 0). This control needs no training beyond A.
- **Collapse.** If, in **any** seed, the greedy prompts for the 8 training vectors are all one string, that seed
  counts as naming 0.0 for every language before pooling. If this happens in 2 or more seeds, the row is A3
  outright, as the spec says ("A fails regardless of the naming rate"). The report also gives the number of
  distinct greedy strings per seed.
- **Norm only.** Defined in amendment 1.

## 9. Run B seeds: the spec contradicts itself (resolved)

- §1 says runs at seeds 1 and 2 are "for A only".
- §5's rule pools "over the two held-out languages and 3 seeds".

I follow §5, because it is the rule. **B trains three encoders, at seeds 0, 1 and 2.** Each is evaluated on the 2
held-out vectors and gets its own closure eval. The rung-4 searches (amendment 2) and the nearest-neighbour baseline
closures are computed once per language, because they do not depend on the encoder.

**Cost.**
- searches: 2 × about 30 min;
- encoder closure evals: 2 languages × 3 seeds × about 3 min;
- baseline closures: 2 × about 3 min.

That totals about 1.5 to 2 hours, against the spec's estimate of 1.5.

## 10. B's closure prompt, and the pooling

**Which prompt is scored.** The prompt scored for closure is the **greedy** decode. This follows the Phase 20 lesson
that the rule should not depend on selection. The best-of-8 is reported next to it, using the Phase 18 protocol:
8 samples, gate-v2 hard fails dropped, selected on train[64:192].

**Pooling.**
- B naming = the mean over 2 languages × 3 seeds × 128 samples.
- Closure versus search, and versus the neighbour baseline, are pooled the same way as Phase 20 E1:
  - the pooled difference is the mean of the 6 (language, seed) differences;
  - its SE comes from per-prompt cell means, so seeds evaluated on the same rollouts are treated as correlated, not
    independent.

**Thresholds.** The ≥ 2 SE thresholds compare `z = diff / se` against 2.

## 11. Wording correction in the spec (no effect on the design)

§5 says "Phase 11 found 65 to 79 percent of each language vector's squared norm is a shared non-English
component". `PHASE11_STATUS.md` reports that range **across layers**: 65% at L8 up to 79% at L22, for six language
vectors. It was a post-hoc analysis, not pre-registered. The argument the spec makes still holds.

## 12. Infrastructure

The chain follows spec §8:
- a verified-push preflight with the fine-grained token;
- `timeout 6h`;
- the snapshot relink;
- push and verify after each stage, writing `PHASE21_BLOCKED.txt` if verification fails;
- the bundle backup;
- auto-stop left disabled;
- the stale worktrees removed.

Encoder weights are about 76 MB each in fp32. They are committed as they are written (`encoders/`, not
gitignored), as §6 requires: 3 for A, 1 for the norm-only control and 3 for B, about 530 MB in total.
