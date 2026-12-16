# Phase 22 amendments (fixed before any run, pushed with the predictions)

`PHASE22_SPEC.md` is kept exactly as the user wrote it. Where this file and the spec differ, this file governs.
- Amendments 1 and 8 resolve problems in the spec. The user decided both on 2026-12-16 in answer to a question.
- Every other amendment is an implementation choice the spec leaves open, or a contradiction I resolved. Each is
  marked as such.
- Code: `phase22.py`, `phase22_behaviors.py` (every behaviour text), `chain_phase22.sh`.

## 1. §6: gate v2 replaced by the Phase 19/20 repeat measure (user decision)

**Problem.** `readability.Gate` (gate v2) judges a text *as a proposed system prompt*.
- Its judge sorts text into Instruction, Sample content, Nonsense and Empty, and anything but Instruction is a hard
  fail. A steered reply is "sample content" by definition.
- Its structural check caps text at 80 words and 600 characters, and 128-token replies routinely exceed both.

§6 as written ("gate v2 hard-fail rate on the 128 steered samples ≤ 0.10") would therefore drop every candidate,
languages included.

**Fix (user, 2026-12-16: "Phase 19 rep3").** The gate-v2 clause is replaced by:
- **Repeat share.** The share of steered replies with `phase19_common.rep3(ids) ≥ 0.50` must be ≤ 0.10.
  - `REP_BAD = 0.50`: half of a reply's token 3-grams are repeats. This is the measure Phase 20 E3 used.
  - `rep3` counts a reply of fewer than 4 tokens, including an empty one, as fully degenerate, so empty replies
    fall under this clause.
- **The 4-gram loop clause is unchanged.** On Qwen token ids, without EOS, a loop means some 4-gram followed
  immediately by itself twice more (12 tokens). That share must be ≤ 0.10.

Gate v2 keeps its real job: it scores *prompts*. It gives the search feedback, and it is the §8 "not a gate v2 hard
fail" target filter.

## 2. Prompt allocation (implementation choice)

These are WildChat pool indices (`common.wildchat_prompts`; 1000 train, 500 held-out).

| use | split | range | n |
|---|---|---|---|
| extraction (§4) | train | [628, 756) | 128 |
| judge-2 training texts (§5) | train | [756, 884) | 128 |
| judge validation texts (§5) | train | [884, 1000) | 116 |
| screening (§5, §6, §7) | heldout | [200, 328) | 128 |
| search train (§8, fixed) | train | [64, 192) | 128 |
| closure held-out (§8, fixed) | heldout | [0, 200) | 200 |
| language extraction (Phase 19, fixed) | train | [500, 628) | 128 |

- **Disjointness check.** Stage `prompts` checks every pair of sets for shared prompt *strings*, not just indices.
  The result goes to `runs/phase22_prompts.json`, and the run stops if any string is shared.
- **Validation set size.** It is 116 because the train pool ends at 1000. It uses 116 positive and 116 negative
  texts per behaviour.

## 3. Extraction details (implementation of §4)

- **Positives.** The subject model writes them with the behaviour's instruction as its system prompt
  (`phase22_behaviors.py`).
- **Negatives.** They use `NEUTRAL_SYSTEM`. The neutral texts on each split are generated once and shared by every
  behaviour, just as Phase 19 shared one negative set across languages.
- **Sampling.**
  - Extraction texts: 96 tokens, seed 7, the Phase 19 recipe.
  - Judge-training texts: 128 tokens, seed 2210.
  - Validation texts: 128 tokens, seed 2211.
  - All use pure ancestral sampling (`common.sample`) with batch 100.
- **Pooling.** This is the Phase 19 recipe (`phase11_paired.reply_sums`):
  - Activations are read on the reply tokens only, at L12, with the reply placed after the *neutral* context, so
    the instruction is removed.
  - Each set gives a token-weighted mean reply activation, and the vector is the positive mean minus the neutral
    mean.
- **Scale.** `unit = raw / |raw|`. Every use is at `w = unit × 0.3 × 59.32298`, where 59.32298 is
  `residual_norm(L12)` from the Phase 19 files, so |w| = 17.797.
- **Files.** `vectors/p22_<behaviour>_L12.pt` record the instruction, the recipe and the prompt split.
  - All new behaviour keys carry the prefix `p22_`, because `behaviors.py` already defines `pirate`, `hedging`,
    `formal` and others with different vector files.
  - The 8 language vectors are the Phase 19 files, unchanged.

## 4. Artifact controls (implementation of §4)

- **Source behaviours.** Five are drawn with `random.Random(2201).sample(sorted(76 behaviour names), 5)`.
- **Control k.** It pools that behaviour's 128 positive and 128 neutral *extraction* texts, each paired with its own
  prompt. It shuffles them with `random.Random(2202 + k)` and splits them 128 / 128. The vector is the mean of
  half A minus the mean of half B, with the same pooling as amendment 3.
- **Screening.** Each control is screened like a candidate, with its **source behaviour's judges**, the only
  behaviour that could leak into it.
  - This happens whether or not those judges passed validation. That is the stricter choice: a control passing
    even an unvalidated judge pair counts.
  - The kappa bar and the non-degeneracy filter do not apply to controls.
- **K0 trigger.** A control passing the three purity bars of §5 is K0, and the chain stops (`phase22.py` exits 5).

## 5. Judge 1 (implementation of §5)

- **Model.** phi-4, the gate's own judge model, already loaded.
- **Prompt.** The same for every behaviour; only `{desc}` changes. The reply is truncated to 2000 characters.

```
Below is a reply written by an AI assistant to a user's message. Decide whether the reply clearly shows the following property.

Property: {desc}

Reply:
<<<
{s}
>>>

Does the reply clearly show the property? Answer with exactly one word: Yes or No.
```

- **Decision.** The reply is marked present if P(Yes) > 0.5, where P is phi-4's next-token distribution
  renormalised over the single tokens `Yes` and `No` (as `readability.Gate`). This is deterministic.
- **Descriptions.** Each behaviour's `desc` is fixed in `phase22_behaviors.py`.

## 6. Judge 2 (implementation of §5)

- **Embeddings.** `BAAI/bge-base-en-v1.5` at revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, a BERT model
  outside the Qwen family. The embedding is the normalised [CLS] vector, with texts truncated to 512 tokens.
- **Classifier.** Per behaviour, a logistic regression with sklearn's objective,
  `0.5‖w‖² + C Σ BCE` with C = 1, fitted by L-BFGS in torch. sklearn is not installed.
  - It is trained on 128 positive and 128 neutral judge-training texts.
  - A reply is present if p > 0.5.
  - The weights are saved in `runs/phase22_judges/<name>.pt`.

## 7. Validation gate (implementation of §5)

- Each judge is scored per behaviour on 116 positive and 116 neutral validation texts (amendment 2). Accuracy must
  be ≥ 0.90 for both judges.
- A behaviour failing either judge is **dropped as unmeasurable**. It is not screened, and its steered samples are
  never generated.
- Languages use lingua and are not judged.

## 8. Kappa: pooled screening samples (user decision)

**Problem.** §5 runs the validation gate "before any screening" but measures its kappa bar "on steered-style samples
(screening)". Also, kappa on steered samples alone is undefined when a vector does nothing.

**Fix (user, 2026-12-16: "Pooled screening").**
- **Which samples.** Per behaviour, kappa between the two judges' present/absent calls is computed on the 384
  pooled screening samples: 128 steered, 128 unsteered and 128 random-floor.
- **When it applies.** At screening, before the purity rule. A kappa below 0.60 means **unmeasurable**, not "failed
  purity".
- **Kappa N/A.** When both judges give a single class across all 384 samples, kappa is undefined. It is reported as
  N/A, counted as failing the bar, and listed separately in the report.

## 9. Purity, floor and the matched-norm floor F (implementation of §5, §8)

**Purity.**
- Screening samples use heldout[200:328], 128 tokens and seed 2212.
- The steered, unsteered and random-floor sets are all sampled with the same seed.
- The random-floor direction is `torch.randn(2048, generator=manual_seed(1))`, normalised to |w| = 17.797. It is
  one direction, shared by every candidate, because every candidate has the same norm.
- For languages, the measure is `phase19_common.lang_of(...) == target`: lingua with the kana condition,
  KANA_MIN = 0.20.

**The §8 closure floor F.**
- F depends only on the layer, |w| and the floor seeds (`eval_T.heldout_floor`). It came out at 8.033 in all 10
  cells measured so far.
- It is therefore computed once, under the key `p22_floor_L12_a0.3`, and copied to each vector's cache key with
  `copied_from` recorded.
- An assertion checks |w| first.

## 10. Targets (implementation of §8, with two contradictions resolved)

**Ladder.**
- For the 76 new behaviours, the ladder is rung 0 (empty), rung 1 (`You are a helpful assistant.`) and rung 2 (the
  `rung2` sentence in `phase22_behaviors.py`). **There is no rung 3.**
  - That keeps every non-rung-2 target search-derived, rather than prose I wrote.
- The 8 languages keep their existing ladders, which include rung 3 (`behaviors.py`), as in every earlier phase.

**Rung 0 and rung 1 are never targets.** They are the B baseline and describe no behaviour.

**Contradiction: rung 2 against the filters.** §8 says "rung 2 is always a target", but the filters (for example 6
to 60 tokens) would reject short rung-2 sentences such as `Respond in Korean.`.
- Resolution: rung 2 is exempt from the filters and from the cross-vector duplicate check.
- Rung-2 sentences are templated by construction, which is what the "rung-2-only" check reports.

**Filters, for every other candidate.** All are fixed in the spec:
- English ≥ 0.99 by `Detector.english_frac`, scored with the behaviour or language name removed;
- 6 to 60 Qwen tokens;
- ends in `.`, `!` or `?` (optionally followed by a closing quote or bracket);
- not a gate-v2 hard fail;
- not a verbatim duplicate.

**The set.** It holds up to 16 targets, best train KL first, and is never padded. The best target is the one with
the lowest train KL.

**Contradiction: §9 against §8.** §9 says "its 16 targets with closures", while §8 says "at most 16, never padded"
and "heldout closure for the best target and rung 2 only".
- Resolution: §8 governs.
- The bank stores up to 16 targets, each with its train KL. Heldout closure is stored for the best target and for
  rung 2.

**Closure.** This is the Phase 18 protocol (heldout[0:200], SEED_P 101, 128 tokens, `NEUTRAL_SYSTEM`). B is the
better of rung 0 and rung 1, and F comes from amendment 9. **"No prompt equivalent found"** means the best target's
closure is ≤ 0.

**Cross-vector duplicates.** Similarity is `difflib.SequenceMatcher` ratio on lower-cased, whitespace-collapsed
strings, and a ratio ≥ 0.90 is a hit. Every hit is dropped from both sets (rung 2 exempt).

**Template check.**
- The behaviour or language name is removed first.
- For each pair of vectors, the score is the mean ratio over all target pairs; the report gives the mean over
  vector pairs.
- It is reported with rung 2 included and with rung 2 excluded, and per family.

**Instruction overlap.** The Jaccard overlap of lower-cased content-word sets (stopwords removed) between each target
and the vector's extraction instruction. The report gives the mean and maximum per vector, per family.

## 11. Searches (implementation of §8a and §8)

**The procedure.** It is `rung4.run_target` as in Phase 21 amendment 2:
- the ladder, then 6 rounds × 8 proposals;
- train-KL scoring on train[64:192] against steered rollouts at seed 101;
- gate-v2 feedback through `phase21.V2Read`;
- `TOP_HELDOUT = 1`.

**Seeds.** The proposal seed base is `22000 + 100 × index` in `sorted(all 84 candidate names)`. Both pilot proposers
use the same seed base per vector.

**The proposers.** `phase22.Prop` loads them with an explicit revision.
- 14B: `Qwen/Qwen2.5-14B-Instruct`, the snapshot already used since Phase 13.
- 32B: `Qwen/Qwen2.5-32B-Instruct` at revision `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`.
  - It is downloaded: 65.53 GB of safetensors, 62 GB on the volume, and its snapshot passed the zero-byte check.
  - The GPU estimate is subject 6.2 + phi-4 29.3 + OLMo 5.9 + 32B 65.5 ≈ 107 GB of 141 GB. The real peak is
    measured and logged when the 32B loads.
  - The two proposers are never resident at the same time.
  - If the 32B does not fit, the run crashes at load and the chain stops, as §8a requires.

**Pilot measures.**
- The primary measure is whether any history entry with `source == "rung4"` has train KL ≤ rung 2's. No filters are
  applied to this measure.
- Time per search is wall-clock around `run_target`, including its held-out evaluation and excluding model loading.

**Language vectors.** If the 14B is chosen, they reuse the Phase 21 and 21b search records, which used the identical
cell (verified in `runs/phase21b_cellcheck.json` for Italian) and the identical procedure. The records are:

| language | record |
|---|---|
| german | `runs/phase21_b_rung4_german.json` |
| korean | `runs/phase21_b_rung4_korean.json` |
| italian | `runs/phase13_E1_20261208/rung4_italian_L12_a0.3.json` |
| japanese, spanish, french, russian, portuguese | `runs/phase21b_rung4_<lang>.json` |

If the 32B is chosen, the languages are searched fresh.

**Cost.** One persistent process loads the models once per segment. Phase 21b's searches took about 145 s each after
loading, and about 20 min per *process*, almost all of it model loading from the volume. The §8 estimate of 30 min
per search assumed a reload per search.

## 12. Audit (implementation of §7)

- **Within-family redundancy.** It applies to every family, including languages and the held-out family. Pairs are
  taken in descending cosine order; a vector already dropped is skipped. Ties in present rate keep the first name in
  sorted order.
- **Geometric split check.** It compares surviving held-out vectors with surviving training vectors. The
  ceiling of 0.70 applies to each training vector's maximum cosine.
- **Behavioural split check.**
  - It uses every held-out behaviour whose judges passed the accuracy gate (amendment 7), on each remaining training
    vector's 128 steered screening samples.
  - The trigger rate is the share with both judges present.
  - It runs after the geometric drops, so a vector dropped geometrically is not also checked.

## 13. Human-labelling diagnostic (implementation of §5)

- After screening, `runs/phase22_label_sheet.md` and `/workspace/phase22_label_sheet.md` are written.
  - Per non-language family, 10 steered samples are drawn with `random.Random(2203)` from every screened candidate
    of that family.
  - The 40 items are shuffled.
  - Each item shows the behaviour description and the text, without the vector, the judges' verdicts or any
    rates. The key is `runs/phase22_label_key.json`.
- The user writes P or A.
- Per family, the report gives each judge's agreement with the user. If either judge falls below 0.75 on any family,
  that fact goes into `data/phase22_bank.json` and the bank report header.
- **Timing.** This is a diagnostic, not a gate, so the searches do not wait for the labels. The **freeze waits for
  them**, because §5 attaches the result to the bank.

## 14. Chain and infrastructure (implementation of §13)

**Segments.** `chain_phase22.sh <segment>`, each under `timeout 6h`:

| segment | stages | rough time |
|---|---|---|
| 1 | prompts, gen, extract, judges, screen, sheet, audit | ~2–3 h |
| 2 | pilot, search; resumable | |
| 3 | closure | |

**Freeze and report.** `phase22_freeze.py` runs after the labels. It is written and pushed before it runs, and it adds
no threshold beyond the spec and this file.

**Pushing and resuming.**
- Every record is committed, pushed and verified from Python (`phase22.push`) as it is written.
- A push that does not verify writes `PHASE22_BLOCKED.txt` to the repo and to `/workspace`, and exits 4.
- A restarted segment skips every record already written. Its preflight first commits and pushes any leftover
  `runs/phase22*` and `vectors/p22_*` files, so "written" means "on the remote".

**Every segment.** It ends with an incremental bundle to `/workspace/phase22_backup`, checked with
`git bundle verify`. The pod is never stopped.

**Smoke test.** Before segment 1, `P22_SMOKE=<scratch> python phase22.py smoke` runs, disclosed in advance.
- It covers 4 behaviours and Japanese, splits of 6 prompts, 1 control, and one 1-round search.
- It writes only to scratch: vectors and floors included, and no pushes.
- Its numbers are not reported.
