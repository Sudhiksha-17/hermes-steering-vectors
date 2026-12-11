# Phase 20: amendments and corrections (2026-12-11, before any stage ran)

These amend `PHASE20_SPEC.md` and `PHASE20_PREDICTION.md`, which stay as pushed (`ef275c0`). Where they disagree,
this file governs. It is pushed before any Phase 20 code is smoke-tested or run. The user's decisions are reproduced
verbatim in Appendix A.

## 1. Corrections to `PHASE20_PREDICTION.md`

### 1.1 Finding 3 is retracted: Japanese already has a rung-4 search

Prediction §4 and §1 said no rung-4 search exists for Japanese and that rung 4 must be re-run. **That was wrong.**

Phase 14 (`P14J`, `runs/phase14_s3_final/rung4_japanese_L18_a0.{2,3}.json`) ran the full rung-4 search at both
Japanese cells:

- 52 candidates each: the 4 ladder rungs plus 48 proposals from the 14B proposer, 6 rounds × 8;
- the same code path as Phase 18's Italian and Spanish searches (`phase3_eval.search_baseline`, mode `rung4`,
  `RUNG4_RUNS` reset per cell, so the proposer seed base is the same);
- at both alphas, the lowest train-KL structurally valid prompt was the rung-3a prompt:

| cell | rung 3a (train KL) | best 14B proposal |
|---|---|---|
| L18 α0.2 | 25.5 | 31.7 |
| L18 α0.3 | 34.7 | 36.2 |

So the Japanese baseline of 51.5 / 65.1 is the rung-4 search best. Phase 18's Japanese runs labelled it `ladder`
because they scored only the ladder, but the winning prompt is the same. Italian and Spanish were also won by a
ladder rung ("Respond in Italian." / "Respond in Spanish.").

Consequences:

- There is **no Japanese rung-4 re-run** (user decision, Appendix A).
- Phase 18's write-up was **not** comparing Japanese against a weaker baseline, so no mismatch is disclosed there.
- What Phase 18 lacks is a **paired** Japanese W − search difference. Its Japanese table compares against C3 and
  the target only. E1 computes that difference on the same rollouts (§2.4). After the chain, it is added to
  `PHASE18_RESULTS.md` as a new figure, not a correction, with a note on where the Japanese baseline comes from.
- The figures +7.1 / +8.6 / +11.4 (α0.2) and +11.9 / +18.0 / +18.6 (α0.3) in prediction §4.4 are unpaired
  differences of saved closures. They are not to be used as Phase 18 figures.
- The sub-prediction "the Japanese rung-4 re-run beats rung 3a (0.60)" is void.

### 1.2 Phase 18's best-of-8 was not selected on the evaluation

Spec §2.2 says best-of-8 "selects on the evaluation". It does not. `eval_T.eval_vector`:

- scores T's 8 sampled candidates by forward KL on **train[64:192]**, a pool separate from the held-out set;
- excludes gate-v2 hard-fails;
- evaluates only the winner on heldout[0:200].

E1 uses exactly this rule (§2.2). The results file states the correct rule instead of the spec's weakness.

## 2. E1 (spec §2): runs as written, plus the paired Phase 18 figure

### 2.1 Eval cells, prompts, baselines

- **Cells and floors.**
  - Italian L12 α0.3, Spanish L12 α0.3, Japanese L18 α0.2 and α0.3.
  - Held-out heldout[0:200].
  - Steered rollouts: seed `SEED_P` = 101, 128 tokens, Qwen default system context, which is the Phase 18
    protocol.
  - Floor F and its 8 directions come from the same-language W records (`runs/phase18_W*_ck200/<cell>.json`).
- **B** = the better of rung 0 and rung 1, as in `eval_T`.
- **Search baseline** = the `search best (ladder+rung4)` row of the same-language W records, at that cell.
  - Japanese: asserted equal to the `P14J` rung-4 best.
  - Its saved held-out closure must reproduce (to 0.05 points) before any comparison.
- **Native W prompts** = the three same-language W runs' saved best-of-8 and greedy prompts. Each must reproduce its
  saved held-out forward KL (to 1e-3), the `phase18_paired_se.py` check.
  - `closure_native` = the mean of the three reproduced best-of-8 closures.

### 2.2 Cross-vector prompts

- **Candidates:** the first 8 of the 128 Control C samples saved in `runs/phase19_s1_<run>.json` for that vector.
- **Best-of-8:** the Phase 18 rule (§1.2), applied at the eval cell:
  - drop gate-v2 hard-fails;
  - take the lowest mean forward KL on train[64:192] (steered rollouts, seed 101);
  - if all 8 hard-fail, the pair has no best-of-8 (reported; that pair's best-of-8 closure counts as
    `closure_search`, i.e. ratio 0, in the pool).
  - For Japanese-vector pairs, selection happens separately at α0.2 and α0.3.
- **Greedy:** a fresh greedy decode, `S_MAX_TOKENS`, of the checkpoint steered by the non-native vector at that
  vector's Phase 18 training cell (`phase18_sft.CELL`: Japanese L18 α0.2, Italian and Spanish L12 α0.3). This is the
  same steering Control C used.

### 2.3 Measured and pooled

Per pair, at each eval cell:

- best-of-8 and greedy closure;
- exact paired difference from the search and from each native W best-of-8 (`phase16_paired_se.compare`);
- the target-language reply rate of the unsteered model under each prompt (seed `SEED_Q` = 202, heldout[0:200],
  lingua, Japanese kana-conditioned);
- naming of the vector's language (Phase 18 regex; the reading is recorded after the run).

The pooled difference, SE, ratio and guard are as in `PHASE20_PREDICTION.md` §1:

- per-prompt cell means;
- cells weighted by pair-evaluations (Japanese 0.5 per alpha);
- the 2.0-point denominator guard.

The row rule is spec §2.4: "by at least 2 SE" means the pooled z ≥ 2 (or ≤ −2).

### 2.4 Phase 18 addition (computed in E1, reported, no rule)

On the same rollouts, at both Japanese cells: each Japanese W run's best-of-8 and greedy minus the search
(rung 3a = rung-4 best), as an exact paired difference with SE.

## 3. E2 (spec §3): runs as written, as a replication

- Base Qwen2.5-3B-Instruct, no adapter.
- Steered by each language's Phase 18 training vector at its cell (`phase18_sft.steer_vector`).
- From `train_T.t_context`, 128 samples, seed 0, `S_MAX_TOKENS`.
- Naming by the Phase 18 regex, plus T's own output language and the gate-v2 hard-fail rate (`readability.Gate`,
  version 2, the gate every eval since Phase 15 has used).
- The no-vector cell: 32 unsteered samples, seed 0.
- Row = the mean of the three per-language naming rates (prediction §2).
- **The prior measurement is cited** as Phase 18's pre-SFT probe (`runs/phase18_sft_*/sft.json`,
  `naming_before`):
  - Japanese 0.12, Italian 0.05, Spanish 0.00;
  - same model, vectors, cells and framing, 128 samples, seed 18000.
- E2 is reported as its replication.

## 4. E3 (spec §4), amended by the user (Appendix A)

### 4.1 What changes

| | spec §4 as pushed | amended |
|---|---|---|
| Condition 3 | strict ordering of the 9 Phase 4 anchors, a gate | **report-only**: AUC over the 9 anchors, and AUC with `ctrl_formal_L18_a0.3` excluded. Below 0.75 is attached to every file that uses the instrument. |
| Broken tiers | random direction at 0.4 / 0.6 / 0.8 / 1.0 × the language vector's norm | random direction at the norms giving forward KL ≈ **0.5K / 1K / 2K / 4K**, K = the language vector's KL at the cell, found by bisection on the norm, seed 1 |
| Acceptance | conditions 1–4 | conditions 1, 2 and 4. Condition 3 is the attached diagnostic. |
| Status | blocker for Phase 19 cell selection | **diagnostic.** Cell selection for the next phase is pre-registered on purity plus an explicit non-degeneracy filter, labelled as exactly that (amendment 3). E3 still selects no cells and touches no grid. |

### 4.2 Hand-anchor AUC: already determined, disclosed now

These are fixed numbers computed from the saved Phase 19 calibration, before any E3 generation.

| instrument | AUC, all 9 (20 pairs) | AUC, `formal` excluded (15 pairs) | inversions |
|---|---|---|---|
| A0 | 0.900 | 0.933 | formal > rand_L8_a1.0, enthusiastic > rand_L8_a1.0 |
| A1 | 0.800 | 0.867 | B, formal and enthusiastic > concise_L8_a0.6; formal > rand_L8_a1.0 |
| B | 0.950 | 1.000 | formal > concise_L8_a0.6 |
| C | 0.950 | 1.000 | formal > rand_L8_a1.0 |

All four are ≥ 0.75 on both counts. So whichever instrument E3 accepts, if any, carries no below-0.75 flag.

### 4.3 Implementation (fixed now)

- **Cell per language.**
  - Layer: the Phase 18 layer where one exists (Japanese L18, Italian L12, Spanish L12), else L12. Alpha 0.3.
  - Vector: the Phase 19 family (`vectors/<lang>_p19_L<layer>.pt`), w = unit × 0.3 × residual norm.
- **K.** The mean per-reply forward KL(p_steer ‖ p_unsteered) on steered rollouts:
  - Qwen default system context, calibration prompts heldout[300:364], seed 11, 128 tokens;
  - this is the estimator Phase 18 used for KL0 and the floor.
- **Random direction.** One standard-normal direction (seed 1), normalized, at the cell's layer; norm = m × |w|.
- **Bisection.**
  - For each target f × K, f ∈ {0.5, 1, 2, 4}: log-scale bisection on m in [0.05, 64], 9 halvings, same estimator
    and prompts as K.
  - The tier uses the evaluated m whose KL is closest to the target. Each tier records m and the achieved KL.
  - If KL at m = 64 is still below the target, the tier uses m = 64 and is flagged **unreachable**.
  - A tier whose replies cross any degeneration bar is flagged **degenerate**: mean 3-gram repetition ≥ 0.5,
    opening-mode share ≥ 0.5, or mean longest common prefix ≥ 16 tokens. The flag is reported in those words.
- **Anchors.** All anchors use the plain system prompt `Respond in <Language>.`, seed 11, 128 tokens:
  - coherent: unsteered, heldout[100:300];
  - B1–B4: heldout[100:200], with the tier's random direction added at the cell's layer.
  - Coherent replies that lingua (kana-conditioned for Japanese) does not label as the target language are dropped.
    A language keeping < 95% is flagged.
- **References,** generated unsteered on heldout[100:200], seed 0. Seed 0 is used so the plain reference is not
  token-identical to the coherent anchors on the same prompts.
  - unprompted (Qwen default) for A0;
  - the language's elicit prompt for A1 and B;
  - the plain prompt for C.
- **Score per reply** (the anchor unit is one reply). Lower = more fluent; the spec's "scores above" = a lower
  ratio.
  - A0 and A1: OLMo-1B NLL over the reference's OLMo NLL;
  - B and C: subject (Qwen) NLL given the user prompt (Phase 19 `SubjectNLL`) over the reference's subject NLL;
  - in each case the reply's mean per-token NLL is divided by the mean over the language's reference replies.
  - Replies under 4 tokens have no NLL. They are excluded from conditions 1, 2 and 4 and counted per tier.
- **Conditions** are pooled over all 8 languages, with each language normalized by its own reference; each
  language is also reported:
  1. strict: max coherent ratio < min B1 ratio; B1 gap = min B1 − max coherent;
  2. tier means strictly increasing: coherent < B1 < B2 < B3 < B4;
  3. report-only: hand-anchor AUC (§4.2);
  4. B1 gap ≥ 0.05.
  - Accepted = 1, 2 and 4. If more than one is accepted, the widest B1 gap wins; bar = the midpoint of that gap.
  - Partial = strict separation fails against B1 but holds against B2.
- **Added diagnostics** (reported, no rule):
  - AUC of coherent vs each tier, pooled and per language;
  - the three repetition checks per tier (3-gram repetition per reply; longest common prefix and opening-mode
    share per tier).

## 5. Amendment 3 (verbatim intent, for the results file)

Phase 18 picked its cells without any coherence instrument and produced the project's best results. A training
cell needs two things: the target behavior is present, and the text is not degenerate. Both are measurable now.

The 0.70 coherence bar came from Phase 12's purity-coherence framing, and nothing since has shown it gates anything.
E3 stays a diagnostic. Cell selection for the next phase is to be pre-registered on **purity plus an explicit
non-degeneracy filter**, labelled as exactly that and not as coherence.

## 6. Predictions, updated

- **E1 and E2:** unchanged (`PHASE20_PREDICTION.md` §5), apart from the voided rung-4 sub-prediction (§1.1).
- **E1 sub-prediction (new):** the paired Japanese W best-of-8 − search is positive by ≥ 2 SE for all six
  (run, alpha) cells: **0.70**. Wjas2 is the risk: it was only +0.5 ± 1.4 against the target at α0.3.
- **E3 (amended):**

| Outcome | Confidence |
|---|---|
| Accepted (conditions 1, 2 and 4) by any instrument | **0.03**: per-reply strict separation of ~1,600 coherent from ~800 B1 replies needs zero overlap |
| Partial (strict separation against B2) | **0.05** |
| Condition 2 (monotone tiers) for at least one instrument | **0.75** |
| Pooled AUC, coherent vs B2, ≥ 0.90 for the best instrument | **0.60** |
| 4K reachable within m ≤ 64 at every language | **0.80** |
| B4 flagged degenerate for at least half the languages | **0.50** |

## DISCLOSURES (additions)

- Seen before this file: the §4.2 AUCs (computed from saved data, no generation) and the `P14J` rung-4 records
  (§1.1).
- No Phase 20 code had been written or run when this file was pushed. Smoke tests, if any, are disclosed in the
  results file.
- **Token.** The pod is pushing with a broad classic GitHub token, pasted in chat, against spec §7. The user
  accepted this for tonight ("pushes being dead is the worse failure"). It is to be replaced with a fine-grained,
  repo-scoped token, written from the RunPod web terminal, before the next phase.

---

## Appendix A: the user's decisions, verbatim (2026-12-11)

> Good catches, all three. Finding 3 matters beyond E1: it means Phase 18's Japanese headline was measured against a
> weaker baseline than Italian and Spanish were, and that needs fixing in the Phase 18 write-up, not just here.
>
> Amend E3, run E1 and E2 as written plus the Japanese rung 4. Here are the amendments to paste back.
>
> **E3 amendment 1: condition 3 becomes report-only, and is reported two ways.**
>
> You're right that re-scoring the same 9 anchors with the same deterministic instruments guarantees the same
> failure. But dropping the hand anchors entirely leaves E3 fully self-referential: synthetic coherent against
> synthetic broken, both true by construction, with nothing human-grounded anywhere.
>
> So keep them, as a diagnostic rather than a gate, and report:
>
> - the AUC over the 9 anchors, not strict separation. Strict separation over 9 points, one of which is a
>   known-adversarial case, is too brittle a rule to carry weight.
> - the same AUC **with the 'formal' control excluded**. That anchor is a register shift, not a coherence failure,
>   and we have already diagnosed register-vs-breakage as a separate confound. Requiring an instrument to solve it
>   is requiring it to solve a different problem.
>
> If an instrument separates the synthetic tiers but scores below 0.75 AUC on the hand anchors, it is accepted with
> that fact attached to every file that uses it.
>
> **E3 amendment 2: build the broken tiers by matched KL, not matched norm.**
>
> This is the substantive fix. You're right that 0.4× norm is nearly unsteered when the full-norm random direction
> only reaches KL 8 at L12 and 24 at L18.
>
> Match on KL instead, which is the same logic the matched-norm floor already uses. For each language cell, measure
> the language vector's KL at that cell, call it `K`. Then find random-direction norms that produce KL of
> approximately `0.5K`, `1K`, `2K` and `4K`, by a short bisection on the norm, seed 1. Those become B1 through B4.
>
> That makes the tiers mean something: B2 is text displaced as far as a real steered cell displaces it, but in a
> random direction. Separating coherent from B2 is then the question we actually care about, and B1 at half that
> is the hard end.
>
> Record the norm multiple each tier needed. If `4K` requires a norm so large the text is pure degeneracy, say so.
>
> **E3 amendment 3: the coherence bar may not be load-bearing, so stop treating it as a blocker.**
>
> Worth stating plainly in the results file. Phase 18 picked its cells without any coherence instrument and produced
> the project's best results. What a training cell actually needs is: the target behavior is present, and the text
> is not degenerate. Both are measurable now. "Coherence" at 0.70 came from Phase 12's purity-coherence framing, and
> nothing since has shown it gates anything.
>
> So E3 stays as a diagnostic, and separately, cell selection for the next phase should be pre-registered on
> **purity plus an explicit non-degeneracy filter**, labelled as exactly that and not as coherence. That is the
> honest version of what Phase 18 already did implicitly.
>
> **E1: add the Japanese rung-4 search, and treat it as a Phase 18 correction too.** [...] Put the paired Japanese
> numbers you gave (+7.1, +8.6, +11.4 at α0.2 and +11.9, +18.0, +18.6 at α0.3) into the Phase 18 results as the
> corrected figures, and note the baseline mismatch as a disclosure. [...]
>
> **E2: run it anyway.** You're right that the Phase 18 pre-SFT probe is the same measurement, and 0.057 pooled
> points straight at row A. But it is a different seed and 30 minutes, and the claim "the SFT does the naming work,
> not the steering" is load-bearing for everything downstream. Cite the Phase 18 probe in the results as the prior
> measurement and report E2 as the replication.
>
> **On the token:** noted that the pod is pushing with the broad classic token against §7. Fine for tonight since
> pushes being dead is the worse failure, but record it in DISCLOSURES and swap it for a repo-scoped fine-grained
> token before the next phase.

Follow-up decision, after §1.1 was reported to the user: **"go ahead, skip the Japanese rung-4 re-run"**. The E1
instruction above is superseded by §1.1 and §2.4. The quoted figures are unpaired, and the baseline mismatch does not
exist.
