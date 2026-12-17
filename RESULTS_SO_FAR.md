# Results so far: Phases 18 to 22e (draft written 2026-12-17)

This file collects facts already stated in the repository's results files; it claims nothing new. Each claim gives
its number, its source, and whether it was **pre-registered** (the rule or prediction was pushed before the run),
**post-hoc** (decided or computed after the data were seen), or **descriptive** (reported, no rule attached). Every
retraction, correction and post-hoc amendment found in those files is listed with its date, in the claim's row and
again in the log at the end.

Subject model throughout: Qwen2.5-3B-Instruct. Closure = 100·(B − KL)/(B − F), where B is the better of rung 0
(neutral) and rung 1 (generic), and F is the 8-direction matched-norm random floor, on heldout[0:200] (the Phase 18
protocol). "Paired" differences are on identical rollouts, with per-prompt SEs.

**Phase 22 v2** (gate A) is in progress: see `PHASE22V2_GATE_A.md` once written. Nothing from it is reported here.

## Phase 18: warm start (W) for the GRPO encoder (2026-12-10 to 12-11)

Sources: `PHASE18_RESULTS.md`, `PHASE18_PREDICTION.md`, `runs/phase18_paired_se.json`, `runs/phase18_japanese_vs_search.json`.

| claim | number | status |
|---|---|---|
| W on Japanese (L18) wins by the decision rule: row 1 | 3/3 seeds name Japanese; closure 60.53 (α0.2) and 81.27 (α0.3) against thresholds 54.88 and 71.50 | pre-registered rule; decided on the regex proxy, then confirmed by reading (12/12, recorded 2026-12-12) |
| W beats same-seed C3 on every seed and both α | +2.6 to +5.4 (α0.2), +4.4 to +11.5 (α0.3), paired | pre-registered comparison |
| W beats the Japanese search (Phase 14 rung-4 best), paired | best-of-8 − search: +7.12 to +11.39 (α0.2), +11.92 to +18.58 (α0.3); smallest z 4.7 | **added 2026-12-12** (computed in Phase 20 E1) as a new figure, see the log |
| L: W beats the fresh rung-4 search on Italian and Spanish (L12 α0.3) | Italian +9.1 to +9.8 (closure 47.6 vs 38.1); Spanish +12.0 to +14.6 (57.5 vs 43.8); each 6–12 SE | pre-registered comparison; this reverses Phase 13's T − search (Italian −13.2, Spanish −4.7) |
| W's prompts name the language | 6/6 L runs (reading); the search best is "Respond in Italian." / "Respond in Spanish." | descriptive |
| W's replies are in the target language slightly less often than under the search prompt | 80–90% vs 89.5–94% | descriptive |

Caveats stated in the source: the seeds vary GRPO, not SFT (the same 32 SFT prompts), so the seed spread understates
variance; the GRPO reference policy is the base model; at α0.3 on Japanese the floor is wide (F = 24.0, range
20.9–28.8).

## Phase 19 pre-screen (2026-12-11)

Sources: `PHASE19_PRESCREEN_RESULTS.md`, `PHASE19_PRESCREEN_PREDICTION.md`, `runs/phase19_s1_reading.json`.

| claim | number | status |
|---|---|---|
| S1: row 2, fluency drag (T names the language only while it is itself writing in it) | N_free 0.0278 pooled after reading (0.0286 by regex), far below the 0.20 bar | pre-registered rule; predicted 0.85; one reading disagreement changed Wjas0 N_free from 1/128 to 0/128 (2026-12-12), row unchanged |
| Control B (English-only prefix): no sample passed the English filter | N_en undefined | pre-registered control; row 2 rests on Control A alone |
| Control C (another language's vector) | T names that vector's language at 0.12–1.00 and never its own training language | added by me, reported only |
| No coherence instrument separates the anchors | 4 attempts (A0, A1, B, C), all with negative gaps (−0.18 to −0.38) | pre-registered acceptance rule; fallback: no cells selected, S3 and S4 skipped |
| S2 purity grid | 392 cells (8 languages × 49); cells with purity ≥ 0.90: 17 (Korean) to 39 (French) per language, 234 in all | descriptive; **the grid was generated before any coherence instrument was settled** (disclosed) |

## Phase 20 (2026-12-11 to 12-12)

Sources: `PHASE20_RESULTS.md`, `PHASE20_AMENDMENTS.md`, `PHASE20_AMENDMENTS_2.md`, `PHASE20_DISCLOSURES.md`.

| claim | number | status |
|---|---|---|
| E1 (cross-vector prompts): row 3 | pooled greedy cross − search −8.83 ± 0.70 (z −12.67); best-of-8 −1.02 ± 0.74 (z −1.37) | pre-registered rule; **pooled values corrected for a sign bug on 2026-12-12**, row unchanged |
| E1 headline | "Transfer between closely related vectors only. Both held-out Japanese pairings are worse than the search." | **post-hoc wording, 2026-12-12, user decision**; the pre-registered wording was "naming without function" |
| E1 by pairing (best-of-8 − search) | ja↔it −6.30, ja↔es −3.76, it↔es +7.00 | descriptive |
| Selection recovers most of greedy's deficit | 7.81 points, 88% | descriptive |
| E2: row A, the SFT contributes most of the naming | base-model naming 0.047 (replicates the Phase 18 pre-SFT probe, 0.057); reading 480/480 | pre-registered rule |
| E3: coherence anchors rebuilt | no instrument accepted; the language confound is small (B1 0.91, B2 0.92) | pre-registered acceptance rule (as amended before the run); diagnostic only |

## Phase 21 (2026-12-12)

Sources: `PHASE21_RESULTS.md`, `PHASE21_DISCLOSURES.md`, `PHASE21_AMENDMENTS.md`.

| claim | number | status |
|---|---|---|
| Run A: row A1, the channel works (8 languages, 3 seeds) | pooled naming 0.971 by reading (0.978 regex), all 8 languages > 0.50 | pre-registered rule; reading agrees 3043/3072, no row changes |
| Run A zero vector names no language | — | descriptive; I had predicted it would (0.75) |
| Run B: row B3, no held-out mapping (German and Korean held out) | held-out naming 0.001 | pre-registered rule |
| "What B cannot settle" | now: "Six training vectors cannot determine a map to a held-out seventh, so B3 is uninformative in both directions." | **corrected 2026-12-16 after the results were seen**; the original pre-specified sentence is preserved in DISCLOSURES and in the spec |
| Limitation | "Run A measured naming only, so whether the encoder's prompts actually work is not established by Phase 21." | **added 2026-12-16** |

## Phase 21b: do run A's encoder prompts work? (2026-12-16)

Source: `PHASE21B_DIAGNOSTIC.md`. **A post-hoc diagnostic** whose predictions and code were pushed before it ran
(`1df8f05`).

| claim | number | status |
|---|---|---|
| Encoder prompts close part of the gap | pooled closure 32.1; > 0 in 8/8 languages | predictions pushed before the run |
| …but below rung 2 (`Respond in <Language>.`) | −7.3 ± 0.6 (z −12.2) | as above; P5 ("near rung 2") failed |
| …and below the search | −10.3 ± 0.5 (z −19.1) | as above |
| The tone clause the encoder learned costs closure | the encoder loses to rung 2 in 6/8 languages | descriptive |
| The steered model is almost fully target-language at this cell | steered target rate 0.88–0.99 (0.96 pooled) | descriptive |
| Fresh searches often pick rung 2 itself | 3/5 (Spanish, Russian, Portuguese); 4/8 including Italian (Phase 13) | descriptive |
| Seed spread is large | up to 21 points (Spanish 14.6–36.0) | descriptive |

Correction: a report label in the generated table named Phase 13 as the source of three fresh searches; fixed in
`5e86ce5` (2026-12-16), no numbers changed.

## Phase 22 v1: vector bank (2026-12-16)

Source: `PHASE22_K3.md`. Stopped at **K3** after segment 1 (pre-registered stop rule).

| claim | number | status |
|---|---|---|
| Judge validation | 7/76 behaviours pass; emotion 0/18 and topic 0/18 as whole families (K3) | pre-registered rule; I predicted 6 unmeasurable, the outcome was 69 |
| Purity | no behaviour passes; the bank is down to 5 language vectors after §7 | pre-registered rule |
| Diagnosis: the 3B writer often ignores the behaviour instruction; DiffMean vectors do nothing at L12 α0.3 | phi-4 finds the behaviour in 3–50% of 3B "positives"; pirate (100% clean positives) has a present rate of 0.01 when steered | post-hoc diagnosis |

## Phase 22d: writer, extraction method, scale (2026-12-17)

Source: `PHASE22D_DIAGNOSTIC.md`.

| claim | number | status |
|---|---|---|
| Rule 1: the 14B writer is not adopted | mean phi-4 hit 3B 0.50, 14B 0.73 (+0.24 < the 0.80 bar) | pre-registered rule |
| Rule 2: neutral extraction context | 8 vs 8 passes, tie keeps neutral; median cosine between the two 0.94 | pre-registered rule |
| Rule 3: "L12 α1.5 works" | 8/10 behaviours and 7/8 languages | pre-registered rule, **withdrawn in substance by a post-hoc check the same day (2026-12-17)**: the text is word salad |
| Post-hoc coherence (median NLL ≤ 3.0) | behaviours pass 1/10 at best (enthusiastic, L12 α0.6) | **post-hoc, exploratory**; it became a pre-registered criterion in 22e |
| Direction stability | cosine across writers 0.83, across contexts 0.94 | descriptive |

## Phase 22e: steering method (2026-12-17)

Source: `PHASE22E_DIAGNOSTIC.md`.

| claim | number | status |
|---|---|---|
| Stage 1 ends it: one setting works | M4 (trained, LM objective) at L12 α0.6: 8/8 behaviours (formal and verbose excluded) and 8/8 languages, after reading | pre-registered rule; I predicted 0.10 that any setting works, and M4 at 2 behaviours |
| No other method works | M0, M1, M2, M3, M4b pass 0–2 behaviours at any α | pre-registered |
| The window is narrow | α0.3: 0/10 behaviours; α1.0: 1/10 behaviours, 1/8 languages | pre-registered grid |
| Reading overturns automatic passes | 4 of 93 rejected | pre-registered reading rule |
| The pre-screen does not predict steering | pooled AUC 0.51 (agreement), 0.67 (separation); inverted among behaviours | pre-registered prediction failed |
| M4 is nearly orthogonal to DiffMean | median cosine 0.09 (0.10 in the predictions table) | **post-hoc** (the predicted value was 0.40) |
| Specificity: the positive-valence emotions cluster; anger is read as sadness | anger → sadness 0.66 | **post-hoc**, exploratory |

## Log of retractions, corrections and post-hoc changes (by date)

| date | phase | what | effect on the claim |
|---|---|---|---|
| 2026-12-11 | 20 | Amendments §1.1: prediction "finding 3" (no Japanese rung-4 search exists) **retracted**; one exists (Phase 14) | before any Phase 20 stage ran; the sub-prediction about it is void |
| 2026-12-12 | 20 | E1 pooled sign bug: +1.02/+8.83 corrected to −1.02 ± 0.74 / −8.83 ± 0.70 | row 3 unchanged; the chain's E1 commit `d8d5fab` carries the wrong sign |
| 2026-12-12 | 20 | Correction to amendments §1.1: the Japanese figures it called unpaired are the paired point estimates | the paired SEs (1.5–2.0) supplied by E1 |
| 2026-12-12 | 18 | New figure: Japanese W vs the search, paired (added to `PHASE18_RESULTS.md`) | all 6 clear 2 SE; not a change to the row |
| 2026-12-12 | 20 | E1 headline reworded after the data, by user decision | row, rule and consequence unchanged |
| 2026-12-12 | 20 | Wording correction: "Qwen default system context" means `NEUTRAL_SYSTEM` | no number changes |
| 2026-12-12 | 18–20 | Manual readings of every row decision | 12/12, 48/48, 480/480, 1151/1152; one sample changed (Phase 19 Wjas0 N_free), no row changed |
| 2026-12-12 | 21 | Amendment §11: wording of "65 to 79 percent" (that range is across layers) | no effect on the design |
| 2026-12-16 | 21 | "What B cannot settle" sentence corrected after B3 was known | row B3 unchanged; the original is preserved |
| 2026-12-16 | 21 | New limitation: run A measured naming only | led to the 21b diagnostic |
| 2026-12-16 | 21b | Report label fix (`5e86ce5`) | no numbers changed |
| 2026-12-17 | 22d | Rule 3's "L12 α1.5 works" shown by a post-hoc coherence check to be degenerate text | the rule's reading stands as recorded, but no claim rests on it; 22e adopted NLL ≤ 3.0 in advance |

## Not yet settled

- Phase 22 v2 gate A (replication of M4 on fresh prompts and seed, controls, orthogonality): **in progress**, see
  `PHASE22V2_GATE_A.md`.
- Whether a trained encoder T beats the search on unseen vectors: Phase 20 E1 (row 3) and Phase 21 run B (B3) say no
  so far, on language vectors only.
