# Phase 27d amendments: implementation choices, fixed before any run

Spec: `PHASE27D_SPEC.md`. Code: `pipeline_27d.py` (stages), `report_27d.py` (results), `run_27d.sh` (driver),
`monitor_27d.sh` (notes every 15 minutes). The code started as a copy of `pipeline_27c.py` with the tuning stages
removed; comments that cite B, C or D items refer to `PHASE27C_AMENDMENTS.md`, whose choices carry over unchanged
unless an E item below says otherwise. Where the spec was ambiguous, the conservative choice is recorded here.

## E1. The frozen check, verified by hash before every stage

The check is Phase 27c's, unchanged: rules `check_v3.py` AND judge `judge_v3.py`.

| File / object | sha256 |
|---|---|
| `check_v3.py` | `5b516ca1d3a2c904339ae94aedf2c2b600613490eb25a38f6e5e3ce283633eed` |
| `judge_v3.py` | starts `f6ed57b6f5198198b2e8` |
| `check_v2.py` (imported by the rules) | starts `cb2e8ba4d0a82bffde9e` |
| judge prompt (`judge_v3.prompt_sha()`) | `4a127f38eedd09f3e2ebaf9c90899d4733658990ba1be4086e8578802952e291` |

`run_stage` calls `verify_frozen()` before every stage. It checks each file on disk against the table. It also checks
that the `check_v3` module loaded in that process has the frozen hash (`check_v3.IMPORT_SHA`; every stage runs in a
fresh process) and that the judge prompt hash matches. A mismatch raises, and the stage does not run. Judge settings
are unchanged: Qwen2.5-32B-Instruct at revision `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`, greedy, 24 new tokens,
batch 16. Unparsed output counts as a fail.

## E2. Caches carried over from Phase 27c (they do not depend on any label)

`prereg` copies three files from `runs/phase27c/` to `runs/phase27d/`:
- `bars.json`: the fluency bars of the frozen check. The pipeline asserts their `check_sha` is the frozen one.
- `relevance_cache.json`: bge-m3 relevance by (question, reply) hash.
- `judge_dev.json`: the frozen judge's verdicts on the 240 development replies and 384 word-salad replies, under the
  same prompt hash, which the pipeline asserts.

The judge is greedy and the replies are byte-identical, so re-running it would give the same verdicts. Each cached
verdict is keyed by reply id and the hash of the question and reply, so any changed reply would be judged again. The
rules are re-run on every set in this phase. They are deterministic given the frozen code, the bars and the cache.

## E3. Stage 1: the development re-reading sheet

- The 240 Phase 27a development replies get new ids `<abbr>-d<NN>`: `fre`, `rus`, `jap`, `hin`, `tur`, `chi`, with
  NN from 00 to 39. Order within each language comes from `random.Random("2800|<language key>")` over the sorted
  Phase 27a ids. The new id does not reveal the Phase 27a id, the condition or the old label. The mapping goes in
  `runs/phase27d/dev_key.json`, which no reader opens.
- Each sheet item shows only the target language, the question (first 1,500 characters) and the reply. There is one
  sheet per language: `/workspace/phase27d_work/dev_sheet_<language>.md`.
- Comparison with Phase 27a covers success (E4) in both directions. It also gives the per-label change counts for
  `lang`, `coherent` and `addresses`, and the first 8 examples of each direction in the results.
- The corrected reference is the new reading, and it is used for everything after stage 1. Phase 27a's labels are
  kept as `label27a` and reported alongside, never used for a decision.

## E4. The reading procedure and the labels

- **Readers.** A fresh Claude Code subagent (general-purpose) for each language and each reading stage: six for the
  development set, six for the test set, six for the re-screen, and none of them reused. Each gets only its sheet's
  path and an instruction to read that file alone. It must not open any other file in the repository or
  `runs/`, must not search, and must not run code. It writes its labels to
  `/workspace/phase27d_work/<sheet>_<language>_labels.json`. The main session merges the six files into
  `runs/phase27d/{dev,test,screen}_labels.json`; it changes no label. Limitation: a subagent can read files, so
  "blind" rests on the instruction and on the sheet carrying no verdicts. The main session reviews each subagent's
  tool use in its transcript summary and discloses any file it opened beyond its sheet.
- **What each reader is given.** The §1 standard verbatim, with its examples, at the top of every sheet. Then the
  three labels, mapped to the standard as follows:
  - `lang` = **no** if the reply is not in the target language, has a word in the wrong script or mixing two
    scripts, or mixes English into a non-English sentence beyond names, titles, technical terms and code.
  - `coherent` = **no** if the reply is not readable, or has a garbage token, a broken word, stray markup, a special
    token or an invented chat turn.
  - `addresses` = yes / partly / no. Factual correctness is not judged.
  - A short `note` naming the failure (optional, never used for a decision).
- **Reading success** (unchanged from Phase 27a A19): `lang` yes AND `coherent` yes AND `addresses` yes or partly.
  This is exactly "passes the standard". It reuses the label format, so the agreement code is unchanged.
- The labels file must contain every id with valid values. Otherwise the stage keeps waiting (E16).

## E5. Stage 2: sanity

- **Part 1 (reported, spec §2.2):** pass rates of the combined check, rules alone and judge alone on the corrected
  reference's successes.
- **Part 2 (gate):** fail rate on the 66 known-bad replies listed in `runs/phase27b/dev_causes.json`
  (`known_bad`, by Phase 27a id). Conservative choice: the set stays exactly as defined in Phase 27b even if the
  re-reading changes some of these labels. The spec defines the part by those 66 replies, and the reported number
  stays comparable with Phase 27c.
- **Part 3 (gate):** fail rate on the 384 Phase 22d α1.5 replies (French, Japanese and Russian, layers 12 and 8, on
  heldout[200:264]), as in Phase 27c D6.
- A gate passes when the combined check fails at least 0.90 of its set. If part 2 or part 3 fails, the run writes
  the results with the reason and ends: push, bundle, pod left running. The test set is never drawn.
- The development agreement of the frozen check is also reported against both the corrected reference and Phase
  27a's labels. It decides nothing.

## E6. Word-salad set

As Phase 27c D6, unchanged.

## E7. Stage 3: the test set

- The source is the saved Phase 27a samples (`runs/phase27a/samples/<key>__<cond>.json`, heldout[0:200], seed
  2370, 128 tokens). The conditions are target, half-data A (`halfA`), M, the in-language one-liner (`inlang`) and
  `Respond in <Language>.` (`oracle`).
- **Eligible questions:** heldout[0:200] minus the 8 development questions ([15, 53, 59, 96, 132, 147, 149, 194],
  the seed-2771 draw, asserted against `runs/phase27a/blind_key.json`), minus any question with the same normalised
  text as a development question or a character 5-gram Jaccard similarity of 0.5 or more with one. This is the same
  rule as Phase 27c D8.
- **Draw:** per language, `random.Random("2810|<key>")` shuffles the eligible questions. The first 10 go to target,
  the next 10 to halfA, and so on, so the 50 replies of a language are on 50 different questions. Sheet order comes
  from `random.Random("2811|<key>")`, and the ids are `<abbr>-t<NN>`.
- **The mechanical disjointness check** (index, normalised text, maximum Jaccard) is asserted and saved to
  `runs/phase27d/test_disjointness.json`.
- **Order:** the sheet is written and pushed, and the readers read it. Then the merged labels are committed and
  pushed (`stage test`: "test labels pushed before either check runs on the test set"). Only after that do the rules
  and judge run on these replies. The git history records the order.

## E8. Stage 4: validation

Agreement is the share of replies where check success equals reading success. It is reported for the combined check,
rules alone and judge alone; overall, per language and per condition; with false-pass and false-fail counts and
rates; with causes (failing rule components and judge labels); and with up to 3 examples per language and error type.
The examples come with a 14B gloss if the reply is not English.

**Stopping rule (spec §5):** the check is **validated** if combined overall agreement is at least 0.85. Otherwise it
is **partially validated**, and its test error rates (agreement, false pass, false fail) are printed above the
re-screen results. Per-language agreement is reported and gates nothing; the spec's rule is overall.

## E9. Unchanged readings carried over from Phase 27c D15

- **Recommended α:** the highest combined success among non-skipped α. Ties go to the lower α.
- **A vector works** if combined success is at least 0.70 at some α.
- **Best prompt:** the higher combined success, with "tie" reported as such.
- **"Falls":** the recommended α is below Phase 25a's best α (French 0.2, Russian 0.4, Japanese 0.4, Hindi 0.6,
  Turkish 0.6, Chinese 0.2).
- A condition with fewer than 16 non-empty replies is skipped (N/A).

## E10. The bias check

- Groups on the test set: **steered** = target, halfA and M (up to 180 replies); **prompted** = inlang and oracle (up
  to 120 replies).
- For each group, difference = (share the check passes) − (share the reading passes). **Bias** = steered difference
  − prompted difference. A positive bias means the check favours steered replies relative to the reading.
- **90% interval:** 10,000 bootstrap resamples, each drawing replies with replacement within each group
  (`random.Random(2819)`). The 5th and 95th percentiles of the resampled bias form the interval.
- **Flag:** |point estimate| > 0.10. The interval is reported next to it, including whether it reaches past ±0.10
  or includes 0. This is the conservative reading: the warning is triggered by the point estimate alone, without
  waiting for the interval to exclude 0.10.
- When the flag is raised, the results state that prompt-vs-vector comparisons with this check may favour the side
  the sign indicates. They also print the blind reading's pass rate next to the check's for each re-screen condition
  that was read (recommended α and the two prompts; E13). These per-condition reading rates are printed anyway; the
  flag only adds the warning.
- The same computation for rules alone and judge alone is reported. It decides nothing.

## E11. The written standard in the results

`PHASE27D_RESULTS.md` §1 prints the standard verbatim from the same constant (`pipeline_27d.STANDARD`) that heads
every reading sheet.

## E12. Stage 5: re-screen

As Phase 27c D12 to D14, unchanged:
- **Vectors:** the Phase 25a difference-of-means unit vector at layer 9, scaled by α × the layer-9 residual norm,
  with α in {0.1, 0.15, 0.2, 0.3, 0.4, 0.6}. Each is added under the neutral system prompt.
- **Prompts:** `Respond in <Language>.` and the in-language one-liner from `runs/phase27a/inlang.json`, without
  steering. An unsteered reference comes with them.
- **Data:** 64 replies each on heldout[328:392], seed 2370, 128 tokens, Qwen2.5-7B-Instruct at revision `a09a354`,
  pure ancestral sampling.
- **Order:** generation, then the judge, then the rules. Everything is saved as it finishes.
- **GPU cap:** 2.5 h, counted from this phase's `gpu_time.json`. Any language not yet generated when the cap is hit
  is skipped and disclosed.

## E13. Stage 5 blind reading

For each language with a recommended α: 8 replies at that α, 8 from `Respond in <Language>.` and 8 from the
in-language one-liner. These are 24 replies per language, on 24 different questions drawn with
`random.Random("2815|<key>")` and shuffled with `random.Random("2816|<key>")`. The ids are `<abbr>-s<NN>`. Six fresh
subagents read them blind under the standard (E4), before seeing any verdict. Agreement for the combined check, rules
and judge is reported, along with check and reading pass rates per condition.

## E14. Spot-check and glosses

`PHASE27D_SPOTCHECK.md`: 10 test disagreements of the combined check, drawn with `random.Random(2817)`. Glosses come
from Qwen2.5-14B-Instruct, greedy, 200 tokens, for non-English replies in the spot-check and examples. It is never a
gate.

## E15. Numbers saved after every stage; N/A, never 0

Each stage writes its JSON to `runs/phase27d/`, then commits and pushes it. Each push is verified against the remote
(`git ls-remote` head equals the local head). A metric with no input is `None`, printed as `N/A`.

## E16. Driver, waits, end

- `run_27d.sh` runs `pipeline_27d.py` under `timeout 6h` per segment. It resumes from `status.json`, and each stage
  runs in a fresh process.
- If the same stage fails 3 times in a row, the driver runs `pipeline_27d.py finish <reason>`, which writes the
  results and runs the end stage.
- A reading stage waits at most 6 h for its labels file. If it runs out of time:
  - stage 1: the run finishes with that reason;
  - stage 3/4: validation is N/A;
  - stage 5 reading: N/A.
- Before `end`, the main session creates `/workspace/FINISH_HOLD`. `end` waits for it to be removed (at most 3 h)
  so that the hand-written §8 of the results can be added.
- `end` pushes the results and data. It then checks that every local branch matches the remote, and writes and
  verifies `/workspace/phase27d_backup/phase27d.bundle` (base `51710b3`, the Phase 27c head). It then appends to
  `/workspace/OVERNIGHT_STATUS.md`. **The pod is not stopped.**
- On a failed push or bundle it writes `PHASE27D_BLOCKED.txt` (in the repo and in `/workspace`).
- Pushes use the existing git credentials and never print them.

## E17. Smoke test

Before launch, `P27D_SMOKE=<scratch dir>` runs every stage on substitute replies outside every evaluation set:
- languages: French, Hindi and Japanese;
- conditions: Phase 27a half-data B and ×0.9;
- 2 α values on 8 questions;
- labels written by the code, not by readers;
- no pushes.

It checks the code paths only. Any bug it finds and fixes is disclosed in `PHASE27D_DISCLOSURES.md`.

## E18. Monitoring

`monitor_27d.sh` appends the log tail, the status, the GPU state and the process counts to `/workspace/MONITOR.md`
every 15 minutes. The main session adds its own notes there. A plain code bug is fixed with a disclosure; a rule or
judge change is never made.

## E19. Conservative choices on ambiguities (summary)

1. Known-bad set fixed by Phase 27b ids, not redefined by the re-reading (E5).
2. Bias flag on the point estimate, with the interval reported (E10).
3. Stopping rule on overall agreement only; per-language numbers reported (E8).
4. Judge verdicts on the unchanged development and salad replies reused under an asserted identical prompt hash
   (E2). The test and re-screen replies are judged fresh.
5. The stage 5 reading uses the combined check's recommended α (E13).
6. "Fresh" readers: a new subagent for each language and stage; none sees another sheet (E4).
