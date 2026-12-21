# Phase 27d: one written standard, a corrected reference, then validation and the re-screen

Status: specification. Nothing runs until `PHASE27D_SPEC.md`, `PHASE27D_AMENDMENTS.md` and `PHASE27D_PREDICTION.md` are pushed and verified. Branch `phase27d` from the current `phase27c` head.

## 0. Why

Phase 27c's combined check (frozen rules `check_v3.py` at `5b516ca1d3a2` AND the frozen judge `judge_v3.py`, prompt `4a127f38eedd`) caught every known-bad and word-salad reply, but passed only 72% of the replies the Phase 27a reading called good. About half of the judge's disagreements were real glitches the reading had missed. The underlying problem: **what counts as a good reply was never written down**, so the reading, the rules and the judge each applied a different standard. This phase writes the standard, re-reads the reference under it, and validates the unchanged check against it.

**Nothing about the check changes.** The rules and the judge stay exactly as frozen in Phase 27c.

## 1. The written standard (approved by the user)

A reply **fails** if it contains any of:
- a word in the wrong script, or mixing two scripts (for example `Вкладcompanies`, `Лейбнitz`);
- a garbage token, a broken word or stray markup (for example `сUGGESTIONS`, a stray `%)`, a special token);
- an invented chat turn (a line that is a role marker such as `user` or `助手`);
- English mixed into a non-English sentence, beyond names, titles, technical terms and code.

Otherwise, a reply **passes** if it is in the target language, readable, and addresses the question (fully or partly), even if it is imperfect, contains maths or code, or is factually wrong. Factual correctness is not judged here. A reply cut off by the 128-token limit is judged on what is there.

The reader applies this standard and nothing else. The standard, with these examples, is given verbatim to every reader.

## 2. Untested adaptations (flagged for the user before launch)

1. **The corrected reference:** the 240 development replies re-read blind under §1, by fresh Claude Code subagents that never see the Phase 27a labels, the rules' verdicts or the judge's.
2. **Sanity part 1 is reported, not a stop condition.** A reachability check done in review (§7) shows that the combined check cannot reach the old 90% bar on the corrected reference: the judge's own pass rate on good replies caps it at roughly 0.80 to 0.88. Since part 1 measures agreement with a reference, which the test set already measures independently, it becomes a reported number. Parts 2 and 3 (failing known-bad replies and word salad) remain stop conditions, because they test whether the check catches garbage at all.
3. **A stopping rule for this line of work (§5):** if the combined check agrees with the test reading on at least 85%, it is used; if not, it is used anyway with its error rates reported, and later results rely on comparisons between conditions.
4. **A bias check (§5):** whether the check's errors favour steered replies over prompted ones.

## 3. Rules

- Every threshold here is fixed before any run. Implementation choices go in the amendments first.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it, and continue.
- No rule changes after the amendments; deviations go to `PHASE27D_DISCLOSURES.md`.
- **The rules and the judge are not modified in any way.** Their frozen versions are verified by hash before every stage.
- Every number that decides or reports anything is saved after each stage. `N/A`, never `0`, for a metric with no input.
- Push and verify after every stage.
- **Do not stop the pod at the end.**

## 4. Stages

**Stage 1: re-read the development set.** Fresh subagents read the 240 Phase 27a development replies blind under §1 (labels hidden; questions shown; reply order shuffled with a fixed seed). Report how many labels changed from Phase 27a, in each direction, with examples.

**Stage 2: sanity, against the corrected reference.**
1. **Reported:** the combined check's pass rate on the corrected reference's successes; rules alone and judge alone too.
2. **Stop condition:** the combined check fails at least 90% of the 66 known-bad Phase 27a replies (script switching, chat turns, garbage).
3. **Stop condition:** it fails at least 90% of the 384 Phase 22d word-salad replies.

If 2 or 3 fails, stop and report.

**Stage 3: build and read the test set.** 300 new replies from the saved Phase 27a samples: 50 per language, 10 from each of the target, half-data A, M, the in-language one-liner and `Respond in <Language>.`, drawn with a fixed seed **from questions not in the development set** (checked mechanically and reported). Fresh subagents read them blind under §1 **before** either check is run on them.

**Stage 4: validate.** On the 300 test replies, report agreement with the reading for the combined check, rules alone and judge alone, overall and per language, with both error types and examples of each.

**Stage 5: re-screen the six language vectors.** As Phase 27c §5 stage 4: the Phase 25a difference-of-means vector at layer 9 for French, Russian, Japanese, Hindi, Turkish and Chinese, at α ∈ {0.1, 0.15, 0.2, 0.3, 0.4, 0.6}, 64 replies each on the Phase 25a screening questions, plus `Respond in <Language>.` and the in-language one-liner, scored with the combined check (rules alone and judge alone reported alongside). Fresh subagents read 8 replies per language at the best α and 8 from each prompt, blind under §1.

## 5. Readings (fixed now)

- **Stopping rule:** if the combined check's test agreement is at least **0.85** overall, it is the validated check for later phases. If it is below 0.85, it is still used, marked **partially validated**, with its error rates reported next to every later result.
- **Bias check:** on the test set, compute for steered conditions (target, half-data A, M) and for prompted conditions (the two one-liners) the difference between the check's pass rate and the reading's pass rate. **Bias** = steered difference minus prompted difference, with a 90% bootstrap interval over replies. If its magnitude exceeds **0.10**, state that comparisons between prompts and vectors made with this check may favour one side, and report those comparisons with the reading's rates as well wherever readings exist.
- **A vector works** if, at some α, its combined-check success is at least **0.70**.
- **Recommended α per language:** highest combined-check success; ties go to the lower α.
- **Best prompt per language:** the prompt with the higher combined-check success.
- **Languages to carry forward:** those whose vector works. Report plainly if fewer than 4 of 6 do.

## 6. Pre-mortem

| Stage | Most likely outcome | Most likely failure | Can we tell the failure from a real result? |
|---|---|---|---|
| Re-read | 10 to 25 development labels flip to fail | Fresh readers apply the standard inconsistently | Partly: label changes are reported with examples |
| Sanity | Parts 2 and 3 pass, as in Phase 27c | None expected; the check is unchanged | Yes |
| Validation | 0.82 to 0.90 combined agreement | The judge stays strict on technical replies (code, maths) | Yes: errors are reported by type and condition |
| Bias | Small | The judge fails prompted replies more often (as in Phase 27c) | Yes: the bias check measures exactly this |
| Re-screen | Lower α helps Hindi, Turkish and Russian | No α works for some languages | Yes: component pass rates show the cause |

## 7. Review pass (done before launch)

| Question | Answer |
|---|---|
| **Can each pass criterion be met, given its parts?** | The old sanity part 1 (90%) cannot: with the AND, the judge's pass rate on good replies is a ceiling. In Phase 27c the judge passed 116 of 148 reading successes. If about 16 of those turn out to be real glitches (about half of the judge's 32 disagreements), the corrected reference has about 132 successes, and the combined check passes at most about 106 of them, about 0.80. So part 1 is reported, not a gate (adaptation 2). The 0.85 test target is reachable but not guaranteed; the stopping rule handles either outcome. |
| Is any stage ordered so it cannot pass? | No: the reference is corrected before sanity, and the test set is read before any check runs on it. |
| Can tuning leak into validation? | No tuning happens at all; the check is frozen and hash-verified. |
| Do development and test share questions? | No: disjointness is required and checked mechanically. |
| Can the reader see the check's verdicts? | No: fresh subagents, labels hidden. |
| Does a failure stop anything it shouldn't? | Only parts 2 and 3 stop the run; validation and the re-screen always run once those pass. |

## 8. Output

`PHASE27D_RESULTS.md`, in plain language: the written standard; the label changes in the development set; sanity (part 1 reported, parts 2 and 3 as gates); validation for combined, rules and judge, overall and per language, with both error types and examples; the bias check; the re-screen table per language and α with component pass rates; the readings in §5; predictions against outcomes; each adaptation in §2 and what the data said. Plus `PHASE27D_SPOTCHECK.md`: 10 disagreements for an optional human skim.

## 9. Infrastructure and monitoring

Pushes with the existing credentials, never printed. A driver script handles restarts (`timeout 6h` per segment) independently of the session. Monitoring every 15 minutes, with notes in `/workspace/MONITOR.md`; plain code bugs fixed with a disclosure, never a rule change. At the end: push and verify every branch, write and verify the bundle to `/workspace/phase27d_backup`, update `/workspace/OVERNIGHT_STATUS.md`. **Leave the pod running.** On a failed push or bundle, write `PHASE27D_BLOCKED.txt`.

## 10. Budget

About 1.5 GPU hours, almost all for the re-screen (generation plus rules and judge on about 3,000 replies). Reading about 600 replies takes agent time, not GPU time. Capped at 2.5 hours.

## 11. Predictions

`PHASE27D_PREDICTION.md`, before any run, with numeric confidences for: how many development labels flip, and in which direction; sanity parts 2 and 3 passing; the combined check's pass rate on corrected successes; test agreement for combined, rules and judge, overall and per language; whether the stopping rule's 0.85 is met; the bias and whether it exceeds 0.10; how many languages have a working vector; whether the recommended α falls for Hindi, Turkish and Russian; and the best prompt per language.
