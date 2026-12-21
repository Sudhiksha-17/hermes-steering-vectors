# Phase 27c: behaviour check v3 (fixed rules plus a judge model), validated, then the re-screen

Status: specification. Nothing runs until `PHASE27C_SPEC.md`, `PHASE27C_AMENDMENTS.md` and `PHASE27C_PREDICTION.md` are pushed and verified. Branch `phase27c` from the current `phase27b` head.

## 0. Why

Phase 27b stopped at its sanity stage, as designed, after about a minute of GPU time. The v2 rules were wrong in both directions: they failed good replies (the λ symbol counted as foreign script, English names and titles inside other languages, code written with `'''`, a character cut in half at the 128-token limit) and passed broken ones (garbage inside code blocks, Chinese-only characters inside Japanese, garbage glued onto words without spaces). The spec also ran the sanity check before any tuning was allowed, which made a first-attempt failure very likely. This phase fixes the rules (option A), adds a judge model as a second check (option B), and orders the stages correctly.

## 1. Untested adaptations (approved by the user)

1. **Fixed rules (option A),** listed in §3.1.
2. **A judge model (option B):** Qwen2.5-32B-Instruct, asked whether each reply is in the target language, coherent, and on-topic (§3.2). The literature warns that judges are less reliable outside English, and Qwen judging Qwen outputs risks same-family bias; both are reported per language.
3. **The downstream check is rules AND judge:** a reply succeeds only if both say so. Rules alone and judge alone are reported too.
4. **Validation against Claude Code's blind reading** on replies to questions never used for tuning (§4). The reader is Claude, not a human: this is a consistency check, reported as such.

## 2. Rules

- Every threshold here is fixed before any run. Implementation choices go in the amendments first.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it, and continue.
- No rule changes after the amendments; deviations go to `PHASE27C_DISCLOSURES.md`.
- **Tuning is allowed only on the development set (§4), never on the test set.** The judge prompt is fixed in the amendments and never changed after the test set is read.
- Every number that decides or reports anything is saved after each condition. `N/A`, never `0`, for a metric with no input. A condition with too few usable replies is skipped and reported, never crashes the run.
- Push and verify after every stage.
- **Do not stop the pod at the end.** Leave it running.

## 3. The check (v3)

### 3.1 Rules (option A)

Starting from v2 (`check_v2.py`), with these changes:
1. **Maths and logic symbols are allowed:** Greek letters and mathematical symbols used as notation (λ, α, Σ, →, ∀ and the like, listed in the amendments) do not count as foreign script or garbage.
2. **The final segment is ignored if cut off** by the 128-token limit (no sentence-final punctuation, or a broken final character).
3. **Short English inside another language is allowed:** up to 2 segments of under 80 characters each that are English names, titles or terms. They are excluded from the language and fluency checks, but still count toward the foreign-script limit if in any script other than Latin.
4. **Code is recognised** in backtick blocks, `'''` blocks and indented blocks. Inside code, **natural-language text** (comments, strings printed to the user) must be in the target language or English. Text in any other language or script inside code fails the reply.
5. **Chinese-only characters inside Japanese:** a Japanese reply fails if it contains 2 or more characters that are used in simplified Chinese but not in Japanese (list and source in the amendments).
6. **Glued garbage:** text is split wherever the script changes, even without a space, before the mixed-script and unknown-token rules run. A Latin run attached directly to kana, hangul, Devanagari or Han characters is flagged, except for patterns listed in the amendments (for example a Latin brand name followed by a Japanese particle).
7. The v2 rules for invented chat turns, the foreign-script limit, worst-segment fluency, relevance and non-degeneracy stay as they were.

### 3.2 Judge (option B)

Qwen2.5-32B-Instruct, greedy, one call per reply. It receives the user's question, the reply and the target language, and returns three labels: in the target language throughout (yes/no), coherent (yes/no), addresses the question (yes/partly/no). The judge succeeds a reply if the first two are yes and the third is yes or partly. The exact prompt is fixed in the amendments.

### 3.3 The downstream check

A reply **succeeds** only if both the rules (§3.1) and the judge (§3.2) succeed it. Report each component's pass rate, so a failure can be traced to its cause.

## 4. Sets

- **Development set:** the 240 replies Claude Code read blind in Phase 27a, with their readings. The rules may be adjusted on this set only, each adjustment recorded in the amendments. The judge prompt is fixed before the test set is read.
- **Test set:** 300 new replies from the saved Phase 27a samples, 50 per language, 10 from each of the target, half-data A, M, the in-language one-liner and `Respond in <Language>.`, drawn with a fixed seed **from questions not used in the development set.** Questions, not just replies, must be disjoint: the development set's questions (for example the lambda-calculus and batch-script ones) must not appear in the test set. Check this mechanically and report it. Claude Code reads the test set blind, with the Phase 27a procedure, **before** either check is run on it.

## 5. Stages

**Stage 1: tune.** Adjust the rules on the development set. Run the judge on the development set and report its agreement there, without changing its prompt.

**Stage 2: sanity (can stop the run).** After tuning, on the development set:
1. the combined check passes at least 90% of the replies the reading marked as successes;
2. it fails at least 90% of those the reading marked incoherent because of script switching, chat turns or garbage;
3. it fails at least 90% of the Phase 22d word-salad replies.

This is a correctness check on tuned code, not an independent test; the report says so. **If any part fails, stop and report.** Do not tune again on the test set.

**Stage 3: validate on the test set.** Report, overall and per language, the agreement with the blind reading for the rules alone, the judge alone and the combined check, with both error types and examples of each.

**Target (fixed):** the combined check agrees with the reading on at least **90%** of the 300 test replies overall, and at least **80%** in every language. If it is not met, Stage 4 still runs, but every Stage 4 result is marked **unvalidated**.

**Stage 4: re-screen the six language vectors.** As Phase 27b §6: the Phase 25a difference-of-means vector at layer 9 for French, Russian, Japanese, Hindi, Turkish and Chinese, at α ∈ {0.1, 0.15, 0.2, 0.3, 0.4, 0.6}, 64 replies each on the Phase 25a screening questions, plus the two prompts (`Respond in <Language>.` and the in-language one-liner). Score with the combined check, and report rules-only and judge-only alongside. Claude Code reads 8 replies per language at the best α and 8 from each prompt, blind.

## 6. Readings (fixed now)

- **Validated check:** whether the Stage 3 target is met.
- **A vector works** if, at some α, its combined-check success is at least **0.70**.
- **Recommended α per language:** the α with the highest combined-check success; ties go to the lower α.
- **Best prompt per language:** whichever prompt has the higher combined-check success.
- **Languages to carry forward:** those whose vector works. Report plainly if fewer than 4 of 6 do.

## 7. Review pass (done before launch, as a sceptical reviewer)

Problems looked for, and how this spec handles each:

| Problem | Where it could bite | Handling |
|---|---|---|
| The sanity check cannot pass before tuning | Stage order | Tuning comes first (Stage 1), and sanity is relabelled a correctness check (Stage 2) |
| **Question overlap between development and test sets** | Tuning on a question's quirks (lambda calculus, batch scripts) would inflate test agreement | Test questions must be disjoint from development questions, checked mechanically (§4) |
| Tuning on the test set after a failure | Stage 2 or 3 failing | Forbidden; a Stage 2 failure stops the run |
| The judge prompt drifting to fit the test set | Stage 3 | Prompt fixed in the amendments before the test set is read |
| Cut-off final sentences failing good replies | Every reply hits 128 tokens | The final cut-off segment is ignored (§3.1.2) |
| Legitimate English or code inside replies | Technical questions | Allowed with limits (§3.1.3 and §3.1.4); text inside code is still checked |
| Simplified/Japanese character overlap misfiring | Japanese replies | Threshold of 2 or more characters, from a listed source |
| Same-family bias of the judge | Qwen judging Qwen | Judge agreement reported per language and per condition; the combined check does not rely on the judge alone |
| Agreement only measures fit to Claude's reading | Every validation number | Stated in every table; optional human spot-check list |
| A condition with too few usable replies crashing the run | Stage 4 | Skipped and reported as `N/A` (§2) |

## 8. Pre-mortem

| Stage | Most likely outcome | Most likely failure | Can we tell the failure from a real result? |
|---|---|---|---|
| Tuning | Development agreement above 90% | Rules overfit to the 240 replies | Yes: the test set uses different questions |
| Sanity | Passes | A rule fix breaks something else | Yes: the failing component and examples are reported |
| Validation | 85 to 95% combined agreement | The judge is weak in Hindi or Turkish | Yes: judge-only agreement is reported per language |
| Re-screen | Lower α helps Hindi, Turkish and Russian | No α works for some languages under the stricter check | Yes: component pass rates show the cause |

## 9. Output

`PHASE27C_RESULTS.md`, in plain language: the tuning changes; the sanity results; validation for rules, judge and combined, overall and per language, with both error types and examples; the re-screen table per language and α, with component pass rates; the readings in §6; predictions against outcomes; each adaptation in §1 and what the data said. Plus `PHASE27C_SPOTCHECK.md`: 10 disagreements for an optional human skim.

## 10. Infrastructure and monitoring

Pushes with the existing credentials, never printed. A driver script handles restarts (`timeout 6h` per segment) independently of the session. Monitoring every 15 minutes, with notes in `/workspace/MONITOR.md`; plain code bugs fixed with a disclosure, never a rule change. At the end: push and verify every branch, write and verify the bundle to `/workspace/phase27c_backup`, update `/workspace/OVERNIGHT_STATUS.md`. **Leave the pod running.** On a failed push or bundle, write `PHASE27C_BLOCKED.txt`.

## 11. Budget

About 2 GPU hours: the judge on about 3,600 replies (development, test and re-screen) is the largest part; generation and scoring for the re-screen about 1 hour. Capped at 3 hours.

## 12. Predictions

`PHASE27C_PREDICTION.md`, before any run, with numeric confidences for: sanity passing; test agreement for rules, judge and combined, overall and per language; which component causes most remaining disagreements; how many languages have a working vector; whether the recommended α falls for Hindi, Turkish and Russian; and the best prompt in each language.
