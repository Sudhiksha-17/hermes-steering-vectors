# Phase 27b: fix the behaviour check, then re-screen the language vectors

Status: specification. Nothing runs until `PHASE27B_SPEC.md`, `PHASE27B_AMENDMENTS.md` and `PHASE27B_PREDICTION.md` are pushed and verified. Branch `phase27b` from the current `phase27a` head.

## 0. Why

Phase 27a's blind reading disagreed with the automatic success check on 37% of 240 replies. In 75 of 89 disagreements, the check passed replies that were actually broken: mid-reply switches into another script, invented chat turns ("user", "助手"), and garbage tokens inside otherwise fluent text. These were concentrated in steered Hindi, Turkish and Russian replies. Read blind, the steered model succeeded about 56% of the time against 92% by the check. Every later result depends on this check, so it is fixed and validated first.

## 1. Untested adaptations (approved by the user before launch)

1. **Language judged per segment, not per reply.** A reply is split into segments (sentences, by sentence-final punctuation for each script, and by line breaks). Code blocks, URLs and numbers are excluded before checking.
2. **A foreign-script limit.** Characters from scripts other than the target's own, Latin and common punctuation must make up at most 1% of the reply outside code blocks.
3. **Detectors for invented chat turns and garbage tokens,** defined in §3.
4. **Fluency judged on the worst segment,** not the whole reply, with the bar set from instructed-reply segments on a separate question set.
5. **Validation against Claude Code's blind reading** on replies never used for building the check, with a fixed agreement target (§4). The reader is Claude, not a human; this is a consistency check, reported as such.

## 2. Rules

- Every threshold here is fixed before any run. Implementation choices go in the amendments first.
- **Do not stop to ask the user anything.** Where something is ambiguous, take the conservative choice, record it, and continue.
- No rule changes after the amendments; deviations go to `PHASE27B_DISCLOSURES.md`.
- **The check may be adjusted only on the development set (§4), never on the test set.**
- Every number that decides or reports anything is saved after each condition. `N/A`, never `0`, for a metric with no input.
- Push and verify after every stage.

## 3. The new check (v2)

A reply **succeeds** only if all of these hold:

1. **Language, per segment:** every segment of at least 20 characters (6 for Chinese and Japanese) that lingua can classify is in the target language (kana share at least 0.20 for Japanese), allowing at most one short exception (under 40 characters) for a quoted name or term.
2. **Script:** foreign-script characters at most 1% outside code blocks (adaptation 2).
3. **No invented chat turns:** no line that is, or begins with, a role marker: `user`, `assistant`, `system`, `Human:`, `AI:`, `助手`, `用户`, `<|im_start|>`, `<|im_end|>`, or their equivalents listed in the amendments.
4. **No garbage tokens:** no word containing characters from two or more scripts (excluding hyphenated compounds, URLs and code), and no run of three or more consecutive tokens the tokenizer marks as unknown or byte-fallback.
5. **Fluency on the worst segment:** the highest per-segment KenLM perplexity is at most the mean plus 2 standard deviations of instructed-reply segments, computed on a separate 64-question set.
6. **Relevance:** as Phase 27a (bge-m3 cosine against the bar from separate instructed replies), also reported against the unsteered model's.
7. **Non-degeneracy:** the Phase 19 rep3 check.

Report each component's pass rate separately, so a failure can be traced to its cause.

## 4. Stage 1: build and validate the check

**Development set:** the 240 replies Claude Code already read blind in Phase 27a, with their readings. Detectors and the per-segment rules may be adjusted on this set only, each adjustment recorded in the amendments.

**Test set:** 300 **new** replies, never read and never used for adjustment: from the saved Phase 27a samples, 50 per language, stratified across the target, half-data A, M, the in-language one-liner and `Respond in <Language>.` (10 each), drawn with a fixed seed. Claude Code reads them blind, with the same procedure as Phase 27a (labels hidden; in target language, coherent, addresses the question), **before** the v2 check is run on them.

**Validation target (fixed):** v2 agrees with the blind reading on at least **90%** of the 300 test replies overall, and at least **80%** in every language. Report both error types: v2 passes what the reading fails, and v2 fails what the reading passes.

**If the target is not met:** report which component causes the disagreements, with examples, and still run Stage 2, but mark every Stage 2 result as **unvalidated** in the results file.

**Optional human spot-check:** list 10 disagreements in `PHASE27B_SPOTCHECK.md` (reply, gloss, v2 verdict, reading verdict) for the user to skim. It is never a gate.

## 5. Stage 0: sanity checks (run first; can stop the run)

Before Stage 1:
1. **Known good:** v2 must pass at least 90% of the French and Chinese instructed replies from Phase 27a that the blind reading marked as successes.
2. **Known bad:** v2 must fail at least 90% of the Phase 27a replies the blind reading marked incoherent because of script switching, chat turns or garbage tokens; and at least 90% of the Phase 22d replies previously identified as word salad.

**If either fails, stop**, and report which, with examples.

## 6. Stage 2: re-screen the six language vectors

For each of French, Russian, Japanese, Hindi, Turkish and Chinese, with the Phase 25a difference-of-means vector at layer 9:
- steer at α ∈ {0.1, 0.15, 0.2, 0.3, 0.4, 0.6}, 64 replies each on the Phase 25a screening questions;
- also score the instructed `Respond in <Language>.` and the in-language one-liner on the same questions.

Score everything with v2. For each language, report the success rate per α and each component's pass rate, the best α, and the two prompts' success rates.

**Blind reading at the best α:** Claude Code reads 8 replies per language at the best α and 8 from each prompt, as a check on v2 in the setting that will be used next.

## 7. Readings (fixed now)

- **Validated check:** whether §4's target is met.
- **A vector works** if, at some α, its v2 success is at least **0.70**.
- **Recommended α per language:** the α with the highest v2 success; ties go to the lower α.
- **Best prompt per language:** whichever of the two prompts has the higher v2 success (it differed by language in Phase 27a).
- **Languages to carry forward:** those whose vector works. Report plainly if fewer than 4 of 6 do.

## 8. Pre-mortem (written before the run)

| Stage | Most likely outcome | Most likely failure | Can we tell the failure from a real result? |
|---|---|---|---|
| Sanity | Passes | Per-segment language detection misreads short segments or names | Yes: known-good replies fail, and the failing component shows it |
| Validation | Agreement rises to about 85 to 95% | Over-strict on code, lists or mixed-language technical terms | Yes: errors are reported by type and component |
| Validation | | Over-fitting to the 240 development replies | Yes: the test set is separate and read before v2 runs on it |
| Re-screen | Lower α helps Hindi, Turkish and Russian | No α works for some languages under the stricter check | Yes: per-component pass rates show whether it is language, script or fluency |
| Reading | Agrees with v2 | Claude Code's reading is not human judgement | Partly: the optional human spot-check exists for this |

## 9. Output

`PHASE27B_RESULTS.md`, in plain language: the sanity checks; the validation (agreement overall and per language, both error types, examples of each); the re-screen table per language and α with component pass rates; the blind reading at the best α; the readings in §7; predictions against outcomes; each adaptation in §1 and what the data said. Plus `PHASE27B_SPOTCHECK.md`.

## 10. Infrastructure and monitoring

Pushes with the existing credentials, never printed. A driver script handles restarts (`timeout 6h` per segment) independently of the session. Monitoring every 15 minutes, with notes in `/workspace/MONITOR.md`; plain code bugs fixed with a disclosure, never a rule change. At the end: push and verify, write and verify the bundle to `/workspace/phase27b_backup`, update `/workspace/OVERNIGHT_STATUS.md`, then stop the pod. On a failed push or bundle, leave the pod running and write `PHASE27B_BLOCKED.txt`.

## 11. Budget

About 1 GPU hour for generation and scoring (6 languages × 8 conditions × 64 replies, plus fluency and relevance scoring). Blind reading of about 400 replies adds agent time, not GPU time. Capped at 2 GPU hours.

## 12. Predictions

`PHASE27B_PREDICTION.md`, before any run, with numeric confidences for: the sanity checks passing; overall and per-language agreement on the test set; which component causes most remaining disagreements; how many languages have a working vector under v2; whether the recommended α falls for Hindi, Turkish and Russian; and which prompt is best in each language.
