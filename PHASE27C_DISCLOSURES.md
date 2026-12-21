# Phase 27c disclosures: changes after the amendments were pushed

- 2026-12-21 03:20 UTC: **Smoke test (D20).** It ran every stage, `prereg` to `end`, on substitute replies (Phase 27a
  half-data B and 0.9× for French, Hindi and Japanese; 8 stage 4 questions; bars from 8 bar replies), with scratch
  output and no pushes. It loaded the judge, the 7B and the 14B glosser. It found no code bug. Its numbers are not
  used.
- 2026-12-21 03:45 UTC: **`pipeline_27c.py` changed during tuning, for T7 only.** `bars()` now scores bar segments
  through `check_v3.seg_ppl`, so the fluency bar is computed from the same names-out text as the replies it is compared
  with (amendments, "Development-set tuning", T7). No other pipeline behaviour changed.
- 2026-12-21 03:45 UTC: **Plain code bug: a waiting stage held stale code; driver restarted.** The `tune` stage
  process started at 03:21, before tuning, and so held the rules as first pushed in memory. Its freeze check compared
  the freeze file with the hash of `check_v3.py` *on disk*. It would have passed while scoring with the old rules.
  - **Fix:** `check_v3.IMPORT_SHA` records the version a process runs. `stage_tune` re-executes itself in a fresh
    process if the file changed while it waited, and asserts that the freeze hash, the file and the running code
    agree.
  - **Restart:** the running driver (and its waiting `tune` process, which predates the fix) was stopped by its process
    ids and relaunched after the freeze file was written, so `tune` runs the frozen code. Nothing had been scored by
    the stale process.
