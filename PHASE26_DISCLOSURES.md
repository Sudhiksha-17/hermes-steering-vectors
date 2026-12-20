# Phase 26 disclosures: changes after the amendments were pushed

No rule, threshold or decision changed. Infrastructure events only.

## D1. One driver segment hit its 6-hour timeout (stage `univ2`, 2026-12-20 08:00 UTC)

- **What happened:** `run_26.sh` runs the whole pipeline inside `timeout 6h` per segment (A27, as in Phase 25a). The
  first segment started at 02:00:26 and was stopped at 08:00:26 (exit 124). At that moment the `univ2` stage was about
  2 minutes into the system-prompt Mid continuation (`sysmid_lang_french_b`), which had not yet reached its first
  checkpoint (every 25 steps). The other six continuations had finished and were pushed.
- **What the driver did:** it restarted 60 seconds later, as designed. `univ2` skipped the finished continuations and
  started `sysmid_lang_french_b` again from its beginning: the same rewritten suffix, the same seed (1), and no saved
  state. This is the same computation an uninterrupted run would have done.
- **Effect on results:** none. About 2 minutes of GPU time were repeated.

## D2. A read-only check after the run, used in §13

After the report stage, and while the end stage was waiting on FINISH_HOLD, I ran `runs/phase26/post_losscheck.py`. It loads the 7B again and computes the activation-matching loss of the plain instructions, the in-language one-liner and every real user-placement suffix version, on the universal training prompts. Output: `runs/phase26/post_losscheck.json`. It changes no stage output and no decision rule. It was not pre-registered, and only §13 (hand-written) uses it. The Mid loss it computes (839678) matches the search's own record (839499) to 0.02%, a bf16 batching difference.
