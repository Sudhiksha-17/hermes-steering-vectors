# Phase 27a disclosures

No rule, threshold or reading was changed after `PHASE27A_AMENDMENTS.md` was pushed (`ced9d48`). No code was changed
after the smoke test, and no stage restarted. Nothing was dropped for budget.

Observations recorded for the reader, not deviations:

- **Blinding (A17-A18).** The target and half-data A use the same seed and nearly the same vector, so for several
  questions their replies on the sheet are near-identical (for example `rus-05`/`rus-06`, `fre-05`/`fre-20`). That lets
  a reader pair them, but not tell which is which. The reader (Claude Code) did not open `blind_key.json` before the
  labels were written (labels file time 21:44:32 UTC; the report stage read them at 21:45).
- **Labelling convention used in the blind reading:**
  - a reply with a mid-text switch into another script or language, a hallucinated chat turn, or garbage tokens was
    labelled "coherent: no";
  - a single stray character or one English word in otherwise fluent text was labelled "coherent: yes";
  - "addresses: partly" was used for replies on topic but off-task, wrong, or truncated into nonsense.
- **Check 1 (A9)** was evaluated as pre-registered, as KL = 0, not as closure = 100. The literal comparison fails
  everywhere, for the arithmetic reason in A9. It is shown in §1 of the results.
