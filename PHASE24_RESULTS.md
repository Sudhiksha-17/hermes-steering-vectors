# Phase 24 results: language generalisation on Qwen2.5-7B, two designs compared

**The pipeline did not finish normally:** unrecoverable crash: stage screen failed 3 times in a row (rc 1)

Spec `PHASE24_SPEC.md`, implementation choices `PHASE24_AMENDMENTS.md`, predictions `PHASE24_PREDICTION.md`, deviations `PHASE24_DISCLOSURES.md` (if present). Code `pipeline_24.py`. Per-stage data in `runs/phase24/`.

## Model

- Qwen/Qwen2.5-7B-Instruct at revision `a09a35458c`; download 15.24 GB, 14 files, zero-byte files: 0.
- 28 layers, hidden size 3584. Steering layer 9; residual_norm(L9) = 54.71.

## Predictions against outcomes

| reading | predicted | outcome |
|---|---|---|

## Stages

| stage | state | time | note |
|---|---|---|---|
| prereg | done | 2026-12-19T05:03:23 | pre-registration verified (spec, amendments, predictions on the remote; push dry-run passes) |
| model | done | 2026-12-19T05:04:53 | model checks: 15.24 GB, no zero-byte files, residual_norm(L9) = 54.71 |
| windows | done | 2026-12-19T05:07:44 | FineWeb windows for 31 sets; all full |
| vectors | done | 2026-12-19T06:37:59 | vectors: 201 trained |
| screen | started | 2026-12-19T07:40:39 |  |
| report | started | 2026-12-19T08:10:08 |  |

Predictions against outcomes, surprises and limitations: see the addendum below if present, and `PHASE24_PREDICTION.md` (§13 of the spec lists the limitations).
