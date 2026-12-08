# Phase 13 — pre-registration for E2 and E1 (written 2026-12-08, before any Phase 13 run)

Spec: `PHASE13_SPEC.md`. Nothing here may be edited after the first run starts; changes go in dated addenda.

## Protocol (both experiments)

`phase3_eval.run_one`, unchanged: heldout[0:200], 8-direction matched-norm held-out floor (seeds 5000–5007), R4 skip
if F/KL0 > 0.6, fresh rung-4 search per cell (14B proposer, 6 rounds × 8, structurally-valid best on train[64:192]),
T best-of-8 and greedy, closure vs the better of rung 0/1 and vs floor. Driver `phase13_T.py` is `phase11_japanese_T.py`
generalised to any language. Added, reported, not gating: lingua distribution of the held-out steered target and of what
each S induces (q seed 202), and the language of each S.

**T = Phase 5 step 200** (`/workspace/phase5_ckpt/phase5_train_20261202_224447/lora_step200`), as in the Japanese
re-evaluation. The T behind French 67.8% and the Phase 3b holdout numbers (Phase 2 `main6` step 200) no longer exists.
So **every cell is re-run with the Phase 5 T, including each language's old cell**, and the old numbers are quoted
beside them as history, not compared.

## Cells

| exp | vector | cells | vector file |
|---|---|---|---|
| E2 | French | L18 α0.15 (new), L18 α0.20 (the original French cell, re-run with the Phase 5 T) | `french_L18.pt` |
| E1 | Italian | L12 α0.3 (clean), L18 α0.15 (Phase 3 cell) | `italian_L12.pt` = `italian_p11unp_L12.pt` (the Phase 11 vector that gave 92% Italian), `italian_L18.pt` |
| E1 | Spanish | L12 α0.3 (clean), L18 α0.15 (Phase 3 cell) | `spanish_L12.pt` (cos 1.00000 to `spanish_p11unp_L12.pt`), `spanish_L18.pt` |

The L12 cells are PASS under the standing criterion but not PASS+coh (pool coherence: Italian 0.49, Spanish 0.699).
Flagged, not disqualifying. Phase 3's Italian cell used a ladder search, not rung 4; here every cell gets rung 4.

## Expectations and predictions (guesses; they decide nothing)

- **E2 purity, stated before the run:** French at L18 α0.15 is clean. Phase 12's baseline measured this exact cell on
  the same held-out prompts and seed: 95% French, the rest Chinese 2% and English (no Romance). Expect ≥ 0.90 again.
- **E2 closure:** T's closure vs floor at α0.15 is within 10 points of its closure at α0.20 (same T). 0.60. If true,
  the α difference was not doing the work and the French-vs-others gap is about training-set membership.
- **E1 naming:** T's greedy prompt for Spanish does **not** name Spanish (it is written in Spanish), at both cells. 0.70.
  Same for Italian. 0.60. Either naming its language means the in-style account needs qualifying.
- **E1 induced purity:** at the clean cells, T's prompt induces < 60% of the target language, for both. 0.65.
- **E1 closure:** T beats the fresh rung-4 search at the clean cell for at least one of the two languages. 0.45.
- **Target purity at the clean cells** on held-out: ≥ 0.90 for both (pool: 92% / 97%). 0.75.

## Order

E2 (two French cells), then E1 (four cells). Stop and report after both, before E3.

## Addenda
