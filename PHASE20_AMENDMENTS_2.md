# Phase 20: amendments, second set (2026-12-12, during E1; before E2 and E3 ran)

The user's instructions, given while E1 was running. E1 was not restarted. This file is pushed before E3 starts.
It adds to `PHASE20_AMENDMENTS.md` and does not replace it.

## 1. The pod stays up

The chain must not stop the pod at the end; the user will read the results. The Phase 18 wrapper was installed at
`/usr/local/bin/runpodctl`. It refuses `stop` with "runpodctl stop: refused by wrapper (user asked the pod to stay
up)" and passes every other command through.

**`/usr/bin/runpodctl` was also shadowed, because the wrapper alone would not have reached the chain.**

- `chain_phase20.sh` calls `RUNPODCTL=${PHASE20_RUNPODCTL:-/usr/bin/runpodctl}`, by absolute path, so PATH order
  is irrelevant. (`/usr/local/bin` does precede `/usr/bin` on the running chain's PATH, but that has no effect.)
- The real binary was moved to `/usr/bin/runpodctl.real`, and the same refusal wrapper was put at
  `/usr/bin/runpodctl`, passing other commands through to `.real`.
- To restore: `mv /usr/bin/runpodctl.real /usr/bin/runpodctl`.
- Verified: `/usr/local/bin/runpodctl stop pod $RUNPOD_POD_ID` and `/usr/bin/runpodctl stop pod $RUNPOD_POD_ID` both
  print the refusal and exit 1; `runpodctl --help` passes through (exit 0).

The chain will try the stop five times (20 s apart), log "runpodctl stop failed", and exit. That is expected, not
an error.

## 2. E3: the broken anchors and language

**The generation is already as required, and is unchanged.** `phase20_e3.build_language` samples every broken
tier from the same in-language plain prompt as the coherent anchors (`chat_ids(tok, x, plain)`, `Respond in
<Language>.`), with the random direction added on top at the cell's layer. Each broken sample starts in the target
language and is degraded from there.

**Added: each tier's target-language purity** (lingua, kana share ≥ 0.20 for Japanese; the per-set `target_share`
the code already computed). It is logged per language and per tier in `runs/phase20_e3_calib.json` and shown in the
results table.

**Fixed reading, decided before E3 ran:**

- The B1 and B2 target-language shares are pooled over the 8 languages (equal n per language).
- **Both ≥ 0.80 → the language confound is small.** A separation means what it claims.
- **Either < 0.50 → confounded.** Any instrument that passes conditions 1, 2 and 4 is flagged confounded and **not
  accepted**. The results name the instruments rejected by this rule.
- **Otherwise (0.50–0.80) → partial.** Acceptance stands, with the share attached as a flag. The user did not specify
  this middle band, so this choice is mine. It is stated here before the run.

## 3. E1: which pairings carry the row

Italian and Spanish share most of their vector mass (Phase 11: 65–79% of each language vector's squared norm is a
shared non-English component). So the it↔es pairs are close to a positive control, not a held-out test.

`PHASE20_RESULTS.md` reports the pooled row exactly as spec §2.4 requires. Next to it is a table for the three
unordered pairings, **ja↔it**, **ja↔es** and **it↔es**. For each it gives:

- the mean best-of-8 paired difference from the search (a Japanese-vector pair counts as the mean of its two alphas);
- an approximate SE, sqrt(Σ pair SE²) / n. Pairs share rollouts within a cell, so this understates the SE; it is
  labelled as approximate;
- the mean transfer ratio.

**Headline (fixed now, written by the report generator without waiting for the user):**

| condition | headline |
|---|---|
| row 1 or 2, and **both** ja↔it and ja↔es have a negative mean difference from the search | **"transfer between closely related vectors only"**: the row is carried by it↔es, and this is not held-out transfer |
| row 1 or 2, and exactly one Japanese pairing is negative | the row's reading, plus "the transfer does not hold across every pairing", naming that pairing |
| otherwise | the row's reading, with the table |

## 4. Seen before this file was written

- E1 progress lines in the chain log: the Japanese cells' and part of the Italian cell's pair results. The Italian
  ja→it results were Wjas0 −9.1, Wjas1 −1.8, Wjas2 −2.0; es→it Wess0 +6.6. The predictions were pushed earlier
  (`ef275c0`, `096ff0b`) and are unchanged. The headline rule in §3 comes from the user's framing instruction, which
  cites the smoke-test pairs.
- The smoke-test E3 anchors (scratch; Italian and Korean, 8 replies per tier). Target-language share was B1 0.75 /
  0.88, B2 0.75 / 0.88, B3 and B4 0.00, which reads "small" under §2. Seen while testing the new code.
