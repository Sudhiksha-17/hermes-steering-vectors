# Phase 29 predictions (written before any Phase 29 run)

Written after the spec and the code, before any Phase 29 computation (no screening, generation or classifier run
exists yet). The only data behind these numbers are earlier phases': Phase 28's results (`PHASE28_RESULTS.md`), the
distillation pilot's format-check rates (`DISTILL_PILOT.md`), and Phase 25a's α grid. The JSON block at the end is
scored automatically by `report_29.py`. Each prediction carries the probability that it holds.

## In words

**Gates.** The replication domains pass again (French and Chinese 0.93 each, lowercase 0.90). Russian 0.90, Japanese
0.88. Each new language that qualifies on screening passes with probability about 0.8 (Portuguese 0.75, because
Spanish replies may be labelled Portuguese and vice versa, which could weaken separation from R). Formats are the
uncertain part: in the pilot the vectors reached only 61% (bullets), 75% (numbered), 75% ("Certainly") and 53% (under
50 words) on their exact checks, against 20%, 28%, 17% and 19% unsteered. Sensitivity ≥ 0.90 against U and R on the
combined representation: bullets 0.60, numbered 0.60, "Certainly" 0.65. **I expect under 50 words to fail** (0.55). It
is the weakest vector, and L2-normalised TF-IDF removes most of the length signal.

**Strength rule.** In Phase 28, French and Chinese D at α 0.2 already gave target shares of 0.93 and 0.99. I expect α
0.2 for Spanish (0.60), German (0.55) and Italian (0.55), and Portuguese at 0.2 with only 0.45 (Spanish confusion may
push it to 0.3). The new M vectors' learned norms are about 20 to 30 against a residual norm of 54.7, and in Phase 25a
M needed α 0.6 to 0.8 under a different criterion. I expect M to need α 0.4 (0.35 each), with a real chance (about
0.2 each) that no α ≤ 0.6 reaches 85%, which would make ΔM N/A for that language.

**Replication.** The bootstrap SD of a normalised score was about 0.03 in Phase 28, so Δrep between two independent
samples has an SD of about 0.045. With no true change, |Δrep| ≤ 0.05 holds about 70% of the time (0.65 each, allowing
for a small shift from the new question sample). The "equivalent within ±0.10" label needs |Δrep| ≲ 0.025 once the
interval's half-width (about 0.075) is added, so 0.40 each. Δrep in [−0.07, 0.07]: 0.75 each. Expected label shares
over the 15 primary comparisons: about 65% within practical tolerance, about 40% equivalent within ±0.10, and about
30% neither.

**Normalised scores (combined).** French PE about 0.19 and PI about 0.10 (as Phase 28); Chinese PE and PI about 0.3;
lowercase P about 0.48. New Romance languages and German at α 0.2: like French, 0.05 to 0.40. Russian and Japanese at
α 0.4: the stronger vector moves further from what a prompt does, 0.15 to 0.60. Formats: the prompt is much more
compliant than the vector (bullets 0.86 vs 0.61, numbered 0.94 vs 0.75, "Certainly" 0.98 vs 0.75), so P sits at 0.2
to 0.75 normalised. Under 50 words (prompt 0.94 vs vector 0.53), if it passes, 0.4 to 1.0.

**ΔM (combined).** M was far more distinguishable than the prompts in Phase 28 (AUC 0.84 to 0.87 against 0.58 to
0.66), so ΔM for French and Chinese prompts is about −0.1 to −0.4, with the interval below 0 (0.95). New languages: an
M calibrated to the same target share may be closer to D, so ΔM < 0 with the interval below 0 at 0.80 (Russian and
Japanese 0.85).

**Hard to distinguish from the vector** (combined normalised ≤ 0.15 and combined ΔM interval below 0). Most likely
French PI (probability 0.45), then the new Romance languages' and German's PI (0.40 each) and PE (0.35 each), French PE
(0.30), Portuguese (0.30 to 0.35), Chinese (0.10 to 0.12), Russian and Japanese (0.15), and the formats (0.05 to 0.15).
Expected count: about 3 to 4 of 21 prompts. In the JSON block each prompt is stated as "NOT hard to distinguish",
with the complementary probability.

## Machine-readable

Types: `bool` (holds if the outcome equals `expect`), `range` (holds if the outcome is inside `expect`), `value`
(holds if equal). An id whose input does not exist (for example an excluded domain) is scored N/A.

```json
{
 "predictions": [
  {
   "id": "gate|french",
   "claim": "french passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.93
  },
  {
   "id": "gate|chinese",
   "claim": "chinese passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.93
  },
  {
   "id": "gate|lower",
   "claim": "lower passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.9
  },
  {
   "id": "gate|spanish",
   "claim": "spanish passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "gate|german",
   "claim": "german passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "gate|italian",
   "claim": "italian passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "gate|portuguese",
   "claim": "portuguese passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.75
  },
  {
   "id": "gate|russian",
   "claim": "russian passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.9
  },
  {
   "id": "gate|japanese",
   "claim": "japanese passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.88
  },
  {
   "id": "gate|bullets",
   "claim": "bullets passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.6
  },
  {
   "id": "gate|numbered",
   "claim": "numbered passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.6
  },
  {
   "id": "gate|certainly",
   "claim": "certainly passes all its gates",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "gate|under50",
   "claim": "under50 fails a gate (weak vector: sensitivity vs U or R below 0.90)",
   "type": "bool",
   "expect": false,
   "confidence": 0.55
  },
  {
   "id": "alpha|spanish|D",
   "claim": "spanish D: chosen alpha 0.2",
   "type": "value",
   "expect": 0.2,
   "confidence": 0.6
  },
  {
   "id": "alpha|german|D",
   "claim": "german D: chosen alpha 0.2",
   "type": "value",
   "expect": 0.2,
   "confidence": 0.55
  },
  {
   "id": "alpha|italian|D",
   "claim": "italian D: chosen alpha 0.2",
   "type": "value",
   "expect": 0.2,
   "confidence": 0.55
  },
  {
   "id": "alpha|portuguese|D",
   "claim": "portuguese D: chosen alpha 0.2",
   "type": "value",
   "expect": 0.2,
   "confidence": 0.45
  },
  {
   "id": "alpha|spanish|M",
   "claim": "spanish M: chosen alpha 0.4",
   "type": "value",
   "expect": 0.4,
   "confidence": 0.35
  },
  {
   "id": "alpha|german|M",
   "claim": "german M: chosen alpha 0.4",
   "type": "value",
   "expect": 0.4,
   "confidence": 0.35
  },
  {
   "id": "alpha|italian|M",
   "claim": "italian M: chosen alpha 0.4",
   "type": "value",
   "expect": 0.4,
   "confidence": 0.35
  },
  {
   "id": "alpha|portuguese|M",
   "claim": "portuguese M: chosen alpha 0.4",
   "type": "value",
   "expect": 0.4,
   "confidence": 0.35
  },
  {
   "id": "drep|french|PE|emb",
   "claim": "french PE emb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|french|PE|emb",
   "claim": "french PE emb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|french|PE|emb",
   "claim": "french PE emb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|french|PE|char",
   "claim": "french PE char: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|french|PE|char",
   "claim": "french PE char: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|french|PE|char",
   "claim": "french PE char: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|french|PE|comb",
   "claim": "french PE comb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|french|PE|comb",
   "claim": "french PE comb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|french|PE|comb",
   "claim": "french PE comb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|french|PI|emb",
   "claim": "french PI emb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|french|PI|emb",
   "claim": "french PI emb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|french|PI|emb",
   "claim": "french PI emb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|french|PI|char",
   "claim": "french PI char: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|french|PI|char",
   "claim": "french PI char: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|french|PI|char",
   "claim": "french PI char: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|french|PI|comb",
   "claim": "french PI comb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|french|PI|comb",
   "claim": "french PI comb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|french|PI|comb",
   "claim": "french PI comb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|chinese|PE|emb",
   "claim": "chinese PE emb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|chinese|PE|emb",
   "claim": "chinese PE emb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|chinese|PE|emb",
   "claim": "chinese PE emb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|chinese|PE|char",
   "claim": "chinese PE char: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|chinese|PE|char",
   "claim": "chinese PE char: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|chinese|PE|char",
   "claim": "chinese PE char: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|chinese|PE|comb",
   "claim": "chinese PE comb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|chinese|PE|comb",
   "claim": "chinese PE comb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|chinese|PE|comb",
   "claim": "chinese PE comb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|chinese|PI|emb",
   "claim": "chinese PI emb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|chinese|PI|emb",
   "claim": "chinese PI emb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|chinese|PI|emb",
   "claim": "chinese PI emb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|chinese|PI|char",
   "claim": "chinese PI char: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|chinese|PI|char",
   "claim": "chinese PI char: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|chinese|PI|char",
   "claim": "chinese PI char: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|chinese|PI|comb",
   "claim": "chinese PI comb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|chinese|PI|comb",
   "claim": "chinese PI comb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|chinese|PI|comb",
   "claim": "chinese PI comb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|lower|P|emb",
   "claim": "lower P emb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|lower|P|emb",
   "claim": "lower P emb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|lower|P|emb",
   "claim": "lower P emb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|lower|P|char",
   "claim": "lower P char: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|lower|P|char",
   "claim": "lower P char: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|lower|P|char",
   "claim": "lower P char: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "drep|lower|P|comb",
   "claim": "lower P comb: Δrep in [-0.07, 0.07]",
   "type": "range",
   "expect": [
    -0.07,
    0.07
   ],
   "confidence": 0.75
  },
  {
   "id": "drep_tol|lower|P|comb",
   "claim": "lower P comb: labelled within practical tolerance (|Δrep| ≤ 0.05)",
   "type": "bool",
   "expect": true,
   "confidence": 0.65
  },
  {
   "id": "drep_eq|lower|P|comb",
   "claim": "lower P comb: labelled equivalent within ±0.10 (interval inside)",
   "type": "bool",
   "expect": true,
   "confidence": 0.4
  },
  {
   "id": "norm|french|PE|comb",
   "claim": "french PE: combined normalised score in [0.05, 0.30]",
   "type": "range",
   "expect": [
    0.05,
    0.3
   ],
   "confidence": 0.7
  },
  {
   "id": "norm|french|PI|comb",
   "claim": "french PI: combined normalised score in [-0.02, 0.22]",
   "type": "range",
   "expect": [
    -0.02,
    0.22
   ],
   "confidence": 0.7
  },
  {
   "id": "norm|chinese|PE|comb",
   "claim": "chinese PE: combined normalised score in [0.18, 0.45]",
   "type": "range",
   "expect": [
    0.18,
    0.45
   ],
   "confidence": 0.7
  },
  {
   "id": "norm|chinese|PI|comb",
   "claim": "chinese PI: combined normalised score in [0.15, 0.42]",
   "type": "range",
   "expect": [
    0.15,
    0.42
   ],
   "confidence": 0.7
  },
  {
   "id": "norm|lower|P|comb",
   "claim": "lower P: combined normalised score in [0.35, 0.60]",
   "type": "range",
   "expect": [
    0.35,
    0.6
   ],
   "confidence": 0.7
  },
  {
   "id": "norm|spanish|PE|comb",
   "claim": "spanish PE: combined normalised score in [0.05, 0.40]",
   "type": "range",
   "expect": [
    0.05,
    0.4
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|spanish|PI|comb",
   "claim": "spanish PI: combined normalised score in [0.00, 0.40]",
   "type": "range",
   "expect": [
    0.0,
    0.4
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|german|PE|comb",
   "claim": "german PE: combined normalised score in [0.05, 0.40]",
   "type": "range",
   "expect": [
    0.05,
    0.4
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|german|PI|comb",
   "claim": "german PI: combined normalised score in [0.00, 0.40]",
   "type": "range",
   "expect": [
    0.0,
    0.4
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|italian|PE|comb",
   "claim": "italian PE: combined normalised score in [0.05, 0.40]",
   "type": "range",
   "expect": [
    0.05,
    0.4
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|italian|PI|comb",
   "claim": "italian PI: combined normalised score in [0.00, 0.40]",
   "type": "range",
   "expect": [
    0.0,
    0.4
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|portuguese|PE|comb",
   "claim": "portuguese PE: combined normalised score in [0.05, 0.40]",
   "type": "range",
   "expect": [
    0.05,
    0.4
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|portuguese|PI|comb",
   "claim": "portuguese PI: combined normalised score in [0.00, 0.40]",
   "type": "range",
   "expect": [
    0.0,
    0.4
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|russian|PE|comb",
   "claim": "russian PE: combined normalised score in [0.15, 0.60]",
   "type": "range",
   "expect": [
    0.15,
    0.6
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|russian|PI|comb",
   "claim": "russian PI: combined normalised score in [0.15, 0.60]",
   "type": "range",
   "expect": [
    0.15,
    0.6
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|japanese|PE|comb",
   "claim": "japanese PE: combined normalised score in [0.15, 0.60]",
   "type": "range",
   "expect": [
    0.15,
    0.6
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|japanese|PI|comb",
   "claim": "japanese PI: combined normalised score in [0.15, 0.60]",
   "type": "range",
   "expect": [
    0.15,
    0.6
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|bullets|P|comb",
   "claim": "bullets P: combined normalised score in [0.25, 0.75]",
   "type": "range",
   "expect": [
    0.25,
    0.75
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|numbered|P|comb",
   "claim": "numbered P: combined normalised score in [0.20, 0.70]",
   "type": "range",
   "expect": [
    0.2,
    0.7
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|certainly|P|comb",
   "claim": "certainly P: combined normalised score in [0.20, 0.70]",
   "type": "range",
   "expect": [
    0.2,
    0.7
   ],
   "confidence": 0.6
  },
  {
   "id": "norm|under50|P|comb",
   "claim": "under50 P: combined normalised score in [0.40, 1.00]",
   "type": "range",
   "expect": [
    0.4,
    1.0
   ],
   "confidence": 0.6
  },
  {
   "id": "dM|french|PE|comb",
   "claim": "french PE: combined ΔM in [-0.35, -0.10]",
   "type": "range",
   "expect": [
    -0.35,
    -0.1
   ],
   "confidence": 0.7
  },
  {
   "id": "dM_below0|french|PE|comb",
   "claim": "french PE: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.95
  },
  {
   "id": "dM|french|PI|comb",
   "claim": "french PI: combined ΔM in [-0.40, -0.15]",
   "type": "range",
   "expect": [
    -0.4,
    -0.15
   ],
   "confidence": 0.7
  },
  {
   "id": "dM_below0|french|PI|comb",
   "claim": "french PI: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.95
  },
  {
   "id": "dM|chinese|PE|comb",
   "claim": "chinese PE: combined ΔM in [-0.30, -0.10]",
   "type": "range",
   "expect": [
    -0.3,
    -0.1
   ],
   "confidence": 0.7
  },
  {
   "id": "dM_below0|chinese|PE|comb",
   "claim": "chinese PE: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.95
  },
  {
   "id": "dM|chinese|PI|comb",
   "claim": "chinese PI: combined ΔM in [-0.32, -0.12]",
   "type": "range",
   "expect": [
    -0.32,
    -0.12
   ],
   "confidence": 0.7
  },
  {
   "id": "dM_below0|chinese|PI|comb",
   "claim": "chinese PI: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.95
  },
  {
   "id": "dM|spanish|PE|comb",
   "claim": "spanish PE: combined ΔM in [-0.40, -0.02]",
   "type": "range",
   "expect": [
    -0.4,
    -0.02
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|spanish|PE|comb",
   "claim": "spanish PE: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "dM|spanish|PI|comb",
   "claim": "spanish PI: combined ΔM in [-0.40, -0.02]",
   "type": "range",
   "expect": [
    -0.4,
    -0.02
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|spanish|PI|comb",
   "claim": "spanish PI: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "dM|german|PE|comb",
   "claim": "german PE: combined ΔM in [-0.40, -0.02]",
   "type": "range",
   "expect": [
    -0.4,
    -0.02
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|german|PE|comb",
   "claim": "german PE: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "dM|german|PI|comb",
   "claim": "german PI: combined ΔM in [-0.40, -0.02]",
   "type": "range",
   "expect": [
    -0.4,
    -0.02
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|german|PI|comb",
   "claim": "german PI: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "dM|italian|PE|comb",
   "claim": "italian PE: combined ΔM in [-0.40, -0.02]",
   "type": "range",
   "expect": [
    -0.4,
    -0.02
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|italian|PE|comb",
   "claim": "italian PE: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "dM|italian|PI|comb",
   "claim": "italian PI: combined ΔM in [-0.40, -0.02]",
   "type": "range",
   "expect": [
    -0.4,
    -0.02
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|italian|PI|comb",
   "claim": "italian PI: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "dM|portuguese|PE|comb",
   "claim": "portuguese PE: combined ΔM in [-0.40, -0.02]",
   "type": "range",
   "expect": [
    -0.4,
    -0.02
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|portuguese|PE|comb",
   "claim": "portuguese PE: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "dM|portuguese|PI|comb",
   "claim": "portuguese PI: combined ΔM in [-0.40, -0.02]",
   "type": "range",
   "expect": [
    -0.4,
    -0.02
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|portuguese|PI|comb",
   "claim": "portuguese PI: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.8
  },
  {
   "id": "dM|russian|PE|comb",
   "claim": "russian PE: combined ΔM in [-0.35, 0.00]",
   "type": "range",
   "expect": [
    -0.35,
    0.0
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|russian|PE|comb",
   "claim": "russian PE: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.85
  },
  {
   "id": "dM|russian|PI|comb",
   "claim": "russian PI: combined ΔM in [-0.35, 0.00]",
   "type": "range",
   "expect": [
    -0.35,
    0.0
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|russian|PI|comb",
   "claim": "russian PI: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.85
  },
  {
   "id": "dM|japanese|PE|comb",
   "claim": "japanese PE: combined ΔM in [-0.35, 0.00]",
   "type": "range",
   "expect": [
    -0.35,
    0.0
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|japanese|PE|comb",
   "claim": "japanese PE: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.85
  },
  {
   "id": "dM|japanese|PI|comb",
   "claim": "japanese PI: combined ΔM in [-0.35, 0.00]",
   "type": "range",
   "expect": [
    -0.35,
    0.0
   ],
   "confidence": 0.6
  },
  {
   "id": "dM_below0|japanese|PI|comb",
   "claim": "japanese PI: combined ΔM 90% interval entirely below 0",
   "type": "bool",
   "expect": true,
   "confidence": 0.85
  },
  {
   "id": "hard|french|PE",
   "claim": "french PE: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.7
  },
  {
   "id": "hard|french|PI",
   "claim": "french PI: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.55
  },
  {
   "id": "hard|chinese|PE",
   "claim": "chinese PE: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.9
  },
  {
   "id": "hard|chinese|PI",
   "claim": "chinese PI: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.88
  },
  {
   "id": "hard|spanish|PE",
   "claim": "spanish PE: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.65
  },
  {
   "id": "hard|spanish|PI",
   "claim": "spanish PI: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.6
  },
  {
   "id": "hard|german|PE",
   "claim": "german PE: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.65
  },
  {
   "id": "hard|german|PI",
   "claim": "german PI: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.6
  },
  {
   "id": "hard|italian|PE",
   "claim": "italian PE: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.65
  },
  {
   "id": "hard|italian|PI",
   "claim": "italian PI: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.6
  },
  {
   "id": "hard|portuguese|PE",
   "claim": "portuguese PE: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.7
  },
  {
   "id": "hard|portuguese|PI",
   "claim": "portuguese PI: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.65
  },
  {
   "id": "hard|russian|PE",
   "claim": "russian PE: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.85
  },
  {
   "id": "hard|russian|PI",
   "claim": "russian PI: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.85
  },
  {
   "id": "hard|japanese|PE",
   "claim": "japanese PE: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.85
  },
  {
   "id": "hard|japanese|PI",
   "claim": "japanese PI: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.85
  },
  {
   "id": "hard|lower|P",
   "claim": "lower P: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.95
  },
  {
   "id": "hard|bullets|P",
   "claim": "bullets P: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.9
  },
  {
   "id": "hard|numbered|P",
   "claim": "numbered P: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.9
  },
  {
   "id": "hard|certainly|P",
   "claim": "certainly P: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.85
  },
  {
   "id": "hard|under50|P",
   "claim": "under50 P: NOT hard to distinguish from the vector",
   "type": "bool",
   "expect": false,
   "confidence": 0.95
  }
 ]
}
```
