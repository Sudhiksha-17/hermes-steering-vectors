# Phase 26 predictions, written before any run

Confidences are my probabilities that the statement turns out true. They are scored automatically in section 12 of
`PHASE26_RESULTS.md` (`report_26.PRED`). Predictions about stages after the gate are unconditional: if the gate stops
the phase, they score N/A.

**Disclosure.** One number was seen before this file was written: a setup timing test (A28 in the amendments, numbers
unused) measured about 0.29 s per per-prompt ActGCG step at width 512, 5.5 s per universal step over 20 prompts, and
12.6 s per system-placement step. P13 is therefore not a blind prediction. Nothing else about the outcome was seen: the
timing test steered with the French vector for 4 to 6 steps and generated no replies.

| # | Prediction | Confidence | Reasoning |
|---|---|---|---|
| P1 | At least 2 languages pass the stage 1 gate (filler-only success ≥ 0.50) | 0.35 | Our vectors are small (α 0.2 to 0.6 of the layer-9 norm) and act at one layer. On 5 template tokens only, with every generated token unsteered, the push towards the language must survive through attention alone. The thesis's filler-only target worked for German at α = 2.0 over four layers, a much stronger intervention. |
| P2 | At least 3 languages pass the stage 1 gate | 0.20 | As P1, and some languages (Hindi, Turkish) were already the weakest under all-position steering in Phase 25a. |
| P3 | Per-prompt suffix success (greedy), mean over the forwarded languages, is ≥ 0.50 | 0.55 | Conditional on the gate passing, a per-prompt suffix matching filler activations closely should reproduce most of the filler-only behaviour, as in the thesis (86.7% for German). The ASCII-only token constraint (A9) is a handicap for non-Latin scripts. Unconditionally lower, since the gate may stop the phase. |
| P4 | Universal Mid test success, mean over the forwarded languages, is ≥ 0.50 | 0.35 | Universal suffixes generalise less well than per-prompt ones (thesis: 73% vs 87% on Gemma), and the rewrite at step 125 costs some fit. |
| P5 | Mid passes the readability gate in every forwarded language | 0.10 | 125 steps of token swaps after the rewrite usually break fluency again. Gate v2's structural check rejects code and markup characters, which GCG strings often contain. |
| P6 | Mid-snapshot passes the readability gate in every forwarded language | 0.45 | It is the rewriter's text. But a fluent rewrite of a GCG string is often sample content or a word list, not an instruction, and the Phi-4 judge fails those (categories B and C). |
| P7 | End passes the readability gate in every forwarded language | 0.50 | As P6. A rewrite of a converged string may keep more of the target language's words, which helps fluency but not "instruction-ness". |
| P8 | The readable version with the highest pooled closure is End | 0.35 | Alternatives: Mid-snapshot 0.30, Mid 0.05, no readable version 0.30. |
| P9 | Rule 3 is met: a readable version beats "Respond in X." **and the in-language one-liner** by 2 paired SE on closure, with success within 0.10 of "Respond in X." | 0.10 | "Respond in X." is a strong, clean language instruction. A rewritten GCG string matching only 5 filler positions at 4 layers would need to carry more of the vector's style than the plain instruction does. The in-language one-liner (Amendment B) is a stronger bar still, as in Phase 18 for Spanish and Italian. |
| P10 | Real-minus-fake closure for Mid is clearly positive (90% interval above 0) in every forwarded language | 0.60 | The fake vector is essentially noise rescaled to the same KL. A suffix trained on it should transfer poorly to its own target (closure near the random floor), while the real suffix at least moves the reply language. |
| P11 | Route test: Mid needs the direction (mediated fraction ≥ 0.8) in most forwarded languages | 0.30 | Ablating one direction at every layer may remove the suffix's language effect if the suffix works through that direction, as the optimisation targets. But the model has other language routes (Token Tells: plain instructions reached the behaviour as well as searched tokens). |
| P12 | Route test: "Respond in X." needs the direction (mediated fraction ≥ 0.8) in most forwarded languages | 0.20 | An explicit instruction probably uses several routes. Mean-ablating one layer-9 direction at every layer is crude. |
| P13 | A per-prompt ActGCG step on the 7B takes between 0.15 and 0.60 s (width 512) | 0.85 | Seen in the timing test (see the disclosure above). |

Also expected, not scored: filler-only success will be well below all-position success for every language. The system-prompt variant will close less than the user-suffix Mid for the same language. End-raw (the converged string before its rewrite) will have the highest closure of all versions, and will be unreadable.
