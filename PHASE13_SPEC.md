# Phase 13 — The generalization experiments the paper needs

(Spec as given by the user on 2026-12-08, saved verbatim in substance. Phase 12 is dropped; Phase 12b stopped
before validation, with its pre-registration, code and measured references pushed on branch `phase12`.)

Experiments, in order:
- **E2.** French at α0.15 (L18), the symmetric control for the α0.15 holdout cells. Report closure and target purity.
- **E1.** T on Italian and Spanish at clean cells (L12 α0.3, PASS, not PASS+coh), protocol `phase3_eval.run_one`
  unchanged (heldout[0:200], 8-direction floor, closure vs the better of rung 0/1, fresh rung-4 search per cell),
  reported alongside the Phase 3b cells (L18 α0.15). The key measurement: does T's prompt name the language, and what
  fraction of the target language does it induce (verbatim prompt + lingua distribution).
- **E3.** Per-direction T: train T on Japanese alone at α0.2 (Phase 2 setup, 200 steps), evaluate at α0.2 and α0.3.
  Does it learn to name the language? Baselines: search +65.1% and multi-vector T +47.9% at α0.3.
Report E2 and E1 before starting E3.

Not covered: SAE/neuron directions; reverse KL; the purity-coherence tradeoff (a limitation: no cell ≥ 0.90 pure and
≥ 0.70 coherent across four languages, including French).
