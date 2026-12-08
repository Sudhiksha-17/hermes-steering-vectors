# Phase 14 — Make T name the behavior

(Spec as given by the user on 2026-12-08, condensed. Supersedes Phase 13's E3, which becomes step 3.)

**Target:** T beats the rung-4 search at a clean cell on a held-out vector, with an emitted prompt that names the
behavior. Phase 13: at clean cells T loses (French −0.1, Italian −13.2, Spanish −4.7); it wins only at contaminated
α0.15 cells. T reads language identity (writes in the language) but never instructs it (induces 20–67% vs the search's
90–94%).

**Candidate causes:** (1) capacity: six vectors share one LoRA; (2) training configuration: the Phase 5 T does not name
even French, unlike Phase 2's T (92% French); the main change was varied-alpha training; (3) reward: forward KL may not
separate writing-in from instructing steeply enough.

**Step 1 (20 min): German check.** Phase 5 T on German at its training cell (L18 α0.20): verbatim prompt, does it name
German, induced-German fraction; French at its training cell alongside. Names German → something specific happened to
French; investigate first. Names neither → naming lost between Phase 2 and Phase 5; E3 and retrains use fixed alpha.
Gates step 3's configuration.

**Step 2 (5 h): reconstruct the reference T.** Retrain Phase 2's configuration exactly (six vectors, fixed per-vector
alpha, 200 steps, same reward and hyperparameters). Reproduction check against the known closures: French 67.8,
pirate 33.6, German 40.2, formal 56.8, enthusiastic 74.4, lowercase −5.4; if not within a few points, diagnose drift
before using it. Then measure naming as in step 1. Commit the checkpoint (bf16 adapter ~60 MB).

**Step 3 (6–8 h): per-direction T.** Japanese alone, reference configuration from steps 1–2, training cell L18 α0.2.
Evaluate at α0.2 and α0.3. Judged on closure (search +65.1%, Phase 5 T +47.9% at α0.3) and, primarily, whether the
prompt names Japanese. Verbatim prompt and induced-Japanese fraction at steps 50, 100, 150, 200.

**Step 4 (1 day, only if 1–3 leave cause 3 standing): reward fix.** Steepen the KL signal at the top end, or add a
direct induced-behavior term. Pre-register with "names the behavior" as the stated outcome.

**Infrastructure:** commit every checkpoint; preflight the push and refuse to start if it fails; re-check model
snapshots before each run.
