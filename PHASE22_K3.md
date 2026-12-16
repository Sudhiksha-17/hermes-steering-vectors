# Phase 22 stopped at K3 after segment 1 (2026-12-16)

Spec §11 K3 includes "the judges fail validation for a whole family". It is met for **emotion (0/18 pass) and
topic (0/18)**. Per the spec, Phase 22 stops and diagnoses; segments 2 and 3 (pilot, search, closure, freeze) were
not run. Segment 1 completed: exit 0, every push verified, bundle verified.

## What segment 1 found

| stage | language | emotion | style | topic | persona | total |
|---|---|---|---|---|---|---|
| candidates | 8 | 18 | 18 | 18 | 22 | 84 |
| judge validation (both ≥ 0.90) | 8 (lingua) | **0** | 1 | **0** | 6 | 15 |
| kappa ≥ 0.60 (pooled screening) | 8 | 0 | 0 | 0 | 1 | 9 |
| purity | 8 | 0 | 0 | 0 | 0 | 8 |
| non-degeneracy | 8 | 0 | 0 | 0 | 0 | 8 |
| §7 audit | 5 | 0 | 0 | 0 | 0 | 5 |

- Prompt sets are mechanically disjoint (0 shared prompts).
- **The artifact control is clean.** The 5 controls' steered present rates were 0.00 to 0.07.
- §7 dropped Korean (with Japanese, cos 0.908), Spanish (with Portuguese, 0.900) and Italian (with French, 0.872).
  This was predicted mechanically.

## Diagnosis: two independent failures

**1. The "constructed" positive texts are often not positive.** Qwen2.5-3B ignores many of the behaviour
instructions.
- Judge 1 (phi-4) has a false-positive rate near 0 on neutral texts, but a true-positive rate of only 0.03 to 0.5 on
  "positive" texts for most behaviours: robot 0.03, surprise 0.13, food 0.46.
- Judge 2, an independent model, is near chance on the same texts, with errors in both directions.
- Reading the texts confirms it. Under "You are a robot…", the subject answers normally. Under the food instruction it
  sometimes complies and sometimes says "not related to food".
- Validation "true by construction" therefore does not hold for a 3B writer.
- It also dilutes extraction. The raw difference-of-means norms of the non-compliant behaviours are small: robot 1.8,
  joy 3.9, food 3.9, against 12.8 to 17.0 for the languages.

**2. Even clean vectors do not steer at the fixed §2 scale.**
- Pirate's positives were 100% pirate (judge-1 true-positive rate 1.00), and its raw norm is 13.8, in the language
  range.
- Yet steered at |w| = 17.8 (L12, α 0.3), its replies show no pirate voice at all: a present rate of 0.01.
- Poetic, cowboy, Shakespearean and fairy-tale narrator, all with valid judges, give 0.01 to 0.09.
- At the same scale the language vectors give 0.84 to 0.99. α 0.3 at L12 is a language-sized intervention and
  too weak for these directions.

## Predictions against outcomes (headline)

| prediction | stated | outcome |
|---|---|---|
| row K3 | 0.35 | K3 |
| unmeasurable by accuracy, of 76 | 6 (80%: 1–16) | **69** |
| some whole family fails validation | 0.05 | **yes (two families)** |
| artifact control clean | 0.95 | yes |
| vectors surviving purity | 51 (80%: 36–66) | **8** (languages only) |
| style has the most unmeasurable behaviours | 0.55 | no (emotion and topic: all 18) |

The pilot, search, closure and freeze predictions were not tested.

## Not done

- No pilot, no search, no targets, no freeze, no tag.
- The human-labelling sheet (`runs/phase22_label_sheet.md`, `/workspace/phase22_label_sheet.md`) was written, but it
  has only 20 items, not 40: 10 terse and 10 from 5 persona vectors. No emotion or topic behaviour was screened.
  It does not need labelling unless the phase resumes.
- `phase22_freeze.py` was written and committed, but never run.
