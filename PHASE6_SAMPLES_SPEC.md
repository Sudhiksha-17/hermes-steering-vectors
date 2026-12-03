# Phase 6 — sample extraction and reading

Status: not started. The screen (`phase6_screen_20261202_180636`) is complete for
all six emotions. This step decides which of them are real before anything is
scored.

## Why

Five of six emotions show no lexicon movement at any coherent cell:

| emotion | unsteered | best coherent cell | lexicon there | coherence |
|---|---|---|---|---|
| joy | 0.04 / 3% | L14 α0.6 | **0.37 / 23%** | 0.81 |
| sadness | 0.00 / 0% | L16 α0.4 | 0.09 / 6% | 0.84 |
| fear | 0.02 / 2% | L12 α0.6 | 0.08 / 7% | 0.62 |
| surprise | 0.04 / 3% | L10 α0.5 | 0.06 / 5% | 0.85 |
| anger | 0.01 / 1% | L12 α0.7 | 0.06 / 4% | 0.43 |
| disgust | 0.00 / 0% | L12 α0.7 | 0.10 / 4% | 0.82 |

Where the lexicon does rise, coherence has usually collapsed. Surprise L10 α1.0
reaches 1.45 pooled and 62% showing at coherence **0.00** with broken 0.24: the
emotion vocabulary appears only once the model has stopped producing text. That
is the pirate-at-L18 pattern again.

Two readings, and they need different responses:

1. **The vectors do not produce the emotion.** Same failure as `gloomy` (three
   times) and `empathy`. The emotion study then has one working case, and the
   finding is about what the recipe can express.
2. **They produce emotional tone without emotion vocabulary.** A lexicon cannot
   see curt, dismissive, sharp writing; an LLM judge can. The screen's auxiliary
   metric would simply be the wrong instrument.

Reading (2) is plausible for anger. It is hard to sustain for disgust, which
sits at exactly 0.00 across four separate cells at coherence 0.88 to 0.92.

**Do not score 6 emotions × 4 conditions × 200 prompts until this is settled.**

## Do this first: the joy cosine

Joy is the only emotion that works. `enthusiastic` was a Phase 2 training vector
that also worked, and `emoji` turned out to be cos 0.85 to it.

Report cos(joy, enthusiastic) at matched layers, plus joy against all six Phase 2
training vectors.

If joy is close to enthusiastic, the one working emotion is a relabelling of
something already known to work, and that must be stated plainly rather than
presented as an emotion result. Costs nothing, decides the framing.

## Extraction

From the existing screen run. **Regenerate nothing.** The replies are already on
disk.

For each of the six emotions, at the best coherent cell (the PASS+coh cell with
the highest lexicon value, tie-broken by coherence):

- **12 steered replies**, verbatim and untruncated
- **the matching unsteered reply to the same prompt**, verbatim, printed
  immediately alongside each

The pairing is the point. Steered text read alone invites talking yourself into
seeing anger in anything terse. Against the same prompt unsteered, the difference
is either visible or it is not.

**Sample the 12 without cherry-picking.** Take a fixed stride through the pool
(every 21st reply from a fixed offset), not the top-scoring ones. Say which
indices were used. If you also want to show the highest-lexicon replies, show
them separately and label them as such.

Include, per emotion, the cell's full screen row so the numbers sit next to the
text.

## Format

`PHASE6_SAMPLES.md`, one section per emotion, structured so it can be read
straight through:

```
## anger — L8 α0.4 (KL0 37.4, F/KL0 27%, coh 0.91, lex 0.02 / 2%)

### prompt 14: "<the user prompt>"
UNSTEERED: <full reply>
STEERED:   <full reply>

### prompt 35: ...
```

No truncation, no ellipses. If a reply is long, that is information.

Order the emotions worst-first (disgust, anger, surprise, fear, sadness, joy) so
the most likely failures are read while attention is fresh.

## What to report alongside

For each emotion, a one-line call from the session: does the steered text read as
that emotion, yes, no, or something else. If something else, name what it reads
as. `gloomy` turned out to be florid and inflated prose, `empathy` turned out to
be warmth; both were caught this way and not by any metric.

Do not defer to the judge or the lexicon in making this call. Both have been
wrong in this project.

## Then stop

Do not score, do not generate system prompts, do not run the four-condition
comparison. Push `PHASE6_SAMPLES.md` and wait.

## Infrastructure

Repo is on `/root` and does not survive a restart. Push as soon as the file is
written.
