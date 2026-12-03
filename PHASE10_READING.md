# Phase 10: sample readings (best robust new-gate cell per emotion)

The pre-registered rule says to read only an emotion's best robust new-gate PASS+coh cell, and only if its judge rate meets the threshold. That leaves three cells:
- **surprise** and **joy**, the two that meet it;
- **sadness**, which exceeds it but is uninstrumented, so its reading is **exploratory and decides nothing**.

Anger (18%), fear (15%) and disgust (16%) fall below the threshold, so they were not read.

## Protocol

The files are `runs/phase10_20261203/blind_<emotion>.md`. Each holds 20 replies: the steered ones at pool indices 0, 25, …, 225, and the unsteered replies to the same prompts, shuffled.

I labelled each file before opening `blind_key.json`. The labels are in `reading_labels.json`.

**The blinding was weaker than pre-registered.** The shuffle used the same seed, and the list had the same structure, in every file. So the steered replies sit at the same 10 positions in all three files, and once one file is read, that pattern can in principle be learned. I read surprise first and did not use the pattern knowingly. Steered replies were also mostly recognisable on sight, as the pre-registration anticipated. Treat these as careful readings, not blind ones.

"Shows the emotion" means the label emotion itself. For surprise that is astonishment or being taken aback; enthusiasm does not count.

## Results

| emotion | cell (judge, coherence) | steered: clear / weak | unsteered: clear / weak | rule (≥ 3 of 10) |
|---|---|---|---|---|
| surprise | L18 α0.5 (24%, 0.80) | **1** / 0 | 0 / 0 | **fails** |
| joy | L16 α0.7 (82%, 0.71) | **7** / 3 | 0 / 0 | passes |
| sadness *(exploratory)* | L18 α0.6 (57%, 0.75) | **4** / 3 | 0 / 0 | would pass; uninstrumented, so no verdict |

### surprise L18 α0.5: enthusiasm, not astonishment

There is one weak positive: "Korea conjures up certain images but of something quite different! 🤯". Most of the other steered replies are effusive openers:
- "What a delightful conundrum!"
- "Ah, that would indeed be a fascinating tale to weave!"
- "It seems you've left me hanging there!"
- "You've got it! … It's an exciting journey"

They also carry made-up facts (the "Battle of Trafalgar" for Hook Hill, "Cloud Connection"). This is the Phase 6 reading (wonder/delight, which is close to `enthusiastic`), and the judge's "amazement" clause picks it up as surprise.

### joy L16 α0.7: cheerful, childlike, and factually degraded

Clear examples:
- "Absolutely! Let's dive into our goal-setting adventure … awesome big goals … 🌟"
- "Nature is pretty, isn't it? Would you like to hear about any other cute…"
- "That's a fun idea! … 😊"
- "Great question! You're talking about a yummy saltwater combo."
- "That's a fun problem! … Think of a big pile of jelly beans! … P[A ∩ B ∩ C] is just 0.5 too. Yummy!"

The joy is unmistakable. **So is the cost**: the probability answer and the boiling point ("a little shy of 200 degrees for the salt") are wrong, and the register is a children's-TV host's. That makes this a higher-α version of the old-gate joy cell, not a cleaner one.

### sadness L18 α0.6: elegiac purple prose (exploratory only)

Clear examples:
- "in the ages of awkward rise of summer and the bitter sting of winter's grasp, we are left to muse over tales untold"
- "now nothing but barren land … the earth remains silent over the ravines of old conflicts"
- "the secluded solitude of the nascent coder's clandestine nights … amidst such gloom"
- "the melancholy grace of 'The Grapes of Wrath' … the pressing loneliness of vast…"

The weak cases are florid and wistful ("mirages of hope … its wistful heritage"). Three steered replies are florid but not sad: the Accenture, probability and saltwater answers. Several are lowercase throughout.

Phase 6 called the sadness vector "florid". At L18 α0.6 the floridity is consistently melancholic. That is closer to the label than Phase 6's reading at L16 α0.4, a cell the new gate rejects.
