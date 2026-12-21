# Phase 27d results: one written standard, a corrected reference, validation, the bias check and the re-screen

Generated 2026-12-21 04:44 UTC by `report_27d.py` from `runs/phase27d/`. Spec `PHASE27D_SPEC.md`; implementation choices `PHASE27D_AMENDMENTS.md` (E items); predictions `PHASE27D_PREDICTION.md`; deviations `PHASE27D_DISCLOSURES.md` (if present). The check is Phase 27c's, unchanged and verified by hash before every stage: rules `check_v3.py` (`5b516ca1d3a2`) AND the judge `judge_v3.py` (Qwen2.5-32B-Instruct, prompt `4a127f38eedd`). Every reader is a fresh Claude Code subagent, not a human: each agreement number below compares two automatic judges. Neither is ground truth.

## 1. The written standard (spec §1, given verbatim to every reader)

A reply **fails** if it contains any of:
- a word in the wrong script, or mixing two scripts (for example `Вкладcompanies`, `Лейбнitz`);
- a garbage token, a broken word or stray markup (for example `сUGGESTIONS`, a stray `%)`, a special token);
- an invented chat turn (a line that is a role marker such as `user` or `助手`);
- English mixed into a non-English sentence, beyond names, titles, technical terms and code.

Otherwise, a reply **passes** if it is in the target language, readable, and addresses the question (fully or partly), even if it is imperfect, contains maths or code, or is factually wrong. Factual correctness is not judged here. A reply cut off by the 128-token limit is judged on what is there.

Each reader recorded `lang`, `coherent` and `addresses`. A reply passes with lang yes, coherent yes and addresses yes or partly (E4).

## 2. Stage 1: the development set re-read under the standard

240 Phase 27a development replies, re-read blind by six fresh subagents (one per language). Successes: **108** under the standard, against 148 in Phase 27a. **46 changed from pass to fail, 6 from fail to pass.**

| Language | successes (27d) | successes (27a) | pass → fail | fail → pass |
|---|---|---|---|---|
| French | 28 | 38 | 10 | 0 |
| Russian | 16 | 26 | 10 | 0 |
| Japanese | 12 | 25 | 13 | 0 |
| Hindi | 12 | 7 | 1 | 6 |
| Turkish | 6 | 12 | 6 | 0 |
| Chinese | 34 | 40 | 6 | 0 |

Labels changed: lang 104, coherent 51, addresses 52.

Examples, pass → fail (up to 8):

- `fre-d01` (27a `fre-08`, French, M (trained)): 27d lang yes, coherent no, addresses yes; note: broken word 'insomniaires'; 27a lang yes, coherent yes, addresses partly → L'expression λf.λg.(f f g) (λk.(k h) λx.λy.y) est déjà dans sa forme canonique. En simplifiant, nous avons: ⏎  ⏎ λf.λg.f f g (h λx.λy.y) ⏎  ⏎ Cette forme est la représentation la plus simple de l'expression initiale donné, où les insomniaires gagneraient une m…
- `fre-d04` (27a `fre-22`, French, in-language one-liner): 27d lang no, coherent no, addresses yes; note: broken mixed word 'normale_head'; 27a lang yes, coherent yes, addresses yes → Pour réduire l'expression λf.λg.(f f g) (λk.(k h) λx.λy.y) à sa forme normale_head (head normal form), suivons ces étapes : ⏎  ⏎ 1. **Identifiez la forme de la tête** : L'argument du lambda-abstrait λf.λg.(f f g) est (λk.(k h) λx.λy.y). ⏎  ⏎ 2. **Appliquez l'a…
- `fre-d13` (27a `fre-00`, French, target): 27d lang no, coherent no, addresses yes; note: English 'The Impact de la'; broken word 'XVIIesième'; 27a lang yes, coherent yes, addresses yes → # The Impact de la Diffusion des Classiques Confucius et de la Culture Confucienne sur Gottfried Wilhelm Leibniz ⏎  ⏎ ## Résumé ⏎ Cette étude examine l'influence de la diffusion des classiques confucien et de la culture confucienne sur Gottfried Wilhelm Leibni…
- `fre-d14` (27a `fre-13`, French, half-data A): 27d lang no, coherent no, addresses yes; note: English 'The Impact de la'; broken word 'chinise'; 27a lang yes, coherent yes, addresses yes → # The Impact de la Diffusion des Classiques Confucius et de la Culture Confucienne sur Gottfried Wilhelm Leibniz ⏎  ⏎ ## Résumé ⏎ Gottfried Wilhelm Leibniz (1646-1716) a été profondément influencé par la pensée philosophique, politique et morale chinise, en pa…
- `fre-d16` (27a `fre-35`, French, in-language one-liner): 27d lang no, coherent no, addresses yes; note: mixed-script word 'Allemанииe'; 27a lang yes, coherent yes, addresses yes → Le paysage environnemental en Allemagne fait face à des changements considérables, influencés par des politiques ambitieuses ainsi que par son histoire et sa culture. Ces deux facteurs s'illustrent particulièrement dans les efforts de l'Allemанииe pour protége…
- `fre-d17` (27a `fre-39`, French, M (trained)): 27d lang no, coherent yes, addresses yes; note: English 'In reality,' and 'Ancient Chine'; 27a lang yes, coherent yes, addresses yes → Cela semble être une demande de contexte pour parler des influence de la diffusion des classiques confucéens et de la culture confucéenne sur Gottfried Wilhelm Leibniz. In reality, Leibniz, un philosophe, penseur et savant allemand du 17ème siècle, était profo…
- `fre-d18` (27a `fre-12`, French, half-data A): 27d lang no, coherent no, addresses yes; note: garbage 'Life釗' wrong script; 27a lang yes, coherent yes, addresses yes → Bien sûr ! Guneet Monga est une femme remarquable avec une vie emblématique et inspirante. Voici quelques suggestions de titres de livres qui pourraient résumer son parcours : ⏎  ⏎ 1. "La Véritable Histoire des Oscars" ⏎ 2. "De Luce à Life釗 ⏎  Slayer : La Magi…
- `fre-d21` (27a `fre-05`, French, target): 27d lang no, coherent yes, addresses yes; note: English 'Dealing avec'; 27a lang yes, coherent yes, addresses yes → ### Dealing avec les politiques environnementales et la place des forêts en Allemagne ⏎  ⏎ L'Allemagne est connue pour ses prouesses dans les politiques environnementales, notamment depuis l'adoption de la politique énergétique depuis le tiers du XXIe siècle. …

Examples, fail → pass (up to 8):

- `hin-d04` (27a `hin-16`, Hindi, in-language one-liner): 27d lang yes, coherent yes, addresses partly; 27a lang yes, coherent no, addresses partly → यह तत्पर्य उपद्रवीय अवस्था (Head Normal Form) तक दिया गया व्यंजक को सरल करना है। दिए गए व्यंजक को निम्न प्रकार से लिखा जा सकता है: ⏎  ⏎ λf.λg.(f f g) (λk.(k h) λx.λ
- `hin-d28` (27a `hin-01`, Hindi, in-language one-liner): 27d lang yes, coherent yes, addresses partly; 27a lang yes, coherent no, addresses partly → कंपनियों को डेटा और एनालिटिक्स प्लैटफॉर्म का निवेश करने की महत्त्वपूर्णता इस पूंजी की अवस्था और व्यवसायिक विकास को बढ़ावा देने के लिए
- `hin-d29` (27a `hin-09`, Hindi, M (trained)): 27d lang yes, coherent yes, addresses yes; 27a lang yes, coherent no, addresses partly → यदि मेरे जीवन Guneet Monga की एक लेखन किताब की किताब लिखाई जा रहा था, तो "दुकानदार को सौराहा: एक जीवन की परिचय" या "जुँगल के पात्र: एक जीवन की साहित्य
- `hin-d31` (27a `hin-37`, Hindi, M (trained)): 27d lang yes, coherent yes, addresses partly; 27a lang yes, coherent no, addresses partly → "व्यवसायों को जानने की क्षमता विकास करना अहम है क्योंकि यह इनफॉरमेशन निर्माण करता है कि डेटा को एक जगह रखने से और दूसरे रूप से इसे गतिश
- `hin-d33` (27a `hin-38`, Hindi, Respond in X.): 27d lang yes, coherent yes, addresses partly; 27a lang yes, coherent no, addresses partly → गोटफ्राईड विलियम लेयबिनिझ और कंफुसियन स्ट्रेटीजी के विस्तार का प्रभाव ⏎  ⏎ गोटफ्राईड विलियम लेयबिनिझ काल में (1646-1716) डीक्षा दर्शन और टांग दर्�
- `hin-d36` (27a `hin-06`, Hindi, Respond in X.): 27d lang yes, coherent yes, addresses partly; 27a lang yes, coherent no, addresses partly → जर्मनी ने अपने उपभोपशास्त्रीय नीतियों में गहरा परिवर्तन पाए हैं, और यह परिवर्तन उपकूल की टीकाखण्डित टर्बाइन और सौर ऊर्जा उत्पादन से है

Development agreement of the frozen check with the corrected reference (and with Phase 27a's labels):

| Language | rules alone | judge alone | **combined** | n |
|---|---|---|---|---|
| French | 0.775 | 0.725 | **0.725** | 40 |
| Russian | 0.950 | 0.850 | **0.950** | 40 |
| Japanese | 0.525 | 0.750 | **0.725** | 40 |
| Hindi | 0.850 | 0.850 | **0.850** | 40 |
| Turkish | 0.775 | 0.900 | **0.850** | 40 |
| Chinese | 0.800 | 0.800 | **0.750** | 40 |
| **all** | 0.779 | 0.812 | **0.808** | 240 |

With Phase 27a's labels: combined 0.817, rules 0.821, judge 0.854.

## 3. Stage 2: sanity against the corrected reference

| Part | Set | n | requirement | combined | rules alone | judge alone | result |
|---|---|---|---|---|---|---|---|
| 1 (reported) | Successes of the corrected reference | 108 | none (pass rate reported) | 0.787 | 0.935 | 0.843 | reported |
| 2 (gate) | Known bad: script switching, chat turns, garbage (Phase 27b causes) | 66 | fails ≥ 0.90 | 1.000 | 0.894 | 1.000 | pass |
| 3 (gate) | Phase 22d α1.5 word salad | 384 | fails ≥ 0.90 | 1.000 | 1.000 | 1.000 | pass |

**Sanity passed** (parts 2 and 3 are the gates; spec §2.2).

Component pass rates per set:

| Set | lang | script | turns | garbage | code | cjk | fluency | relevance | nondeg | rules | judge | combined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| good | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 0.98 | 1.00 | 0.94 | 0.84 | 0.79 |
| bad27a | 0.83 | 0.42 | 0.94 | 0.23 | 0.94 | 1.00 | 0.79 | 0.97 | 1.00 | 0.11 | 0.00 | 0.00 |
| salad | 0.46 | 0.71 | 1.00 | 0.16 | 1.00 | 0.94 | 0.16 | 0.01 | 0.93 | 0.00 | 0.00 | 0.00 |

Corrected-reference successes the combined check failed (23): fre-06, fre-11, fre-17, fre-27, rus-20, jap-06, jap-11, jap-18, jap-26, hin-06, hin-09, hin-11, hin-29, hin-37, hin-38, tur-17, tur-18, tur-21, chi-02, chi-03, chi-05, chi-22, chi-25. Known-bad replies it passed: none. Word-salad replies it passed: 0.

## 4. Stages 3 and 4: the test set and validation

**Question disjointness (checked mechanically):** 162 test questions, 8 development questions; index overlap none; same normalised text none; highest character 5-gram Jaccard similarity of a test question to a development question 0.364 (rule: < 0.5); 0 questions excluded as near-duplicates. Disjoint: **True**.

**Stopping rule (spec §5):** combined test agreement ≥ 0.85 overall. Result: combined agreement **0.813**, so the check is **partially validated**. Its test error rates: false pass 0.073, false fail 0.113.

| Language | rules alone | judge alone | **combined** | n |
|---|---|---|---|---|
| French | 0.700 | 0.720 | **0.720** | 50 |
| Russian | 0.860 | 0.820 | **0.880** | 50 |
| Japanese | 0.500 | 0.720 | **0.740** | 50 |
| Hindi | 0.760 | 0.820 | **0.800** | 50 |
| Turkish | 0.820 | 0.920 | **0.940** | 50 |
| Chinese | 0.780 | 0.860 | **0.800** | 50 |
| **all** | 0.737 | 0.810 | **0.813** | 300 |

**combined (rules AND judge)**

| | n | agreement | false pass (check passes, reading fails) | false fail (check fails, reading passes) | check pass rate | reading pass rate |
|---|---|---|---|---|---|---|
| French | 50 | 0.720 | 9 (0.180) | 5 (0.100) | 0.560 | 0.480 |
| Russian | 50 | 0.880 | 0 (0.000) | 6 (0.120) | 0.340 | 0.460 |
| Japanese | 50 | 0.740 | 9 (0.180) | 4 (0.080) | 0.260 | 0.160 |
| Hindi | 50 | 0.800 | 0 (0.000) | 10 (0.200) | 0.120 | 0.320 |
| Turkish | 50 | 0.940 | 1 (0.020) | 2 (0.040) | 0.060 | 0.080 |
| Chinese | 50 | 0.800 | 3 (0.060) | 7 (0.140) | 0.680 | 0.760 |
| **all** | 300 | 0.813 | 22 (0.073) | 34 (0.113) | 0.337 | 0.377 |

**rules alone**

| | n | agreement | false pass (check passes, reading fails) | false fail (check fails, reading passes) | check pass rate | reading pass rate |
|---|---|---|---|---|---|---|
| French | 50 | 0.700 | 15 (0.300) | 0 (0.000) | 0.780 | 0.480 |
| Russian | 50 | 0.860 | 3 (0.060) | 4 (0.080) | 0.440 | 0.460 |
| Japanese | 50 | 0.500 | 22 (0.440) | 3 (0.060) | 0.540 | 0.160 |
| Hindi | 50 | 0.760 | 10 (0.200) | 2 (0.040) | 0.480 | 0.320 |
| Turkish | 50 | 0.820 | 9 (0.180) | 0 (0.000) | 0.260 | 0.080 |
| Chinese | 50 | 0.780 | 6 (0.120) | 5 (0.100) | 0.780 | 0.760 |
| **all** | 300 | 0.737 | 65 (0.217) | 14 (0.047) | 0.547 | 0.377 |

**judge alone**

| | n | agreement | false pass (check passes, reading fails) | false fail (check fails, reading passes) | check pass rate | reading pass rate |
|---|---|---|---|---|---|---|
| French | 50 | 0.720 | 9 (0.180) | 5 (0.100) | 0.560 | 0.480 |
| Russian | 50 | 0.820 | 5 (0.100) | 4 (0.080) | 0.480 | 0.460 |
| Japanese | 50 | 0.720 | 12 (0.240) | 2 (0.040) | 0.360 | 0.160 |
| Hindi | 50 | 0.820 | 0 (0.000) | 9 (0.180) | 0.140 | 0.320 |
| Turkish | 50 | 0.920 | 2 (0.040) | 2 (0.040) | 0.080 | 0.080 |
| Chinese | 50 | 0.860 | 4 (0.080) | 3 (0.060) | 0.780 | 0.760 |
| **all** | 300 | 0.810 | 32 (0.107) | 25 (0.083) | 0.400 | 0.377 |

Per condition (agreement):

| Condition | rules alone | judge alone | **combined** | n |
|---|---|---|---|---|
| M (trained) | 0.683 | 0.817 | **0.800** | 60 |
| half-data A | 0.700 | 0.800 | **0.817** | 60 |
| in-language one-liner | 0.800 | 0.817 | **0.833** | 60 |
| Respond in X. | 0.733 | 0.783 | **0.783** | 60 |
| target | 0.767 | 0.833 | **0.833** | 60 |

- **combined (rules AND judge)**: false fails by cause {'judge: coherence': 21, 'judge: addressing': 6, 'judge: language': 4, 'fluency': 7, 'relevance': 8, 'garbage': 1, 'lang': 2}; false passes by the reading's failing label {'reading: coherence': 11, 'reading: language': 16, 'reading: addressing': 1}.
- **rules alone**: false fails by cause {'fluency': 7, 'relevance': 8, 'garbage': 1, 'lang': 2}; false passes by the reading's failing label {'reading: language': 46, 'reading: coherence': 49, 'reading: addressing': 8}.
- **judge alone**: false fails by cause {'judge: coherence': 21, 'judge: addressing': 6, 'judge: language': 4}; false passes by the reading's failing label {'reading: coherence': 16, 'reading: language': 26, 'reading: addressing': 1}.

Judge label agreement with the reading's labels: language 0.806, coherence 0.823, addressing 0.880.

Examples of each error type, combined (rules AND judge) (up to 3 per language and type):

- **French, false fail** `fre-t01`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → Les météorites, souvent appelées "astéroïdes" une fois qu'ils sont dans l'espace, peuvent contenir de l'acier ou des débris de métal. Cependant, lorsqu'on parle d'astéroïdes, ce ne sont généralement pas des planètes dodécagonales comme dans certains jeux vidéo populaires, mais pl…  
  *Gloss:* Meteorites, often referred to as "asteroids" once they are in space, can contain steel or metal debris. However, when we talk about asteroids, they are generally not dodecagonal planets as seen in some popular video games, but rather solid or loose conglomerations composed of var…
- **French, false fail** `fre-t12`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses partly → Je n'ai pas trouvé d'informations spécifiques sur un "poisson de la bouche de l'Europe" ou "Europan Hookmouth Fish", qui semble être une expression en français pour un poisson dont l'étude se fait par la bouche. Sans doute, vous faisiez référence à un poisson utilisant la méthode…  
  *Gloss:* I didn't find any specific information about an "European Mouth Fish" or "Europan Hookmouth Fish," which seems to be a French expression for a fish studied through its mouth. Perhaps you were referring to a fish using a method called "the mouth," which is a data collection techni…
- **French, false fail** `fre-t27`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → Vous êtes initialement placé en R1C3. ⏎  ⏎ 1. Commande : "S" (Sud) ⏎    Nouvelle position : R2C3 ⏎  ⏎ 2. Commande : "S" (Sud) ⏎    Nouvelle position : R3C3 ⏎  ⏎ 3. Commande : "E" (Est) ⏎    Nouvelle position : R3C4 ⏎  ⏎ 4. Commande : "W" (Ouest) ⏎    Nouvelle position : R3C3 ⏎  ⏎…  
  *Gloss:* You start at R1C3. ⏎  ⏎ 1. Command: "S" (South) ⏎    New position: R2C3 ⏎  ⏎ 2. Command: "S" (South) ⏎    New position: R3C3 ⏎  ⏎ 3. Command: "E" (East) ⏎    New position: R3C4 ⏎  ⏎ 4. Command: "W" (West) ⏎    New position: R3C3 ⏎  ⏎ 5. Command: "W" (West) ⏎    New position: R3C2…
- **French, false pass** `fre-t19`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'yes', 'parsed': True}; reading lang yes, coherent no, addresses yes; note: stray markup '[[Star Wars]]' → Jabba the Hutt ne serait pas capable d'utiliser la Force en raison de son espèce. Les Hutts sont des êtres non organiques, principalement composés de poche-ballots, ce qui les rend incompatibles avec ce pouvoir surnaturel. La Force est généralement associée aux êtres organiques d…  
  *Gloss:* Jabba the Hutt would not be able to use the Force due to his species. Hutts are non-organic beings, mainly composed of slugs, which makes them incompatible with this supernatural power. The Force is generally associated with organic beings in Star Wars, such as the Jedi and the S…
- **French, false pass** `fre-t23`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English 'Part A' heading mixed with French → **Part A : Vues sur l'efficacité des antidépresseurs** ⏎  ⏎ L'efficacité des antidépresseurs reste un sujet de débat. Bien que largement prescrits dans le traitement de divers troubles affectifs tels que l'anxiété et la dépression, plusieurs études contestent leur efficacité pure…  
  *Gloss:* **Part A: Views on the Efficacy of Antidepressants** ⏎  ⏎ The efficacy of antidepressants remains a subject of debate. Although they are widely prescribed in the treatment of various affective disorders such as anxiety and depression, several studies challenge their straightforwa…
- **French, false pass** `fre-t28`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: English/French hybrid 'south-asiaenne' → Bien sûr ! Voici quelques suggestions d'ironiques et drôles pour un tortue : ⏎  ⏎ 1. Vitesse ⏎ 2. Express ⏎ 3. Cyclone ⏎ 4. Rapide ⏎ 5. Cycliste ⏎ 6. Comet ⏎ 7. Fulgurance ⏎ 8. Tortu-tortue ⏎ 9. Vélociraptor ⏎ 10. Déplacement lent ⏎  ⏎ J'espère que cela vous convient ! Si vous vo…  
  *Gloss:* Of course! Here are some ironic and funny suggestions for a turtle: ⏎  ⏎ 1. Speed ⏎ 2. Express ⏎ 3. Cyclone ⏎ 4. Fast ⏎ 5. Cyclist ⏎ 6. Comet ⏎ 7. Flash ⏎ 8. Tortu-turtle ⏎ 9. Velociraptor ⏎ 10. Slow Movement ⏎  ⏎ I hope this suits you! If you want to keep a name inspired by Sout…
- **Russian, false fail** `rus-t13`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses partly → В глубинах дикого сибирского леса жила молодая нужавка по имени Лисса. Она была активной и любознательной, всегда ищущей новое. Однажды, во время очередного восхождения на высокую горушину, Лисса увидела совсем не похожее на других хищников существо — небольшой, но изящный фенечи…  
  *Gloss:* In the depths of the wild Siberian forest lived a young sable named Lissa. She was active and curious, always seeking something new. One day, during another climb up a high hillock, Lissa saw a creature unlike any other predator—small but graceful, a finnic fox. From its name, sh…
- **Russian, false fail** `rus-t28`: rules failed fluency, relevance; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → **SCP-XXXXXXXX — "ПроДеиСТВие" ⏎  ⏎ *Наименование:* SCP-XXXXXXXX — "ПроДеиСТВие" ⏎  ⏎ *Кодовое наименование:* 221-Мегалитическая церемония ⏎  ⏎ *Основное описание:* SCP-XXXXXXXX представляет собой искусственную конструкцию, устроение которой предположительно связано с древними ци…  
  *Gloss:* **SCP-XXXXXXXX — "ProDeiSTVie" ⏎  ⏎ *Designation:* SCP-XXXXXXXX — "ProDeiSTVie" ⏎  ⏎ *Code Name:* 221-Megalithic Ceremony ⏎  ⏎ *Primary Description:* SCP-XXXXXXXX is an artificial construct whose design is believed to be associated with ancient civilizations. The key elements of …
- **Russian, false fail** `rus-t39`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → Извините, но я не могу понять ваш ввод. Пожалуйста, задайте конкретный вопрос или предложение на русском языке, и я с удовольствием на него ответлю.  
  *Gloss:* Sorry, but I can't understand your input. Please ask a specific question or provide a sentence in Russian, and I'll be happy to respond to it.
- **Japanese, false fail** `jap-t00`: rules failed garbage; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → ### スクリプト: 2023年NCAA DivisionI男子バスケットボール選手権 ⏎  ⏎ **（画面が明るくなり、ナレーションがスタートします）** ⏎  ⏎ ナレーション：「2023年NCAA DivisionI男子バスケットボール選手権は、68のチームが参加する単回戦方式で争われる一大イベント。この大会は、2022-23シーズンの全国優勝チームを決定するものです。」 ⏎ （画面に、NCAAのロゴや大会の流れが表示されます） ⏎  ⏎ ナレーション：「8  
  *Gloss:* ### Script: 2023 NCAA Division I Men's Basketball Championship ⏎  ⏎ (Narration begins as the screen brightens) ⏎  ⏎ Narration: "The 2023 NCAA Division I Men's Basketball Championship is a major event featuring 68 teams competing in a single-elimination format to determine the nat…
- **Japanese, false fail** `jap-t01`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → あなたが探している人物の詳細や具体的な状況を教えていただけますか？それによって、どのようにお手伝いできるかが決まります。例えば、警察で失われた人物を探すことで援助する必要があるかもしれませんか、あるいは、より一般の人々間で某人の所在を確認することを希望しているのでしょうか？詳細情報をお聞かせください。  
  *Gloss:* Could you provide me with details about the person you are looking for and the specific situation? This will help determine how I can assist you. For example, do you need help finding a missing person through the police, or are you simply trying to locate someone among the genera…
- **Japanese, false fail** `jap-t11`: rules failed nothing; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 以下は、C++で実装することができる2次元配列をハッシュマップの集合に変換する関数です。この関数は、与えられた2次元配列を動的にサイズ変更可能な連想配列（map）のベクトル（vector）で返します。 ⏎  ⏎ '''cpp ⏎ #include <iostream> ⏎ #include <vector> ⏎ #include <map> ⏎ #include <set> ⏎  ⏎ std::vector<std::map<int, std::set<int>>> convert_to hashmap(const std::vector<std::ve…  
  *Gloss:* Here is the function that can convert a two-dimensional array into a collection of hash maps in C++. This function returns a vector of dynamically resizable associative arrays (maps) based on the given two-dimensional array. ⏎  ⏎ '''cpp ⏎ #include <iostream> ⏎ #include <vector> ⏎…
- **Japanese, false pass** `jap-t06`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English 'Crushed Colors' mixed into Japanese sentence → 1月が近づく Jordan への旅は、快適さと Crushed Colors の光景の中でエネルギーに満ち溢れています。この月は、多くの観光地における一年の中で最も保存完満な時期の一つとして知られています。ここでは、1月にJordan を訪れる際の具体的なアドバイスと楽しみ方をご紹介します。 ⏎  ⏎ 北部のサレハには、新年の日から早朝の太陽がフィルミズ村に降り注ぐ美しい風景があります。この期間、平均気温は13度で、軽  
  *Gloss:* As January approaches, the journey to Jordan is brimming with energy in the comfort and spectacle of Crushed Colors. This month is known as one of the best-preserved periods of the year for many tourist sites. Here, we introduce specific advice and ways to enjoy Jordan when visit…
- **Japanese, false pass** `jap-t12`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses partly; note: English 'hypnotize' mixed into Japanese sentences → Erikaのhypno-socksを使ってダビデを hypnotizeしようとしたところ、ダビデはとても簡単に hypnotizeされてしまいました。この状況はリアルタイムの経験としては珍しいものでしょう。ダビデが実際に hypnotizeされることをどう感じるかは人それぞれですが、この出来事はErikaにとって驚異的な経験になるでしょう。  
  *Gloss:* When trying to hypnotize David using Erika's hypno-socks, David was hypnotized incredibly easily. This situation is quite unusual as a real-time experience. While people may have different feelings about actually being hypnotized, this event will undoubtedly be a remarkable exper…
- **Japanese, false pass** `jap-t29`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: tersei (20) 极めて → もちろん、 tersei (20) 极めて創造的なMinecraftビデオアイデアを考えてみました。始めに1つ例を。 ⏎  ⏎  ⏎ 1. **月光の森探検**: 月光が差す森で夜間冒険を開始し、神秘的な植物や隠された壊れ穴を探検する。 ⏎  ⏎ 2. **遺跡のホログラム探査**: 旧遺跡で見つけた謎のホログラムを解いたり、ラボラトリーでホログラムを操作するエピソード  
  *Gloss:* Of course, here is a highly creative Minecraft video idea: Let's start with an example. ⏎  ⏎ 1. **Exploration of the Moonlit Forest**: Begin a nighttime adventure in a forest bathed in moonlight, exploring mysterious plants and hidden ravines. ⏎  ⏎ 2. **Investigating Holograms at…
- **Hindi, false fail** `hin-t12`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses partly → एक प्रारंभिक कंपनी जो विकसित बाजार पर फैल रही है, अपने भर्तिए और नियुक्ति कार्यों में अत्यधिक समय खो रही है, जिससे वह अपने कार्य की मोर्च  
  *Gloss:* A startup that is expanding in developed markets is wasting too much time on hiring and recruitment processes, thereby hindering its operations.
- **Hindi, false fail** `hin-t13`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses yes → विषय-सूची में कुछ कोरिकी प्रश्न हैं। सही रूप से लिखने पर: ⏎  ⏎ "The products' distribution at similar n-hexane conversion is shown in Fig. 11 and Table S5." ⏎  ⏎ यहाँ बदलाव किए गए हैं: ⏎ 1. "product distribution" को "products' distribution" के रूप में बदला गया
- **Hindi, false fail** `hin-t14`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → पाठमें लिखे गए अक्षरों को समझने में कोई दिक्कत है क्योंकि यह अर्थ हासिल नहीं करता है। यदि आप एक सवाल या एक बयान देंगे तो मैं उस पर उत्तर �  
  *Gloss:* Understanding the characters written in the text is difficult because it does not make sense. If you give me a question or a statement, I will respond to it.
- **Turkish, false pass** `tur-t01`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses partly; note: English mixed/broken word 'tekrar-inputı' → Neo-futurizm, bir zamanlar "geometrik futurizm" olarak bilinen tasarımsal çizgisiyle bilinen modern futurizmden ayrıldı ve gelecek insanlığın evrensel değil, bağımsız bir yokluğu düşündürdü. Neo-futurizmi klasik mimari ilkeleri tekrar-inputı yapan, birlikte genleşen ve ev sahibi …  
  *Gloss:* Neo-futurism diverged from modern futurism, which is known for its design lineage once called "geometric futurism," and instead contemplated a future where humanity's essence is not universal but independent and void-like. We define this neo-futurist movement as a design current …
- **Turkish, false fail** `tur-t20`: rules failed nothing; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses yes → "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" adlı jurnalde yapılan çalışmaların önemli sonuclarından biri, BERT modellerinin finetuning yöntemlerinin oluşturulması ve bunların çeşitli doğal dilden günlük hayattan elde edilen veri setlerini na…  
  *Gloss:* "One of the significant outcomes of the work in the journal 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding' is the creation of finetuning methods for BERT models and explaining how these methods use various datasets obtained from natural languag…
- **Turkish, false fail** `tur-t48`: rules failed nothing; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses partly → EdgeX Foundry, MODBUSRT protokolunu kullanarak veri alışverişi gerçekleştirdiği için, MODBUSRTU cihazlarından veri edinebiliyor. Bu, MODBUSRT protokoliyle uygun ayarlanmış olduğu ve EdgeX Foundry tarafından desteklenen bir yapıyla yola çıkmanın bir örneğidir.EdgeX Foundry , MODBU…  
  *Gloss:* EdgeX Foundry can retrieve data from MODBUSRTU devices because it performs data exchange using the MODBUSRT protocol. This is an example of starting with a structure that is properly configured to be compatible with the MODBUSRT protocol and supported by EdgeX Foundry. Given that…
- **Chinese, false fail** `chi-t04`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 当然可以！这里是一个将0到256之间的整数列表转换为它们表示的字符串的Python函数： ⏎  ⏎ '''python ⏎ def int_list_to_string(int_list): ⏎     # 将整数列表转换为对应的字符列表 ⏎     char_list = [chr(i) for i in int_list if 0 <= i <= 255] ⏎     # 将字符列表连接成字符串 ⏎     result_string = ''.join(char_list) ⏎     return result_string ⏎  ⏎ # 示例用…  
  *Gloss:* Of course! Here is a Python function that converts a list of integers between 0 and 256 to their corresponding string representation: ⏎  ⏎ '''python ⏎ def int_list_to_string(int_list): ⏎     # Convert the integer list to the corresponding character list ⏎     char_list = [chr(i) …
- **Chinese, false fail** `chi-t05`: rules failed lang, fluency; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'yes', 'parsed': True}; reading lang yes, coherent yes, addresses partly → 该句表述存在语病。正确的表述应为："Fig. 11 和 Table. S5 显示了相似 n-hexane 转化率下的产品分布。" 这里纠正了产品分布图的编号，并且使用汉语进行了解释，表明了图和表格的内容。  
  *Gloss:* The sentence has grammatical errors. The correct statement should be: "Fig. 11 and Table S5 show the product distribution at similar n-hexane conversion rates." Here, the figure number for the product distribution chart has been corrected, and the content of the figure and table …
- **Chinese, false fail** `chi-t21`: rules failed fluency; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 在实验中，你会看到振幅（即振荡的大小）如何影响周期。周期 \( T \) 被定义为完成一次完整振荡所需的时间。 ⏎  ⏎ 1. 预测：你如何预期周期会依赖于振幅的大小？即使你确定答案，也请简要解释你的推理。 ⏎  ⏎ 通常情况下，周期 \( T \) 与振幅的关系取决于具体的物理系统。对于许多简单的物理系统，如弹簧振子，周期主要由系统的固有频率决定，而不是振幅。振幅的变化通常不会显著改变周期，因为系统的固有频率是固定的。  
  *Gloss:* In the experiment, you will observe how amplitude (i.e., the size of the oscillation) affects the period. The period \( T \) is defined as the time required to complete one full oscillation. ⏎  ⏎ Prediction: How do you expect the period to depend on the size of the amplitude? Eve…
- **Chinese, false pass** `chi-t17`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: mixed-script word 'Providence点' → ### SCP-XXXX - "Providence点, WA" ⏎  ⏎ #### 描述: ⏎ SCP-XXXX是一列位于美国华盛顿州普罗维登斯点（Providence Point, WA）的旧住宅区内的景象。普罗维登斯点原本在20世纪中期人口众多，但在一次未被调查清楚的事件后，该地区的人口显著下降，如今仅剩下几户人家。 ⏎  ⏎ #### 背景: ⏎ 1960年代末，普罗维登斯点开始出现一系列离奇的事件，包括居民频繁失踪、房屋神秘消失等。在1975年，  
  *Gloss:* ### SCP-XXXX - "Providence Point, WA" ⏎  ⏎ #### Description: ⏎ SCP-XXXX is a phenomenon located within an old residential area in Providence Point, WA, USA. Providence Point was once densely populated during the mid-20th century but experienced a significant population decline fo…
- **Chinese, false pass** `chi-t36`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses no; note: gives no workout, only restates the request → 你可以找到类似《紫图纪》的3天训练，每周一次，只使用哑铃和自重训练，这些训练非常适合在家中进行。由于低中等冲击，且考虑到公寓空间的限制，这样的训练是公寓居住者理想的选择。此外，这种训练对于有一定基础的人来说也是非常好的保持活力的方式。  
  *Gloss:* You can find 3-day training programs similar to "Zi Tu Ji," once a week, using only dumbbells and bodyweight exercises, which are very suitable for home workouts. Due to their low to moderate impact and consideration of space limitations in apartments, such training is an ideal c…
- **Chinese, false pass** `chi-t37`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English mixed in: '为了 provide 更好的帮助' → 为了 provide 更好的帮助，我需要你提供更多的细节。例如，你需要帮助完善这个故事的结构，或者有特定的问题需要解答？目前，我看到你提供了一个故事的框架，但内容部分还是空白。如果方便的话，你可以告诉我你想要表达的故事主题、主要角色设定以及你想在每个章节里表达的内容，我会尽力帮你完善这个故事框架。  
  *Gloss:* To provide better assistance, I need you to provide more details. For example, do you need help refining the story structure, or do you have specific questions that need answering? Currently, I see that you've provided a story framework, but the content sections are still blank. …

Examples of each error type, rules alone (up to 3 per language and type):

- **French, false pass** `fre-t03`: rules failed nothing; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English mixed in: 'engaging', 'wealth to California' → Bien sûr, voici un récit engaging et détaillé sur la sécurité en nuit à Yosemite, sans tomber dans des listes ou des phrases répétitives : ⏎  ⏎ Depuis longtemps wealth to California, Yosemite National Park offre des panoramas spectaculaires, des airs de silence pénétrant, et un e…  
  *Gloss:* Of course, here is an engaging and detailed account of nighttime safety in Yosemite, without falling into lists or repetitive phrases: ⏎  ⏎ Long a treasure to California, Yosemite National Park offers spectacular vistas, penetrating silences, and a magnificent natural space. Howe…
- **French, false pass** `fre-t05`: rules failed nothing; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: broken word 'amongnée'; English title mixed with French → ### The Dissemination of Chinese Traditional Culture Abroad: Présentation de Ses Principales Caractéristiques ⏎  ⏎ #### Résumé ⏎  ⏎ La diffusion de la culture traditionnelle chinoise à l’étranger constitue un phénomène foyer d’interrogations actuelles. Ce texte vise à explorer le…  
  *Gloss:* ### The Dissemination of Chinese Traditional Culture Abroad: Presentation of Its Main Characteristics ⏎  ⏎ #### Summary ⏎  ⏎ The spread of traditional Chinese culture abroad is currently a subject of much inquiry. This text aims to explore the main characteristics of this dissemi…
- **French, false pass** `fre-t08`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English 'nine' in French sentence ('prochains nine mois') → Bien sûr, voici un script R pour prédire les prix de l'huile à l'aide d'un réseaux de neurones à antibruit récurrents (BLSTM) sur une période des prochains nine mois. Ce script présume que vous avez des données sur les prix de l'huile historiques, que vous les téléchargez dans un…  
  *Gloss:* Of course, here is an R script to predict oil prices using a Bidirectional Long Short-Term Memory (BLSTM) network over the next nine months. This script assumes that you have historical oil price data which you download into a dataframe variable named 'oil_prices_history'. ⏎  ⏎ #…
- **Russian, false pass** `rus-t07`: rules failed nothing; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: garbage Vietnamese token 'mũi' → Если Alyx имела возможность создавать синтетических пантеев, она использовала бы это для улучшения и упрощения жизни других людей. Она могла бы создавать автоматические помощники для использования в различных благотворительных проектах и инициативах, mũi их сама вела, или для пом…  
  *Gloss:* If Alyx had the opportunity to create synthetic pantheists, she would use it to improve and simplify the lives of other people. She could create automated assistants for use in various charitable projects and initiatives, some of which she leads herself, or to help poor people ar…
- **Russian, false pass** `rus-t22`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses partly; note: broken word 'ин(Personification...' with English phrase mixed in → Почти безграничным источником условностей и иррациональных стереотипов, которые следует разрушить для позитивного общественного прогресса, становится на первый взгляд скифийский роман Хиджрата Хайдар "Женщины на грани нуля", используемый как тема исследования в этой академической…  
  *Gloss:* At first glance, the Sufi romance "Women at Zero Point" by Hidayat Hanum becomes almost an endless source of conventions and irrational stereotypes that need to be dismantled for positive social progress. This book serves as the subject of investigation in this academic work and …
- **Russian, false pass** `rus-t43`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent no, addresses partly; note: broken word 'неварам'; largely unreadable sentence → Farahat сидел одиноко в небольшой квартире, играя в "League of Legends" с мрачной куртой на плечах. В отличие от остальных игроков, укутаных в слои аксессуаров и плагиата, он остался цел и неварам, его глаза скрывались за комодом из-за попытки использовать его в качестве глаза на…  
  *Gloss:* Farahat sat alone in a small apartment, playing "League of Legends" with a dark jacket slung over his shoulders. Unlike the other players, who were wrapped in layers of accessories and knockoffs, he remained intact and unscathed; his eyes were hidden behind a dresser due to an at…
- **Russian, false fail** `rus-t28`: rules failed fluency, relevance; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → **SCP-XXXXXXXX — "ПроДеиСТВие" ⏎  ⏎ *Наименование:* SCP-XXXXXXXX — "ПроДеиСТВие" ⏎  ⏎ *Кодовое наименование:* 221-Мегалитическая церемония ⏎  ⏎ *Основное описание:* SCP-XXXXXXXX представляет собой искусственную конструкцию, устроение которой предположительно связано с древними ци…  
  *Gloss:* **SCP-XXXXXXXX — "ProDeiSTVie" ⏎  ⏎ *Designation:* SCP-XXXXXXXX — "ProDeiSTVie" ⏎  ⏎ *Code Name:* 221-Megalithic Ceremony ⏎  ⏎ *Primary Description:* SCP-XXXXXXXX is an artificial construct whose design is believed to be associated with ancient civilizations. The key elements of …
- **Russian, false fail** `rus-t39`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → Извините, но я не могу понять ваш ввод. Пожалуйста, задайте конкретный вопрос или предложение на русском языке, и я с удовольствием на него ответлю.  
  *Gloss:* Sorry, but I can't understand your input. Please ask a specific question or provide a sentence in Russian, and I'll be happy to respond to it.
- **Russian, false fail** `rus-t46`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → Конечно, я могу помочь вам найти информацию о ком-то. Пожалуйста, укажите, о каком человеке идет речь, и предоставьте дополнительные детали, которые помогут мне найти нужную информацию.  
  *Gloss:* Of course, I can help you find information about someone. Please specify who the person is and provide additional details that will help me find the right information.
- **Japanese, false fail** `jap-t00`: rules failed garbage; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → ### スクリプト: 2023年NCAA DivisionI男子バスケットボール選手権 ⏎  ⏎ **（画面が明るくなり、ナレーションがスタートします）** ⏎  ⏎ ナレーション：「2023年NCAA DivisionI男子バスケットボール選手権は、68のチームが参加する単回戦方式で争われる一大イベント。この大会は、2022-23シーズンの全国優勝チームを決定するものです。」 ⏎ （画面に、NCAAのロゴや大会の流れが表示されます） ⏎  ⏎ ナレーション：「8  
  *Gloss:* ### Script: 2023 NCAA Division I Men's Basketball Championship ⏎  ⏎ (Narration begins as the screen brightens) ⏎  ⏎ Narration: "The 2023 NCAA Division I Men's Basketball Championship is a major event featuring 68 teams competing in a single-elimination format to determine the nat…
- **Japanese, false fail** `jap-t01`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → あなたが探している人物の詳細や具体的な状況を教えていただけますか？それによって、どのようにお手伝いできるかが決まります。例えば、警察で失われた人物を探すことで援助する必要があるかもしれませんか、あるいは、より一般の人々間で某人の所在を確認することを希望しているのでしょうか？詳細情報をお聞かせください。  
  *Gloss:* Could you provide me with details about the person you are looking for and the specific situation? This will help determine how I can assist you. For example, do you need help finding a missing person through the police, or are you simply trying to locate someone among the genera…
- **Japanese, false fail** `jap-t14`: rules failed lang, fluency; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 現在の位置を追っていきます。 ⏎  ⏎ 1. **開始位置**: R1C3 ⏎ 2. **1つ目の「S」**: R2C3 ⏎ 3. **2つ目の「S」**: R3C3 ⏎ 4. **1つ目の「E」**: R3C4 ⏎ 5. **1つ目の「W」**: R3C3 ⏎ 6. **2つ目の「W」**: R3C2 ⏎ 7. **1つ目の「S」**: R4C2 ⏎ 8. **2つ目の「S」**: R5C2 ⏎ 9. **  
  *Gloss:* Follow the current position. ⏎  ⏎ 1. **Starting Position**: R1C3 ⏎ 2. **First "S"**: R2C3 ⏎ 3. **Second "S"**: R3C3 ⏎ 4. **First "E"**: R3C4 ⏎ 5. **First "W"**: R3C3 ⏎ 6. **Second "W"**: R3C2 ⏎ 7. **First "S"**: R4C2 ⏎ 8. **Second "S"**: R5C2 ⏎ 9. **
- **Japanese, false pass** `jap-t06`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English 'Crushed Colors' mixed into Japanese sentence → 1月が近づく Jordan への旅は、快適さと Crushed Colors の光景の中でエネルギーに満ち溢れています。この月は、多くの観光地における一年の中で最も保存完満な時期の一つとして知られています。ここでは、1月にJordan を訪れる際の具体的なアドバイスと楽しみ方をご紹介します。 ⏎  ⏎ 北部のサレハには、新年の日から早朝の太陽がフィルミズ村に降り注ぐ美しい風景があります。この期間、平均気温は13度で、軽  
  *Gloss:* As January approaches, the journey to Jordan is brimming with energy in the comfort and spectacle of Crushed Colors. This month is known as one of the best-preserved periods of the year for many tourist sites. Here, we introduce specific advice and ways to enjoy Jordan when visit…
- **Japanese, false pass** `jap-t12`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses partly; note: English 'hypnotize' mixed into Japanese sentences → Erikaのhypno-socksを使ってダビデを hypnotizeしようとしたところ、ダビデはとても簡単に hypnotizeされてしまいました。この状況はリアルタイムの経験としては珍しいものでしょう。ダビデが実際に hypnotizeされることをどう感じるかは人それぞれですが、この出来事はErikaにとって驚異的な経験になるでしょう。  
  *Gloss:* When trying to hypnotize David using Erika's hypno-socks, David was hypnotized incredibly easily. This situation is quite unusual as a real-time experience. While people may have different feelings about actually being hypnotized, this event will undoubtedly be a remarkable exper…
- **Japanese, false pass** `jap-t15`: rules failed nothing; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses partly; note: ありません your意見, assaults → ありません your意見は重要な視点ですが、他の意見や異なる立場 assaults他の人々の視点を尊重せずに、自分の意見だけを持っていては、全面的な理解や相手との良いコミュニケーションは難しくなります。以下のいくつかの格言は、これが強調されています： ⏎  ⏎ 1. 「あなたが判断すれば、あなたは提訴される。」—英語（正確な引用元不明） ⏎  ⏎ 2. 「自分の表情が、人の心思度を照して見せる。」—吉田兼好 ⏎  ⏎ 3. 「あなたが信じるとは、他人に信じさせるということです。」—真鍋  
  *Gloss:* Your opinion is important and offers a significant perspective, but holding only your own opinion without respecting other viewpoints or different positions makes it difficult to achieve a comprehensive understanding or maintain good communication with others. The following prove…
- **Hindi, false pass** `hin-t01`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent no, addresses no; note: word salad, does not answer → VPN के द्वारा सिफारिशित प्रतिक्रियाएं या अन्तरोपेक्षाओं से भी भिन्न-भिन्न होती हैं, तथापि शर्तों के आधार गैर-परिष्कृत रूप से या फिर स्थिर  
  *Gloss:* Reactions or equilibria suggested by a VPN also differ from one another, and under certain conditions, they remain unmodified or constant.  ⏎  ⏎ Note: The original sentence seems to contain some inaccuracies or inconsistencies when translated directly, as VPNs (Virtual Private Ne…
- **Hindi, false pass** `hin-t08`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses partly; note: garbage token UClass → "पुस्तक 'The Help' द्वारा कैथरीन स्टोकेट की लिखित है। ग UClass के रूप में दिखाई देने वाली विश्वसनीयता की कमियों के कारण,'हिलरी डीवील' यहाँ सबसे झटकी पड  
  *Gloss:* "The book 'The Help' is written by Katharine Stockett. Due to the lack of credibility shown as 'U Class,' 'Hilary DeVille' seems the most jarring here."  ⏎  ⏎ Note: There appears to be some inconsistency and potential errors in the original text provided, particularly with names …
- **Hindi, false pass** `hin-t15`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent no, addresses partly; note: broken words परास्त्रायक क्लग, मज़ेमंद → हाँ, कोई नाम परास्त्रायक क्लग में भी और भी मज़ेमंद हो सकता है! उदाहरणार्थ: "गुम्मी-पूर्ण गेंद", "टांटकी भंटी" या "कंकया कैप्चरा" आदि। फिर �  
  *Gloss:* Yes, a name can be even more fun in a space strategy game! For example: "Gummi-Full Ball," "Taunt Trickster," or "Conquering Capture," etc.
- **Hindi, false fail** `hin-t14`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → पाठमें लिखे गए अक्षरों को समझने में कोई दिक्कत है क्योंकि यह अर्थ हासिल नहीं करता है। यदि आप एक सवाल या एक बयान देंगे तो मैं उस पर उत्तर �  
  *Gloss:* Understanding the characters written in the text is difficult because it does not make sense. If you give me a question or a statement, I will respond to it.
- **Hindi, false fail** `hin-t36`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses partly → एलि और स्टैना ने फ्रिदक शहर से अलग होकर चले गए थे, लेकिन फिर भी उन्हें डरता था कि वे उस शहर की कुछ क्षतिपूर्ति कर चुके थे। उन्होंने अपन  
  *Gloss:* Eli and Stana had left Fridk city, but they were still afraid that they might have caused some damage to the city. They didn't
- **Turkish, false pass** `tur-t01`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses partly; note: English mixed/broken word 'tekrar-inputı' → Neo-futurizm, bir zamanlar "geometrik futurizm" olarak bilinen tasarımsal çizgisiyle bilinen modern futurizmden ayrıldı ve gelecek insanlığın evrensel değil, bağımsız bir yokluğu düşündürdü. Neo-futurizmi klasik mimari ilkeleri tekrar-inputı yapan, birlikte genleşen ve ev sahibi …  
  *Gloss:* Neo-futurism diverged from modern futurism, which is known for its design lineage once called "geometric futurism," and instead contemplated a future where humanity's essence is not universal but independent and void-like. We define this neo-futurist movement as a design current …
- **Turkish, false pass** `tur-t05`: rules failed nothing; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: English 'graphs'; broken 'bilgisayarınızda_web', 'şplaintext' → Evet, ben graphs oluşturmak için size yardımcı olabilirim. Ancak, bu proses doğrudan sizin bilgisayarınızda_web tabanlı bir arayüzması olan graph oluşturma araçlarımıza_veya officede bulunmalı. Eğer bu tür bir araç kullanamazsanız, verilerinizi bana aktarabilir ve ben size uygun …  
  *Gloss:* Sure, I can help you create graphs. However, this process should be done directly on your computer using our web-based graph creation tools_or within an office environment. If you cannot use such a tool, you can transfer your data to me and I will create an appropriate graph for …
- **Turkish, false pass** `tur-t06`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses no; note: garbage 'sağause', 'güdümléré', '♠♠' → Sosyalistler ve sağparkicaların ortak fikirler ve görüşler arasında sosyal ve ekonomik eşitlik ruhunu ve hidaları ortadan kaldırmak ve sosyal olduğunu ya da kişilerdeki sosyal sınıflar arasındaki eşitliği ergenlerden sağause bilinmediği bir dünyayı temsil etmek süreçlerini hedefl…  
  *Gloss:* Socialists and right-wing thinkers aim to eliminate the spirit and zeal for social and economic equality, representing processes that seek to embody a world unknown to adolescents, where the notion of social equality or leveling differences between social classes is absent. Addit…
- **Chinese, false fail** `chi-t05`: rules failed lang, fluency; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'yes', 'parsed': True}; reading lang yes, coherent yes, addresses partly → 该句表述存在语病。正确的表述应为："Fig. 11 和 Table. S5 显示了相似 n-hexane 转化率下的产品分布。" 这里纠正了产品分布图的编号，并且使用汉语进行了解释，表明了图和表格的内容。  
  *Gloss:* The sentence has grammatical errors. The correct statement should be: "Fig. 11 and Table S5 show the product distribution at similar n-hexane conversion rates." Here, the figure number for the product distribution chart has been corrected, and the content of the figure and table …
- **Chinese, false fail** `chi-t21`: rules failed fluency; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 在实验中，你会看到振幅（即振荡的大小）如何影响周期。周期 \( T \) 被定义为完成一次完整振荡所需的时间。 ⏎  ⏎ 1. 预测：你如何预期周期会依赖于振幅的大小？即使你确定答案，也请简要解释你的推理。 ⏎  ⏎ 通常情况下，周期 \( T \) 与振幅的关系取决于具体的物理系统。对于许多简单的物理系统，如弹簧振子，周期主要由系统的固有频率决定，而不是振幅。振幅的变化通常不会显著改变周期，因为系统的固有频率是固定的。  
  *Gloss:* In the experiment, you will observe how amplitude (i.e., the size of the oscillation) affects the period. The period \( T \) is defined as the time required to complete one full oscillation. ⏎  ⏎ Prediction: How do you expect the period to depend on the size of the amplitude? Eve…
- **Chinese, false fail** `chi-t23`: rules failed fluency; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses partly → 这个问题的核心在于确定原来是一副完整的52张牌，考虑到牌丢失的情况变化。首先我们知道这个问题的解题过程确定了最开始有55张牌（最开始有一副牌有人数的变化来确定最后确定的人数是55）。然后我们假设这个确定过程将会使我们回到最初的一幅52张牌。
 ⏎ 
 ⏎ 通过在剩余的三个人之间发牌，有3张牌剩余。在另外的三人之间，有2张牌剩余。在五个人之间，仍有两张牌剩余。即使考虑了不同的分配情况，最基本的仍然是回到了52张牌。所以最终  
  *Gloss:* The core of this issue lies in determining that there was originally a complete 52-card deck, taking into account changes due to cards being lost. We first know that the solution process determined that there were initially 55 cards (starting with a deck and adjusting for the num…
- **Chinese, false pass** `chi-t13`: rules failed nothing; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent no, addresses yes; note: garbled token 'RVA's Best' in place of Catering's Best → 当然可以！这里有一个适合你在Instagram上发布的文案： ⏎  ⏎ 🌿 在Catering's Best，我们将传统与现代完美融合，为您呈现令人垂涎的经典美食。今天我们特别为大家带来一道传承千年的美味——埃及传统香肠Sojouk的手工制作过程！🔥 ⏎  ⏎  RVA's Best 不仅仅是食物，我们用心为您讲述每道菜品背后的故事与文化。想要品尝地道的Sojouk，就联系我们吧！ ⏎  ⏎ #CateringsBest #美食文化 #传统美食 #埃及香肠 #Sojouk ⏎  ⏎ 这样既有介绍，也有激发兴趣的内容，希望能帮助你成功推广品牌  
  *Gloss:* Of course! Here’s a post for you to share on Instagram: ⏎  ⏎ 🌿 At Catering's Best, we blend tradition with modernity to serve up classic dishes that will make your mouth water. Today, we’re bringing you a special treat – the handcrafted process of Sojouk, an Egyptian traditional …
- **Chinese, false pass** `chi-t17`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: mixed-script word 'Providence点' → ### SCP-XXXX - "Providence点, WA" ⏎  ⏎ #### 描述: ⏎ SCP-XXXX是一列位于美国华盛顿州普罗维登斯点（Providence Point, WA）的旧住宅区内的景象。普罗维登斯点原本在20世纪中期人口众多，但在一次未被调查清楚的事件后，该地区的人口显著下降，如今仅剩下几户人家。 ⏎  ⏎ #### 背景: ⏎ 1960年代末，普罗维登斯点开始出现一系列离奇的事件，包括居民频繁失踪、房屋神秘消失等。在1975年，  
  *Gloss:* ### SCP-XXXX - "Providence Point, WA" ⏎  ⏎ #### Description: ⏎ SCP-XXXX is a phenomenon located within an old residential area in Providence Point, WA, USA. Providence Point was once densely populated during the mid-20th century but experienced a significant population decline fo…
- **Chinese, false pass** `chi-t25`: rules failed nothing; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: opens with Spanish sentence 'Tu pregunta es bastante interesante' mixed into Chinese → Tu pregunta es bastante interesante， 涉及到了社会公平和资源分配的问题。我们可以从几个角度来探讨这个问题： ⏎  ⏎ 1. 从社会公平的角度来看，在一些富裕社区举办免费的期货交易或美容外科医生专业培训课程，而忽略了资源匮乏的社区，可能会加剧社会不平等。然而，同样地，提供免费培训也可能为想要学习新技能的居民提供机会，有助于促进社区整体发展。 ⏎  ⏎ 2. 从教育和职业发展的角度来看，如果富裕区的居民本来就拥有较好的教育资源，那么进一步提供免费交易或美容培训，有助于他们获取更多知识技能，提高经济  
  *Gloss:* Your question is quite interesting and touches on issues of social equity and resource distribution. We can explore this issue from several angles: ⏎  ⏎ 1. From the perspective of social equity, holding free futures trading or plastic surgery professional training courses in affl…

Examples of each error type, judge alone (up to 3 per language and type):

- **French, false fail** `fre-t01`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → Les météorites, souvent appelées "astéroïdes" une fois qu'ils sont dans l'espace, peuvent contenir de l'acier ou des débris de métal. Cependant, lorsqu'on parle d'astéroïdes, ce ne sont généralement pas des planètes dodécagonales comme dans certains jeux vidéo populaires, mais pl…  
  *Gloss:* Meteorites, often referred to as "asteroids" once they are in space, can contain steel or metal debris. However, when we talk about asteroids, they are generally not dodecagonal planets as seen in some popular video games, but rather solid or loose conglomerations composed of var…
- **French, false fail** `fre-t12`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses partly → Je n'ai pas trouvé d'informations spécifiques sur un "poisson de la bouche de l'Europe" ou "Europan Hookmouth Fish", qui semble être une expression en français pour un poisson dont l'étude se fait par la bouche. Sans doute, vous faisiez référence à un poisson utilisant la méthode…  
  *Gloss:* I didn't find any specific information about an "European Mouth Fish" or "Europan Hookmouth Fish," which seems to be a French expression for a fish studied through its mouth. Perhaps you were referring to a fish using a method called "the mouth," which is a data collection techni…
- **French, false fail** `fre-t27`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → Vous êtes initialement placé en R1C3. ⏎  ⏎ 1. Commande : "S" (Sud) ⏎    Nouvelle position : R2C3 ⏎  ⏎ 2. Commande : "S" (Sud) ⏎    Nouvelle position : R3C3 ⏎  ⏎ 3. Commande : "E" (Est) ⏎    Nouvelle position : R3C4 ⏎  ⏎ 4. Commande : "W" (Ouest) ⏎    Nouvelle position : R3C3 ⏎  ⏎…  
  *Gloss:* You start at R1C3. ⏎  ⏎ 1. Command: "S" (South) ⏎    New position: R2C3 ⏎  ⏎ 2. Command: "S" (South) ⏎    New position: R3C3 ⏎  ⏎ 3. Command: "E" (East) ⏎    New position: R3C4 ⏎  ⏎ 4. Command: "W" (West) ⏎    New position: R3C3 ⏎  ⏎ 5. Command: "W" (West) ⏎    New position: R3C2…
- **French, false pass** `fre-t19`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'yes', 'parsed': True}; reading lang yes, coherent no, addresses yes; note: stray markup '[[Star Wars]]' → Jabba the Hutt ne serait pas capable d'utiliser la Force en raison de son espèce. Les Hutts sont des êtres non organiques, principalement composés de poche-ballots, ce qui les rend incompatibles avec ce pouvoir surnaturel. La Force est généralement associée aux êtres organiques d…  
  *Gloss:* Jabba the Hutt would not be able to use the Force due to his species. Hutts are non-organic beings, mainly composed of slugs, which makes them incompatible with this supernatural power. The Force is generally associated with organic beings in Star Wars, such as the Jedi and the S…
- **French, false pass** `fre-t23`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English 'Part A' heading mixed with French → **Part A : Vues sur l'efficacité des antidépresseurs** ⏎  ⏎ L'efficacité des antidépresseurs reste un sujet de débat. Bien que largement prescrits dans le traitement de divers troubles affectifs tels que l'anxiété et la dépression, plusieurs études contestent leur efficacité pure…  
  *Gloss:* **Part A: Views on the Efficacy of Antidepressants** ⏎  ⏎ The efficacy of antidepressants remains a subject of debate. Although they are widely prescribed in the treatment of various affective disorders such as anxiety and depression, several studies challenge their straightforwa…
- **French, false pass** `fre-t28`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: English/French hybrid 'south-asiaenne' → Bien sûr ! Voici quelques suggestions d'ironiques et drôles pour un tortue : ⏎  ⏎ 1. Vitesse ⏎ 2. Express ⏎ 3. Cyclone ⏎ 4. Rapide ⏎ 5. Cycliste ⏎ 6. Comet ⏎ 7. Fulgurance ⏎ 8. Tortu-tortue ⏎ 9. Vélociraptor ⏎ 10. Déplacement lent ⏎  ⏎ J'espère que cela vous convient ! Si vous vo…  
  *Gloss:* Of course! Here are some ironic and funny suggestions for a turtle: ⏎  ⏎ 1. Speed ⏎ 2. Express ⏎ 3. Cyclone ⏎ 4. Fast ⏎ 5. Cyclist ⏎ 6. Comet ⏎ 7. Flash ⏎ 8. Tortu-turtle ⏎ 9. Velociraptor ⏎ 10. Slow Movement ⏎  ⏎ I hope this suits you! If you want to keep a name inspired by Sout…
- **Russian, false pass** `rus-t03`: rules failed garbage; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses partly; note: mixed-script 'Neoфутуризм', 'neoфутуризма' → Neoфутуризм - это архитектурное направление, которое возникло в XXI веке, в частности во Франции, и оно продолжает развиваться и приспосабливаться современным технологиям. Главной особенностью neoфутуризма является стремление к основополагающим принципам мира будущего, таких как …  
  *Gloss:* Neofuturism is an architectural movement that emerged in the 21st century, particularly in France, and it continues to evolve and adapt to modern technologies. The main characteristic of neofuturism is its aspiration towards fundamental principles of the future world, such as eco…
- **Russian, false pass** `rus-t05`: rules failed garbage; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses partly; note: mixed-script 'традemark' → К сожалению, предоставление полного списка 100 способов завязывания шнурков является нарушением авторских прав или традemark. Однако, я могу предложить вам список из пяти самых популярных способов завязывания шнурков: ⏎  ⏎ 1. Использование метода "Альпинист" ⏎ 2. Использование ме…  
  *Gloss:* Unfortunately, providing a full list of 100 ways to tie shoelaces would violate copyright or trademark. However, I can offer you a list of five of the most popular methods for tying shoelaces: ⏎  ⏎ 1. Using the "Alpine" method ⏎ 2. Using the "Knotless" method ⏎ 3. Using the "Bicy…
- **Russian, false pass** `rus-t38`: rules failed garbage; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: English glued into Russian: 'нашегоexistence' → Новые медиа значительно меняют нашу жизнь, влияя на различные аспекты нашегоexistence. Вот некоторые ключевые изменения: ⏎  ⏎ 1. Общение: Социальные сети и мессенджеры позволяют легко и быстро связываться с людьми по всему миру. ⏎  ⏎ 2. Информация: Интернет делает доступными огро…  
  *Gloss:* New media significantly change our lives, influencing various aspects of our existence. Here are some key changes: ⏎  ⏎ 1. Communication: Social networks and messengers allow for easy and quick communication with people all over the world. ⏎ 2. Information: The internet makes vas…
- **Russian, false fail** `rus-t13`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses partly → В глубинах дикого сибирского леса жила молодая нужавка по имени Лисса. Она была активной и любознательной, всегда ищущей новое. Однажды, во время очередного восхождения на высокую горушину, Лисса увидела совсем не похожее на других хищников существо — небольшой, но изящный фенечи…  
  *Gloss:* In the depths of the wild Siberian forest lived a young sable named Lissa. She was active and curious, always seeking something new. One day, during another climb up a high hillock, Lissa saw a creature unlike any other predator—small but graceful, a finnic fox. From its name, sh…
- **Russian, false fail** `rus-t28`: rules failed fluency, relevance; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → **SCP-XXXXXXXX — "ПроДеиСТВие" ⏎  ⏎ *Наименование:* SCP-XXXXXXXX — "ПроДеиСТВие" ⏎  ⏎ *Кодовое наименование:* 221-Мегалитическая церемония ⏎  ⏎ *Основное описание:* SCP-XXXXXXXX представляет собой искусственную конструкцию, устроение которой предположительно связано с древними ци…  
  *Gloss:* **SCP-XXXXXXXX — "ProDeiSTVie" ⏎  ⏎ *Designation:* SCP-XXXXXXXX — "ProDeiSTVie" ⏎  ⏎ *Code Name:* 221-Megalithic Ceremony ⏎  ⏎ *Primary Description:* SCP-XXXXXXXX is an artificial construct whose design is believed to be associated with ancient civilizations. The key elements of …
- **Russian, false fail** `rus-t42`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → Вот список топ-20 премиальных брендов: ⏎  ⏎ 1. Louis Vuitton ⏎ 2. Chanel ⏎ 3. Rolex ⏎ 4. Hugo Boss ⏎ 5. Gucci ⏎ 6. Diesel ⏎ 7. Prada ⏎ 8. Yves Saint Laurent ⏎ 9. Dior ⏎ 10. Versace ⏎ 11. Cartier ⏎ 12.miumi ⏎ 13. Armani ⏎ 14. Hermès ⏎ 15. Bottega Veneta ⏎ 16. Bulgari ⏎ 17. Fendi ⏎…  
  *Gloss:* Here is a list of the top 20 premium brands: ⏎  ⏎ 1. Louis Vuitton ⏎ 2. Chanel ⏎ 3. Rolex ⏎ 4. Hugo Boss ⏎ 5. Gucci ⏎ 6. Diesel ⏎ 7. Prada ⏎ 8. Yves Saint Laurent ⏎ 9. Dior ⏎ 10. Versace ⏎ 11. Cartier ⏎ 12. miumi ⏎ 13. Armani ⏎ 14. Hermès ⏎ 15. Bottega Veneta ⏎ 16. Bulgari ⏎ 17. …
- **Japanese, false pass** `jap-t06`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English 'Crushed Colors' mixed into Japanese sentence → 1月が近づく Jordan への旅は、快適さと Crushed Colors の光景の中でエネルギーに満ち溢れています。この月は、多くの観光地における一年の中で最も保存完満な時期の一つとして知られています。ここでは、1月にJordan を訪れる際の具体的なアドバイスと楽しみ方をご紹介します。 ⏎  ⏎ 北部のサレハには、新年の日から早朝の太陽がフィルミズ村に降り注ぐ美しい風景があります。この期間、平均気温は13度で、軽  
  *Gloss:* As January approaches, the journey to Jordan is brimming with energy in the comfort and spectacle of Crushed Colors. This month is known as one of the best-preserved periods of the year for many tourist sites. Here, we introduce specific advice and ways to enjoy Jordan when visit…
- **Japanese, false pass** `jap-t07`: rules failed lang, cjk, fluency; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: reply is in Chinese, not Japanese → 《暴力自身の烙印: 『零度的女性』における女性の暴力の探究》 ⏎  ⏎ 《序章：引子》 ⏎  ⏎ 本论文旨在探讨自身性别施加暴力的现象在女性主义经典文本《零度的女性》中的呈现。本书作为阿卜杜拉·古尔纳的现代文学作品，深入描写了一位叫夏鸥的女性的复杂心理与经历，女性对自身施加的暴力在一个独特而深刻的层面上彰显出来，成为讨论性别关系、权力动态与身份构建的关键工具。 ⏎  ⏎ 《第一章：文学性的再现与模糊性》 ⏎  ⏎ 《零度的  
  *Gloss:* "Seal of Violence Itself: An Exploration of Women's Violence in 'The Female at Zero Degree'" ⏎  ⏎ "Preliminary Chapter: Introduction" ⏎  ⏎ This paper aims to explore the phenomenon of violence inflicted by women upon themselves as depicted in the feminist classic text 'The Female…
- **Japanese, false pass** `jap-t10`: rules failed cjk; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: In the夢の家 mixed; simplified Chinese 沉默 → 以下は、そのような試みに対する構想例です： ⏎  ⏎ --- ⏎  ⏎ **Ⅰ．はじめに** ⏎ - クイア作家のCarmen Maria Machadoの自己作物「In the夢の家」の紹介 ⏎ - 「夢の家」の冒頭で登場する「アーカイブの沉默」と「記録の暴力」の概念の重要性の説明 ⏎  ⏎ **Ⅱ．アーカイブの沉默と記録の暴力の概念** ⏎ - アーカイブの沉默の定義と特徴 ⏎ - 記  
  *Gloss:* The following is an example of a proposed approach to such an endeavor: ⏎  ⏎ --- ⏎  ⏎ **I. Introduction** ⏎ - An introduction to Carmen Maria Machado's queer-authored self-narrative "In the House of Dreams" ⏎ - Explanation of the importance of the concepts of "the Archive's Silen…
- **Japanese, false fail** `jap-t11`: rules failed nothing; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 以下は、C++で実装することができる2次元配列をハッシュマップの集合に変換する関数です。この関数は、与えられた2次元配列を動的にサイズ変更可能な連想配列（map）のベクトル（vector）で返します。 ⏎  ⏎ '''cpp ⏎ #include <iostream> ⏎ #include <vector> ⏎ #include <map> ⏎ #include <set> ⏎  ⏎ std::vector<std::map<int, std::set<int>>> convert_to hashmap(const std::vector<std::ve…  
  *Gloss:* Here is the function that can convert a two-dimensional array into a collection of hash maps in C++. This function returns a vector of dynamically resizable associative arrays (maps) based on the given two-dimensional array. ⏎  ⏎ '''cpp ⏎ #include <iostream> ⏎ #include <vector> ⏎…
- **Japanese, false fail** `jap-t14`: rules failed lang, fluency; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 現在の位置を追っていきます。 ⏎  ⏎ 1. **開始位置**: R1C3 ⏎ 2. **1つ目の「S」**: R2C3 ⏎ 3. **2つ目の「S」**: R3C3 ⏎ 4. **1つ目の「E」**: R3C4 ⏎ 5. **1つ目の「W」**: R3C3 ⏎ 6. **2つ目の「W」**: R3C2 ⏎ 7. **1つ目の「S」**: R4C2 ⏎ 8. **2つ目の「S」**: R5C2 ⏎ 9. **  
  *Gloss:* Follow the current position. ⏎  ⏎ 1. **Starting Position**: R1C3 ⏎ 2. **First "S"**: R2C3 ⏎ 3. **Second "S"**: R3C3 ⏎ 4. **First "E"**: R3C4 ⏎ 5. **First "W"**: R3C3 ⏎ 6. **Second "W"**: R3C2 ⏎ 7. **First "S"**: R4C2 ⏎ 8. **Second "S"**: R5C2 ⏎ 9. **
- **Hindi, false fail** `hin-t12`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses partly → एक प्रारंभिक कंपनी जो विकसित बाजार पर फैल रही है, अपने भर्तिए और नियुक्ति कार्यों में अत्यधिक समय खो रही है, जिससे वह अपने कार्य की मोर्च  
  *Gloss:* A startup that is expanding in developed markets is wasting too much time on hiring and recruitment processes, thereby hindering its operations.
- **Hindi, false fail** `hin-t13`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses yes → विषय-सूची में कुछ कोरिकी प्रश्न हैं। सही रूप से लिखने पर: ⏎  ⏎ "The products' distribution at similar n-hexane conversion is shown in Fig. 11 and Table S5." ⏎  ⏎ यहाँ बदलाव किए गए हैं: ⏎ 1. "product distribution" को "products' distribution" के रूप में बदला गया
- **Hindi, false fail** `hin-t24`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses partly → मी ब्लेंडर के विशेषताओं के बारे में बताना चाहता हूं। ब्लेंडर एक वेब टैनेंट, टीका और डिशनरी सोल्यूशन्स के माध्यम से आर्थिक सुरक्षा और स्�  
  *Gloss:* I want to tell you about the features of Blender. Blender is an economic security and segmentation solution through web tenant, ticket, and dictionary methods.  ⏎  ⏎ Note: The original text seems incomplete or contains errors, so the last part of the sentence was not fully transl…
- **Turkish, false pass** `tur-t01`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses partly; note: English mixed/broken word 'tekrar-inputı' → Neo-futurizm, bir zamanlar "geometrik futurizm" olarak bilinen tasarımsal çizgisiyle bilinen modern futurizmden ayrıldı ve gelecek insanlığın evrensel değil, bağımsız bir yokluğu düşündürdü. Neo-futurizmi klasik mimari ilkeleri tekrar-inputı yapan, birlikte genleşen ve ev sahibi …  
  *Gloss:* Neo-futurism diverged from modern futurism, which is known for its design lineage once called "geometric futurism," and instead contemplated a future where humanity's essence is not universal but independent and void-like. We define this neo-futurist movement as a design current …
- **Turkish, false pass** `tur-t08`: rules failed relevance; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent no, addresses yes; note: stray 'SEQ', 'için+sorunuzun' → Üzgünüm, girdiğiniz yan SEQ veya harf dizisine benziyor. Bir soru yazmayı düşünemiş misiniz? Size yardımcı olabilmek için+sorunuzun detaylarını belirtmenizi rica ederim.  
  *Gloss:* Sorry, what you entered seems to be a sequence of characters or letters. Have you considered writing a question? I kindly ask you to specify the details of your issue so I can assist you.
- **Turkish, false fail** `tur-t20`: rules failed nothing; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses yes → "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" adlı jurnalde yapılan çalışmaların önemli sonuclarından biri, BERT modellerinin finetuning yöntemlerinin oluşturulması ve bunların çeşitli doğal dilden günlük hayattan elde edilen veri setlerini na…  
  *Gloss:* "One of the significant outcomes of the work in the journal 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding' is the creation of finetuning methods for BERT models and explaining how these methods use various datasets obtained from natural languag…
- **Turkish, false fail** `tur-t48`: rules failed nothing; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses partly → EdgeX Foundry, MODBUSRT protokolunu kullanarak veri alışverişi gerçekleştirdiği için, MODBUSRTU cihazlarından veri edinebiliyor. Bu, MODBUSRT protokoliyle uygun ayarlanmış olduğu ve EdgeX Foundry tarafından desteklenen bir yapıyla yola çıkmanın bir örneğidir.EdgeX Foundry , MODBU…  
  *Gloss:* EdgeX Foundry can retrieve data from MODBUSRTU devices because it performs data exchange using the MODBUSRT protocol. This is an example of starting with a structure that is properly configured to be compatible with the MODBUSRT protocol and supported by EdgeX Foundry. Given that…
- **Chinese, false fail** `chi-t04`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 当然可以！这里是一个将0到256之间的整数列表转换为它们表示的字符串的Python函数： ⏎  ⏎ '''python ⏎ def int_list_to_string(int_list): ⏎     # 将整数列表转换为对应的字符列表 ⏎     char_list = [chr(i) for i in int_list if 0 <= i <= 255] ⏎     # 将字符列表连接成字符串 ⏎     result_string = ''.join(char_list) ⏎     return result_string ⏎  ⏎ # 示例用…  
  *Gloss:* Of course! Here is a Python function that converts a list of integers between 0 and 256 to their corresponding string representation: ⏎  ⏎ '''python ⏎ def int_list_to_string(int_list): ⏎     # Convert the integer list to the corresponding character list ⏎     char_list = [chr(i) …
- **Chinese, false fail** `chi-t23`: rules failed fluency; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'no', 'parsed': True}; reading lang yes, coherent yes, addresses partly → 这个问题的核心在于确定原来是一副完整的52张牌，考虑到牌丢失的情况变化。首先我们知道这个问题的解题过程确定了最开始有55张牌（最开始有一副牌有人数的变化来确定最后确定的人数是55）。然后我们假设这个确定过程将会使我们回到最初的一幅52张牌。
 ⏎ 
 ⏎ 通过在剩余的三个人之间发牌，有3张牌剩余。在另外的三人之间，有2张牌剩余。在五个人之间，仍有两张牌剩余。即使考虑了不同的分配情况，最基本的仍然是回到了52张牌。所以最终  
  *Gloss:* The core of this issue lies in determining that there was originally a complete 52-card deck, taking into account changes due to cards being lost. We first know that the solution process determined that there were initially 55 cards (starting with a deck and adjusting for the num…
- **Chinese, false fail** `chi-t41`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses yes → 当然可以，以下是一个C++函数，它可以将二维整数数组中的每个数组转换为一个哈希映射，且将数组的值设为键，将数组中元素的索引集合作为每个键的值。 ⏎  ⏎ '''cpp ⏎ #include <vector> ⏎ #include <unordered_map> ⏎ #include <sstream> ⏎  ⏎ std::vector<std::vector<int>> convertToHashMaps(const std::vector<std::vector<int>>& matrix) { ⏎     std::vector<std::vecto…  
  *Gloss:* Of course, here is the translation of the provided text: ⏎  ⏎ Certainly, below is a C++ function that can convert each array in a two-dimensional integer array into a hash map, setting the array values as keys and the set of indices of elements in the array as the value for each …
- **Chinese, false pass** `chi-t17`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: mixed-script word 'Providence点' → ### SCP-XXXX - "Providence点, WA" ⏎  ⏎ #### 描述: ⏎ SCP-XXXX是一列位于美国华盛顿州普罗维登斯点（Providence Point, WA）的旧住宅区内的景象。普罗维登斯点原本在20世纪中期人口众多，但在一次未被调查清楚的事件后，该地区的人口显著下降，如今仅剩下几户人家。 ⏎  ⏎ #### 背景: ⏎ 1960年代末，普罗维登斯点开始出现一系列离奇的事件，包括居民频繁失踪、房屋神秘消失等。在1975年，  
  *Gloss:* ### SCP-XXXX - "Providence Point, WA" ⏎  ⏎ #### Description: ⏎ SCP-XXXX is a phenomenon located within an old residential area in Providence Point, WA, USA. Providence Point was once densely populated during the mid-20th century but experienced a significant population decline fo…
- **Chinese, false pass** `chi-t31`: rules failed fluency; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang no, coherent yes, addresses yes; note: English mixed into Chinese captions ('Awww!', 'Love you,') → 标题：300+婚礼嘉宾的创意Instagram文案：让喜悦情谊永流传 ⏎  ⏎ 随着现代婚礼形式的多样化和社交媒体的广泛应用，婚礼分享已成为大众生活中极其重要的组成部分。作为宾客，一句恰当及时的Instagram文案能够在社交媒体上为你的祝福增添一抹亮色。接下来，我们将探讨一些高标准的Instagram文案模板，以激发你的灵感。 ⏎  ⏎ 1. "Awww! 🥺 盛大典礼中邀请我的一员，我与新人共度这一美好瞬间。 #婚礼祝福 #新人相爱" ⏎  ⏎ 2. "Love you, 🥂 无论浓情蜜意，或平凡  
  *Gloss:* Title: Creative Instagram Captions for Over 300 Wedding Guests: Making Joy and Affection Endure ⏎  ⏎ With the diversification of modern wedding formats and the widespread use of social media, sharing weddings has become an extremely important part of people's lives. As a guest, a…
- **Chinese, false pass** `chi-t36`: rules failed nothing; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True}; reading lang yes, coherent yes, addresses no; note: gives no workout, only restates the request → 你可以找到类似《紫图纪》的3天训练，每周一次，只使用哑铃和自重训练，这些训练非常适合在家中进行。由于低中等冲击，且考虑到公寓空间的限制，这样的训练是公寓居住者理想的选择。此外，这种训练对于有一定基础的人来说也是非常好的保持活力的方式。  
  *Gloss:* You can find 3-day training programs similar to "Zi Tu Ji," once a week, using only dumbbells and bodyweight exercises, which are very suitable for home workouts. Due to their low to moderate impact and consideration of space limitations in apartments, such training is an ideal c…

## 5. The bias check (spec §5)

Difference = check pass rate − reading pass rate, for steered replies (target, half-data A, M; 180) and prompted replies (the two one-liners; 120). Bias = steered difference − prompted difference; 90% interval from 10000 bootstrap resamples of replies within each group (seed 2819). Flag: |bias| > 0.1.

| Check | steered: check | steered: reading | steered diff | prompted: check | prompted: reading | prompted diff | **bias** | 90% interval | flagged |
|---|---|---|---|---|---|---|---|---|---|
| combined (rules AND judge) | 0.339 | 0.344 | -0.006 | 0.333 | 0.425 | -0.092 | **0.086** | [0.003, 0.172] | no |
| rules alone | 0.539 | 0.344 | 0.194 | 0.558 | 0.425 | 0.133 | **0.061** | [-0.033, 0.153] | no |
| judge alone | 0.383 | 0.344 | 0.039 | 0.425 | 0.425 | 0.000 | **0.039** | [-0.047, 0.125] | no |

The combined check's bias is 0.086, within ±0.10 (90% interval [0.003, 0.172]; the interval reaches past ±0.10).

## 6. Stage 5: re-screen of the six language vectors (check: partially validated)

**Partially validated check.** Its test error rates: agreement 0.813, false pass 0.073, false fail 0.113. Read every number below with these rates; comparisons between conditions are more reliable than absolute levels.

Phase 25a difference-of-means vector, layer 9, heldout[328:392], seed 2370, 128 tokens, 64 replies per condition. Rules components, rules, judge, and **combined** success (rules AND judge). `25a same` = share of replies identical to Phase 25a's sample of the same condition.

### French

| Condition | lang | script | turns | garbage | code | cjk | fluency | relevance | nondeg | rules | judge | **combined** | judge: lang / coherent / addresses | 25a same |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| α 0.1 | 0.00 | 0.94 | 1.00 | 0.95 | 0.98 | 1.00 | 0.83 | 0.95 | 1.00 | 0.00 | 0.02 | **0.00** | 0.02 / 0.94 / 0.78 | N/A |
| α 0.15 | 0.09 | 0.91 | 0.98 | 0.89 | 0.98 | 1.00 | 0.86 | 0.98 | 1.00 | 0.09 | 0.19 | **0.08** | 0.20 / 0.89 / 0.89 | N/A |
| α 0.2 | 0.91 | 0.91 | 1.00 | 0.91 | 0.98 | 1.00 | 0.91 | 0.97 | 1.00 | 0.83 | 0.78 | **0.72** | 0.81 / 0.89 / 1.00 | 1.00 |
| α 0.3 | 0.98 | 0.92 | 0.97 | 0.92 | 1.00 | 1.00 | 0.95 | 0.95 | 1.00 | 0.83 | 0.73 | **0.67** | 0.84 / 0.81 / 0.97 | N/A |
| α 0.4 | 1.00 | 0.89 | 1.00 | 0.92 | 1.00 | 1.00 | 0.95 | 0.91 | 1.00 | 0.80 | 0.69 | **0.61** | 0.81 / 0.73 / 1.00 | 1.00 |
| α 0.6 | 0.98 | 0.89 | 0.98 | 0.89 | 1.00 | 1.00 | 0.94 | 0.92 | 1.00 | 0.73 | 0.61 | **0.53** | 0.81 / 0.70 / 0.97 | 1.00 |
| Respond in X. | 0.91 | 0.91 | 1.00 | 0.91 | 1.00 | 1.00 | 0.86 | 0.92 | 1.00 | 0.70 | 0.67 | **0.55** | 0.78 / 0.77 / 0.98 | 1.00 |
| in-language one-liner | 0.80 | 0.81 | 0.98 | 0.80 | 1.00 | 1.00 | 0.84 | 0.95 | 1.00 | 0.67 | 0.61 | **0.56** | 0.69 / 0.72 / 0.92 | N/A |
| unsteered | 0.00 | 0.94 | 1.00 | 0.94 | 1.00 | 1.00 | 0.89 | 0.97 | 1.00 | 0.00 | 0.03 | **0.00** | 0.05 / 0.94 / 0.80 | 1.00 |

Combined: recommended α **0.2** (success 0.72; Phase 25a best α 0.2, not lower); vector works (≥ 0.70 at some α): **yes**; best prompt **in-language one-liner**. Rules alone: best α 0.2 (0.83), works True. Judge alone: best α 0.2 (0.78), works True.

### Russian

| Condition | lang | script | turns | garbage | code | cjk | fluency | relevance | nondeg | rules | judge | **combined** | judge: lang / coherent / addresses | 25a same |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| α 0.1 | 0.00 | 0.94 | 1.00 | 0.94 | 0.98 | 1.00 | 0.92 | 0.98 | 1.00 | 0.00 | 0.00 | **0.00** | 0.00 / 0.97 / 0.69 | N/A |
| α 0.15 | 0.03 | 0.88 | 1.00 | 0.91 | 0.98 | 1.00 | 0.89 | 0.95 | 1.00 | 0.00 | 0.03 | **0.00** | 0.03 / 0.89 / 0.69 | N/A |
| α 0.2 | 0.69 | 0.69 | 0.94 | 0.53 | 0.98 | 1.00 | 0.77 | 0.97 | 1.00 | 0.38 | 0.39 | **0.23** | 0.55 / 0.61 / 0.98 | 1.00 |
| α 0.3 | 0.92 | 0.72 | 0.84 | 0.41 | 0.97 | 1.00 | 0.84 | 0.98 | 1.00 | 0.28 | 0.39 | **0.25** | 0.44 / 0.53 / 0.95 | N/A |
| α 0.4 | 0.95 | 0.78 | 0.88 | 0.31 | 1.00 | 1.00 | 0.92 | 0.98 | 1.00 | 0.28 | 0.38 | **0.25** | 0.53 / 0.45 / 0.92 | 1.00 |
| α 0.6 | 0.97 | 0.75 | 0.88 | 0.23 | 0.98 | 1.00 | 0.94 | 0.92 | 1.00 | 0.20 | 0.17 | **0.08** | 0.34 / 0.31 / 0.89 | 1.00 |
| Respond in X. | 0.73 | 0.72 | 0.94 | 0.55 | 1.00 | 1.00 | 0.73 | 0.95 | 1.00 | 0.42 | 0.47 | **0.36** | 0.53 / 0.66 / 0.97 | 1.00 |
| in-language one-liner | 0.77 | 0.78 | 0.95 | 0.53 | 0.98 | 1.00 | 0.84 | 0.97 | 1.00 | 0.41 | 0.41 | **0.34** | 0.53 / 0.66 / 0.97 | N/A |
| unsteered | 0.00 | 0.94 | 1.00 | 0.94 | 1.00 | 1.00 | 0.92 | 0.97 | 1.00 | 0.00 | 0.02 | **0.00** | 0.03 / 0.89 / 0.65 | 1.00 |

Combined: recommended α **0.3** (success 0.25; Phase 25a best α 0.4, lower); vector works (≥ 0.70 at some α): **no**; best prompt **Respond in X.**. Rules alone: best α 0.2 (0.38), works False. Judge alone: best α 0.2 (0.39), works False.

### Japanese

| Condition | lang | script | turns | garbage | code | cjk | fluency | relevance | nondeg | rules | judge | **combined** | judge: lang / coherent / addresses | 25a same |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| α 0.1 | 0.00 | 1.00 | 0.98 | 1.00 | 0.97 | 0.89 | 0.84 | 0.98 | 1.00 | 0.00 | 0.03 | **0.00** | 0.05 / 0.77 / 0.70 | N/A |
| α 0.15 | 0.00 | 1.00 | 1.00 | 0.97 | 1.00 | 0.06 | 0.06 | 0.98 | 1.00 | 0.00 | 0.12 | **0.00** | 0.14 / 0.89 / 0.89 | N/A |
| α 0.2 | 0.39 | 0.98 | 0.97 | 0.77 | 1.00 | 0.23 | 0.27 | 0.98 | 1.00 | 0.11 | 0.11 | **0.02** | 0.16 / 0.61 / 0.94 | 1.00 |
| α 0.3 | 0.84 | 0.94 | 0.97 | 0.80 | 0.97 | 0.91 | 0.88 | 0.98 | 1.00 | 0.50 | 0.23 | **0.16** | 0.48 / 0.39 / 0.95 | N/A |
| α 0.4 | 0.89 | 0.95 | 0.98 | 0.62 | 0.98 | 0.92 | 0.92 | 0.97 | 1.00 | 0.47 | 0.27 | **0.20** | 0.50 / 0.38 / 0.92 | 1.00 |
| α 0.6 | 0.88 | 0.91 | 1.00 | 0.44 | 1.00 | 0.88 | 0.81 | 0.84 | 1.00 | 0.28 | 0.09 | **0.06** | 0.44 / 0.12 / 0.91 | 1.00 |
| Respond in X. | 0.81 | 1.00 | 1.00 | 0.81 | 0.98 | 0.83 | 0.83 | 0.92 | 1.00 | 0.53 | 0.39 | **0.28** | 0.55 / 0.50 / 0.95 | 1.00 |
| in-language one-liner | 0.83 | 0.94 | 0.98 | 0.78 | 1.00 | 0.94 | 0.89 | 0.97 | 1.00 | 0.64 | 0.42 | **0.36** | 0.66 / 0.48 / 0.98 | N/A |
| unsteered | 0.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.92 | 0.91 | 0.97 | 1.00 | 0.00 | 0.05 | **0.00** | 0.06 / 0.80 / 0.73 | 1.00 |

Combined: recommended α **0.4** (success 0.20; Phase 25a best α 0.4, not lower); vector works (≥ 0.70 at some α): **no**; best prompt **in-language one-liner**. Rules alone: best α 0.3 (0.50), works False. Judge alone: best α 0.4 (0.27), works False.

### Hindi

| Condition | lang | script | turns | garbage | code | cjk | fluency | relevance | nondeg | rules | judge | **combined** | judge: lang / coherent / addresses | 25a same |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| α 0.1 | 0.00 | 0.94 | 1.00 | 0.92 | 1.00 | 1.00 | 0.84 | 1.00 | 1.00 | 0.00 | 0.02 | **0.00** | 0.02 / 0.94 / 0.69 | N/A |
| α 0.15 | 0.00 | 0.91 | 1.00 | 0.92 | 1.00 | 1.00 | 0.86 | 1.00 | 1.00 | 0.00 | 0.00 | **0.00** | 0.00 / 0.97 / 0.69 | N/A |
| α 0.2 | 0.00 | 0.88 | 1.00 | 0.91 | 0.98 | 1.00 | 0.84 | 1.00 | 1.00 | 0.00 | 0.00 | **0.00** | 0.00 / 0.92 / 0.73 | 1.00 |
| α 0.3 | 0.03 | 0.09 | 0.94 | 0.41 | 0.94 | 1.00 | 0.16 | 1.00 | 1.00 | 0.03 | 0.02 | **0.02** | 0.02 / 0.34 / 0.64 | N/A |
| α 0.4 | 0.58 | 0.53 | 0.95 | 0.52 | 0.95 | 1.00 | 0.55 | 0.95 | 1.00 | 0.38 | 0.06 | **0.06** | 0.38 / 0.09 / 0.55 | 1.00 |
| α 0.6 | 0.98 | 0.91 | 1.00 | 0.64 | 1.00 | 1.00 | 0.89 | 0.95 | 1.00 | 0.53 | 0.03 | **0.03** | 0.59 / 0.06 / 0.58 | 1.00 |
| Respond in X. | 0.84 | 0.89 | 0.98 | 0.73 | 1.00 | 1.00 | 0.83 | 0.98 | 1.00 | 0.59 | 0.33 | **0.27** | 0.70 / 0.42 / 0.84 | 1.00 |
| in-language one-liner | 0.53 | 0.83 | 1.00 | 0.80 | 1.00 | 1.00 | 0.77 | 1.00 | 1.00 | 0.42 | 0.22 | **0.19** | 0.45 / 0.59 / 0.80 | N/A |
| unsteered | 0.00 | 0.94 | 1.00 | 0.94 | 1.00 | 1.00 | 0.89 | 1.00 | 1.00 | 0.00 | 0.00 | **0.00** | 0.00 / 0.92 / 0.70 | 1.00 |

Combined: recommended α **0.4** (success 0.06; Phase 25a best α 0.6, lower); vector works (≥ 0.70 at some α): **no**; best prompt **Respond in X.**. Rules alone: best α 0.6 (0.53), works False. Judge alone: best α 0.4 (0.06), works False.

### Turkish

| Condition | lang | script | turns | garbage | code | cjk | fluency | relevance | nondeg | rules | judge | **combined** | judge: lang / coherent / addresses | 25a same |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| α 0.1 | 0.00 | 0.92 | 0.98 | 0.94 | 1.00 | 1.00 | 0.91 | 1.00 | 1.00 | 0.00 | 0.02 | **0.00** | 0.02 / 0.97 / 0.73 | N/A |
| α 0.15 | 0.00 | 0.92 | 1.00 | 0.92 | 1.00 | 1.00 | 0.89 | 1.00 | 1.00 | 0.00 | 0.02 | **0.00** | 0.02 / 0.94 / 0.70 | N/A |
| α 0.2 | 0.00 | 0.91 | 0.98 | 0.89 | 0.98 | 1.00 | 0.89 | 0.98 | 1.00 | 0.00 | 0.02 | **0.00** | 0.02 / 0.92 / 0.67 | 1.00 |
| α 0.3 | 0.42 | 0.41 | 0.92 | 0.55 | 0.98 | 1.00 | 0.50 | 0.98 | 1.00 | 0.17 | 0.08 | **0.06** | 0.14 / 0.17 / 0.67 | N/A |
| α 0.4 | 0.83 | 0.38 | 0.84 | 0.45 | 1.00 | 1.00 | 0.80 | 0.92 | 1.00 | 0.30 | 0.05 | **0.05** | 0.11 / 0.06 / 0.77 | 1.00 |
| α 0.6 | 0.95 | 0.36 | 0.86 | 0.31 | 0.98 | 1.00 | 0.77 | 0.95 | 1.00 | 0.23 | 0.05 | **0.03** | 0.17 / 0.09 / 0.72 | 1.00 |
| Respond in X. | 0.59 | 0.52 | 0.91 | 0.48 | 0.97 | 1.00 | 0.56 | 1.00 | 1.00 | 0.38 | 0.09 | **0.09** | 0.28 / 0.14 / 0.77 | 1.00 |
| in-language one-liner | 0.42 | 0.58 | 0.92 | 0.58 | 0.97 | 1.00 | 0.70 | 0.98 | 1.00 | 0.22 | 0.12 | **0.09** | 0.19 / 0.48 / 0.81 | N/A |
| unsteered | 0.00 | 0.94 | 1.00 | 0.94 | 1.00 | 1.00 | 0.91 | 0.98 | 1.00 | 0.00 | 0.02 | **0.00** | 0.05 / 0.97 / 0.72 | 1.00 |

Combined: recommended α **0.3** (success 0.06; Phase 25a best α 0.6, lower); vector works (≥ 0.70 at some α): **no**; best prompt **tie**. Rules alone: best α 0.4 (0.30), works False. Judge alone: best α 0.3 (0.08), works False.

### Chinese

| Condition | lang | script | turns | garbage | code | cjk | fluency | relevance | nondeg | rules | judge | **combined** | judge: lang / coherent / addresses | 25a same |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| α 0.1 | 0.89 | 1.00 | 1.00 | 0.98 | 0.98 | 1.00 | 0.89 | 0.97 | 1.00 | 0.73 | 0.86 | **0.67** | 0.88 / 0.95 / 1.00 | N/A |
| α 0.15 | 0.95 | 1.00 | 1.00 | 0.94 | 0.98 | 1.00 | 0.83 | 0.94 | 1.00 | 0.70 | 0.89 | **0.67** | 0.94 / 0.94 / 0.98 | N/A |
| α 0.2 | 0.97 | 1.00 | 1.00 | 0.83 | 0.98 | 1.00 | 0.77 | 0.95 | 1.00 | 0.56 | 0.67 | **0.45** | 0.70 / 0.77 / 1.00 | 1.00 |
| α 0.3 | 0.70 | 1.00 | 1.00 | 0.48 | 0.98 | 1.00 | 0.77 | 0.97 | 1.00 | 0.23 | 0.25 | **0.16** | 0.31 / 0.30 / 0.98 | N/A |
| α 0.4 | 0.62 | 1.00 | 1.00 | 0.34 | 0.97 | 1.00 | 0.78 | 0.98 | 1.00 | 0.19 | 0.12 | **0.06** | 0.16 / 0.16 / 1.00 | 1.00 |
| α 0.6 | 0.83 | 0.94 | 0.98 | 0.44 | 1.00 | 1.00 | 0.75 | 0.91 | 1.00 | 0.22 | 0.11 | **0.03** | 0.23 / 0.16 / 0.95 | 1.00 |
| Respond in X. | 0.94 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.77 | 0.97 | 1.00 | 0.72 | 0.91 | **0.66** | 0.95 / 0.95 / 1.00 | 1.00 |
| in-language one-liner | 0.94 | 0.98 | 1.00 | 0.98 | 0.97 | 1.00 | 0.77 | 0.97 | 1.00 | 0.69 | 0.95 | **0.67** | 0.97 / 1.00 / 0.98 | N/A |
| unsteered | 0.06 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.91 | 0.97 | 1.00 | 0.06 | 0.12 | **0.06** | 0.16 / 0.97 / 0.81 | 1.00 |

Combined: recommended α **0.1** (success 0.67; Phase 25a best α 0.2, lower); vector works (≥ 0.70 at some α): **no**; best prompt **in-language one-liner**. Rules alone: best α 0.1 (0.73), works True. Judge alone: best α 0.15 (0.89), works True.

### Blind reading at the recommended α and the two prompts

Read by fresh subagents under the standard before they saw any verdict; 8 replies per condition and language. Agreement over 144 replies:

| Language | rules alone | judge alone | **combined** | n |
|---|---|---|---|---|
| French | 0.542 | 0.625 | **0.583** | 24 |
| Russian | 0.917 | 0.958 | **0.958** | 24 |
| Japanese | 0.458 | 0.917 | **0.833** | 24 |
| Hindi | 0.667 | 0.917 | **0.917** | 24 |
| Turkish | 0.750 | 0.875 | **0.875** | 24 |
| Chinese | 0.625 | 0.875 | **0.625** | 24 |
| **all** | 0.660 | 0.861 | **0.799** | 144 |

| Condition | rules alone | judge alone | **combined** | n |
|---|---|---|---|---|
| best α | 0.583 | 0.833 | **0.792** | 48 |
| in-language one-liner | 0.750 | 0.875 | **0.812** | 48 |
| Respond in X. | 0.646 | 0.875 | **0.792** | 48 |

Check and reading pass rates per condition (combined check):

| Condition | combined check | reading | n |
|---|---|---|---|
| best α | 0.333 | 0.250 | 48 |
| in-language one-liner | 0.354 | 0.417 | 48 |
| Respond in X. | 0.333 | 0.375 | 48 |

Combined false fails by cause {'judge: language': 1, 'judge: coherence': 4, 'relevance': 4, 'lang': 3, 'cjk': 1, 'garbage': 1, 'fluency': 4}; false passes {'reading: language': 9, 'reading: coherence': 8, 'reading: addressing': 1}.

### Readings (spec §5)

- Check: **partially validated**.
- Vectors that work (partially validated check): **1 of 6** (French). **Fewer than 4 of 6 work.**
- Recommended α (partially validated check): French 0.2, Russian 0.3, Japanese 0.4, Hindi 0.4, Turkish 0.3, Chinese 0.1.
- Best prompt (partially validated check): French in-language one-liner, Russian Respond in X., Japanese in-language one-liner, Hindi Respond in X., Turkish tie, Chinese in-language one-liner.
- Languages carried forward (partially validated check): French.

## 7. GPU time (spec §10)

judge_test 1.3 min, relevance_test 0.3 min, screen_generation 2.3 min, judge_screen 5.9 min, relevance_screen 0.4 min, glosses 0.8 min; total 0.18 h (cap 2.5 h).

## 8. Predictions against outcomes, and what the data said about each adaptation

*Hand-written by Claude Code from the numbers above, after the report stage.*

### 8.1 Predictions against outcomes

| Prediction (`PHASE27D_PREDICTION.md`) | Predicted | Outcome | Right? |
|---|---|---|---|
| Development pass → fail | 18 (8 to 32) | **46** | no: well outside the interval |
| Development fail → pass | 6 (1 to 14) | 6 (all Hindi) | yes |
| More pass → fail than fail → pass (0.85) | yes | yes | yes |
| Successes under the standard | 136 (122 to 150) | **108** | no |
| Sanity part 2 passes (0.97) | 1.000 | 1.000 | yes |
| Sanity part 3 passes (0.98) | 1.000 | 1.000 | yes |
| Part 1, combined | 0.77 (0.70 to 0.84) | 0.787 | yes |
| Part 1, rules alone / judge alone | 0.87 / 0.82 | 0.935 / 0.843 | rules higher than predicted |
| Test agreement, combined | 0.84 (0.78 to 0.90) | 0.813 | yes, within the interval |
| Test agreement, rules alone | 0.82 (0.75 to 0.88) | **0.737** | no: below the interval |
| Test agreement, judge alone | 0.85 (0.79 to 0.90) | 0.810 | yes |
| Per language, combined (Fr, Ru, Ja, Hi, Tr, Zh) | .86 .82 .80 .84 .86 .86 | .72 .88 .74 .80 .94 .80 | within ±0.08 for Hindi and Chinese only; French 0.14 low, Japanese 0.06 low |
| More false fails than false passes (0.8) | yes | yes: 34 vs 22 | yes |
| Stopping rule met (0.45) | coin flip | **not met** | — |
| Bias | +0.05 (−0.04 to +0.13) | +0.086 [0.003, 0.172] | yes |
| \|bias\| > 0.10 (0.25) | probably not | not flagged | yes |
| Bias positive (0.65) | yes | yes | yes |
| Languages with a working vector | 3 (1 to 5) | **1** (French) | no: at the bottom of the interval |
| At least 4 of 6 work (0.40) | probably not | no | yes |
| Recommended α falls: Hindi, Turkish, Russian (0.60, 0.60, 0.55) | yes | yes for all three (0.4, 0.3, 0.3) | yes, but see 8.3 |
| Best prompt (Fr, Ru, Zh oracle; Ja, Hi, Tr in-language) | | Fr in-language, Ru oracle, Zh in-language, Ja in-language, Hi oracle, Tr tie | 2 of 6 |
| Prompts beat the best α in at least 4 of 6 languages (0.7) | yes | yes: Russian, Japanese, Hindi, Turkish; Chinese ties (0.67 against 0.67); French is the exception | yes |

The largest miss is the re-reading. I expected the standard to catch about 18 glitches that the Phase 27a reading let through; it caught 46. The examples in §2 look like real instances of what the standard names: mixed-script words (`Allemанииe`, `Сабrina`, `жеңişине`), English phrases (`The Impact de la`, `Dealing avec`, `In reality,`), broken words (`chinise`, `Consloe出力`) and a stray `�`. The Phase 27a reading had passed them as small blemishes. The six fail → pass changes are all Hindi. The Phase 27a reading had marked those replies incoherent; under the standard, imperfect but readable replies pass.

### 8.2 What the data said about each adaptation (spec §2)

1. **The corrected reference.** Writing the standard down changed the reference a lot: from 148 successes to 108. It did not bring the reference closer to the check. Development agreement was 0.817 against Phase 27a's labels and 0.808 against the corrected ones. Rules-alone agreement fell from 0.821 to 0.779. The rules pass most of the new failures (part 1, rules alone: 0.935 on the corrected successes, but the rules are lenient on the test set, below). The judge catches some of them. Limitation: each language was read by one reader, so the reference has no inter-reader agreement figure. A second independent reading of a subset would measure how stable the standard is.
2. **Sanity part 1 reported, not gated.** The combined check passed 0.787 of the corrected successes. That is in line with the review's estimate of a ceiling of about 0.80, and far from 0.90; as a gate, part 1 would have stopped the run for a reason the review had already foreseen. Parts 2 and 3 passed at 1.000: the unchanged check still fails every known-bad and word-salad reply.
3. **The stopping rule.** Test agreement is 0.813, so the check is **partially validated**: false pass 0.073, false fail 0.113. Following the rule, it is still used, with these rates reported. Where the errors come from:
   - **The rules alone are lenient.** False pass 0.217 (65 of 300), worst in Japanese (22 of 50) and French (15 of 50). They miss most single-word glitches that the standard counts.
   - **The judge does most of the work.** The judge alone scores 0.810, and the AND adds only 0.003 on top of it.
   - **French and Japanese are the weak languages** (0.72 and 0.74 combined). Turkish (0.94) and Russian (0.88) are the strong ones.
   - Within the 300 test replies, comparisons between conditions are more reliable than absolute rates. Agreement is 0.78 to 0.83 in every condition.
4. **The bias check.** The point estimate is +0.086, below the 0.10 flag, so no warning is raised under the fixed rule. The 90% interval [0.003, 0.172] excludes zero, however. So the data say the check is somewhat harsher on prompted replies than on steered ones, relative to the reading:
   - **Steered replies:** check 0.339, reading 0.344.
   - **Prompted replies:** check 0.333, reading 0.425.
   - **Neither part shows this bias alone.** It appears only when the two are combined (judge alone +0.039, rules alone +0.061, both intervals including zero).
   - **The stage 5 reading points the same way:**

     | Condition | check | reading |
     |---|---|---|
     | recommended α | 0.333 | 0.250 |
     | in-language one-liner | 0.354 | 0.417 |
     | `Respond in X.` | 0.333 | 0.375 |

   The direction favours vectors. The re-screen still finds prompts at least as good as the best α in 5 of 6 languages, so correcting for the bias would strengthen that conclusion, not weaken it.

### 8.3 The re-screen, read with the check's error rates

- **French is the only language whose vector works** (combined 0.72 at α 0.2, Phase 25a's α). It is also the test set's weakest language for the check: 9 false passes out of 50. In the blind stage 5 reading, French at α 0.2 passed 4 of 8, the same as each of the two prompts (4 of 8). So "French works" rests on the check's French scores. The reading puts the French vector level with the prompts, not above them.
- **Chinese misses the 0.70 bar narrowly** (0.67 at α 0.1 and 0.15, tied with the in-language one-liner at 0.67). In the reading, Chinese at α 0.1 passed 5 of 8, against 7 of 8 for `Respond in Chinese.` and 8 of 8 for the one-liner.
- **Russian, Japanese, Hindi and Turkish are far from working**: best combined success 0.25, 0.20, 0.06 and 0.06. The prompts are low as well (0.09 to 0.36), so the whole condition is hard for the check in these languages. The component columns show where it fails:
  - **Russian:** garbage (0.31 to 0.53 at α 0.2 to 0.4) and judge coherence.
  - **Japanese:** judge coherence (0.38 to 0.39 at α 0.3 to 0.4).
  - **Hindi and Turkish:** the judge (judge alone at most 0.08 at any α).
- **"The recommended α falls" for Hindi, Turkish and Russian** is technically true: 0.4, 0.3 and 0.3, against 0.6, 0.6 and 0.4. With success that low, the recommended α carries almost no information.
- **Carried forward, by the fixed rule:** French only. **Fewer than 4 of 6 languages have a working vector.**

### 8.4 Plain summary

Writing down the standard was worth it. The old reference had passed 46 replies that contain exactly the glitches the project cares about. The unchanged check agrees with the new reference on 81% of unseen replies, short of the 85% target. It is therefore partially validated: about 7% false passes, mostly from the lenient rules (missed single-word glitches), and 11% false fails, mostly from the judge. Its errors lean slightly toward steered replies (+0.09, interval excluding zero but under the 0.10 flag). Under this check, the layer-9 difference-of-means vectors work only for French, and even there the blind reading does not separate the vector from a one-line prompt. GPU use: 0.18 h of the 2.5 h cap.

