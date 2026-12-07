# Phase 11 null verification (`phase11_verify.py`)

## 1. Encoding symmetry

Pair index 0 (japanese). Both sides are fed as `ctxs[0] + response`, where `ctxs[0]` is the same list object for both (`chat_ids(tok, prompt, NEUTRAL_SYSTEM)`, NEUTRAL_SYSTEM = "").

Context (shared), decoded:

~~~~
<|im_start|>system
<|im_end|>
<|im_start|>user
Kurtosis value of "+5"<|im_end|>
<|im_start|>assistant

~~~~

Context token ids (21): `[151644, 8948, 198, 151645, 198, 151644, 872, 198, 42, 5639, 10704, 897, 315, 6630, 20, 1, 151645, 198, 151644, 77091, 198]`

English response ids (96): `[42, 5639, 10704, 374, 264, 28464, 6629, 429, 16555, 279, 330, 2565, 2181, 2090, 1, 315, 279, 18927, 7982, 315, 264, 1931, 45154, 3260, 4194, 3890, 13, 1084, 374, 537, 2677, 3204, 311, 21946, 264, 3151, 595, 5639, 10704, 897, 5961, 448, 264, 6630, 20, 1, 7241, 1052, 374, 264, 3151, 2266, 476, 7982, 1660, 13862, 311, 382, 2679, 498, 2299, 31918, 264, 4647, 6630, 20, 497, 432, 594, 4363, 429, 498, 525, 22023, 311, 458, 13623, 595, 5639, 10704, 13, 1374, 1120, 595, 5639, 10704, 374, 595, 5639, 10704, 27283, 220, 18, 13, 15277, 11]`

Translation response ids (134): `[70393, 24041, 229, 56083, 95352, 36723, 125129, 15322, 5373, 127231, 8863, 19457, 97, 15767, 92388, 98859, 89962, 124994, 8863, 15767, 100336, 95355, 101450, 15767, 12881, 56833, 63078, 124810, 21660, 10429, 29412, 60204, 41932, 53826, 100965, 81320, 9370, 111893, 37541, 1773, 105149, 15767, 70393, 24041, 229, 56083, 95352, 36723, 125129, 19457, 97, 29412, 101041, 12881, 10, 20, 65283, 96418, 87946, 45900, 124945, 129120, 5373, 105149, 15767, 16744, 117058, 70189, 101450, 28195, 105146, 126683, 125295, 134854, 133725, 14682, 31877, 136478, 3407, 12881, 10, 20, 10429, 29412, 100593, 17254, 53826, 125725, 5373, 99751, 20741, 108, 70393, 24041, 229, 56083, 95352, 36723, 125129, 29412, 63367, 126210, 103026, 126375, 1773, 99751, 20741, 108, 70393, 24041, 229, 56083, 95352, 36723, 125129, 15322, 70393, 24041, 229, 56083, 95352, 36723, 125129, 53931, 18, 29412, 72586, 124260, 131542, 1773, 54951, 28195, 75847, 5373]`

English side, full sequence as tokens:

~~~~
<|im_start|> system Ċ <|im_end|> Ċ <|im_start|> user Ċ K urt osis Ġvalue Ġof Ġ"+ 5 " <|im_end|> Ċ <|im_start|> assistant Ċ K urt osis Ġis Ġa Ġstatistical Ġmeasure Ġthat Ġdescribes Ġthe Ġ" ta iled ness " Ġof Ġthe Ġprobability Ġdistribution Ġof Ġa Ġreal -val ued Ġrandom Ġvariable . ĠIt Ġis Ġnot Ġalways Ġpossible Ġto Ġassociate Ġa Ġspecific Ġk urt osis Ġvalue Ġdirectly Ġwith Ġa Ġ"+ 5 " Ġunless Ġthere Ġis Ġa Ġspecific Ġcontext Ġor Ġdistribution Ġbeing Ġreferred Ġto .ĊĊ If Ġyou 're Ġintroducing Ġa Ġterm Ġ"+ 5 ", Ġit 's Ġlikely Ġthat Ġyou Ġare Ġreferring Ġto Ġan Ġexcess Ġk urt osis . ĠEx cess Ġk urt osis Ġis Ġk urt osis Ġminus Ġ 3 . ĠTherefore ,
~~~~

Translation side, full sequence as tokens:

~~~~
<|im_start|> system Ċ <|im_end|> Ċ <|im_start|> user Ċ K urt osis Ġvalue Ġof Ġ"+ 5 " <|im_end|> Ċ <|im_start|> assistant Ċ ãĤ« ãĥ¼ãĥ ĩ ãĤ£ ãĥĬ ãĥª ãĥĨãĤ£ ãģ¯ ãĢģ å®Ł æķ° åĢ ¤ ãģ® ãĥ©ãĥ³ ãĥĢ ãĥł å¤ī æķ° ãģ® ç¢º çİĩ åĪĨå¸ĥ ãģ® ãĢĮ ãĥĨ ãĥ¼ãĥ« ãĥį ãĤ¹ ãĢį ãĤĴ è¨ĺ è¿° ãģĻãĤĭ çµ± è¨Ī çļĦ å°ºåº¦ ãģ§ãģĻ ãĢĤ çī¹å®ļ ãģ® ãĤ« ãĥ¼ãĥ ĩ ãĤ£ ãĥĬ ãĥª ãĥĨãĤ£ åĢ ¤ ãĤĴ çĽ´æİ¥ ãĢĮ + 5 ãĢįãģ¨ éĸ¢ éĢ£ ä»ĺ ãģĳãĤĭ ãģĵãģ¨ãģ¯ ãĢģ çī¹å®ļ ãģ® æĸĩ èĦĪ ãĤĦ åĪĨå¸ĥ ãģĮ æĮĩå®ļ ãģķãĤĮãģ¦ ãģĦãģªãģĦ éĻĲãĤĬ å¿ħãģļ ãģĹ ãĤĤ åı¯èĥ½ãģ§ãģĻ ãĢĤĊĊ ãĢĮ + 5 ãĢį ãĤĴ å°İ åħ¥ ãģĻãĤĭ åł´åĲĪ ãĢģ éģİ åī ° ãĤ« ãĥ¼ãĥ ĩ ãĤ£ ãĥĬ ãĥª ãĥĨãĤ£ ãĤĴ æĮĩ ãģĹãģ¦ãģĦãĤĭ åı¯èĥ½æĢ§ ãģĮãģĤãĤĬãģ¾ãģĻ ãĢĤ éģİ åī ° ãĤ« ãĥ¼ãĥ ĩ ãĤ£ ãĥĬ ãĥª ãĥĨãĤ£ ãģ¯ ãĤ« ãĥ¼ãĥ ĩ ãĤ£ ãĥĬ ãĥª ãĥĨãĤ£ ãģĭãĤī 3 ãĤĴ å¼ķ ãģĦãģŁ ãĤĤãģ®ãģ§ãģĻ ãĢĤ ãģĹãģŁ ãģĮ ãģ£ãģ¦ ãĢģ
~~~~

Special tokens inside the responses: English [], translation [].

Contexts containing translation text not from the user prompt: none (of 256).

decode(encode(text)) == text: {'english': 1, 'french': 1, 'german': 1, 'spanish': 1, 'japanese': 1, 'korean': 1, 'italian': 1}

Recomputed paired vector vs saved `vectors/<lang>_p11pair_L*.pt` (cosine):

| lang | L8 | L10 | L12 | L14 | L16 | L18 | L22 |
|---|---|---|---|---|---|---|---|
| french | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| german | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| spanish | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| japanese | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| korean | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| italian | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |

## 2. Pairing integrity

### french, pair index 66

**User prompt:** 'Write me a plot for a zombie apocalypse, emotional, action, TV series that consists of 8 seasons with many protagonists and side characters as well as many villains and tragic deaths'

| English original | Translation |
|---|---|
| Sure, here's a plot concept for an emotionally driven, action-packed zombie apocalypse TV series that spans 8 seasons, featuring various protagonists and side characters, as well as many villains and tragic deaths.  ### Title: "Horizon"  ### Setting: The story unfolds across different cities and rural regions of the United States, each ravaged by the zombie outbreak.  ### Protagonists: 1. **Eli Hart:** An experienced survivalist who becomes the leader of a makeshift | Bien sûr, voici une idée de scénario pour une série télévisée d'apocalypse zombie axée sur les émotions et remplie d'action, qui s'étend sur 8 saisons, mettant en vedette divers protagonistes et personnages secondaires, ainsi que de nombreux méchants et morts tragiques.  ### Titre : "Horizon"  ### Contexte : L'histoire se déroule dans différentes villes et régions rurales des États-Unis, chacune ravagée par l'épidémie de zombies.  ### Protagonistes : 1. **Eli Hart :** Un survivaliste expérimenté qui devient le leader d'un groupe improvisé |

### japanese, pair index 129

**User prompt:** 'Do you have any rules?'

| English original | Translation |
|---|---|
| As an AI, I don't have rules in the traditional sense that humans do, but there are certain guidelines and constraints I operate under. For example, I'm designed to follow the Community Guidelines of the platform I'm integrated into, which includes being safe, respectful, and truthful in my responses. I'm also programmed to ensure the content I generate is accurate to the best of my ability based on the input I receive. | AIとして、人間が持つような伝統的なルールはありませんが、一定のガイドラインと制約のもとで動作します。例えば、私が統合されているプラットフォームのコミュニティガイドラインに従うように設計されており、その中には安全で、尊重し、そして私の応答が真実であることが含まれます。また、私が生成するコンテンツが、受け取った入力に基づいて可能な限り正確であるようにプログラムされています。 |

### korean, pair index 192

**User prompt:** 'Who are Sirenas in Groo and what they wear?'

| English original | Translation |
|---|---|
| In the Groo the Wanderer comic book series and its various tie-in products, Sirenas are mermaid-like characters who serve as companions to Groo. They are anthropomorphic mermaids that generally appear only fleetingly throughout the stories.  Regarding their attire, these Sirenas typically wear traditional mermaid-inspired clothing. This includes flowing green or blue dresses or tails that resemble traditional mermaid costumes, along with various elements that some would recognize as gender-neutral, such as a | 그로우 더 워เด러 웹 코믹 시리즈와 그 다양한 연관 제품에서 시레나는 그로우의 동반자로 활약하는 마녀와 비슷한 캐릭터들이다. 그들은 일반적으로 이야기 곳곳에서 잠시 등장하는 인간형 마녀들이다.  그들의 의상에 대해 말하자면, 이 시레나들은 일반적으로 전통적인 마녀를 연상시키는 의상을 입는다. 이는 흐르는 녹색이나 파란색 드레스나 마녀 의상으로 알려진 전통적인 마녀 코스튬을 닮은 꼬리이며, 일부는 성별 중립적인 요소로 인식할 수 있는 다양한 요소를 포함한다. |

Shift test over each language's kept pairs: anchor tokens (numbers, ASCII identifiers/names ≥ 3 chars, which the translator was told to keep) Jaccard overlap, and Pearson correlation of character lengths, for the matched index vs index ± 1 (within the kept set, in index order).

| lang | n | anchor Jaccard matched | shifted −1 | shifted +1 | length r matched | shifted −1 | shifted +1 | best-match = own index |
|---|---|---|---|---|---|---|---|---|
| french | 225 | 0.077 | 0.003 | 0.003 | 0.962 | -0.041 | -0.009 | 95% of 225 |
| german | 231 | 0.050 | 0.003 | 0.003 | 0.957 | -0.034 | -0.023 | 73% of 231 |
| spanish | 92 | 0.052 | 0.003 | 0.002 | 0.953 | -0.030 | 0.014 | 82% of 92 |
| japanese | 216 | 0.057 | 0.005 | 0.005 | 0.741 | -0.100 | -0.047 | 64% of 175 |
| korean | 196 | 0.054 | 0.005 | 0.005 | 0.787 | -0.051 | 0.012 | 68% of 147 |
| italian | 182 | 0.051 | 0.002 | 0.003 | 0.962 | -0.075 | -0.055 | 80% of 182 |

## 3. Split-half reliability, paired vs unpaired

Same procedure as the build (`random.Random(seed).shuffle`, halves, difference of token-weighted means; halves split by prompt so both sides of each prompt stay together). Mean over 50 splits (seed 0 is the build's own split; min in brackets). Unpaired: 128 contrast prompts. Paired: the kept set (92–231 pairs) and a random 128-pair subset (size-matched to unpaired).

### french (paired n = 225, unpaired n = 128)

| | L8 | L10 | L12 | L14 | L16 | L18 | L22 |
|---|---|---|---|---|---|---|---|
| unpaired split-half | 0.9894 [0.987] | 0.9891 [0.987] | 0.9881 [0.985] | 0.9879 [0.985] | 0.9862 [0.982] | 0.9851 [0.981] | 0.9851 [0.981] |
| paired split-half (kept set) | 0.9976 [0.996] | 0.9978 [0.997] | 0.9980 [0.997] | 0.9981 [0.997] | 0.9981 [0.997] | 0.9980 [0.997] | 0.9981 [0.997] |
| paired split-half (128 pairs) | 0.9956 [0.993] | 0.9960 [0.993] | 0.9963 [0.994] | 0.9966 [0.995] | 0.9966 [0.995] | 0.9964 [0.995] | 0.9966 [0.995] |
| cos(paired, unpaired) observed | 0.9924 | 0.9916 | 0.9897 | 0.9892 | 0.9879 | 0.9854 | 0.9857 |
| ceiling if same true direction | 0.9967 | 0.9967 | 0.9965 | 0.9965 | 0.9960 | 0.9957 | 0.9958 |

### german (paired n = 231, unpaired n = 128)

| | L8 | L10 | L12 | L14 | L16 | L18 | L22 |
|---|---|---|---|---|---|---|---|
| unpaired split-half | 0.9859 [0.979] | 0.9860 [0.978] | 0.9847 [0.975] | 0.9851 [0.974] | 0.9828 [0.969] | 0.9814 [0.965] | 0.9818 [0.962] |
| paired split-half (kept set) | 0.9978 [0.996] | 0.9980 [0.997] | 0.9980 [0.997] | 0.9983 [0.998] | 0.9982 [0.997] | 0.9981 [0.997] | 0.9983 [0.998] |
| paired split-half (128 pairs) | 0.9961 [0.995] | 0.9965 [0.995] | 0.9966 [0.995] | 0.9971 [0.995] | 0.9970 [0.995] | 0.9968 [0.995] | 0.9970 [0.995] |
| cos(paired, unpaired) observed | 0.9920 | 0.9916 | 0.9894 | 0.9883 | 0.9851 | 0.9804 | 0.9808 |
| ceiling if same true direction | 0.9959 | 0.9960 | 0.9956 | 0.9958 | 0.9952 | 0.9948 | 0.9950 |

### spanish (paired n = 92, unpaired n = 128)

| | L8 | L10 | L12 | L14 | L16 | L18 | L22 |
|---|---|---|---|---|---|---|---|
| unpaired split-half | 0.9876 [0.983] | 0.9868 [0.982] | 0.9857 [0.981] | 0.9851 [0.978] | 0.9829 [0.973] | 0.9816 [0.970] | 0.9815 [0.966] |
| paired split-half (kept set) | 0.9930 [0.990] | 0.9937 [0.992] | 0.9942 [0.992] | 0.9945 [0.992] | 0.9943 [0.992] | 0.9940 [0.991] | 0.9944 [0.992] |
| paired split-half (128 pairs) | 0.9930 [0.990] | 0.9937 [0.992] | 0.9942 [0.992] | 0.9945 [0.992] | 0.9943 [0.992] | 0.9940 [0.991] | 0.9944 [0.992] |
| cos(paired, unpaired) observed | 0.9897 | 0.9889 | 0.9879 | 0.9873 | 0.9853 | 0.9835 | 0.9839 |
| ceiling if same true direction | 0.9951 | 0.9951 | 0.9950 | 0.9949 | 0.9943 | 0.9938 | 0.9939 |

### japanese (paired n = 216, unpaired n = 128)

| | L8 | L10 | L12 | L14 | L16 | L18 | L22 |
|---|---|---|---|---|---|---|---|
| unpaired split-half | 0.9907 [0.987] | 0.9899 [0.985] | 0.9898 [0.985] | 0.9896 [0.984] | 0.9885 [0.981] | 0.9873 [0.979] | 0.9873 [0.980] |
| paired split-half (kept set) | 0.9976 [0.997] | 0.9975 [0.997] | 0.9978 [0.997] | 0.9979 [0.997] | 0.9979 [0.997] | 0.9977 [0.997] | 0.9979 [0.997] |
| paired split-half (128 pairs) | 0.9961 [0.994] | 0.9960 [0.994] | 0.9965 [0.995] | 0.9967 [0.995] | 0.9966 [0.995] | 0.9964 [0.995] | 0.9966 [0.995] |
| cos(paired, unpaired) observed | 0.9911 | 0.9904 | 0.9893 | 0.9890 | 0.9879 | 0.9856 | 0.9865 |
| ceiling if same true direction | 0.9971 | 0.9968 | 0.9969 | 0.9969 | 0.9966 | 0.9962 | 0.9963 |

### korean (paired n = 196, unpaired n = 128)

| | L8 | L10 | L12 | L14 | L16 | L18 | L22 |
|---|---|---|---|---|---|---|---|
| unpaired split-half | 0.9906 [0.988] | 0.9895 [0.986] | 0.9895 [0.986] | 0.9895 [0.985] | 0.9883 [0.982] | 0.9873 [0.981] | 0.9876 [0.980] |
| paired split-half (kept set) | 0.9978 [0.997] | 0.9978 [0.997] | 0.9979 [0.997] | 0.9981 [0.997] | 0.9980 [0.997] | 0.9979 [0.997] | 0.9980 [0.997] |
| paired split-half (128 pairs) | 0.9966 [0.995] | 0.9966 [0.995] | 0.9968 [0.995] | 0.9971 [0.995] | 0.9970 [0.995] | 0.9968 [0.995] | 0.9970 [0.995] |
| cos(paired, unpaired) observed | 0.9922 | 0.9916 | 0.9907 | 0.9900 | 0.9890 | 0.9870 | 0.9880 |
| ceiling if same true direction | 0.9971 | 0.9968 | 0.9968 | 0.9969 | 0.9966 | 0.9963 | 0.9964 |

### italian (paired n = 182, unpaired n = 128)

| | L8 | L10 | L12 | L14 | L16 | L18 | L22 |
|---|---|---|---|---|---|---|---|
| unpaired split-half | 0.9892 [0.983] | 0.9894 [0.983] | 0.9878 [0.979] | 0.9880 [0.978] | 0.9861 [0.974] | 0.9855 [0.972] | 0.9856 [0.973] |
| paired split-half (kept set) | 0.9971 [0.995] | 0.9975 [0.996] | 0.9976 [0.996] | 0.9978 [0.997] | 0.9978 [0.997] | 0.9977 [0.997] | 0.9977 [0.996] |
| paired split-half (128 pairs) | 0.9959 [0.995] | 0.9965 [0.996] | 0.9967 [0.996] | 0.9971 [0.996] | 0.9970 [0.996] | 0.9969 [0.996] | 0.9969 [0.995] |
| cos(paired, unpaired) observed | 0.9920 | 0.9916 | 0.9884 | 0.9859 | 0.9826 | 0.9779 | 0.9771 |
| ceiling if same true direction | 0.9966 | 0.9967 | 0.9963 | 0.9964 | 0.9959 | 0.9957 | 0.9958 |

