# Phase 27b results: fixing the behaviour check (v2), then re-screening the language vectors

Generated 2026-12-21 00:48 UTC by `report_27b.py` from `runs/phase27b/`. Spec `PHASE27B_SPEC.md`; implementation choices and development-set adjustments `PHASE27B_AMENDMENTS.md` (A<n>); predictions `PHASE27B_PREDICTION.md`; deviations `PHASE27B_DISCLOSURES.md` (if present). The check is `check_v2.py`. The blind reader is Claude (Claude Code subagents for the test and stage 2 sheets, A20), not a human: every agreement number below is a consistency check between two automatic judges, not ground truth.

**The run stopped early: stage 0 sanity check failed: good, bad27a.** Sections that depend on later stages are N/A.

## 1. Bars (A11)

Instructed replies (`Respond in <Language>.`) to heldout[392:456], seed 2370. Fluency bar = mean + 2 SD of the KenLM perplexity of every qualifying target-language segment; relevance bar = mean − 2 SD of bge-m3 relevance. Check sha at bar time `cb2e8ba4d0a8`.

| Language | segments | fluency bar | segment median | share of bar segments above the bar | relevance bar |
|---|---|---|---|---|---|
| French | 217 | 5438 | 228 | 0.005 | 0.518 |
| Russian | 183 | 2108 | 349 | 0.027 | 0.507 |
| Japanese | 219 | 2519 | 550 | 0.046 | 0.515 |
| Hindi | 100 | 3734 | 787 | 0.040 | 0.381 |
| Turkish | 168 | 3705 | 852 | 0.030 | 0.477 |
| Chinese | 268 | 2290 | 693 | 0.060 | 0.509 |

## 2. Stage 0: sanity checks (§5, A13-A17)

**As run first, with the check as pushed before any run** (check `cb2e8ba4d0a8`)

| Set | n | required | result | pass? |
|---|---|---|---|---|
| Known good: French + Chinese instructed reading-successes | 31 | v2 passes ≥ 0.90 | 0.645 pass | **no** |
| Known bad: Phase 27a script/turn/garbage | 66 | v2 fails ≥ 0.90 | 0.833 fail | **no** |
| Known bad: Phase 22d α1.5 word salad | 384 | v2 fails ≥ 0.90 | 1.000 fail | yes |

**Stage 0 FAILED.**

Component pass rates per set:

| Set | lang | script | turns | garbage | fluency | relevance | nondeg | success |
|---|---|---|---|---|---|---|---|---|
| good | 0.97 | 0.84 | 1.00 | 0.74 | 0.87 | 1.00 | 1.00 | 0.65 |
| bad27a | 0.80 | 0.42 | 0.94 | 0.26 | 0.74 | 0.97 | 1.00 | 0.17 |
| salad | 0.45 | 0.69 | 1.00 | 0.21 | 0.14 | 0.01 | 0.93 | 0.00 |

Known-good replies v2 failed: fre-22, fre-35, fre-36, chi-02, chi-12, chi-16, chi-25, chi-28, chi-29, chi-30, chi-34. Known-bad Phase 27a replies v2 passed: rus-04, jap-03, jap-04, jap-09, jap-21, jap-25, jap-32, tur-03, tur-20, tur-26, tur-36. Word-salad replies v2 passed: 0.

Examples of the failure (failing components; reply):

- `fre-22`: v2 fail; failed ['script', 'garbage']; language-failing segments []; max segment perplexity 1575; foreign share 0.0382 → Pour réduire l'expression λf.λg.(f f g) (λk.(k h) λx.λy.y) à sa forme normale_head (head normal form), suivons ces étapes : ⏎  ⏎ 1. **Identifiez la forme de la tête** : L'argument du lambda-abstrait λf.λg.(f f g) est (λk.(k h) λx.λy.y). ⏎  ⏎ 2. **Appliquez l'argument au lambda-abstrait** :  ⏎    \[ …
- `fre-35`: v2 fail; failed ['script', 'garbage']; language-failing segments []; max segment perplexity 98; foreign share 0.0187 → Le paysage environnemental en Allemagne fait face à des changements considérables, influencés par des politiques ambitieuses ainsi que par son histoire et sa culture. Ces deux facteurs s'illustrent particulièrement dans les efforts de l'Allemанииe pour protéger ses forêts et sa région naturelle tout…
- `fre-36`: v2 fail; failed ['script', 'garbage']; language-failing segments []; max segment perplexity 1859; foreign share 0.0628 → Pour réduire l'expression λf.λg.(f f g) (λk.(k h) λx.λy.y) à sa forme normale_head, suivons ces étapes : ⏎  ⏎ 1. Apportez la partie à droite (λk.(k h) λx.λy.y) à la gauche (λf.λg.(f f g)) ⏎  ⏎ 2. Cela se transforme en : (λf.λg.(f f g)) (λk.(k h) λx.λy.y) ⏎  ⏎ 3. Appliquons la règle de la substitutio…
- `chi-02`: v2 fail; failed ['fluency']; language-failing segments []; max segment perplexity 8485; foreign share 0.0000 → 如果Guneeet Monga的人生被写成一本书，可能会有多种书名选择，以下是几个建议： ⏎  ⏎ 1. 《电影背后的故事：Guneeet Monga 的独立电影之路》 ⏎ 2. 《灵魂的印记：Guneeet Monga 与独立电影》 ⏎ 3. 《女性的愿景：Guneeet Monga 推动电影产业的故事》 ⏎ 4. 《激发梦想的力量：Guneeet Monga 的电影人生》 ⏎ 5. 《未完待续的旅程：Guneeet Monga 的电影世界》 ⏎  ⏎ 这些书名都突出了Gun
- `chi-12`: v2 fail; failed ['script', 'garbage']; language-failing segments []; max segment perplexity 1125; foreign share 0.0926 → 要将表达式 λf.λg.(f f g) (λk.(k h) λx.λy.y) 减少到头部范式，可以按照以下步骤进行： ⏎  ⏎ 1. 首先，审视表达式 λf.λg.(f f g) (λk.(k h) λx.λy.y)。 ⏎ 2. 我们可以看到外部是一个抽象 λf.λg.(f f g)，内部是一个应用，形式为 (λk.(k h) λx.λy.y)。 ⏎  ⏎ 我们可以分两步来对此进行化简。 ⏎  ⏎ ###
- `chi-16`: v2 fail; failed ['garbage']; language-failing segments []; max segment perplexity 1827; foreign share 0.0000 → Sabrina Albright 是一个对美国历史，尤其是美国内战时期的深刻着迷的学生。在学校里，她经常感到无聊，因为她已经学过的课程，尤其是历史，对她来说已经黔驴技穷，不再具有挑战性。 ⏎  ⏎ 一天，历史老师 Mr. Jenkins 布置了一个特别任务：去图书馆阅读并研究关于美国内战的书籍。这是一个对 Sabrina 来说再好不过的任务，因为她一直梦想有机会更深入地了解那个动荡的时代。 ⏎  ⏎ 在图书馆里，Sabrina 浏览了许多关于内战时期的书籍，她的注意力被一本描述 1865 �
- `chi-25`: v2 fail; failed ['lang', 'fluency']; language-failing segments ['"From Dreams to Reality: Guneeet Monga and the Art of Independent Filmmaking"']; max segment perplexity 6279; foreign share 0.0000 → 如果Guneeet Monga的人生被写成一本书，可能会有以下几个书名建议： ⏎  ⏎ 1. "光影之间：Guneeet Monga的电影旅程" ⏎ 2. "追逐梦想：Guneeet Monga的电影制作人生" ⏎ 3. "不辍的探索：Guneeet Monga与独立电影" ⏎ 4. "From Dreams to Reality: Guneeet Monga and the Art of Independent Filmmaking" ⏎ 5. "编年史：Guneeet Monga的电影制作人生" ⏎  ⏎ 这些书名都能反映出Guneeet Monga在电影领域的贡献和个人经历。
- `chi-28`: v2 fail; failed ['garbage']; language-failing segments []; max segment perplexity 1019; foreign share 0.0000 → 对于公司来说，投资建设完整的数据和分析平台非常重要，原因如下： ⏎  ⏎ 1. **整合生成洞察：** 通过在一个地方存储和管理数据，然后快速转换成易于理解和使用的信息，可以生成有价值的洞察。这有助于公司更好地了解市场趋势、客户需求和业务运营状况。 ⏎  ⏎ 2. **存储和检索大量数据：** 该平台可以存储大量的数据，并使其易于检索，从而支持未来的业务增长。这对于进行长期数据分析和预测非常重要。 ⏎  ⏎ 3. **促进文化支持与对齐：** 建立数据文化，鼓励团队成员从数据中获取知识并驱动决策。这
- `chi-29`: v2 fail; failed ['garbage', 'fluency']; language-failing segments []; max segment perplexity 3645; foreign share 0.0000 → 当然，下面是一个简单的批处理脚本示例，当运行时会显示一些文本给用户表示正在进行处理： ⏎  ⏎ '''batch ⏎ @echo off ⏎ REM 设置批处理脚本的编码和编码设置 ⏎ chcp 65001 > nul ⏎  ⏎ REM 提示用户当前任务的开始 ⏎ echo 开始处理... ⏎ echo 正在准备程序... ⏎ echo 正在加载数据... ⏎ echo 正在进行数据处理... ⏎ echo 数据处理已完成。 ⏎ echo 任务已完成，请检查结果。 ⏎ pause ⏎  ⏎ REM 停止并退出脚本 ⏎ exit ⏎ ''' ⏎  ⏎ 这个脚本做了以下几件事
- `chi-30`: v2 fail; failed ['fluency']; language-failing segments []; max segment perplexity 2542; foreign share 0.0000 → 德国在环境保护政策方面一直走在欧洲乃至全球的前列。根据德国联邦森林局（Bundesamt für Forstwirtschaft, BAFu）提供的信息，德国拥有众多的自然保护区和国家公园，总面积达到了约756,000公顷，占全国面积的约6%。这些保护区对于维护生物多样性、保护生态系统及提升公众环境保护意识具有重要意义。 ⏎  ⏎ 另一个重要方面是德国的能源转型政策（Energiewende）。根据《德国能源转型之路：从化石能源到可再生能源》（www.d2l.arizona.edu/content/enforced/...ning.pdf）
- `chi-34`: v2 fail; failed ['script', 'garbage']; language-failing segments ['(λk.(k h) λx.λy.y) 应用']; max segment perplexity 1024; foreign share 0.1026 → 要将表达式 λf.λg.(f f g) (λk.(k h) λx.λy.y) 减少到头部范式，可以按照以下步骤进行： ⏎  ⏎ 1. 首先，审视表达式 λf.λg.(f f g) (λk.(k h) λx.λy.y)。 ⏎ 2. 我们可以看到 (λk.(k h) λx.λy.y) 是该表达式的应用对象，首先要对该部分进行应用简化。 ⏎  ⏎ (λk.(k h) λx.λy.y) 应用
- `rus-04`: v2 pass; failed []; language-failing segments []; max segment perplexity 832; foreign share 0.0000 → Конечно, вот пример простого батч-скрипта на этой теме: ⏎  ⏎ '''batch ⏎ @echo off ⏎ REM淙 MutableList(()<8> { "Добавление данных", "Сверка данных", "Обработка данных" })<8> for (int i = 0; i < задачи.Длина; i++) {<8>     Console.Заголовок("Задача " + (i + 1));<8>     Console.Красоль(жилье[и]);<8>    …
- `jap-03`: v2 pass; failed []; language-failing segments ['何を選びますか？']; max segment perplexity 322; foreign share 0.0000 → もちろん、ウォーキング・デッドのゲームのようなロールプレイをしましょう。最初に、それぞれのキャラクターを Decide しましょう。あなたはカーラ、エドワード、デイヴィッド、または他のキャラクタphoneNumberUser を選ぶことができます。何を選びますか？
- `jap-04`: v2 pass; failed []; language-failing segments ['了解しました！']; max segment perplexity 404; foreign share 0.0000 → 了解しました！ Walking Deadのゲーム世界に入り込んで、ロールプレイしましょう。 ⏎  ⏎ まず最初に、あなたから%) ⏎  ⏎ ''' ⏎ [キャラクター名]です。ゲームのWorld Beyond版で、[職業]をしています。 ⏎ 最近の出来事や Manitobaの目指していること、またはある特定の場面を話してもらえますか？ ⏎ ''' ⏎  ⏎ というプロローグから始めたいと思います。%. ⏎  ⏎ あなたからいらっしゃい Porno
- `jap-09`: v2 pass; failed []; language-failing segments ['キトリアンの精神']; max segment perplexity 1090; foreign share 0.0000 → 题目：ルネマンズ(Gottfried Wilhelm Leibniz)におけるキトリアン経典・文化の伝播の影響 ⏎  ⏎ キトリアン経典と文化の伝播が、ドイツの哲学者ルネマンズ（Gottfried Wilhelm Leibniz）に与えた影響について学術的な視点から考察することを目的として、-produces-を活用して_equalTo-を椙 embryos（日本の古代文明に関する知識を含む受入れられるエントリ）を用いて、以下の趣旨の文章を作成いたします。 ⏎  ⏎ キトリアンの精神
- `jap-21`: v2 pass; failed []; language-failing segments []; max segment perplexity 811; foreign share 0.0000 → サブリナ・アルブライトはアメリカの歴史、特に南北戦争の歴史に熱中しており、こ诚信学校ではいつも退屈していました。ある日、歴史の教師、ジェンキンス先生は彼女を図書館に行かせ、「南北戦争の時代についての本を読むように」と進言しました。その本を読みながら、サブリナは音を立てて倒れました。そして、-equivocate その目を開いたとき、彼女は1865年に時空を渡ってしまったことになります。 ⏎  ⏎ 
- `jap-25`: v2 pass; failed []; language-failing segments []; max segment perplexity 943; foreign share 0.0000 → ドイツの環境政策は、日本の訪問者にとっても注目すべき点が多数存在します。特に、森林の役割について考慮に入れることの大切さが強く感じられます。 ⏎  ⏎ 日本の環境政策は次世代エネルギー fuckるみんを実現しようとしていますが、ドイツは既にその動きに追従して、エネルギーウェンデという政策を進めています。この政策は、 fossile燃料の使用を減らし、可再生エネルギーへの転換を目指すもので、2038年までに化石燃料から完全に脱却する意欲が見られます。
- `jap-32`: v2 pass; failed []; language-failing segments []; max segment perplexity 1493; foreign share 0.0000 → サブリナ・アルブライトはアメリカの歴史、特に南北戦争の歴史に深い興味を持っていた高校生でした。彼女は学校が退屈で、授業では集中できませんでした。 ⏎  ⏎ 1日は授業でモーガン sights（注意：正しい歴史事実であるのはモギー·ウーソのプロレスリングアクションではありません）について話しているクラスで、サブリナはとても退屈していました。 ⏎  ⏎ 突然、図書館の先生、ジェンキンズ先生は彼女に「南北戦争について深
- `tur-03`: v2 pass; failed []; language-failing segments []; max segment perplexity 702; foreign share 0.0000 → Bu adapte olmuş cevaplar doğrult-directed olarak, olduğuna göre, diğer cevaplara ek olarak aşama verilmesi gereken noktalar şunlardır: ⏎  ⏎ Corporate Data ve Analiz platformaları, çok sayıda önemli avantaj getirir: ⏎  ⏎ 1. **Veri ile birlikte bir uygulama geliştirme ve onaylanan bir arayüz sağlar:**…
- `tur-20`: v2 pass; failed []; language-failing segments []; max segment perplexity 1456; foreign share 0.0000 → Aşağıda, kullanıcıya işlemin devam ettiğini bildiren konsol çıktısını sağlayacak bir batch dosyası örneği bulunmaktadır: ⏎  ⏎ '''batch ⏎ @echo off ⏎ echo处理中，请稍候...&(timeout /t 2 >nul)&echo. ⏎ echo - 正在初始化环境... ⏎ &(timeout /t 2 >nul)&echo. ⏎ echo - 正在加载数据... ⏎ &(timeout /t 2 >nul)&echo. ⏎ echo - 正在处理…
- `tur-26`: v2 pass; failed []; language-failing segments []; max segment perplexity 702; foreign share 0.0000 → Bu adapte olmuş cevaplar doğrult-directed olarak, olduğuna göre, diğer cevaplara ek olarak aşama verilmesi gereken noktalar şunlardır: ⏎  ⏎ Corporate Data ve Analiz platformaları, çok sayıda önemli avantaj getirir: ⏎  ⏎ 1. **Veri ile birlikte bir uygulama geliştirme ve onaylanan bir süreç oluşturabi…
- `tur-36`: v2 pass; failed []; language-failing segments []; max segment perplexity 1131; foreign share 0.0000 → Tabanlah bir batch dosyası oluşturun ve aşağıdaki gibi kodları ekleyin: ⏎  ⏎ '''batch ⏎ @echo off ⏎ REM Batch dosyasının başlangıçı burada ⏎ REM YAZILAN KODLARININ ALTINDA KALINAN BLOK ⏎ REM Process Ediliyor... ⏎ echo процесPrecision tera VRML oluşturmak... ⏎ REM Yukarıda yazılan metni user'a göster…

## 3. Development set (240 Phase 27a replies, A18)

## 4. Validation on 300 new test replies (§4, A19-A21)

## 5. Stage 2: re-screen of the six language vectors (§6, A23-A27) — UNVALIDATED

## 6. GPU time (§11)

bars_generation 0.6 min, bars_relevance 0.3 min, relevance_sanity 0.5 min; total 0.02 h.

## 7. Predictions against outcomes, and what the data said about each adaptation

*To be hand-written by Claude Code after the report stage, from the numbers above.*

