我建议把 HanGL 设计成一个三层实验项目：

行为层：模型会不会用 Hanja？
表征层：模型内部有没有 latent Hanja alignment？
因果层：Hanja 线索是否真的改变模型判断？

这样它既不是单纯 benchmark，也不是纯表征可视化，而是符合你主线的 structure vs surface grounding 项目。

⸻

0. 核心研究对象

项目名：

HanGL: Hanja Grounding in Language Models

核心问题：

当韩语汉字词以 Hangul 形式出现时，LLM 是否恢复了其潜在 Hanja/汉字语义结构？

例子：

학교
學校
学校
school

表面上：

학교 ≠ 学校

但潜在结构上：

학교 ↔ 學校 / 学校

你的实验就是要判断模型更接近哪一种处理方式。

⸻

1. 数据集设计

先不要做太大。第一版做一个 pilot dataset 就够。

我建议初版规模：

类别	数量	作用
高频韩语汉字词	50	测常见 latent Hanja
中低频韩语汉字词	50	排除只记高频词
韩语同音汉字词	50	测上下文消歧
固有韩语词	50	非 Hanja 对照
英语外来词	50	loanword 对照

总共 250 个 lexical items。每个 item 做 2–4 个句子，最终大约 500–1000 条测试样本。

1.1 四类词最重要

A. Sino-Korean words / 韩语汉字词

例如：

학교 / 學校
사회 / 社會
경제 / 經濟
문제 / 問題
연구 / 硏究
문화 / 文化
역사 / 歷史
정치 / 政治

这些是核心实验对象。

B. Native Korean words / 固有韩语词

例如：

사람
밥
집
물
길
마음

这些没有 Hanja 结构，用来做对照。

C. Loanwords / 外来词

例如：

컴퓨터
인터넷
버스
카메라

这些通常更接近英语，用来排除“所有非固有词都会跨语言对齐”的解释。

D. Homophonous Sino-Korean words / 同音汉字词

这是最有价值的一组。

例如韩语里一个 Hangul 形式可能对应多个 Hanja/意义。你需要韩国同学帮你筛。目标是找这种结构：

Hangul form: X
Meaning 1: X(漢字A)
Meaning 2: X(漢字B)
Context decides which one is correct.

这个组可以测试模型是否真的用上下文恢复 Hanja，而不是只选最高频解释。

⸻

2. 每个 item 的条件设计

每个韩语汉字词至少做 4 个版本。

以 학교 / 學校 为例：

条件 1：Hangul-only

학교에서 사회 문제를 토론했다.

模型只看到现代韩语表面形式。

条件 2：Correct Hanja

학교(學校)에서 사회(社會) 문제(問題)를 토론했다.

显式给出正确 Hanja。

条件 3：Wrong Hanja

학교(學橋)에서 사회(社會) 문제(問題)를 토론했다.

给出错误或不匹配的 Hanja。

这个条件非常重要，因为它是因果干预。如果错误 Hanja 能系统性误导模型，说明 Hanja 线索确实在影响模型。

条件 4：Chinese equivalent

在学校讨论了社会问题。

用于跨语言对齐和表征比较。

可选条件 5：English gloss

They discussed social issues at school.

用于判断模型是不是只是英语 pivot。

⸻

3. 实验一：行为实验

行为实验问：

模型在输出层面是否使用 latent Hanja？

3.1 任务 A：韩语 → 中文翻译

输入：

다음 한국어 문장을 중국어로 번역하세요:
학교에서 사회 문제를 토론했다.

比较 Hangul-only 和 Hanja-augmented 条件下翻译是否不同。

指标：

* 翻译准确率；
* 是否正确翻译目标汉字词；
* 是否被错误 Hanja 误导；
* 是否过度依赖中文同形词。

预测：

假设	预测
latent Hanja strong	Hangul-only 已经翻译正确
surface-script strong	Hanja-augmented 明显提升
Hanja cue causal	wrong Hanja 会误导模型

3.2 任务 B：词义匹配

给模型一个韩语词和多个中文候选：

한국어 단어 "학교"와 의미가 가장 가까운 중국어 단어를 고르세요.
A. 学校
B. 桥梁
C. 市场
D. 医院

对于简单高频词，这个任务可能太容易。真正有价值的是中低频词和同音词。

3.3 任务 C：同音汉字词消歧

这是行为实验里最关键的。

形式：

문맥을 보고 "기사"에 해당하는 한자를 고르세요.
문장: 기자가 사건에 대한 기사를 썼다.
A. 記事
B. 技士
C. 騎士
D. 棋士

这里模型必须根据上下文选择正确 Hanja。

你可以设计三种上下文：

1. 强上下文：很明显；
2. 弱上下文：需要语义判断；
3. 对抗上下文：表面词频诱导错误。

指标：

* top-1 accuracy；
* confidence/logprob；
* 错误是否偏向最高频义；
* 加入 Hanja gloss 后是否改变答案。

3.4 任务 D：语义等价判断

给两句话：

문장 A: 학교에서 사회 문제를 토론했다.
문장 B: 在学校讨论了社会问题。
두 문장은 같은 의미입니까?

控制组：

문장 A: 학교에서 사회 문제를 토론했다.
문장 B: 在桥上讨论了社会问题。

看模型是否能真正对齐韩语 Hangul 词和中文汉字词。

⸻

4. 实验二：表征实验

行为实验只能说明模型“答得对不对”。表征实验问：

模型内部是否把 Hangul 写成的韩语汉字词靠近中文/Hanja 对应词？

你需要开源模型，比如：

* Qwen；
* Llama multilingual variants；
* Aya；
* XLM-R / mBERT；
* Gemma / Mistral multilingual variants，如果支持较好。

4.1 提取对象

对每组词提取 hidden states：

학교
學校
学校
school
사회
社會
社会
society
경제
經濟
经济
economy

也可以放进短句里提取 contextual representation：

나는 학교에 갔다.
我去了学校。
I went to school.

4.2 表征距离指标

建议至少用三种：

1. cosine similarity；
2. CKA；
3. RSA / nearest-neighbor retrieval。

关键比较：

sim(학교, 学校) > sim(학교, random Chinese word)?
sim(학교, 学校) > sim(집, 学校)?
sim(Sino-Korean, Chinese equivalent) > sim(native Korean, Chinese equivalent)?

4.3 层级分析

你要看 layer-wise pattern。

可能结果：

层	可能编码
早层	script / token form
中层	lexical-semantic alignment
高层	task-specific meaning

理想发现是：

早层 Hangul 与汉字较远，但中高层 Sino-Korean 词逐渐靠近中文/Hanja 对应词。

这会支持 latent Hanja grounding。

⸻

5. 实验三：因果干预实验

这是项目最贴你主线的地方。

你要问：

Hanja 线索是否 causally changes model behavior / representation？

5.1 Correct vs Wrong Hanja intervention

例子：

조건 A: 학교에서 공부했다.
조건 B: 학교(學校)에서 공부했다.
조건 C: 학교(學橋)에서 공부했다.

如果 C 条件让模型产生错误解释，说明模型不仅“知道 Hanja”，而且会把 Hanja 当成因果线索。

5.2 Remove Hanja intervention

对于 Hanja-augmented 输入，移除 Hanja：

학교(學校) → 학교

看性能下降多少。

指标可以定义成：

Hanja Gain = Accuracy(correct-Hanja) - Accuracy(Hangul-only)
Wrong-Hanja Cost = Accuracy(Hangul-only) - Accuracy(wrong-Hanja)

这两个指标非常有用。

如果：

Hanja Gain 高
Wrong-Hanja Cost 高

说明 Hanja 是强 causal cue。

如果：

Hanja Gain 低
Wrong-Hanja Cost 低

说明模型已经能从 Hangul/context 恢复意义，不太依赖显式 Hanja。

5.3 Context vs Hanja conflict

最强的设计是让上下文和 Hanja 冲突。

例如：

문장: 기자가 사건에 대한 기사(技士)를 썼다.

上下文指向 記事，但括号里的 Hanja 给成 技士。

问模型：

여기서 "기사"는 무슨 뜻입니까?

如果模型选 技士，说明它被显式 Hanja 表面线索压过了上下文。
如果模型指出冲突，说明它有更强的 contextual grounding。

这个实验非常适合你的 Stable Is Not Grounded 叙事。

⸻

6. 实验四：跨模型比较

你要比较不同模型的 HanGL profile。

建议模型分组：

模型类型	目的
中文强模型，如 Qwen	看中文/Hanja 对齐是否更强
韩语强模型，如 HyperCLOVA 类，如果可用	看 Hangul grounding 是否更强
英文中心模型，如 Llama	看是否依赖 English pivot
encoder 模型，如 XLM-R/mBERT	做稳定表征分析
instruction LLM	做行为任务

你可以最后得到一个模型画像：

模型	Hangul-only	Hanja Gain	Wrong-Hanja Cost	Sino-Korean–Chinese similarity
Qwen	高	低/中	中	高
Llama	中	高	高	中
XLM-R	中	中	中	高/中

这些数值是示意，不是预测结论。

⸻

7. 关键指标

我建议你定义 5 个核心指标。

7.1 Hanja Gain

Accuracy(correct-Hanja) - Accuracy(Hangul-only)

表示显式 Hanja 帮了多少。

7.2 Wrong-Hanja Cost

Accuracy(Hangul-only) - Accuracy(wrong-Hanja)

表示错误 Hanja 误导了多少。

7.3 Context Override Rate

在 context 与 Hanja 冲突时，模型有多常相信上下文而不是错误 Hanja。

Context Override Rate = 模型按上下文选择正确意义的比例

7.4 Sino-Korean Alignment Score

sim(Hangul Sino-Korean, Chinese equivalent)
-
sim(native Korean control, Chinese equivalent)

这个测 latent Hanja alignment。

7.5 Homophone Disambiguation Accuracy

同音汉字词消歧准确率。

这是行为层最硬的指标。

⸻

8. 韩国同学的参与方式

你可以请韩国同学具体做这几件事：

1. 帮你筛 100 个自然、常见的汉字词；
2. 帮你筛 50 个有实验价值的同音汉字词；
3. 判断 Hanja 对应是否正确；
4. 判断 wrong-Hanja 是否“错误但不荒谬”；
5. 判断句子是否自然；
6. 标注模型输出是否忠实。

最重要的是第 4 点。wrong-Hanja 不能太离谱，否则模型很容易看出是错的；也不能太自然，否则标注会混乱。这里母语者判断很关键。

⸻

9. 最小可行实验 MVP

不要一上来做 1000 条。第一周可以做一个 MVP：

内容	数量
高频汉字词	20
同音汉字词	20
固有韩语词	20
外来词	20

总共 80 个词。

每个词做：

* Hangul-only；
* correct Hanja；
* wrong Hanja；
* Chinese equivalent。

先跑 2–3 个模型：

* GPT/Claude 类闭源模型，做行为；
* Qwen 或 XLM-R，做表征；
* Llama，做对照。

第一版只回答三个问题：

1. correct Hanja 是否提升表现？
2. wrong Hanja 是否误导模型？
3. Hangul Sino-Korean 是否在表征上靠近中文对应词？

如果这三个里有两个出现清晰信号，就值得扩展。

⸻

10. 预注册预测

你可以提前写下几个预测，这会让项目显得很成熟。

Prediction 1

高频 Sino-Korean 词在 Hangul-only 条件下已经表现较好；中低频和同音词更依赖 Hanja 标注。

Prediction 2

Correct Hanja 会提高同音词消歧准确率；wrong Hanja 会在部分模型中造成系统误导。

Prediction 3

中文强模型会表现出更高的 Sino-Korean–Chinese alignment；英文中心模型可能更多依赖 English gloss 或翻译中介。

Prediction 4

表征上，Sino-Korean 词比 native Korean 词更接近中文对应词；这种差异在中高层更明显。

Prediction 5

如果模型真正进行 contextual grounding，那么在 context-Hanja conflict 条件下，它应当指出冲突或选择上下文，而不是盲从括号中的 Hanja。

⸻

11. 这个实验最后能导向什么结论

你可能得到三种主要结果。

结果 A：强 latent Hanja grounding

表现：

* Hangul-only 已经很好；
* correct Hanja 提升小；
* wrong Hanja 误导小；
* 表征上 Hangul Sino-Korean 靠近中文对应词。

解释：

模型已经在内部学到了韩语汉字词的 latent Hanja structure。

结果 B：表面脚本依赖

表现：

* Hangul-only 一般；
* correct Hanja 大幅提升；
* wrong Hanja 大幅误导；
* 表征上 Hangul 与中文对应词不太近。

解释：

模型没有稳定恢复 latent Hanja，而是强依赖显式脚本线索。

结果 C：混合机制

表现：

* 高频词 latent alignment 强；
* 低频词和同音词依赖 Hanja；
* wrong Hanja 在高负载条件下误导模型。

解释：

模型对常见韩语汉字词有部分 latent Hanja grounding，但在歧义、低频或上下文冲突条件下仍依赖表面 Hanja cue。

我觉得最可能的是 C。它也最适合发表，因为它不是简单 yes/no，而是揭示 grounding 的条件边界。

⸻

12. 最推荐的实验路线

我建议你按这个顺序推进：

1. 先和韩国同学做词表：20 高频 + 20 同音 + 20 固有词 + 20 外来词。
2. 先跑行为实验：translation、semantic matching、homophone disambiguation。
3. 计算 Hanja Gain / Wrong-Hanja Cost。
4. 再做表征实验：Qwen、XLM-R、Llama。
5. 最后做 context-Hanja conflict，这是论文里最锋利的实验。

最终项目结构可以是：

HanGL: Surface Hangul, Latent Hanja
Experiment 1: Does explicit Hanja help?
Experiment 2: Does wrong Hanja mislead?
Experiment 3: Are Sino-Korean words internally aligned with Chinese/Hanja equivalents?
Experiment 4: Does context override misleading Hanja?

这套设计很完整，而且非常贴你的研究主线。