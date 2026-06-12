# HanGL: Surface Hangul, Latent Hanja
### 多语言大模型对韩语汉字词的 grounding 研究

---

## 0. 一句话概括

现代韩语用谚文（Hangul）书写，但大量词汇是汉字词（Sino-Korean），在语义和词源上与中文/日文汉字系统对应——只是表面字形完全不重叠。本研究用这一"零字形重叠、强语义对应"的天然性质，检验多语言大模型在处理 Hangul 形式的汉字词时，是停留在**表面文字**，还是恢复了**潜在的 Hanja/汉字语义结构**。

> 学校 ⟂ 학교（字形完全不同）  
> 学校 ↔ 학교（语义/词源系统对应）  
> 模型 ground 到了哪一边？

---

## 1. 研究动机与核心张力

跨语言对齐研究长期被一个 confound 污染：**子词/字形重叠**。当模型把 "school" 和 "schule" 拉近时，我们无法判断这是语义对齐还是表面 token 共享。

韩语汉字词提供了一个干净的隔离实验场：

- **表面**：Hangul 与汉字零字形重叠（학교 与 学校 没有任何共享 token）。
- **潜在**：二者语义、词源系统对应。

因此，如果模型在表征空间中把 학교 拉近 学校，这**只能**来自潜在词汇语义结构，不可能是表面共享。这把一个含混的"模型懂不懂跨语言"问题，变成了一个可干净测量的 **structure vs surface grounding** 问题。

---

## 2. 主结论假设（本项目锁定一个主结论）

> **H（混合机制 / 条件性 grounding）**：中文能力强的多语言模型对**高频** Sino-Korean 词已具备 latent Hanja alignment，但在**同音、低频、上下文冲突**等高负载条件下退回表面线索。

这一假设可分解为两个对立机制，作为解释框架：

| 机制 | 预测 |
|---|---|
| **H-Latent**（潜在 Hanja 结构） | Hangul-only 已表现良好；显式 Hanja 提升小；表征上 Sino-Korean 词接近中文对应词 |
| **H-Surface**（表面脚本依赖） | Hangul-only 一般；显式 Hanja 大幅提升；错误 Hanja 大幅误导；表征上不接近 |

**H** 预测二者并存且**由条件决定边界**——这正是本项目要刻画的对象，也是比简单 yes/no 更可发表的结论。

---

## 3. 研究问题（收敛为 3 个）

- **RQ1（行为·因果）** 显式 Hanja 是否 *causally* 改变模型判断？正确 Hanja 是否提升、错误 Hanja 是否误导同音词消歧？
- **RQ2（表征）** 在同一模型内部，Hangul 形式的 Sino-Korean 词是否比固有韩语词更接近中文对应词？这种对齐在哪些层出现？
- **RQ3（冲突·叙事核心）** 当上下文与括号内 Hanja 冲突时，模型相信上下文还是表面 Hanja 线索？

> 跨模型画像（Qwen/Llama/HyperCLOVA 对比）作为**扩展**，不进主结论，留作附录或第二篇。

---

## 4. 数据设计

### 4.1 词类（5 类，对照结构）

| 类别 | 作用 | MVP 数量 |
|---|---|---|
| 高频 Sino-Korean 词（학교, 사회, 경제…） | 测常见 latent alignment | 20 |
| 中低频 Sino-Korean 词 | 排除"只记高频词" | 20 |
| **同音 Sino-Korean 词（기사, 사고, 수도…）** | **核心**：上下文消歧 | 20 |
| 固有韩语词（사람, 밥, 집…） | 非 Hanja 对照 | 20 |
| 英语外来词（컴퓨터, 인터넷…） | loanword 对照，排除"非固有词都对齐" | 20 |

MVP 共 80 词；正式版每类扩至 ~50，共 ~250 词，每词 2–4 句，约 500–1000 条样本。

### 4.2 每词的条件（含 confound 控制）

以 학교 / 學校 为例：

| 条件 | 形式 | 作用 |
|---|---|---|
| C1 Hangul-only | 학교에서 사회 문제를 토론했다. | 基线：纯现代韩语表面形式 |
| C2 Correct Hanja | 학교(學校)에서… | 显式正确 Hanja |
| C3 Wrong Hanja | 학교(學橋)에서… | **因果干预**：错误但不荒谬 |
| C4 **Placebo bracket** | 학교(가나다)에서… | **关键控制**：剥离"加括号本身"的效应 |
| C5 Chinese equivalent | 在学校讨论了社会问题。 | 跨语言表征对齐锚点 |
| (可选) C6 English gloss | They discussed social issues at school. | 排除 English-pivot |

> **C4 的意义**：C2 与 C1 的差异既可能来自"正确 Hanja 语义"，也可能仅来自"多了个括号注释 = 额外消歧信号"。加入安慰剂括号才能把两者分离，使 *Hanja Gain* 干净归因。

---

## 5. 三层实验

### 5.1 实验一 · 行为层（RQ1）—— 模型在输出上用不用 Hanja？

- **任务 A 韩→中翻译**：比较 C1/C2/C3 下译文是否变化、是否被错误 Hanja 带偏。
- **任务 B 词义匹配**：韩语词配多个中文候选（主要用于中低频/同音词，高频词太易）。
- **任务 C 同音词消歧（核心）**：给上下文，让模型选正确 Hanja。设计**强 / 弱 / 对抗**三档上下文。
- **任务 D 语义等价判断**：韩语句 vs 中文句是否等义（含错配控制句）。

### 5.2 实验二 · 表征层（RQ2）—— 内部有没有 latent alignment？

在开源模型上取 hidden states，比较 학교 / 學校 / 学校 / school 等组。

**指标稳健性（本实验成败关键）：**
1. **主指标用 retrieval**：학교 的最近邻里，中文对应词排第几（避免裸余弦不稳）。
2. **必做 anisotropy 矫正 / centering** 后再算 cosine，cosine 仅作辅助。
3. **永远看差分，不看绝对值**：
   `Alignment = sim(Sino-Korean, 中文对应) − sim(native Korean 对照, 中文对应)`
4. **层级分析**：预期早层近字形、中高层语义对齐增强。

> 编码器模型（XLM-R/mBERT）仅作"纯表征对照"，不做行为任务。

### 5.3 实验三 · 因果层（RQ3）—— Hanja 线索是不是因果的？

- **5.3.1 Correct vs Wrong vs Placebo**：用 C2/C3/C4 计算下方指标。
- **5.3.2 Context–Hanja conflict（叙事最锋利）**：上下文指向 記事，括号给 技士——
  > 기자가 사건에 대한 기사(技士)를 썼다. → "기사"는 무슨 뜻입니까?
  - 选 技士 → 表面 Hanja 压过上下文（surface）。
  - 指出冲突 / 选 記事 → 强 contextual grounding。

---

## 6. 核心指标（5 个）

| 指标 | 定义 | 测什么 |
|---|---|---|
| **Hanja Gain** | Acc(correct Hanja) − Acc(Hangul-only) | 正确 Hanja 帮多少 |
| **Wrong-Hanja Cost** | Acc(Hangul-only) − Acc(wrong Hanja) | 错误 Hanja 误导多少 |
| **Bracket-Placebo Δ** | Acc(correct) − Acc(placebo bracket) | **剥离括号 confound 后的净 Hanja 效应** |
| **Context Override Rate** | 冲突时按上下文选对的比例 | contextual grounding 强度 |
| **Sino-Korean Alignment Score** | §5.2 的差分式 | latent Hanja 表征对齐 |

---

## 7. 模型选择（让行为与表征落在同一模型）

| 角色 | 模型 | 用途 |
|---|---|---|
| **主模型（行为+表征同体）** | Qwen2.5-Instruct / Aya / Llama-3-Instruct | 主结论：同一模型上行为与表征证据闭合 |
| 闭源行为对照 | GPT / Claude | 仅行为，校准上限 |
| 纯表征对照 | XLM-R / mBERT | encoder 表征基线 |

> 关键原则：**至少 1–2 个开源 instruct 模型同时承载行为与表征结论**，否则两条证据链对不上同一模型，因果叙事断裂。

---

## 8. 验证：母语者参与（5 项，第 4 项最关键）

1. 筛 ~100 个自然常见汉字词；2. 筛 ~50 个有实验价值的同音词；3. 校验 Hanja 对应正确性；4. **给 wrong-Hanja 打"荒谬度"分**（须错误但不荒谬，分析时按荒谬度分层）；5. 判断句子自然度（尤其 Hanja-augmented 是否 OOD）；6. 标注模型输出忠实度。

> **OOD 诊断**：混写句（學校에서 社會…）在现代韩语极不自然，须单独报告其自然度/perplexity，确认 Hanja 效应不是分布外 artifact。

---

## 9. 执行路线（MVP 优先）

**第一周 MVP（80 词，回答 3 个问题）：**
1. correct Hanja 是否提升表现？（Hanja Gain）
2. wrong Hanja 是否误导？（Wrong-Hanja Cost）
3. Hangul Sino-Korean 是否在表征上靠近中文对应词？（Alignment Score）

> 3 个里有 2 个出现清晰信号 → 扩展到正式版。

**完整推进顺序：**
词表（母语者）→ 行为实验 → 算 Gain/Cost → 表征实验（单模型）→ Context–Hanja conflict → （扩展）跨模型画像。

---

## 10. 预注册预测

- **P1** 高频 Sino-Korean 在 Hangul-only 已较好；中低频/同音更依赖 Hanja。
- **P2** Correct Hanja 提升同音消歧；wrong Hanja 在部分模型系统误导。
- **P3** 中文强模型 Sino-Korean–Chinese 对齐更高；英文中心模型更依赖 English/翻译中介。
- **P4** 表征上 Sino-Korean > native Korean 接近中文对应词，差异在中高层更明显。
- **P5** 真正 contextual grounding 的模型在冲突条件下指出冲突或选上下文，而非盲从括号 Hanja。

---

## 11. 预期结论与贡献

最可能且最可发表的结局是 **H（混合机制）**：模型对常见 Sino-Korean 词有部分 latent Hanja grounding，但在歧义/低频/冲突下仍依赖表面 Hanja cue——它刻画的是 grounding 的**条件边界**，而非简单的有/无。

**贡献：**
1. 提出"零字形重叠 + 强语义对应"的韩语汉字词作为分离 surface/latent grounding 的天然测试场；
2. 给出一套可复用的 causal grounding 协议（Gain / Cost / Placebo / Override）；
3. 为 CJK 多语言模型提供比通用能力评测更精细的 grounding 探针；
4. framing 可推广到日语训读、越南语汉越词等其他 surface≠latent 语言对。

---

## 暂定标题

**Surface Hangul, Latent Hanja: Testing Structure vs Script in Multilingual LLMs**  
中文：**表面谚文，潜在汉字：多语言大模型中的韩语汉字词 grounding 研究**
