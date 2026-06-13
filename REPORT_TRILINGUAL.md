# HanGL 实验报告 / HanGL Experiment Report / HanGL 실험 보고서

## 0. 一句话摘要 / One-Sentence Summary / 한 문장 요약

**中文**  
本实验研究多语言大模型看到 Hangul 写成的韩语汉字词时，是否能恢复其背后的 Hanja/汉字语义结构，而不是只依赖表面文字形式。结果显示：强模型基本已经内化这种结构，所以正确 Hanja 对它们帮助很小；但错误 Hanja 仍会在一定程度上误导它们。弱模型则明显需要正确 Hanja，并且很容易被错误 Hanja 带偏。

**English**  
This experiment asks whether multilingual LLMs recover the latent Hanja/Chinese semantic structure behind Hangul-written Sino-Korean words, rather than relying only on surface script. The main result is capability-dependent: strong models largely internalize the structure, so correct Hanja provides little extra help, but wrong Hanja can still mislead them. A weak model both needs correct Hanja and is strongly misled by wrong Hanja.

**한국어**  
이 실험은 다국어 LLM이 한글로 쓰인 한자어를 볼 때, 표면 문자만 보는 것이 아니라 그 뒤의 잠재적 한자/중국어 의미 구조를 회복하는지를 묻는다. 결과적으로 강한 모델은 이 구조를 상당히 내재화하여 올바른 한자가 추가되어도 큰 이득이 없지만, 잘못된 한자는 여전히 어느 정도 모델을 오도한다. 약한 모델은 올바른 한자에 크게 의존하고, 잘못된 한자에도 쉽게 끌려간다.

---

## 1. 动机 / Motivation / 연구 동기

**中文**  
现代韩语主要用 Hangul 书写，但大量词汇来自汉字词。例如 `학교` 对应 Hanja `學校`，中文简体是 `学校`。这三者在表面字符上几乎没有重叠，尤其是 `학교` 和 `学校` 完全不是同一种文字系统。正因为如此，韩语汉字词是一个很干净的测试对象：如果模型把 `학교` 和 `学校` 在语义或表征空间中联系起来，这种联系不太可能来自字符重叠，而更可能来自模型学到的潜在词源和语义结构。

**English**  
Modern Korean is written mostly in Hangul, but a large part of its vocabulary is Sino-Korean. For example, `학교` corresponds to Hanja `學校` and Mandarin Chinese `学校`. The Hangul form and the Chinese-character form share no surface characters. This makes Sino-Korean vocabulary a clean probe: if a model links `학교` with `学校`, the link is unlikely to come from surface token overlap and more likely reflects latent lexical-semantic structure.

**한국어**  
현대 한국어는 주로 한글로 쓰이지만, 어휘의 큰 부분은 한자어이다. 예를 들어 `학교`는 한자 `學校`, 중국어 `学校`와 대응된다. 한글 표기와 한자 표기는 표면 문자가 겹치지 않는다. 따라서 한자어는 좋은 실험 대상이다. 모델이 `학교`와 `学校`를 의미적으로 가깝게 처리한다면, 이는 단순한 문자 중복 때문이라기보다 잠재적 어휘-의미 구조를 학습했기 때문일 가능성이 크다.

---

## 2. 核心研究问题 / Core Research Question / 핵심 연구 질문

**中文**  
核心问题是：多语言 LLM 对 Hangul 形式的韩语汉字词，到底是按表面脚本处理，还是能恢复其潜在 Hanja/中文语义结构？

可以拆成三个子问题：

1. 行为层面：模型能不能在没有显式 Hanja 的情况下正确理解韩语汉字词？
2. 表征层面：模型内部是否把 Hangul 汉字词放到接近中文对应词的位置？
3. 因果层面：显式给出正确或错误 Hanja，是否会改变模型判断？

**English**  
The core question is: when a multilingual LLM sees a Sino-Korean word written in Hangul, does it process it mainly as surface script, or does it recover the latent Hanja/Chinese semantic structure?

This is split into three subquestions:

1. Behavioral: can the model understand Sino-Korean words without explicit Hanja?
2. Representational: are Hangul Sino-Korean words internally closer to their Chinese equivalents?
3. Causal: does adding correct or wrong Hanja change the model's answer?

**한국어**  
핵심 질문은 다음과 같다. 다국어 LLM은 한글로 쓰인 한자어를 볼 때 표면 문자로만 처리하는가, 아니면 잠재적 한자/중국어 의미 구조를 회복하는가?

이를 세 가지 하위 질문으로 나눌 수 있다.

1. 행동 수준: 명시적 한자가 없어도 모델이 한자어를 올바르게 이해하는가?
2. 표상 수준: 모델 내부에서 한글 한자어가 중국어 대응어와 가까운 위치에 놓이는가?
3. 인과 수준: 올바른 한자 또는 잘못된 한자를 추가하면 모델 판단이 바뀌는가?

---

## 3. 数据与条件设计 / Data and Conditions / 데이터와 조건 설계

### 3.1 数据规模 / Dataset Size / 데이터 규모

| 数据文件 / File / 파일 | 内容 / Content / 내용 | 数量 / Count / 수량 |
|---|---:|---:|
| `data/lexical_items.csv` | 高频汉字词、固有词、外来词 / high-frequency Sino-Korean, native Korean, loanwords / 고빈도 한자어, 고유어, 외래어 | 60 rows |
| `data/homophones.csv` | 韩语同音汉字词 / homophonous Sino-Korean words / 동음 한자어 | 60 rows |
| `data/low_freq.csv` | 低频汉字词意义识别 / low-frequency meaning identification / 저빈도 한자어 의미 식별 | 25 rows |
| `runs/word_quads.jsonl` | 表征实验词对 / representation word quadruples / 표상 실험 단어 묶음 | 60 items |
| `runs/disambiguation.jsonl` | 同音词消歧实验项 / homophone disambiguation items / 동음어 중의성 해소 문항 | 60 items |
| `runs/lowfreq_meaning.jsonl` | 低频词意义实验项 / low-frequency meaning-ID items / 저빈도 의미 식별 문항 | 25 items |

**中文**  
数据包括普通汉字词、固有韩语词、外来词、同音汉字词和低频汉字词。同音词是最关键的数据，因为同一个 Hangul 形式可以对应多个不同 Hanja 和意义，必须依靠上下文判断。

**English**  
The data includes ordinary Sino-Korean words, native Korean controls, loanword controls, homophonous Sino-Korean words, and low-frequency Sino-Korean words. The homophone set is the most important because one Hangul form can correspond to multiple Hanja meanings, so the model must use context.

**한국어**  
데이터에는 일반 한자어, 고유어 대조군, 외래어 대조군, 동음 한자어, 저빈도 한자어가 포함된다. 이 중 동음어 데이터가 가장 중요하다. 같은 한글 표기가 여러 한자와 의미에 대응될 수 있으므로, 모델은 문맥을 이용해야 한다.

### 3.2 四个实验条件 / Four Experimental Conditions / 네 가지 실험 조건

| 条件 / Condition / 조건 | 中文说明 | English | 한국어 |
|---|---|---|---|
| C1 | 只给 Hangul，不给 Hanja | Hangul-only | 한글만 제시 |
| C2 | 给正确 Hanja | Correct Hanja bracket | 올바른 한자 제시 |
| C3 | 给错误 Hanja，与上下文冲突 | Wrong Hanja bracket, conflicting with context | 문맥과 충돌하는 잘못된 한자 제시 |
| C4 | 给无意义括号，占位 placebo | Placebo bracket | 무의미한 괄호 표지 |

**例子 / Example / 예시**

```text
C1: 기자가 사건에 대한 기사를 신문에 실었다.
C2: 기자가 사건에 대한 기사(記事)를 신문에 실었다.
C3: 기자가 사건에 대한 기사(技士)를 신문에 실었다.
C4: 기자가 사건에 대한 기사(가나다)를 신문에 실었다.
```

**中文**  
C2 测量“正确 Hanja 是否有帮助”。C3 是核心因果干预：如果错误 Hanja 会误导模型，说明模型确实把括号里的 Hanja 当作语义线索。C4 控制“括号本身”是否造成影响。

**English**  
C2 measures whether correct Hanja helps. C3 is the key causal intervention: if wrong Hanja misleads the model, the bracketed Hanja is being used as a semantic cue. C4 controls for the mere presence of brackets.

**한국어**  
C2는 올바른 한자가 도움이 되는지를 측정한다. C3는 핵심 인과 개입이다. 잘못된 한자가 모델을 오도한다면, 괄호 속 한자가 의미 단서로 실제 사용되고 있다는 뜻이다. C4는 괄호 자체의 효과를 통제한다.

---

## 4. 研究方法 / Research Method / 연구 방법

### 4.1 行为实验 / Behavioral Experiment / 행동 실험

**中文**  
行为实验让模型直接回答选择题。主要任务有两个：

1. 同音汉字词消歧：给出一个韩语句子和四个 Hanja 选项，让模型选择上下文中正确的 Hanja。
2. 低频词意义识别：给出低频韩语汉字词和四个释义，让模型选择正确意义。

每个同音词项目有 3 个 prompt variant，选项位置会随机打乱，避免位置偏差。评分时使用 robust parser 解析模型输出，只统计 valid response 的准确率，并报告 invalid rate。

**English**  
The behavioral experiment asks models to answer multiple-choice questions. There are two main tasks:

1. Homophone disambiguation: given a Korean sentence and four Hanja options, choose the Hanja that matches the context.
2. Low-frequency meaning identification: given a rare Sino-Korean word and four definitions, choose the correct meaning.

Each homophone item is tested with 3 prompt variants. Option positions are shuffled to avoid position bias. A robust parser extracts the answer; accuracy is computed over valid responses only, and invalid rate is reported separately.

**한국어**  
행동 실험에서는 모델이 객관식 문제에 직접 답한다. 주요 과제는 두 가지이다.

1. 동음 한자어 중의성 해소: 한국어 문장과 네 개의 한자 선택지를 주고, 문맥에 맞는 한자를 고르게 한다.
2. 저빈도 단어 의미 식별: 저빈도 한자어와 네 개의 뜻풀이를 주고, 올바른 의미를 고르게 한다.

각 동음어 문항은 3개의 프롬프트 변형으로 평가한다. 선택지 위치는 무작위로 섞어 위치 편향을 줄인다. robust parser로 답을 추출하고, 유효한 응답만 정확도 계산에 포함하며 invalid rate는 따로 보고한다.

### 4.2 表征实验 / Representational Experiment / 표상 실험

**中文**  
表征实验使用 Qwen2.5 系列开源模型，提取 hidden states，比较韩语目标词和中文对应词的余弦相似度。早期尝试发现 isolated word + last-token pooling + mean-centering 会产生严重 artifact，因此最终 pipeline 做了三个修正：

1. 把目标词放在句子中，使用 contextual span pooling。
2. 对每层表示做 per-dimension whitening，而不是只做 mean-centering。
3. 加入三个 control：shuffled Chinese、same-template wrong target、native Korean control。

**English**  
The representational experiment uses Qwen2.5 open models and compares hidden-state cosine similarity between Korean target words and Chinese equivalents. An early isolated-word pipeline produced artifacts, so the final pipeline makes three corrections:

1. Embed the target word inside a sentence and use contextual span pooling.
2. Apply per-dimension whitening per layer rather than only mean-centering.
3. Add three controls: shuffled Chinese, same-template wrong target, and native Korean control.

**한국어**  
표상 실험은 Qwen2.5 계열 오픈 모델의 hidden states를 추출하여 한국어 목표 단어와 중국어 대응어의 cosine similarity를 비교한다. 초기의 isolated word + last-token pooling + mean-centering 방식은 artifact를 만들었기 때문에, 최종 pipeline은 세 가지 수정을 적용했다.

1. 목표 단어를 문장 안에 넣고 contextual span pooling을 사용한다.
2. 단순 mean-centering이 아니라 layer별 per-dimension whitening을 적용한다.
3. shuffled Chinese, same-template wrong target, native Korean control을 추가한다.

### 4.3 核心指标 / Core Metrics / 핵심 지표

| 指标 / Metric / 지표 | 公式 / Formula / 공식 | 含义 / Meaning / 의미 |
|---|---|---|
| Hanja Gain | acc(C2) - acc(C1) | 正确 Hanja 帮了多少 / how much correct Hanja helps / 올바른 한자의 도움 |
| Wrong-Hanja Cost | acc(C1) - acc(C3) | 错误 Hanja 伤害多少 / how much wrong Hanja hurts / 잘못된 한자의 손상 |
| Bracket-Placebo Delta | acc(C2) - acc(C4) | Hanja 内容效果，不是括号效果 / content effect beyond brackets / 괄호가 아니라 한자 내용의 효과 |
| Context Override Rate | acc(C3) | 冲突时模型仍相信上下文的比例 / context-trusting rate under conflict / 충돌 상황에서 문맥을 따른 비율 |
| Bracket Follow Rate | followed wrong bracket in C3 | 模型跟随错误 Hanja 的比例 / wrong-bracket following rate / 잘못된 한자를 따른 비율 |

---

## 5. 模型与实验设置 / Models and Setup / 모델과 실험 설정

**中文**  
行为实验包括三个 frontier/strong instruct 模型和一个较弱开源模型：

- Claude Opus 4.8
- DeepSeek-chat
- Gemini 2.5 Flash
- Qwen2.5-1.5B-Instruct

表征实验使用 Qwen2.5 系列：

- Qwen2.5-1.5B
- Qwen2.5-7B
- Qwen2.5-14B
- Qwen2.5-32B

**English**  
The behavioral experiment includes three frontier or strong instruct models and one weaker open model:

- Claude Opus 4.8
- DeepSeek-chat
- Gemini 2.5 Flash
- Qwen2.5-1.5B-Instruct

The representation experiment uses the Qwen2.5 family:

- Qwen2.5-1.5B
- Qwen2.5-7B
- Qwen2.5-14B
- Qwen2.5-32B

**한국어**  
행동 실험에는 세 개의 frontier/strong instruct 모델과 하나의 약한 오픈 모델이 포함된다.

- Claude Opus 4.8
- DeepSeek-chat
- Gemini 2.5 Flash
- Qwen2.5-1.5B-Instruct

표상 실험에는 Qwen2.5 계열을 사용한다.

- Qwen2.5-1.5B
- Qwen2.5-7B
- Qwen2.5-14B
- Qwen2.5-32B

---

## 6. 主要结果 / Main Results / 주요 결과

### 6.1 同音词消歧结果 / Homophone Disambiguation / 동음어 중의성 해소

| Model | C1 Accuracy | Hanja Gain | Wrong-Hanja Cost | Context Override | Bracket Follow |
|---|---:|---:|---:|---:|---:|
| Claude Opus 4.8 | 1.000 | 0.000 | 0.089 | 0.911 | 0.083 |
| DeepSeek-chat | 0.994 | 0.000 | 0.206 | 0.789 | 0.200 |
| Gemini 2.5 Flash | 0.983 | 0.017 | 0.106 | 0.878 | 0.111 |

**中文**  
三个强模型在 Hangul-only 条件下已经几乎满分，所以正确 Hanja 基本没有带来提升。这说明它们已经能从 Hangul 和上下文中恢复正确意义。但在 C3 中，错误 Hanja 会明显降低准确率，尤其是 DeepSeek-chat，Wrong-Hanja Cost 约为 0.206。这说明强模型不需要 Hanja，但并不是完全免疫 Hanja。

**English**  
The three strong models are already near ceiling in the Hangul-only condition, so correct Hanja adds little or no benefit. This suggests that they can recover the intended meaning from Hangul and context. However, in C3, wrong Hanja reduces accuracy, especially for DeepSeek-chat, whose Wrong-Hanja Cost is about 0.206. Strong models do not need Hanja, but they are not fully immune to it.

**한국어**  
세 강한 모델은 Hangul-only 조건에서도 거의 만점에 가깝기 때문에 올바른 한자의 추가 효과가 거의 없다. 이는 모델들이 한글과 문맥만으로도 의도된 의미를 회복할 수 있음을 보여준다. 그러나 C3에서는 잘못된 한자가 정확도를 떨어뜨린다. 특히 DeepSeek-chat의 Wrong-Hanja Cost는 약 0.206이다. 즉, 강한 모델은 한자를 필요로 하지는 않지만, 한자 단서에 완전히 면역인 것은 아니다.

### 6.2 低频词意义识别 / Low-Frequency Meaning Identification / 저빈도 의미 식별

| Model | C1 Accuracy | Hanja Gain | Bracket-Placebo Delta | Items |
|---|---:|---:|---:|---:|
| Claude Opus 4.8 | 1.000 | 0.000 | 0.000 | 25 |
| DeepSeek-chat | 0.960 | 0.013 | 0.040 | 25 |
| Gemini 2.5 Flash | 1.000 | 0.000 | 0.013 | 25 |
| Qwen2.5-1.5B-Instruct | 0.240 | 0.520 | 0.400 | 25 |

**中文**  
低频词实验打破了强模型的 ceiling 问题，但结果显示 frontier 模型仍然几乎不需要 Hanja。相比之下，Qwen2.5-1.5B-Instruct 在 Hangul-only 条件下只有 0.24 准确率，接近随机水平；加入正确 Hanja 后提升到约 0.76，Hanja Gain 为 0.52。这是能力差异最清楚的证据。

**English**  
The low-frequency task was designed to break the ceiling effect, but frontier models still need little or no Hanja. In contrast, Qwen2.5-1.5B-Instruct reaches only 0.24 accuracy in Hangul-only, close to chance, and rises to about 0.76 with correct Hanja. Its Hanja Gain is 0.52. This is the clearest evidence for a capability gradient.

**한국어**  
저빈도 단어 과제는 ceiling effect를 깨기 위해 설계되었지만, frontier 모델들은 여전히 한자를 거의 필요로 하지 않았다. 반면 Qwen2.5-1.5B-Instruct는 Hangul-only 조건에서 정확도 0.24로 거의 우연 수준에 가깝고, 올바른 한자를 추가하면 약 0.76까지 상승한다. Hanja Gain은 0.52이다. 이는 능력 차이를 가장 분명하게 보여준다.

### 6.3 表征结果 / Representation Results / 표상 결과

| Model | Mean Alignment | Mean Word-Level Residual | Mean Top-1 Retrieval |
|---|---:|---:|---:|
| Qwen2.5-1.5B | 0.297 | 0.070 | 0.714 |
| Qwen2.5-7B | 0.269 | 0.120 | 0.741 |
| Qwen2.5-14B | 0.225 | 0.115 | 0.710 |
| Qwen2.5-32B | 0.215 | 0.123 | 0.713 |

**中文**  
表征实验显示，Sino-Korean 词和中文对应词之间确实存在正向 alignment，但必须非常谨慎解释。普通 alignment 很大一部分来自中韩句子框架的平行语义，而不一定是目标词本身的 latent Hanja。因此 same-template wrong target control 很重要。控制后仍有小但稳定的 word-level residual，且从 1.5B 到更大模型有上升并趋于平台的迹象。

**English**  
The representation experiment shows a positive alignment between Sino-Korean words and Chinese equivalents, but this must be interpreted carefully. Much of the raw contextual alignment comes from the parallel sentence frame rather than the target word itself. The same-template wrong target control is therefore crucial. After this control, there remains a small but stable word-level residual, which appears to increase from 1.5B to larger models and then plateau.

**한국어**  
표상 실험은 한자어와 중국어 대응어 사이에 양의 alignment가 있음을 보여준다. 하지만 해석에는 주의가 필요하다. 원래의 contextual alignment 중 상당 부분은 목표 단어 자체가 아니라 한중 문장 프레임의 병렬 의미에서 올 수 있다. 그래서 same-template wrong target control이 중요하다. 이 통제 이후에도 작지만 안정적인 word-level residual이 남으며, 1.5B에서 더 큰 모델로 갈 때 증가한 뒤 plateau에 가까워지는 경향이 보인다.

---

## 7. 综合结论 / Overall Conclusion / 종합 결론

**中文**  
实验的核心结论是：latent Hanja grounding 是模型能力的函数。强模型已经能在没有显式 Hanja 的情况下理解韩语汉字词，所以 Hanja Gain 接近 0。但它们仍然会受错误 Hanja 干扰，说明显式 Hanja 仍是一个真实的因果线索。弱模型则相反：它既需要正确 Hanja，又会强烈跟随错误 Hanja。

一句话说：强模型已经把 Hanja 结构内化了，弱模型还没有。

**English**  
The central conclusion is that latent Hanja grounding is a function of model capability. Strong models understand Sino-Korean words without explicit Hanja, so Hanja Gain is near zero. But they can still be misled by wrong Hanja, which means explicit Hanja remains a real causal cue. The weak model shows the opposite pattern: it needs correct Hanja and strongly follows wrong Hanja.

In short: strong models have internalized the Hanja structure; weak models have not.

**한국어**  
핵심 결론은 latent Hanja grounding이 모델 능력의 함수라는 것이다. 강한 모델은 명시적 한자 없이도 한자어를 이해하므로 Hanja Gain이 거의 0에 가깝다. 그러나 잘못된 한자에는 여전히 오도될 수 있으므로, 명시적 한자는 실제 인과적 단서로 작동한다. 약한 모델은 반대 양상을 보인다. 올바른 한자가 필요하고, 잘못된 한자도 강하게 따른다.

요약하면, 강한 모델은 한자 구조를 내재화했지만 약한 모델은 아직 그렇지 않다.

---

## 8. 代码结构 / Code Structure / 코드 구조

| 文件 / File / 파일 | 作用 / Role / 역할 |
|---|---|
| `src/expand.py` | 把 CSV 数据扩展成 C1-C4 实验条件，生成 `runs/*.jsonl`。 / Expands CSV data into experimental conditions. / CSV 데이터를 조건별 문항으로 확장한다. |
| `src/behavioral.py` | 跑行为实验，包括同音词消歧和低频词意义识别。 / Runs behavioral tasks. / 행동 실험을 실행한다. |
| `src/metrics.py` | 计算 Hanja Gain、Wrong-Hanja Cost、bootstrap CI 等指标。 / Computes metrics and bootstrap CIs. / 지표와 bootstrap CI를 계산한다. |
| `src/representation.py` | 提取 hidden states，做 contextual span pooling、whitening 和 alignment 分析。 / Extracts representations and computes alignment. / 표상을 추출하고 alignment를 분석한다. |
| `src/models.py` | 封装不同模型 API 和本地 HuggingFace 模型。 / Wraps model clients. / 모델 클라이언트를 감싼다. |
| `src/figures.py` | 从结果文件生成图表。 / Generates figures from result files. / 결과 파일로부터 그림을 생성한다. |
| `data/*.csv` | 原始词表和人工审核字段。 / Raw item tables and review fields. / 원자료와 검토 필드. |
| `runs/*.jsonl`, `runs/*.json` | 实验展开项、模型输出和指标结果。 / Expanded items, model outputs, metrics. / 확장 문항, 모델 출력, 지표 결과. |
| `figures/*.pdf` | 论文或展示用图。 / Figures for paper or presentation. / 논문 또는 발표용 그림. |

---

## 9. 复现方法 / Reproduction / 재현 방법

**中文**

```bash
python3 src/expand.py
python3 src/behavioral.py --model anthropic:claude-opus-4-8 --tasks disambiguation
python3 src/metrics.py --results runs/behavioral_anthropic_claude-opus-4-8.jsonl
python3 src/behavioral.py --model hf:Qwen/Qwen2.5-1.5B-Instruct --tasks meaning_id --prompt minimal --workers 1
python3 src/representation.py --model Qwen/Qwen2.5-7B --mode contextual --norm standardize
python3 src/figures.py
```

**English**

```bash
python3 src/expand.py
python3 src/behavioral.py --model anthropic:claude-opus-4-8 --tasks disambiguation
python3 src/metrics.py --results runs/behavioral_anthropic_claude-opus-4-8.jsonl
python3 src/behavioral.py --model hf:Qwen/Qwen2.5-1.5B-Instruct --tasks meaning_id --prompt minimal --workers 1
python3 src/representation.py --model Qwen/Qwen2.5-7B --mode contextual --norm standardize
python3 src/figures.py
```

**한국어**

```bash
python3 src/expand.py
python3 src/behavioral.py --model anthropic:claude-opus-4-8 --tasks disambiguation
python3 src/metrics.py --results runs/behavioral_anthropic_claude-opus-4-8.jsonl
python3 src/behavioral.py --model hf:Qwen/Qwen2.5-1.5B-Instruct --tasks meaning_id --prompt minimal --workers 1
python3 src/representation.py --model Qwen/Qwen2.5-7B --mode contextual --norm standardize
python3 src/figures.py
```

---

## 10. 局限与下一步 / Limitations and Next Steps / 한계와 다음 단계

**中文**  
这仍然是 pilot experiment，不是最终论文版本。主要局限包括：

1. 同音词中 HP21-HP60 是 AI 起草，仍需韩语母语者逐条审核。
2. 低频词只有 25 个，规模还小。
3. 表征实验的 word-level residual 为正，但幅度不大，需要更多模型和更多词项验证。
4. frontier 模型在很多行为任务上接近 ceiling，因此未来需要更难的任务或更细粒度的评分。

下一步可以做三件事：完成母语者审核，扩大低频和同音词数据，并加入更多开源模型做 scaling comparison。

**English**  
This is still a pilot experiment, not a final paper. The main limitations are:

1. Homophone items HP21-HP60 were AI-drafted and still need native Korean review.
2. The low-frequency set has only 25 items.
3. The representation word-level residual is positive but small, so it needs validation with more models and more items.
4. Frontier models are near ceiling on many behavioral tasks, so future work needs harder tasks or finer-grained scoring.

Next steps: complete native-speaker review, expand the low-frequency and homophone sets, and add more open models for scaling comparisons.

**한국어**  
이 실험은 아직 pilot experiment이며 최종 논문 버전은 아니다. 주요 한계는 다음과 같다.

1. 동음어 HP21-HP60은 AI 초안이므로 한국어 원어민 검토가 필요하다.
2. 저빈도 단어는 25개로 아직 작다.
3. 표상 실험의 word-level residual은 양수이지만 크지 않으므로 더 많은 모델과 단어로 검증해야 한다.
4. frontier 모델은 여러 행동 과제에서 ceiling에 가깝기 때문에, 앞으로는 더 어려운 과제나 더 세밀한 평가가 필요하다.

다음 단계는 원어민 검토 완료, 저빈도 및 동음어 데이터 확장, 더 많은 오픈 모델을 통한 scaling comparison이다.

