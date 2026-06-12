# HanGL — Surface Hangul, Latent Hanja

**Do multilingual LLMs ground Hangul-written Sino-Korean words to a latent Hanja/Chinese
semantic structure, or only to surface script?**

Modern Korean is written in Hangul, but much of its vocabulary is *Sino-Korean* — words with
a Hanja (Chinese-character) origin that is no longer written. Crucially, Hangul and Hanja
share **zero character overlap** (학교 vs. 學校/学校) yet correspond systematically in meaning.
This makes Sino-Korean a clean natural probe for the **structure-vs-surface** question that
runs through my research: if a model places 학교 near 学校 in representation space, that can
*only* come from latent lexical-semantic structure, not shared surface tokens.

This repo is the empirical, real-LLM pilot of that question. It complements the synthetic
[MiniCausalLang](https://xchuan-li.github.io/research/typological-grounding) sandbox with a
natural CJK phenomenon, and uses a **causal intervention** — bracketing a *wrong* Hanja —
that echoes the `do`-intervention logic of the main line.

## Headline result

**Latent Hanja grounding is a function of model capability.** Two independent probes —
behavioral and representational — agree:

| | weak (Qwen2.5-1.5B) | strong (7B / frontier) |
|---|---|---|
| **Hanja Gain** — does *correct* Hanja help? | **+0.52** (needs it) | ≈ 0 (redundant) |
| **Wrong-Hanja Cost** — does *wrong* Hanja mislead? | **+0.55** (caves) | +0.09–0.21 |
| representational word-level Hanja residual | 0.06 | 0.12 (↑, plateaus by 7B) |

Strong models have **internalized** the Hanja structure — they neither need the correct cue
nor are misled by a false one. Weak models have **not** — they both need explicit Hanja and
follow a wrong one. Among frontier models, the Chinese-strong DeepSeek relies on the surface
cue most. See [`RESULTS.md`](RESULTS.md) for the three core results and [`runs/FINDINGS.md`](runs/FINDINGS.md)
for the full run-by-run log (incl. methodological corrections).

## Figures

| | |
|---|---|
| ![Hanja Gain by model](figures/fig1_hanja_gain.png) | ![Wrong-Hanja Cost by model](figures/fig2_wrong_hanja_cost.png) |
| ![Context Override Rate](figures/fig3_context_override.png) | ![Representation residual scaling](figures/fig5_residual_scaling.png) |

## Three layers of probing

- **Behavioral** — homophone disambiguation & low-frequency meaning-ID under four bracket
  conditions: C1 Hangul-only, C2 +correct Hanja, C3 +wrong Hanja, C4 +placebo bracket.
  Robust answer parser, invalid-rate tracking, item-clustered bootstrap 95% CIs.
- **Representational** — Sino-Korean↔Chinese alignment from contextual span-pooled hidden
  states, with **whitening** (vs. mean-centering, which leaves a rank-1 degenerate space) and
  three controls (shuffled-Chinese, same-template-wrong-target, native-Korean). Scaled
  1.5B → 7B → 14B → 32B (the 32B run sharded across 2× A100).
- **Causal** — correct vs. wrong vs. placebo Hanja as a `do`-style intervention on the
  surface cue; *Context Override Rate* measures whether the model trusts context or the cue.

## Reproduce

```bash
python3 src/expand.py                                    # CSV word lists -> conditioned items
python3 src/behavioral.py --model anthropic:claude-opus-4-8 --tasks disambiguation
python3 src/metrics.py --results runs/behavioral_<tag>.jsonl   # bootstrap-CI metrics
python3 src/representation.py --model Qwen/Qwen2.5-7B --mode contextual --norm standardize
python3 src/figures.py                                   # regenerate figures/ from runs/*.json
```

Model clients (Anthropic / DeepSeek / Gemini via `.env`; local HuggingFace via `hf:<repo>`)
are in `src/models.py`. Copy `.env.template` → `.env` and add keys. Data (`data/*.csv`) is
a pilot set; homophone items HP21–60 are AI-drafted and pending native-speaker review.

## Status & caveats

A pilot, not a finished paper: n = 60 homophones + 25 low-frequency words; cross-model
*ordering* is robust (identical items across models), absolute values may shift after native
review. Part of a broader research program on
[causal interpretability through linguistic structure](https://xchuan-li.github.io).
