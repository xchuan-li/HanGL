# Proposal: The Dominant-Language Gravity Hypothesis (Chinese × Korean)

> **Status:** speculative branch direction, not yet run. Spun out of the HanGL
> pilot (see [`REPORT_TRILINGUAL.md`](REPORT_TRILINGUAL.md) and
> [`PROPOSAL.md`](PROPOSAL.md)). The trigger was an asymmetry in the homophone
> results: DeepSeek-chat gained nothing from *correct* Hanja (it was already at
> ceiling) yet was misled by *wrong* Hanja roughly twice as much as Claude or
> Gemini (wrong-Hanja cost ≈ 0.21 vs ≈ 0.09–0.11). This document turns the
> question "is that because DeepSeek is more familiar with Chinese?" into a
> falsifiable hypothesis.

## 1. One-sentence hypothesis

**When a model is especially strong in language A (Chinese), it over-recruits
A's representations as a "stand-in" when processing the parts of language B
(Sino-Korean vocabulary) that are cognate with A. This is positive transfer
when A and B agree (more accurate), but negative transfer when A and B conflict
(more fragile).** In short: *strong, but brittle — and brittle specifically
where B is cognate with A and the two disagree.*

We call this **Dominant-Language Gravity**: the dominant language A acts like a
gravity well that pulls cognate items of B toward A's semantic space.

## 2. Why Chinese × Korean is the cleanest testbed

- A Sino-Korean word `기사`, its Hanja `記事`, and its Chinese form `记事`
  **share no surface characters**. This rules out the "they just look alike"
  explanation for any cross-lingual effect.
- Chinese is the dominant language of several open models (DeepSeek, Qwen, GLM,
  Yi, …), while Korean is comparatively weaker — a natural "A-strong / B-weak"
  configuration.
- The HanGL data and pipeline already exist, so the marginal cost is small.

## 3. Three decomposable, falsifiable sub-hypotheses

| | Claim | Prediction |
|---|---|---|
| **H1 — Positive transfer** | The stronger A is, the more accurate B becomes when A's cue **agrees** with context | On a non-ceiling task, higher Chinese strength → larger gain from *correct* Hanja |
| **H2 — Negative transfer (core)** | The stronger A is, the more easily B is misled when A's cue **conflicts** with context | Higher Chinese strength → higher *wrong-Hanja* cost |
| **H3 — A-specificity (the decisive test)** | The fragility is **Chinese-specific**, not "trusts any annotation" | For an equally *wrong* English/Korean gloss, fragility does **not** rise with Chinese strength |

H3 is the crux: it separates "Dominant-Language Gravity" from generic
sycophancy / annotation-trusting behavior.

## 4. Two confounds that must be ruled out

1. **"Korean is weak", not "Chinese is strong".** The fragility could simply be
   that B is weak, so the model lacks the confidence to hold onto context.
   → Independently measure each model's **Chinese strength** and **Korean
   strength**, then run a cross-model regression:
   `wrong_Hanja_cost ~ β₁·ChineseStrength + β₂·KoreanStrength`.
   The hypothesis requires **β₁ > 0 and still significant after controlling for
   Korean strength**.
2. **Instruction-following / sycophancy.** The model may treat the bracket as an
   authoritative gloss, independent of language.
   → Ruled out by the "swap the cue language" experiment of H3.

## 5. Experimental design (two additions to HanGL)

### (a) Cue "language swap" — new conditions

Alongside the existing C3 (wrong Hanja), add semantically equivalent wrong cues:

```
C1     : 기자가 사건에 대한 기사를 …                (Korean only)
C2     : …기사(記事)…   correct Hanja
C3-han : …기사(技士)…   wrong Hanja          ← existing condition
C3-en  : …기사(technician)…  wrong English gloss   ← new
C3-ko  : …기사(기술자)…      wrong Korean synonym  ← new
C3-py  : …기사(jìshì)…       wrong pinyin          ← new (optional)
```

### (b) An independent "language strength" scale (decoupled from this task)

- **Chinese strength:** Chinese benchmark score / Chinese-text perplexity /
  isolated Hanja meaning-ID accuracy.
- **Korean strength:** Korean benchmark / Korean-only C1 accuracy on a
  *hard* (non-ceiling) task.

### (c) A model spectrum (to give "Chinese strength" range)

- **Chinese-centric:** DeepSeek, Qwen2.5 (multiple sizes), GLM, Yi, …
- **Western / balanced:** Claude, Gemini, GPT, Llama, Mistral, …

## 6. Core metrics

- Interference cost per cue language: `cost_x = acc(C1) − acc(C3-x)`
- **Chinese-specificity index:** `Δ = cost_han − cost_en`
  (> 0 and growing with Chinese strength → supports H3)
- Cross-model regression coefficient β₁ (after controlling for Korean strength)
- Positive transfer: `gain = acc(correct cue) − acc(C1)`
  (needs a non-ceiling task — use low-frequency words)

## 7. Outcome interpretation matrix

| Observed pattern | Conclusion |
|---|---|
| β₁ > 0 (survives Korean control) **and** Δ > 0 rising with Chinese strength | ✅ Dominant-Language Gravity holds |
| Interference equal across all cue languages (Δ ≈ 0) | ❌ Generic "annotation-trusting", not cognate gravity |
| Only β₂ (Korean weakness) significant, β₁ ≈ 0 | ❌ Just B being weak, unrelated to A's strength |
| Chinese-strong → large interference **and** large gain | ✅✅ H1+H2 same direction; strongest support (dominant-language double-edged sword) |

## 8. Scope and limitations

- This is still behavioral evidence. Claims about *internal mechanism* require
  follow-up causal interventions (activation patching, directional ablation of a
  "Hanja direction").
- Ceiling effects: strong models need low-frequency / harder tasks before H1 is
  visible.
- Run as a pilot first; homophone items need native-speaker review before
  scaling up.
- Chinese × Korean is the first testbed. If it holds, the design generalizes to
  other cognate pairs (Spanish × Portuguese, Arabic × Persian, …).

## 9. Minimum viable version (run this first)

**Add only the `C3-en` condition, and rerun on the existing 60 homophones × 4
existing models.** Compute each model's `Δ = cost_han − cost_en`.

- If the Chinese-centric models (DeepSeek/Qwen) show a clearly larger Δ than the
  Western models (Claude/Gemini), the hypothesis has its first positive signal
  and is worth expanding.
- Results in under a day, at near-zero new data cost.

---

The point of this framing is that it **can be falsified**: if either the H3
"language swap" or the β₁ regression fails, the hypothesis collapses. That is
exactly the discipline of not mistaking a behavioral phenomenon for a mechanism.
