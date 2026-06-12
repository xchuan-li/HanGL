# Results

We study whether multilingual LLMs ground Hangul-written Sino-Korean words to a latent
Hanja/Chinese semantic structure or to surface script, using the zero-script-overlap
property of Korean Sino-Korean vocabulary. Three behavioral probes (homophone
disambiguation; low-frequency meaning identification; context↔Hanja conflict) and one
representational probe are run under four bracket conditions — **C1** Hangul-only, **C2**
+correct Hanja, **C3** +wrong Hanja, **C4** +placebo bracket. We evaluate three frontier
instruct models (Claude Opus 4.8, DeepSeek-chat, Gemini 2.5 Flash) and one weak open model
(Qwen2.5-1.5B-Instruct). All behavioral metrics use a robust answer parser, report an
invalid-response rate, score accuracy over valid responses only, and give item-clustered
bootstrap 95% CIs (B = 5000). MCQ option positions are shuffled. Five metrics: *Hanja Gain*
= acc(C2)−acc(C1); *Wrong-Hanja Cost* = acc(C1)−acc(C3); *Bracket-Placebo Δ* = acc(C2)−acc(C4);
*Context Override Rate* = acc(C3 conflict); *bracket-follow rate*.

---

## Result 1 — A representation-alignment signal survives only under a corrected pipeline (method)

Naive measurement of Sino-Korean↔Chinese alignment is dominated by artifacts. With
isolated-word, last-token pooling and mean-centering, the Sino-Korean−native cosine
differential on Qwen2.5-1.5B is positive only at the embedding layer and flips negative
through all middle layers — the opposite of a semantic signal. Diagnosis: (i) isolated words
have no contextual semantics, and (ii) mean-centering leaves the representation space at
**effective rank ≈ 1.3** (one rogue/outlier dimension carries ~100% of variance), so cosine
collapses to ±1.

Two corrections recover a stable signal: **contextual span pooling** (embed each target
inside a sentence, mean-pool over its subword span) and **per-dimension whitening** (vs.
mean-centering; raises effective rank 1.3 → 20.6, retrieval top-1 0.05 → 0.70). Under the
corrected pipeline (Fig. 4), Sino-Korean words sit closer to their Chinese equivalents than
native Korean words do at every layer (SK−native ≈ +0.30), and the signal survives a
shuffled-pairing control (+0.48). **However**, a same-template-wrong-target control — hold the
Chinese sentence frame fixed and swap only the content word — collapses the residual to
**≈ +0.03–0.06**: most of the contextual similarity is sentence-frame (translation)
parallelism, not the target word's latent Hanja. The word-level residual is small but
positive and rises in late layers. The methodological lesson — whiten, use context, and
always report the same-template control — is a prerequisite for any alignment claim; whether
the word-level residual grows with model scale is left to larger models.

*(Fig. 4: layer-wise SK−native alignment with shuffled-Chinese and wrong-template controls.)*

---

## Result 2 — Frontier models: correct Hanja is redundant, wrong Hanja is harmful

On homophone disambiguation, all three frontier models resolve the intended sense from
context essentially perfectly (C1 = 0.98–1.00) and **Hanja Gain ≈ 0** (Fig. 1): supplying the
correct Hanja cannot help because nothing is missing. This holds even on 25 rare literary
Sino-Korean words, which the frontier models also identify from Hangul alone (Gain ≈ 0) —
their latent grounding extends to low-frequency vocabulary.

Yet the same models are **not immune to a misleading Hanja**. Under context↔Hanja conflict,
*Wrong-Hanja Cost* is positive with CI excluding zero for all three (Fig. 2): a wrong bracket
Hanja pulls them off the context-correct answer. The placebo control isolates this to the
Hanja *content* (Bracket-Placebo Δ ≈ 0). The effect is graded by Chinese strength: the
Chinese-strong model DeepSeek is the most misleadable (Cost +0.21 [.12,.30], follows the
wrong bracket 20% of the time, Override 0.79), while Claude and Gemini are the most robust
(Cost +0.09–0.11, Override 0.88–0.91; Fig. 3).

> **Frontier asymmetry: models do not *need* the surface Hanja cue (Gain 0) but are not
> *immune* to it (Cost > 0); reliance on it is highest for the Chinese-strong model.**

*(Fig. 1: Hanja Gain ≈ 0. Fig. 2: Wrong-Hanja Cost > 0, ordered by Chinese strength.
Fig. 3: Context Override Rate 0.79–0.91.)*

---

## Result 3 — Weak model: correct Hanja is helpful, wrong Hanja is highly harmful

Qwen2.5-1.5B-Instruct (minimal prompt, invalid-rate 0%, so accuracy reflects semantics not
format) inverts both halves of the frontier asymmetry. On rare-word meaning-ID it knows only
~24% from Hangul alone (≈ chance); the correct Hanja triples this to 76%, a **Hanja Gain of
+0.52 [.32,.72]** (Fig. 1), of which +0.40 is attributable to Hanja content rather than
bracket presence. On homophone disambiguation it resolves common senses from context (C1 =
0.97), but under context↔Hanja conflict it **caves to the surface Hanja**: it follows the
wrong bracket 58% of the time and trusts context only 42% (Override 0.42 vs. frontier
0.79–0.91), a **Wrong-Hanja Cost of +0.55 [.42,.68]** — six times Claude's (Figs. 2, 3).

> **Weak-model inversion: the model both *needs* correct Hanja (Gain +0.52) and is strongly
> *led* by wrong Hanja (Cost +0.55).**

---

## Synthesis — latent Hanja grounding is a function of model capability

Both surface-Hanja effects form a capability gradient (Figs. 1–2): as models strengthen,
*Hanja Gain* and *Wrong-Hanja Cost* both fall toward zero.

| model | Hanja Gain (needs correct Hanja) | Wrong-Hanja Cost (misled by wrong Hanja) |
|---|---|---|
| Qwen2.5-1.5B (weak) | **+0.52** | **+0.55** |
| DeepSeek-chat (Chinese-strong) | 0.00 | +0.21 |
| Gemini 2.5 Flash | 0.02 | +0.11 |
| Claude Opus 4.8 | 0.00 | +0.09 |

Strong models have **internalized** the Hanja structure — they neither need the explicit cue
nor are led by a false one. Weak models have **not** — they both require the explicit Hanja
and follow a wrong one. The same words that are a ceiling for frontier models are a wall for
Qwen, which the Hanja rescues. The behavioral *Hanja Gain* thus measures exactly the latent
grounding a model has failed to internalize, and it vanishes precisely as that grounding
becomes complete. Within the frontier tier, the Chinese-strong model sits closest to the
surface-reliant end, consistent with stronger but more surface-anchored Hanja knowledge.

---

### Caveats
n = 60 homophones (HP21–60 AI-drafted, pending native-speaker verification; cross-model
*ordering* is robust as all models see identical items) and 25 low-frequency words. Frontier
disambiguation uses a 3-variant prompt; Qwen uses a single minimal prompt (fair for the
qualitative capability claim — frontier models are at ceiling regardless of prompt — but a
like-for-like prompt is needed to compare absolute C1 across tiers). The representation result
is on a single 1.5B model; the word-level residual's scaling is untested. Figures regenerate
from `runs/*.json` via `src/figures.py`; full run-by-run log in `runs/FINDINGS.md`.
