"""Generate the paper's key figures from runs/*.json. Reproducible: re-run after
any re-eval to refresh. Outputs figures/<name>.pdf and .png.

  fig1_hanja_gain        - Hanja Gain by model (meaning-ID task)
  fig2_wrong_hanja_cost  - Wrong-Hanja Cost by model (disambiguation)
  fig3_context_override  - Context Override Rate by model (disambiguation)
  fig4_representation     - layer-wise alignment + controls (Qwen2.5-1.5B)

Run:  python3 src/figures.py
"""
from __future__ import annotations
import json, os
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS, FIGS = os.path.join(HERE, "runs"), os.path.join(HERE, "figures")

# models ordered weak -> strong; (display name, disambiguation-metrics tag)
MODELS = [
    ("Qwen2.5-1.5B", "hf_Qwen_Qwen2.5-1.5B-Instruct"),
    ("DeepSeek-chat", "deepseek_deepseek-chat"),
    ("Gemini 2.5 Flash", "gemini_gemini-2.5-flash"),
    ("Claude Opus 4.8", "anthropic_claude-opus-4-8"),
]
INK, ACCENT, WARN, MUTED = "#1a1a1a", "#534AB7", "#D85A30", "#888780"


def _load(name):
    with open(os.path.join(RUNS, name), encoding="utf-8") as f:
        return json.load(f)


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y", color="0.85", lw=0.6)
    ax.set_axisbelow(True)


def _yerr(metric):
    """asymmetric [lower, upper] error from point + ci95, or None."""
    ci = metric.get("ci95")
    if not ci or metric["point"] is None:
        return None
    return [[metric["point"] - ci[0]], [ci[1] - metric["point"]]]


def _bar_by_model(suffix, key, title, ylabel, color, fname, hi=None):
    names = [n for n, _ in MODELS]
    pts, errs = [], [[], []]
    for _, tag in MODELS:
        m = _load(f"metrics_{tag}{suffix}.json")[key]
        pts.append(m["point"] or 0.0)
        e = _yerr(m)
        errs[0].append(e[0][0] if e else 0.0)
        errs[1].append(e[1][0] if e else 0.0)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = range(len(names))
    ax.bar(x, pts, width=0.62, color=color, zorder=3)
    ax.errorbar(x, pts, yerr=errs, fmt="none", ecolor=INK, elinewidth=1.1, capsize=4, zorder=4)
    for xi, p in zip(x, pts):
        ax.text(xi, p + (hi or max(pts)) * 0.02, f"{p:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, loc="left", weight="medium")
    ax.set_xlabel("weaker  →  stronger", fontsize=9, color=MUTED)
    if hi:
        ax.set_ylim(0, hi)
    _style(ax)
    _save(fig, fname)


def fig_representation():
    d = _load("representation_Qwen2.5-1.5B_contextual_standardize.json")
    L = [l["layer"] for l in d["layers"]]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(L, [l["vs_shuffled_chinese"] for l in d["layers"]], color=ACCENT, lw=1.8,
            label="vs shuffled Chinese (pairing)")
    ax.plot(L, [l["alignment_score"] for l in d["layers"]], color=INK, lw=1.8,
            label="SK − native alignment")
    ax.plot(L, [l["vs_wrong_template"] for l in d["layers"]], color=WARN, lw=1.8,
            label="vs wrong template (word-level)")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("layer", fontsize=10); ax.set_ylabel("cosine differential", fontsize=10)
    ax.set_title("Representation alignment & controls (Qwen2.5-1.5B, whitened)",
                 fontsize=11, loc="left", weight="medium")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    _style(ax)
    _save(fig, "fig4_representation")


def fig_scaling():
    """Word-level residual (vs_wrong_template): layer curves (left) + scale summary (right)."""
    import statistics as st
    sizes = [("Qwen2.5-1.5B", 1.5), ("Qwen2.5-7B", 7), ("Qwen2.5-14B", 14), ("Qwen2.5-32B", 32)]
    shades = ["#BBB9B0", "#7F77DD", "#534AB7", "#26215C"]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw={"width_ratios": [1.4, 1]})
    means = []
    for (tag, _), color in zip(sizes, shades):
        d = _load(f"representation_{tag}_contextual_standardize.json")
        L = d["layers"]
        axL.plot([l["layer"] / (len(L) - 1) for l in L],
                 [l["vs_wrong_template"] for l in L], color=color, lw=1.8, label=tag)
        means.append(st.mean(l["vs_wrong_template"] for l in L[1:]))
    axL.axhline(0, color="0.6", lw=0.8)
    axL.set_xlabel("relative depth", fontsize=10)
    axL.set_ylabel("word-level residual (vs wrong-template)", fontsize=10)
    axL.set_title("Per-layer", fontsize=10, loc="left", weight="medium")
    axL.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    _style(axL)
    axR.plot([s for _, s in sizes], means, "-o", color=ACCENT, lw=1.8, ms=6)
    axR.set_xscale("log")
    axR.set_xticks([s for _, s in sizes]); axR.set_xticklabels(["1.5B", "7B", "14B", "32B"], fontsize=9)
    axR.set_xlabel("model size (params, log)", fontsize=10)
    axR.set_ylabel("mean residual (layers 1+)", fontsize=10)
    axR.set_title("Steps up, then plateaus", fontsize=10, loc="left", weight="medium")
    axR.set_ylim(0, 0.16)
    _style(axR)
    fig.suptitle("Word-level latent-Hanja residual vs. model scale", fontsize=11.5,
                 x=0.01, ha="left", weight="medium")
    _save(fig, "fig5_residual_scaling")


def _save(fig, fname):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{fname}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{fname}.pdf / .png")


def main():
    os.makedirs(FIGS, exist_ok=True)
    _bar_by_model("__meaning_id", "hanja_gain",
                  "Hanja Gain: does correct Hanja help?", "Hanja Gain (acc)",
                  ACCENT, "fig1_hanja_gain", hi=0.65)
    _bar_by_model("", "wrong_hanja_cost",
                  "Wrong-Hanja Cost: does wrong Hanja mislead?", "Wrong-Hanja Cost (acc)",
                  WARN, "fig2_wrong_hanja_cost", hi=0.7)
    _bar_by_model("", "context_override_rate",
                  "Context Override Rate: trusts context over wrong Hanja", "Override Rate",
                  MUTED, "fig3_context_override", hi=1.0)
    fig_representation()
    fig_scaling()


if __name__ == "__main__":
    main()
