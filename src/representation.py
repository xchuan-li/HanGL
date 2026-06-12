"""Representation experiment (RQ2): is Hangul Sino-Korean internally closer to
its Chinese/Hanja equivalent than native Korean is?

Robustness choices baked in (see PROPOSAL §5.2):
  1. PRIMARY metric is retrieval rank, not raw cosine.
  2. Anisotropy correction: per-layer mean-centering before any similarity.
  3. Always a DIFFERENTIAL: Sino-Korean alignment minus native-Korean control.
  4. Layer-wise: report the curve, expect mid/high layers to align more.

Needs:  pip install torch transformers
Reads:  runs/word_quads.jsonl
Writes: runs/representation.json

Run:  python3 src/representation.py --model Qwen/Qwen2.5-1.5B
"""
from __future__ import annotations
import argparse, json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")


def _derangement(n, seed=0):
    """A fixed permutation of range(n) with no fixed points (i -> p[i] != i)."""
    import random
    rng = random.Random(seed)
    if n < 2:
        return list(range(n))
    while True:
        p = list(range(n)); rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


def _load_quads():
    with open(os.path.join(RUNS, "word_quads.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _require_libs():
    try:
        import torch, transformers  # noqa
    except ImportError:
        sys.exit("representation.py needs torch+transformers:\n"
                 "    pip install torch transformers\n"
                 "(the rest of the pipeline runs without them.)")


_DEVICE_MAP = None  # set to "auto" via --device_map to shard large models across GPUs


def _load_model(model_name):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if torch.cuda.is_available():
        dev, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        dev, dtype = "mps", torch.float32
    else:
        dev, dtype = "cpu", torch.float32
    if _DEVICE_MAP:  # sharded across GPUs; feed inputs to cuda:0, let accelerate dispatch
        model = AutoModel.from_pretrained(model_name, output_hidden_states=True,
                                          torch_dtype=dtype, device_map=_DEVICE_MAP).eval()
        dev = "cuda:0"
    else:
        model = AutoModel.from_pretrained(model_name, output_hidden_states=True,
                                          torch_dtype=dtype).to(dev).eval()
    print(f"  [device={dev} dtype={dtype} device_map={_DEVICE_MAP}]")
    return tok, model, dev


def _word_span_tokens(tok, sentence, word):
    """Token indices whose char-offsets overlap the first occurrence of `word`."""
    s = sentence.find(word)
    if s < 0:
        return None
    e = s + len(word)
    enc = tok(sentence, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc["offset_mapping"][0].tolist()
    idx = [i for i, (a, b) in enumerate(offsets) if b > a and a < e and b > s]
    return enc, idx or None


def extract_isolated(model_name, words):
    """{word: [L+1, H]} = last-token hidden state of the word in isolation."""
    import torch
    tok, model, dev = _load_model(model_name)
    reps = {}
    with torch.no_grad():
        for w in words:
            enc = tok(w, return_tensors="pt").to(dev)
            hs = model(**enc).hidden_states
            reps[w] = torch.stack([h[0, -1].float().cpu() for h in hs])
    return reps


def extract_contextual(model_name, pairs):
    """pairs: list of (key, sentence, word). Returns {key: [L+1, H]} = hidden states
    mean-pooled over `word`'s subword span inside `sentence`."""
    import torch
    tok, model, dev = _load_model(model_name)
    reps, skipped = {}, []
    with torch.no_grad():
        for key, sentence, word in pairs:
            span = _word_span_tokens(tok, sentence, word)
            if span is None or span[1] is None:
                skipped.append((key, word)); continue
            enc, idx = span
            hs = model(**{k: v.to(dev) for k, v in enc.items()
                          if k != "offset_mapping"}).hidden_states
            reps[key] = torch.stack([h[0, idx].mean(0).float().cpu() for h in hs])  # [L+1, H]
    if skipped:
        print(f"  (contextual: skipped {len(skipped)} unlocatable spans: {skipped[:5]}...)")
    return reps


def center_per_layer(reps):
    """Mean-centering: subtract the per-layer mean over all words.
    WARNING: does NOT remove rogue/outlier dimensions (they vary per token, not as a
    constant offset). On Qwen2.5-1.5B this leaves a ~rank-1 space -> cosine is degenerate.
    Use `standardize_per_layer` instead; kept here only for comparison."""
    import torch
    stack = torch.stack(list(reps.values()))         # [N, L, H]
    mean = stack.mean(dim=0, keepdim=True)           # [1, L, H]
    return {w: v - mean[0] for w, v in reps.items()}


def standardize_per_layer(reps, eps=1e-6):
    """Whitening (z-score per dimension across the vocab, per layer). Neutralizes
    rogue dimensions that otherwise dominate cosine similarity."""
    import torch
    stack = torch.stack(list(reps.values()))         # [N, L, H]
    mean = stack.mean(dim=0, keepdim=True)
    std = stack.std(dim=0, keepdim=True)
    return {w: (v - mean[0]) / (std[0] + eps) for w, v in reps.items()}


def _normalize(reps, how):
    return standardize_per_layer(reps) if how == "standardize" else center_per_layer(reps)


def cosine(a, b):
    import torch
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)  # over H -> [L]


def retrieval_rank(reps, query, gold, candidates, layer):
    """Rank of `gold` among `candidates` by cosine to `query` at a layer (1=best)."""
    sims = [(c, float(cosine(reps[query][layer], reps[c][layer]))) for c in candidates]
    sims.sort(key=lambda x: -x[1])
    order = [c for c, _ in sims]
    return order.index(gold) + 1


def analyze(model_name, mode="contextual", norm="standardize"):
    """Item-keyed reps: '<id>:ko' = Korean target, '<id>:zh' = Chinese equivalent.

    mode='isolated'   - words embedded alone, last-token (the Run-001 config).
    mode='contextual' - target mean-pooled over its subword span inside a sentence.
    """
    import torch
    quads = _load_quads()
    sino = [q for q in quads if q["category"] == "sino_korean" and q["chinese"]]
    native = [q for q in quads if q["category"] == "native_korean" and q["chinese"]]

    if mode == "isolated":
        vocab = sorted({q["hangul"] for q in sino + native}
                       | {q["chinese"] for q in sino + native})
        word_reps = extract_isolated(model_name, vocab)
        reps = {}
        for q in sino + native:
            reps[f"{q['item_id']}:ko"] = word_reps[q["hangul"]]
            reps[f"{q['item_id']}:zh"] = word_reps[q["chinese"]]
    else:
        pairs, missing = [], []
        for q in sino + native:
            ks, cs = q.get("korean_sentence"), q.get("chinese_sentence")
            if not (ks and cs):
                missing.append(q["item_id"]); continue
            pairs.append((f"{q['item_id']}:ko", ks, q["hangul"]))
            pairs.append((f"{q['item_id']}:zh", cs, q["chinese"]))
        if missing:
            print(f"  (skipped {len(missing)} items lacking KO/ZH sentences: {missing})")
        # CONTROL 2 (same-template wrong target): keep each Chinese sentence frame
        # but swap its content word for a deranged partner's word, pool over the
        # swapped word. Isolates "alignment from the word" vs "from the template".
        sino_ok = [q for q in sino if q.get("korean_sentence") and q.get("chinese_sentence")]
        perm = _derangement(len(sino_ok))
        for i, q in enumerate(sino_ok):
            wrong = sino_ok[perm[i]]["chinese"]
            corrupted = q["chinese_sentence"].replace(q["chinese"], wrong, 1)
            if wrong in corrupted:
                pairs.append((f"{q['item_id']}:zh_wrongtpl", corrupted, wrong))
        reps = extract_contextual(model_name, pairs)

    reps = _normalize(reps, norm)
    sino = [q for q in sino if f"{q['item_id']}:ko" in reps and f"{q['item_id']}:zh" in reps]
    native = [q for q in native if f"{q['item_id']}:ko" in reps and f"{q['item_id']}:zh" in reps]
    zh_keys = [f"{q['item_id']}:zh" for q in sino + native]  # retrieval candidate pool
    # CONTROL 1 (shuffled Chinese): pair each KO target with a deranged partner's ZH.
    sperm = _derangement(len(sino))

    def _cos(a_key, b_key, L):
        return float(cosine(reps[a_key][L], reps[b_key][L]))

    n_layers = next(iter(reps.values())).shape[0]
    per_layer = []
    for L in range(n_layers):
        sk = torch.tensor([_cos(f"{q['item_id']}:ko", f"{q['item_id']}:zh", L)
                           for q in sino]).mean()
        nk = torch.tensor([_cos(f"{q['item_id']}:ko", f"{q['item_id']}:zh", L)
                           for q in native]).mean()
        # control means (only meaningful in contextual mode)
        shuf = torch.tensor([_cos(f"{sino[i]['item_id']}:ko", f"{sino[sperm[i]]['item_id']}:zh", L)
                             for i in range(len(sino))]).mean() if mode == "contextual" else float("nan")
        tpl_keys = [q for q in sino if f"{q['item_id']}:zh_wrongtpl" in reps]
        wtpl = (torch.tensor([_cos(f"{q['item_id']}:ko", f"{q['item_id']}:zh_wrongtpl", L)
                              for q in tpl_keys]).mean() if tpl_keys else float("nan"))
        ranks = [retrieval_rank(reps, f"{q['item_id']}:ko", f"{q['item_id']}:zh", zh_keys, L)
                 for q in sino]
        per_layer.append({
            "layer": L, "alignment_score": float(sk - nk),
            "sino_cosine": float(sk), "native_cosine": float(nk),
            # control gaps: positive = signal survives the control
            "vs_shuffled_chinese": float(sk - shuf),     # true pair > random Chinese pair
            "vs_wrong_template": float(sk - wtpl),       # true word > wrong word, same frame
            "mean_retrieval_rank": sum(ranks) / len(ranks),
            "top1_retrieval_acc": sum(r == 1 for r in ranks) / len(ranks),
        })
    return {"model": model_name, "mode": mode, "n_sino": len(sino),
            "n_native": len(native), "n_chinese_pool": len(zh_keys),
            "n_wrong_template": len(tpl_keys), "layers": per_layer}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--mode", default="contextual", choices=["isolated", "contextual"])
    ap.add_argument("--norm", default="standardize", choices=["standardize", "center"])
    ap.add_argument("--device_map", default=None, help="'auto' to shard a large model across GPUs")
    args = ap.parse_args()
    _require_libs()
    global _DEVICE_MAP
    _DEVICE_MAP = args.device_map
    result = analyze(args.model, args.mode, args.norm)
    tag = args.model.split("/")[-1] + "_" + args.mode + "_" + args.norm
    out = os.path.join(RUNS, f"representation_{tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    best = max(result["layers"], key=lambda l: l["alignment_score"])
    print(f"model={result['model']} mode={args.mode}  best layer={best['layer']}  "
          f"alignment={best['alignment_score']:+.3f}  "
          f"top1_retrieval={best['top1_retrieval_acc']:.2f}")
    print(f"-> runs/representation_{tag}.json")


if __name__ == "__main__":
    main()
