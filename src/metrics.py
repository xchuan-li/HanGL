"""Compute the 5 core HanGL metrics with item-clustered bootstrap 95% CIs.

Each item is measured under conditions C1-C4 and (optionally) several prompt
variants. We aggregate variants within an item (item-condition accuracy), then
bootstrap by resampling ITEMS with replacement (the correct cluster — variants are
nested within items). Reports point estimate + 95% percentile CI.

Run:  python3 src/metrics.py                       # reads behavioral_results.jsonl
      python3 src/metrics.py --results runs/behavioral_anthropic_claude-opus-4-8.jsonl
"""
from __future__ import annotations
import argparse, json, math, os, random

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _per_item(results, task="disambiguation"):
    """Per item: accuracy computed over VALID responses (pred_idx not None) and the
    validity rate per condition. Invalid (unparseable) responses are excluded from
    accuracy, not scored wrong -> separates semantic ability from format-following."""
    agg = {}
    for r in results:
        if r.get("task") != task:
            continue
        d = agg.setdefault(r["item_id"], {"correct": {}, "valid": {}, "follow": []})
        valid = r.get("pred_idx") is not None
        d["valid"].setdefault(r["condition"], []).append(valid)
        if valid:
            d["correct"].setdefault(r["condition"], []).append(bool(r["correct"]))
            if r["condition"] == "C3" and "followed_bracket" in r:
                d["follow"].append(bool(r["followed_bracket"]))
    items = {}
    for iid, d in agg.items():
        acc = {c: sum(v) / len(v) for c, v in d["correct"].items() if v}
        valid = {c: sum(v) / len(v) for c, v in d["valid"].items()}
        follow = sum(d["follow"]) / len(d["follow"]) if d["follow"] else None
        items[iid] = {"acc": acc, "valid": valid, "follow": follow}
    return items


def _metrics_from(items):
    """Point metrics from a dict of per-item summaries."""
    def mean(cond, key="acc"):
        vals = [it[key][cond] for it in items.values() if cond in it[key]]
        return sum(vals) / len(vals) if vals else float("nan")

    present = {c for it in items.values() for c in it["acc"]}
    a = {c: mean(c) for c in present}
    # invalid rate = 1 - mean validity across all conditions (format-following signal)
    vrates = [v for it in items.values() for v in it["valid"].values()]
    follows = [it["follow"] for it in items.values() if it["follow"] is not None]
    m = {"invalid_rate": 1 - (sum(vrates) / len(vrates) if vrates else 1.0)}
    if "C1" in a:
        m["disambiguation_acc"] = a["C1"]                       # Hangul-only accuracy
    if "C2" in a and "C1" in a:
        m["hanja_gain"] = a["C2"] - a["C1"]                    # does correct Hanja help?
    if "C1" in a and "C3" in a:
        m["wrong_hanja_cost"] = a["C1"] - a["C3"]
    if "C2" in a and "C4" in a:
        m["bracket_placebo_delta"] = a["C2"] - a["C4"]         # Hanja content vs bracket presence
    if "C3" in a:
        m["context_override_rate"] = a["C3"]
        if follows:
            m["bracket_follow_rate"] = sum(follows) / len(follows)
    return m


def bootstrap(items, B=5000, seed=0):
    rng = random.Random(seed)
    ids = list(items)
    point = _metrics_from(items)
    samples = {k: [] for k in point}
    for _ in range(B):
        draw = {i: items[ids[rng.randrange(len(ids))]] for i in range(len(ids))}
        mb = _metrics_from(draw)
        for k, v in mb.items():
            samples[k].append(v)
    out = {}
    for k, v in point.items():
        s = sorted(x for x in samples[k] if not math.isnan(x))
        if len(s) < 0.5 * B or math.isnan(v):
            out[k] = {"point": round(v, 4) if not math.isnan(v) else None, "ci95": None}
        else:
            lo, hi = s[int(0.025 * len(s))], s[int(0.975 * len(s))]
            out[k] = {"point": round(v, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    out["_n_items"] = len(ids)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(RUNS, "behavioral_results.jsonl"))
    ap.add_argument("--task", default="disambiguation")
    ap.add_argument("-B", type=int, default=5000)
    args = ap.parse_args()
    items = _per_item(_load(args.results), task=args.task)
    m = bootstrap(items, B=args.B)
    print(json.dumps(m, ensure_ascii=False, indent=2))
    out = args.results.replace("behavioral", "metrics").replace(".jsonl", ".json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    print(f"\n-> {os.path.relpath(out, HERE)}  (n={m['_n_items']} items, B={args.B})")


if __name__ == "__main__":
    main()
