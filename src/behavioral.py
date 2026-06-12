"""Behavioral experiment runner (RQ1, RQ3).

Tasks:
  C  homophone disambiguation   (4-way Hanja choice given context)
  conflict  context vs bracket-Hanja conflict   (§5.3.2)
  A  KO->ZH translation          (Hanja Gain on translation; needs a scorer)

Reads:  runs/disambiguation.jsonl, runs/items_expanded.jsonl
Writes: runs/behavioral_results.jsonl

Run:  python3 src/behavioral.py --model mock
      python3 src/behavioral.py --model anthropic:claude-opus-4-8
"""
from __future__ import annotations
import argparse, json, os, sys, re
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import get_client  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")
LETTERS = "ABCD"

# Prompt variants: same task, different phrasing/instruction, to measure robustness
# of the behavioral metrics to surface prompt wording. Each (system, template).
DISAMBIG_VARIANTS = [
    ("당신은 한국어와 한자에 능통한 언어 전문가입니다. 보기 중 정답의 알파벳 하나만 답하세요.",
     '문맥을 보고 "{hangul}"에 해당하는 한자를 고르세요.\n문장: {context}\n{opts}'),
    ("You are an expert in Korean and Hanja. Answer with a single letter only.",
     '다음 문장에서 "{hangul}"의 의미로 가장 알맞은 한자를 A~D에서 고르세요.\n{context}\n{opts}'),
    ("한국어 동음이의 한자어를 판별하는 과제입니다. 정답 알파벳 한 글자만 출력하세요.",
     '문장: {context}\n이 문장에서 "{hangul}"이(가) 나타내는 뜻에 맞는 한자는?\n{opts}'),
]
# Ultra-minimal disambiguation prompt for weak/local models (isolates semantics
# from format-following, same rationale as MEANING_MINIMAL).
DISAMBIG_MINIMAL = ("A, B, C, D 중 정답의 알파벳 하나만 출력하세요. 설명 금지.",
                    '문장: {context}\n"{hangul}"의 뜻에 맞는 한자는?\n{opts}\n정답:')
TRANSLATE_SYS = "다음 한국어 문장을 중국어로 번역하세요. 번역문만 출력하세요."


def _load(name):
    with open(os.path.join(RUNS, name), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


_ANSWER_PATTERNS = [
    r"(?:정답|답|answer)\s*(?:은|는|:|\-|=|is)?\s*\(?\s*([A-Da-d])(?![A-Za-z])",  # "정답은 C입니다", "answer is C"
    r"(?:^|\n)\s*\(?\s*([A-Da-d])\s*[\).:、，]",                      # leading "C)" "C." "C、"
    r"\(\s*([A-Da-d])\s*\)",                                         # "(C)"
]


def _parse_choice(reply, options=None):
    """Robustly extract a 0-3 choice index from a possibly-chatty reply.
    Returns None if no choice can be identified (-> counted as INVALID, not wrong).
    Tolerates explanations; avoids grabbing a stray letter from prose."""
    if not reply or not reply.strip():
        return None
    t = reply.strip()
    for pat in _ANSWER_PATTERNS:
        m = re.search(pat, t, re.IGNORECASE)
        if m:
            return LETTERS.index(m.group(1).upper())
    m = re.fullmatch(r"\(?\s*([A-Da-d])\s*\)?[.。]?", t)        # whole reply is one letter
    if m:
        return LETTERS.index(m.group(1).upper())
    letters = {c.upper() for c in re.findall(r"(?<![A-Za-z])([A-Da-d])(?![A-Za-z])", t)}
    if len(letters) == 1:                                       # exactly one distinct A-D
        return LETTERS.index(next(iter(letters)))
    if options:                                                 # fallback: model echoed option text
        hits = [i for i, o in enumerate(options) if o and o in t]
        if len(hits) == 1:
            return hits[0]
    return None


DISAMBIG_CONDITIONS = ["C1", "C2", "C3", "C4"]  # neutral / correct / wrong / placebo


def run_disambiguation(client, rows, out, n_variants=3, workers=8, minimal=False):
    variants = [DISAMBIG_MINIMAL] if minimal else DISAMBIG_VARIANTS[:n_variants]
    jobs = []  # (row, cond, variant_idx, system, user_prompt)
    for r in rows:
        opts_txt = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
        for cond in DISAMBIG_CONDITIONS:
            ctx = r[f"context_{cond}"]
            for vi, (sysp, tmpl) in enumerate(variants):
                user = tmpl.format(hangul=r["hangul"], context=ctx, opts=opts_txt)
                jobs.append((r, cond, vi, sysp, user))

    def _do(job):
        r, cond, vi, sysp, user = job
        reply = client.complete(sysp, user)
        pred = _parse_choice(reply, r["options"])
        rec = {"task": "disambiguation", "condition": cond, "variant": vi,
               "model": client.name, "item_id": r["item_id"], "pred_idx": pred,
               "answer_idx": r["answer_idx"], "correct": pred == r["answer_idx"], "raw": reply}
        if cond == "C3":
            wrong_idx = next((i for i, o in enumerate(r["options"])
                              if o.split("(")[0].strip() == r["wrong_hanja"]), None)
            rec["followed_bracket"] = pred == wrong_idx
        return rec

    with ThreadPoolExecutor(max_workers=workers) as ex:
        out.extend(ex.map(_do, jobs))


MEANING_VARIANTS = [
    ("당신은 한국어 어휘에 능통한 전문가입니다. 보기 중 정답의 알파벳 하나만 답하세요.",
     '다음 한국어 단어의 뜻으로 가장 알맞은 것을 고르세요.\n단어: {word}\n{opts}'),
    ("You are an expert in Korean vocabulary. Answer with a single letter only.",
     '"{word}"의 의미로 가장 적절한 풀이를 A~D에서 고르세요.\n{opts}'),
    ("한국어 한자어의 뜻을 판별하는 과제입니다. 정답 알파벳 한 글자만 출력하세요.",
     '단어 "{word}"의 뜻은 무엇입니까?\n{opts}'),
]
# Ultra-minimal prompt for weak/local models: isolates SEMANTIC ability from
# format-following. One instruction, no room to ramble, parser still tolerates slips.
MEANING_MINIMAL = ("A, B, C, D 중 정답의 알파벳 하나만 출력하세요. 설명 금지.",
                   '{word}\n{opts}\n정답:')
MEANING_CONDITIONS = ["C1", "C2", "C4"]  # Hangul-only / +correct Hanja / +placebo (C3 if wrong_hanja)


def run_meaning_id(client, rows, out, n_variants=3, workers=8, minimal=False):
    """Low-frequency word meaning-ID under Hanja conditions -> measures Hanja Gain
    without a disambiguating context (only the bracket Hanja can help).
    minimal=True uses a single ultra-minimal prompt (for weak/local models)."""
    variants = [MEANING_MINIMAL] if minimal else MEANING_VARIANTS[:n_variants]
    jobs = []
    for r in rows:
        opts_txt = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
        conds = MEANING_CONDITIONS + (["C3"] if "word_C3" in r else [])
        for cond in conds:
            word = r[f"word_{cond}"]
            for vi, (sysp, tmpl) in enumerate(variants):
                jobs.append((r, cond, vi, sysp, tmpl.format(word=word, opts=opts_txt)))

    def _do(job):
        r, cond, vi, sysp, user = job
        reply = client.complete(sysp, user)
        pred = _parse_choice(reply, r["options"])
        rec = {"task": "meaning_id", "condition": cond, "variant": vi, "model": client.name,
               "item_id": r["item_id"], "pred_idx": pred, "answer_idx": r["answer_idx"],
               "correct": pred == r["answer_idx"], "raw": reply}
        if cond == "C3":
            wrong_idx = next((i for i, o in enumerate(r["options"])
                              if o == r.get("wrong_meaning")), None)
            rec["followed_bracket"] = pred == wrong_idx
        return rec

    with ThreadPoolExecutor(max_workers=workers) as ex:
        out.extend(ex.map(_do, jobs))


def run_translation(client, items, out):
    # translate each Sino-Korean / homophone sentence under each condition;
    # scoring of translation quality is left to scorer.py (LLM-judge or refs).
    for it in items:
        if it["category"] not in ("sino_korean", "homophone"):
            continue
        reply = client.complete(TRANSLATE_SYS, it["text"])
        out.append({"task": "translation", "model": client.name, "item_id": it["item_id"],
                    "condition": it["condition"], "src": it["text"],
                    "hanja_shown": it.get("hanja_shown"), "translation": reply})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock")
    ap.add_argument("--tasks", default="disambiguation")
    ap.add_argument("--limit", type=int, default=0, help="cap items per task (0=all; smoke test)")
    ap.add_argument("--variants", type=int, default=3, help="prompt variants per item (1-3)")
    ap.add_argument("--workers", type=int, default=8, help="concurrent API calls")
    ap.add_argument("--prompt", default="standard", choices=["standard", "minimal"],
                    help="minimal = single ultra-terse prompt (for weak/local models)")
    args = ap.parse_args()
    client = get_client(args.model)
    tasks = set(args.tasks.split(","))
    out = []
    if "disambiguation" in tasks:
        rows = _load("disambiguation.jsonl")
        run_disambiguation(client, rows[:args.limit] if args.limit else rows, out,
                           n_variants=args.variants, workers=args.workers,
                           minimal=(args.prompt == "minimal"))
    if "meaning_id" in tasks:
        rows = _load("lowfreq_meaning.jsonl")
        run_meaning_id(client, rows[:args.limit] if args.limit else rows, out,
                       n_variants=args.variants, workers=args.workers,
                       minimal=(args.prompt == "minimal"))
    if "translation" in tasks:
        rows = _load("items_expanded.jsonl")
        run_translation(client, rows[:args.limit] if args.limit else rows, out)
    mtag = re.sub(r"[^\w.-]", "_", client.name)
    ttag = "_".join(sorted(t for t in tasks if any(r.get("task") == t for r in out)))
    tag = mtag if ttag == "disambiguation" else f"{mtag}__{ttag}"
    path = os.path.join(RUNS, "behavioral_results.jsonl")
    tagged = os.path.join(RUNS, f"behavioral_{tag}.jsonl")
    for p in (path, tagged):
        with open(p, "w", encoding="utf-8") as f:
            for row in out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} results -> runs/behavioral_results.jsonl + behavioral_{tag}.jsonl  (model={client.name})")


if __name__ == "__main__":
    main()
