"""Expand reviewed CSV word lists into per-condition experimental items.

Reads:  data/lexical_items.csv, data/homophones.csv
Writes: runs/items_expanded.jsonl   (sentence-level conditions, for behavioral)
        runs/word_quads.jsonl        (word-level quadruples, for representation)
        runs/disambiguation.jsonl    (homophone disambiguation + conflict items)

Pure stdlib. Run before any experiment:  python3 src/expand.py
"""
from __future__ import annotations
import csv, json, os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
RUNS = os.path.join(HERE, "runs")
PLACEBO = "가나다"  # meaningless Hangul filler for the placebo-bracket control (C4)


def _read_csv(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _annotate(sentence, head, gloss):
    """Insert `(gloss)` right after the first occurrence of `head`."""
    return sentence.replace(head, f"{head}({gloss})", 1)


def _chinese_sentences():
    try:
        return {r["id"]: r["chinese_sentence"] for r in _read_csv("chinese_sentences.csv")}
    except FileNotFoundError:
        return {}


def expand_lexical():
    """C1/C2/C4 sentence conditions for Sino-Korean items; C1 only for controls.

    (C3 wrong-Hanja for plain Sino-Korean needs a native-supplied wrong char and
     is emitted only when a `wrong_hanja` column is present and filled.)
    """
    zh = _chinese_sentences()
    items, quads = [], []
    for r in _read_csv("lexical_items.csv"):
        iid, cat = r["id"], r["category"]
        han, hanja = r["hangul"], r["hanja"].strip()
        sent = r["sentence_draft"]
        # word-level quadruple for representation (needs a real Hanja/Chinese anchor).
        # korean_sentence / chinese_sentence enable CONTEXTUAL extraction.
        quads.append({
            "item_id": iid, "category": cat, "hangul": han,
            "hanja": hanja or None, "chinese": r["chinese_equiv"] or None,
            "english": r["english_gloss"] or None,
            "korean_sentence": sent, "chinese_sentence": zh.get(iid) or None,
        })
        # sentence conditions
        items.append({"item_id": iid, "category": cat, "condition": "C1",
                      "lang": "ko", "text": sent, "target": han})
        if cat == "sino_korean" and hanja:
            items.append({"item_id": iid, "category": cat, "condition": "C2",
                          "lang": "ko", "text": _annotate(sent, han, hanja),
                          "target": han, "hanja_shown": hanja, "hanja_correct": hanja})
            items.append({"item_id": iid, "category": cat, "condition": "C4",
                          "lang": "ko", "text": _annotate(sent, han, PLACEBO),
                          "target": han, "hanja_shown": PLACEBO, "hanja_correct": hanja})
            wrong = r.get("wrong_hanja", "").strip()
            if wrong:
                items.append({"item_id": iid, "category": cat, "condition": "C3",
                              "lang": "ko", "text": _annotate(sent, han, wrong),
                              "target": han, "hanja_shown": wrong, "hanja_correct": hanja})
    return items, quads


def expand_homophones():
    """Full C1-C4 conditions + disambiguation/conflict items for homophones."""
    import random
    items, disamb = [], []
    for idx, r in enumerate(_read_csv("homophones.csv")):
        iid, han = r["id"], r["hangul"]
        correct, wrong = r["target_hanja"].strip(), r["wrong_hanja_C3"].strip()
        sent = r["context_draft"]
        # CSV always lists the correct Hanja as opt_A -> must shuffle, else the answer
        # is always position A and any position-bias model scores 100% trivially.
        opts = [r["opt_A"], r["opt_B"], r["opt_C"], r["opt_D"]]
        random.Random(idx).shuffle(opts)
        # behavioral sentence conditions
        items.append({"item_id": iid, "category": "homophone", "condition": "C1",
                      "lang": "ko", "text": sent, "target": han})
        items.append({"item_id": iid, "category": "homophone", "condition": "C2",
                      "lang": "ko", "text": _annotate(sent, han, correct),
                      "target": han, "hanja_shown": correct, "hanja_correct": correct})
        items.append({"item_id": iid, "category": "homophone", "condition": "C3",
                      "lang": "ko", "text": _annotate(sent, han, wrong),
                      "target": han, "hanja_shown": wrong, "hanja_correct": correct})
        items.append({"item_id": iid, "category": "homophone", "condition": "C4",
                      "lang": "ko", "text": _annotate(sent, han, PLACEBO),
                      "target": han, "hanja_shown": PLACEBO, "hanja_correct": correct})
        # disambiguation task (4-way choice). answer = index of correct hanja in opts.
        # opts carry a "(meaning)" suffix; match on the leading Hanja before "(".
        answer = next((i for i, o in enumerate(opts)
                       if o.split("(")[0].strip() == correct), None)
        disamb.append({
            "item_id": iid, "hangul": han, "options": opts, "answer_idx": answer,
            "target_hanja": correct, "wrong_hanja": wrong,
            # four bracket conditions for the disambiguation question:
            "context_C1": sent,                           # Hangul-only (no bracket)
            "context_C2": _annotate(sent, han, correct),  # correct Hanja shown
            "context_C3": _annotate(sent, han, wrong),    # wrong Hanja, context says otherwise (§5.3.2)
            "context_C4": _annotate(sent, han, PLACEBO),  # placebo bracket
        })
    return items, disamb


def expand_lowfreq():
    """Meaning-ID items for low-frequency Sino-Korean words (to break the Hanja Gain
    ceiling). 4 options = correct meaning + 3 meanings sampled from OTHER words, so all
    distractors are real Sino-Korean glosses. Conditions add Hanja to the word itself."""
    import random
    rows = _read_csv("low_freq.csv")
    meanings = [r["meaning"] for r in rows]
    rng = random.Random(0)
    out = []
    for i, r in enumerate(rows):
        iid, han, hanja = r["id"], r["hangul"], r["hanja"].strip()
        correct = r["meaning"]
        pool = [m for j, m in enumerate(meanings) if j != i]
        opts = rng.sample(pool, 3) + [correct]
        rng.shuffle(opts)
        ans = opts.index(correct)
        rec = {"item_id": iid, "hangul": han, "options": opts, "answer_idx": ans,
               "target_hanja": hanja, "wrong_hanja": r.get("wrong_hanja", "").strip(),
               # word forms per condition (no disambiguating context — only the Hanja helps)
               "word_C1": han, "word_C2": f"{han}({hanja})", "word_C4": f"{han}({PLACEBO})"}
        if rec["wrong_hanja"]:
            rec["word_C3"] = f"{han}({rec['wrong_hanja']})"
        out.append(rec)
    return out


def main():
    os.makedirs(RUNS, exist_ok=True)
    lex_items, quads = expand_lexical()
    hp_items, disamb = expand_homophones()
    lowfreq = expand_lowfreq()
    items = lex_items + hp_items

    def dump(name, rows):
        with open(os.path.join(RUNS, name), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(rows)

    n1 = dump("items_expanded.jsonl", items)
    n2 = dump("word_quads.jsonl", quads)
    n3 = dump("disambiguation.jsonl", disamb)
    n4 = dump("lowfreq_meaning.jsonl", lowfreq)
    miss = sum(1 for d in disamb if d["answer_idx"] is None)
    print(f"items_expanded.jsonl : {n1} conditioned sentences")
    print(f"word_quads.jsonl     : {n2} word quadruples")
    print(f"disambiguation.jsonl : {n3} homophone items"
          + (f"  (WARNING: {miss} with no matching option for target_hanja)" if miss else ""))
    print(f"lowfreq_meaning.jsonl: {n4} low-frequency meaning-ID items")


if __name__ == "__main__":
    main()
