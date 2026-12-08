r"""Check that your multi-hop questions really are multi-hop, before you run any system.

For each question you list `evidence` phrases: short exact snippets from the document(s) that you
need to answer it (for example one from a method section and one from a results table).
This script reads PrivGraphAI's saved elements file and reports, per question:
  * whether every phrase occurs in the document at all (typos in a phrase are caught here), and
  * whether ONE element already contains all phrases. If so, the question can be answered from a
    single passage, so it is not a real multi-hop test.

  python check_questions.py --questions my_multihop.json --elements C:\pilot\p_elements.json
"""
import argparse
import json
from pathlib import Path


def norm(text):
    return " ".join(text.lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--elements", required=True, help="the --elements file written by the ingest command")
    args = ap.parse_args()

    elements = json.loads(Path(args.elements).read_text(encoding="utf-8"))
    texts = {}
    for e in elements:
        body = " ".join(filter(None, [e.get("content"), e.get("ai_description")]))
        texts[e["element_id"]] = norm(body)

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    good = 0
    for q in questions:
        phrases = [p for p in q.get("evidence", []) if p.strip()]
        if len(phrases) < 2:
            print(f"{q['id']:>5}  WARNING: list at least 2 evidence phrases")
            continue
        where = {p: [i for i, t in texts.items() if norm(p) in t] for p in phrases}
        missing = [p for p, ids in where.items() if not ids]
        single = [i for i, t in texts.items() if all(norm(p) in t for p in phrases)]
        if missing:
            status = "FIX: phrase not found -> " + "; ".join(repr(p[:40]) for p in missing)
        elif single:
            status = f"NOT MULTI-HOP: one element contains everything ({', '.join(single[:3])})"
        else:
            status = "OK multi-hop: " + " + ".join(",".join(ids[:2]) for ids in where.values())
            good += 1
        print(f"{q['id']:>5}  {status}")
    print(f"\n{good}/{len(questions)} questions are genuine multi-hop with their evidence found.")


if __name__ == "__main__":
    main()
