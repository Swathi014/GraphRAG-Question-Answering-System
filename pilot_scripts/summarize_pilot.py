"""Summarize results.csv after you have filled in the 'correct' column.

    python summarize_pilot.py

'correct': 1 = fully correct, 0.5 = partly correct, 0 = wrong.
Retrieval hit uses 'hit_manual' (0/1) when filled, otherwise 'hit_auto'.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results.csv")
args = ap.parse_args()
rows = list(csv.DictReader(open(HERE / args.results, newline="", encoding="utf-8-sig")))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(v):
    return f"{st.mean(v):.2f}" if v else "n/a"


groups = defaultdict(list)
for r in rows:
    groups[(r["system"], "all")].append(r)
    groups[(r["system"], r["type"])].append(r)

lines = ["| System | Question type | N scored | Mean correctness | Retrieval hit rate | Median latency (s) | 95th pct latency (s) | Mean context (chars) |",
         "|---|---|---|---|---|---|---|---|"]
for (system, qtype), rs in sorted(groups.items()):
    scored = [num(r["correct"]) for r in rs if num(r["correct"]) is not None]
    hits = [num(r["hit_manual"]) if num(r["hit_manual"]) is not None else num(r["hit_auto"]) for r in rs]
    hits = [h for h in hits if h is not None]
    secs = sorted(num(r["seconds"]) for r in rs if num(r["seconds"]) is not None)
    ctx = [num(r["context_chars"]) for r in rs if num(r["context_chars"]) is not None]
    p95 = secs[min(len(secs) - 1, int(round(0.95 * (len(secs) - 1))))] if secs else None
    lines.append(
        f"| {system} | {qtype} | {len(scored)}/{len(rs)} | {mean(scored)} | {mean(hits)} | "
        f"{(f'{st.median(secs):.1f}' if secs else 'n/a')} | {(f'{p95:.1f}' if p95 is not None else 'n/a')} | "
        f"{(f'{st.mean(ctx):.0f}' if ctx else 'n/a')} |"
    )

extra = []
pg = [r for r in rows if r["system"] == "privgraph"]
if pg:
    routes = defaultdict(int)
    for r in pg:
        routes[r["route"] or "unknown"] += 1
    retries = [num(r["retries"]) for r in pg if num(r["retries"]) is not None]
    suff = [str(r["sufficient"]).lower() == "true" for r in pg if r["sufficient"] != ""]
    extra.append("\nPrivGraphAI routes chosen: " + ", ".join(f"{k}: {v}" for k, v in sorted(routes.items())))
    if retries:
        extra.append(f"Mean retries per question: {st.mean(retries):.2f}")
    if suff:
        extra.append(f"Verifier judged evidence sufficient: {sum(suff)}/{len(suff)}")
errs = [r for r in rows if r["notes"].startswith("ERROR")]
if errs:
    extra.append(f"Rows with errors: {len(errs)} (see notes column)")

out = "\n".join(lines + extra)
print(out)
(HERE / "summary.md").write_text(out + "\n", encoding="utf-8")
print("\nSaved to summary.md")
