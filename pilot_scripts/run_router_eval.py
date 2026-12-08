r"""Measure how well the routing agent separates single-fact questions from multi-fact ones.

Only the router runs (one short model call per question), so 29 questions take a few minutes.
Nothing in the PrivGraphAI project is modified.

  & "D:\...\GraphRAG-Question-Answering-System\venv\Scripts\python.exe" run_router_eval.py --out router_current.csv
  & "D:\...\venv\Scripts\python.exe" run_router_eval.py --prompt-file router_prompt_fewshot.txt --out router_fewshot.csv

--prompt-file swaps the routing prompt IN MEMORY, so you can try a different prompt without editing the project.

Labels: "vector" = one fact in one passage, table row or figure.
        "multi"  = needs several passages or entities; "graph" or "hybrid" both count as right.
The labels are our judgement. Edit LABELS if you disagree, and decide them BEFORE looking at the router's answers.
"""
import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
PRIVGRAPH_DIR = r"D:\Mtech2025\S3 MAIN PROJECT\Main Project\GraphRAG-Question-Answering-System"

# survey questions (text comes from questions.json)
SURVEY_LABELS = {
    "S1": "vector", "S2": "vector", "S3": "vector", "S4": "vector", "S5": "vector", "S6": "vector",
    "S7": "vector", "S8": "vector",
    "M1": "multi", "M2": "multi", "M3": "multi", "M4": "multi", "M5": "vector", "M6": "multi",
    "M7": "multi", "M8": "vector", "M9": "multi", "M10": "multi", "M11": "multi", "M12": "vector",
}
# multimodal test document questions
TESTDOC = [
    ("T1", "Which sensor model was deployed, and in how many greenhouses?", "vector"),
    ("T2", "Who led the pilot?", "vector"),
    ("T3", "What is the offset of sensor S-103?", "vector"),
    ("T4", "Which sensor had the largest drift per month, and how large was it?", "vector"),
    ("T5", "In the correction formula, what does d represent?", "vector"),
    ("T6", "Which greenhouse had the highest mean corrected humidity in the chart, and what value?", "vector"),
    ("T7", "What is the corrected humidity for a raw reading of 70.0 from sensor S-102 at t = 2 months?", "multi"),
    ("T8", "Which greenhouse had the largest drift, and was its mean corrected humidity above the alarm threshold?", "multi"),
    ("T9", "Why was greenhouse G2 recalibrated, and on what date?", "vector"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", help="text file with a replacement routing prompt ({question} placeholder)")
    ap.add_argument("--out", default="router_eval.csv")
    ap.add_argument("--project-dir", default=PRIVGRAPH_DIR)
    args = ap.parse_args()

    # resolve paths BEFORE changing directory, so nothing is written into the project folder
    out_path = Path(args.out).resolve()
    prompt_path = Path(args.prompt_file).resolve() if args.prompt_file else None

    os.chdir(args.project_dir)
    sys.path.insert(0, args.project_dir)
    from privgraphai import routing_agent
    from privgraphai.config import DEFAULT_CONFIG
    from privgraphai.ollama_client import OllamaClient
    logging.getLogger("privgraphai").setLevel(logging.WARNING)

    if prompt_path:
        routing_agent._ROUTING_PROMPT = prompt_path.read_text(encoding="utf-8")
        print(f"Using routing prompt from {prompt_path}")

    llm = OllamaClient(DEFAULT_CONFIG.ollama_host, DEFAULT_CONFIG.request_timeout_s)
    router = routing_agent.RoutingAgent(DEFAULT_CONFIG, llm)

    items = []
    for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8")):
        items.append((q["id"], q["question"], SURVEY_LABELS[q["id"]]))
    items.extend(TESTDOC)

    rows, correct = [], 0
    for qid, question, label in items:
        t0 = time.perf_counter()
        route = router.route(question)
        secs = round(time.perf_counter() - t0, 1)
        ok = (route == "vector") if label == "vector" else (route in ("graph", "hybrid"))
        correct += ok
        rows.append({"id": qid, "label": label, "route": route, "match": int(ok), "seconds": secs, "question": question})
        print(f"{qid:>4} label={label:<6} route={route:<6} {'OK ' if ok else 'MISS'} {secs}s")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def rate(label):
        sub = [r for r in rows if r["label"] == label]
        return f"{sum(r['match'] for r in sub)}/{len(sub)}"

    counts = {k: sum(r["route"] == k for r in rows) for k in ("vector", "graph", "hybrid")}
    print(f"\nAgreement overall: {correct}/{len(rows)}  |  single-fact -> vector: {rate('vector')}  |  multi -> graph/hybrid: {rate('multi')}")
    print(f"Routes chosen: {counts}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
