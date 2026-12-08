r"""Ask the 9 multimodal test-document questions and log the results to a CSV.

Run from C:\pilot with the PrivGraphAI venv's Python (Wi-Fi on or off, both work):

  & "D:\...\GraphRAG-Question-Answering-System\venv\Scripts\python.exe" run_testdoc.py ^
      --graph C:\pilot\mm_graph2.json --elements C:\pilot\mm_elements2.json --out testdoc_after.csv

The graph is loaded once, so all 9 questions take a few minutes in total.
The CSV records the router's FIRST choice (the final strategy is often 'hybrid'
only because the retry widens the search) and each verifier verdict.
Nothing in the PrivGraphAI project is modified.
"""
import argparse
import csv
import logging
import os
import re
import sys
import time

PRIVGRAPH_DIR = r"D:\Mtech2025\S3 MAIN PROJECT\Main Project\GraphRAG-Question-Answering-System"

QUESTIONS = [
    (1, "text", "Which sensor model was deployed, and in how many greenhouses?", "HS-20, three greenhouses"),
    (2, "text", "Who led the pilot?", "Dr. R. Menon"),
    (3, "table", "What is the offset of sensor S-103?", "+0.3 %RH"),
    (4, "table", "Which sensor had the largest drift per month, and how large was it?", "S-102, 0.9 %RH per month"),
    (5, "formula", "In the correction formula, what does d represent?", "Drift per month (t = months since calibration)"),
    (6, "figure", "Which greenhouse had the highest mean corrected humidity in the chart, and what value?", "G2, 71.8"),
    (7, "table+formula", "What is the corrected humidity for a raw reading of 70.0 from sensor S-102 at t = 2 months?", "70.0 - (-0.8) - 0.9 x 2 = 69.0 %RH"),
    (8, "table+figure+text", "Which greenhouse had the largest drift, and was its mean corrected humidity above the alarm threshold?", "G2 (drift 0.9); 71.8 is above 70.0, so yes"),
    (9, "table+text", "Why was greenhouse G2 recalibrated, and on what date?", "Its sensor S-102 had the largest drift; 12 May"),
]


class Capture(logging.Handler):
    """Records the router's choices and the verifier's verdicts for one question."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.routes, self.verdicts = [], []

    def reset(self):
        self.routes, self.verdicts = [], []

    def emit(self, record):
        msg = record.getMessage()
        if record.name.endswith("routing_agent"):
            m = re.search(r"strategy=(\w+)", msg)
            if m:
                self.routes.append(m.group(1))
        elif record.name.endswith("verification_agent") and "sufficient=" in msg:
            self.verdicts.append("yes" if "sufficient=True" in msg else "no")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--elements", required=True)
    ap.add_argument("--out", default="testdoc_results.csv")
    ap.add_argument("--answer-prompt-file", help="text file replacing the answer prompt ({question} and {evidence})")
    args = ap.parse_args()

    out_path = os.path.abspath(args.out)  # resolve before changing directory (keeps the project folder clean)
    prompt_path = os.path.abspath(args.answer_prompt_file) if args.answer_prompt_file else None
    os.chdir(PRIVGRAPH_DIR)
    sys.path.insert(0, PRIVGRAPH_DIR)
    from privgraphai.config import DEFAULT_CONFIG
    from privgraphai.system import PrivGraphAISystem
    from privgraphai import qa_pipeline

    if prompt_path:  # swap the answer prompt in memory; no project file is changed
        with open(prompt_path, encoding="utf-8") as fh:
            qa_pipeline._ANSWER_PROMPT = fh.read()
        print(f"Using answer prompt from {prompt_path}")

    cap = Capture()
    base = logging.getLogger("privgraphai")
    base.setLevel(logging.INFO)
    base.addHandler(cap)

    system = PrivGraphAISystem(DEFAULT_CONFIG)
    system.load(args.graph, args.elements)

    rows = []
    for n, qtype, question, key in QUESTIONS:
        cap.reset()
        t0 = time.perf_counter()
        res = system.ask(question)
        secs = round(time.perf_counter() - t0, 1)
        retrieved = res.get("retrieved", []) or []
        row = {
            "n": n, "type": qtype, "question": question, "answer_key": key,
            "answer": res.get("answer", ""),
            "first_route": cap.routes[0] if cap.routes else "",
            "final_strategy": res.get("strategy", ""),
            "retries": max(0, (res.get("retry_count", 0) or 0) - 1),
            "verifier_verdicts": ",".join(cap.verdicts),
            "n_ctx": len(retrieved),
            "ctx_ids": " ".join(str(i.get("element_id")) for i in retrieved),
            "seconds": secs, "correct": "",
        }
        rows.append(row)
        print(f"Q{n} [{qtype}] route={row['first_route']}->{row['final_strategy']} "
              f"verdicts={row['verifier_verdicts']} {secs}s\n    {row['answer'][:160]!r}")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out_path}. Fill the 'correct' column (1 / 0.5 / 0) and send it to me.")


if __name__ == "__main__":
    main()
