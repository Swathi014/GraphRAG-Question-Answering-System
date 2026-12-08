r"""Answer every question of a checking sheet in ONE process, so the graph and vector index load once.

Why: the web UI starts a new `privgraphai.cli ask` process for every question, and each one rebuilds
the vector index (one embedding call per element) before answering. That is what makes a single UI
question take many minutes. Here the system is loaded once, then each question takes about as long as
the answer itself (roughly 30-60 s on your laptop).

Run from C:\pilot with the PrivGraphAI venv active (Ollama running):

  python ask_batch.py --sheet ui_check_sheet_GraphRAG_survey.csv ^
      --graph "D:\Mtech2025\S3 MAIN PROJECT\Main Project\GraphRAG-Question-Answering-System\graph.json" ^
      --elements "D:\Mtech2025\S3 MAIN PROJECT\Main Project\GraphRAG-Question-Answering-System\elements.json" ^
      --out sheet_answered.csv

Use --first 10 to try only the first 10 questions. Re-running skips questions already answered in --out.
Nothing in the PrivGraphAI project is modified. You then read each answer against the paper and fill in
the 'correct' column.
"""
import argparse
import csv
import logging
import os
import re
import sys
import time

PRIVGRAPH_DIR = r"D:\Mtech2025\S3 MAIN PROJECT\Main Project\GraphRAG-Question-Answering-System"

ANSWER_COL = "PrivGraphAI answer (paste from the UI)"
EVIDENCE_COL = "right passage shown as evidence (yes/no)"
ROUTE_COL = "route shown in the UI"
SECONDS_COL = "seconds"
NOTES_COL = "notes"


class Capture(logging.Handler):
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


def load_system(graph, elements, project_dir=PRIVGRAPH_DIR):
    os.chdir(project_dir)
    sys.path.insert(0, project_dir)
    from privgraphai.config import DEFAULT_CONFIG
    from privgraphai.system import PrivGraphAISystem

    system = PrivGraphAISystem(DEFAULT_CONFIG)
    t0 = time.perf_counter()
    system.load(graph, elements)  # builds the vector index once (the slow part)
    print(f"Graph and vector index loaded in {time.perf_counter() - t0:.0f} s")
    return system


def apply_overrides(answer_prompt=None, verify_prompt=None, abstain=False):
    """Swap prompts / switch abstention on IN MEMORY (no project file is changed)."""
    from privgraphai import qa_pipeline, verification_agent
    if answer_prompt:
        with open(answer_prompt, encoding="utf-8") as fh:
            qa_pipeline._ANSWER_PROMPT = fh.read()
        print(f"Using answer prompt from {answer_prompt}")
    if verify_prompt:
        with open(verify_prompt, encoding="utf-8") as fh:
            verification_agent._VERIFY_PROMPT = fh.read()
        print(f"Using verifier prompt from {verify_prompt}")
    if abstain:
        qa_pipeline._ABSTAIN_WHEN_UNSUPPORTED = True
        print("Abstention switched on")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--elements", required=True)
    ap.add_argument("--out", default="sheet_answered.csv")
    ap.add_argument("--first", type=int, default=0, help="only the first N questions")
    ap.add_argument("--project-dir", default=PRIVGRAPH_DIR)
    ap.add_argument("--answer-prompt-file", help="text file replacing the answer prompt ({question}, {evidence})")
    ap.add_argument("--verify-prompt-file", help="text file replacing the verifier prompt ({question}, {evidence})")
    ap.add_argument("--abstain", action="store_true", help="answer 'not stated' when the verifier finds no support")
    args = ap.parse_args(argv)

    # resolve paths before changing directory, so outputs stay out of the project folder
    sheet, out = os.path.abspath(args.sheet), os.path.abspath(args.out)
    graph, elements = os.path.abspath(args.graph), os.path.abspath(args.elements)
    answer_prompt = os.path.abspath(args.answer_prompt_file) if args.answer_prompt_file else None
    verify_prompt = os.path.abspath(args.verify_prompt_file) if args.verify_prompt_file else None

    with open(sheet, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)
    if args.first:
        rows = rows[: args.first]

    done = {}
    if os.path.exists(out):
        with open(out, newline="", encoding="utf-8-sig") as f:
            done = {r["n"]: r for r in csv.DictReader(f) if r.get(ANSWER_COL)}

    todo = [r for r in rows if r["n"] not in done]
    system = None
    cap = Capture()
    results = dict(done)

    def save():
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(results.get(r["n"], r))

    if todo:
        system = load_system(graph, elements, args.project_dir)
        apply_overrides(answer_prompt, verify_prompt, args.abstain)
        base = logging.getLogger("privgraphai")
        base.setLevel(logging.INFO)
        base.addHandler(cap)

    for r in todo:
        cap.reset()
        t0 = time.perf_counter()
        try:
            res = system.ask(r["question"])
            answer = (res.get("answer") or "").strip()
            ids = " ".join(str(i.get("element_id")) for i in (res.get("retrieved") or []))
            err = ""
        except Exception as exc:  # keep going; note the failure in the sheet
            answer, ids, err = "", "", f"ERROR {type(exc).__name__}: {exc}"
            res = {}
        secs = round(time.perf_counter() - t0)
        first = cap.routes[0] if cap.routes else "?"
        row = dict(r)
        row[ANSWER_COL] = answer
        row[ROUTE_COL] = f"{first}->{res.get('strategy', '')}"
        row[SECONDS_COL] = secs
        row[NOTES_COL] = (err or f"verifier: {','.join(cap.verdicts)}; evidence: {ids}")
        results[r["n"]] = row
        save()
        print(f"Q{r['n']:>2} [{r['type']}] {secs}s {row[ROUTE_COL]}\n     {answer[:140]!r}")

    save()
    print(f"\nSaved {out}. Read each answer against the paper and fill in the 'correct' column "
          f"(1 / 0.5 / 0) and '{EVIDENCE_COL}'.")


if __name__ == "__main__":
    main()
