r"""Pilot comparison: local vector-RAG baseline vs PrivGraphAI.

Run from C:\pilot (NOT from inside either project), one system per pass:

  # 1) baseline pass - open a fresh PowerShell, NO venv active, Streamlit closed
  python run_pilot.py --systems baseline --ids S1 S2

  # 2) PrivGraphAI pass - use that project's venv python
  D:\...\GraphRAG-Question-Answering-System\venv\Scripts\python.exe run_pilot.py --systems privgraph --ids S1 S2

Drop --ids to run all 20 questions. Re-running skips rows already in
results.csv, so you can stop and resume. Nothing in either project is edited.
"""
import argparse
import csv
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
QUESTIONS = HERE / "questions.json"
RESULTS = HERE / "results.csv"

# ---- EDIT THESE IF YOUR PATHS DIFFER -------------------------------------
BASELINE_DIR = r"D:\EVOLVE ROBOTICS\Domain-Specific-Document-QA-via-RetrievalAugmented-Generation"
PRIVGRAPH_DIR = r"D:\Mtech2025\S3 MAIN PROJECT\Main Project\GraphRAG-Question-Answering-System"
PG_GRAPH = r"C:\pilot\pg_graph.json"
PG_ELEMENTS = r"C:\pilot\pg_elements.json"
EXPECTED_MODEL = "qwen2.5:3b-instruct-q4_K_M"   # must be the baseline's OLLAMA_MODEL
ANSWER_PROMPT_FILE = None                         # set by --answer-prompt-file (PrivGraphAI only)
FORCE_ROUTE = None                                # set by --force-route vector|graph|hybrid (ablation)
NO_VERIFY = False                                 # set by --no-verify (ablation)
EVIDENCE_CHARS = None                             # set by --evidence-chars N (evidence budget)
BASELINE_K = 4                                    # chunks retrieved; keep fixed for the whole pilot
# ---------------------------------------------------------------------------

FIELDS = [
    "id", "type", "system", "question", "answer_key", "answer", "seconds",
    "route", "retries", "sufficient", "n_contexts", "context_chars",
    "context_preview", "hit_auto", "hit_manual", "correct", "notes",
]

_cache = {}


class _RouteCapture(logging.Handler):
    """Records the router's choices and the verifier's verdicts for the current question."""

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


def ask_baseline(question: str) -> dict:
    """Calls the baseline's RAGEngine.query(); the baseline code is not modified."""
    if "engine" not in _cache:
        os.chdir(BASELINE_DIR)              # .env and ./chroma_db are relative to this folder
        sys.path.insert(0, BASELINE_DIR)
        from config import Config
        if Config.LLM_PROVIDER != "ollama" or Config.OLLAMA_MODEL != EXPECTED_MODEL:
            sys.exit(f"STOP: baseline .env has provider={Config.LLM_PROVIDER}, "
                     f"model={Config.OLLAMA_MODEL}. Set LLM_PROVIDER=ollama and "
                     f"OLLAMA_MODEL={EXPECTED_MODEL}, then run again.")
        from rag_engine import RAGEngine
        _cache["engine"] = RAGEngine()
        print(f"[baseline] model={Config.OLLAMA_MODEL} k={BASELINE_K} chunks_in_store=see Streamlit")
    r = _cache["engine"].query(question, k=BASELINE_K)
    return {"answer": r.answer, "contexts": r.retrieved_chunks}


def apply_privgraph_overrides():
    """Apply ablation switches IN MEMORY (no project file is modified). Call before the system is built."""
    import os
    if EVIDENCE_CHARS:
        os.environ["PRIVGRAPH_EVIDENCE_CHARS"] = str(EVIDENCE_CHARS)   # read when qa_pipeline is imported
    from privgraphai import qa_pipeline, routing_agent, verification_agent
    if ANSWER_PROMPT_FILE:
        with open(ANSWER_PROMPT_FILE, encoding="utf-8") as fh:
            qa_pipeline._ANSWER_PROMPT = fh.read()
        print(f"[privgraph] using answer prompt from {ANSWER_PROMPT_FILE}")
    if FORCE_ROUTE:
        forced = FORCE_ROUTE
        routing_agent.RoutingAgent.route = lambda self, question: forced
        print(f"[privgraph] routing forced to '{forced}'")
    if NO_VERIFY:
        verification_agent.VerificationAgent.verify = lambda self, question, evidence: (True, "")
        print("[privgraph] verifier switched off")
    if EVIDENCE_CHARS:
        print(f"[privgraph] evidence budget {EVIDENCE_CHARS} characters")


def ask_privgraph(question: str) -> dict:
    """Calls PrivGraphAISystem.load()/ask() exactly as cli.py does; project not modified."""
    if "pg" not in _cache:
        os.chdir(PRIVGRAPH_DIR)
        sys.path.insert(0, PRIVGRAPH_DIR)
        from privgraphai.config import DEFAULT_CONFIG
        if EVIDENCE_CHARS:  # must be set before privgraphai.qa_pipeline is first imported
            os.environ["PRIVGRAPH_EVIDENCE_CHARS"] = str(EVIDENCE_CHARS)
        from privgraphai.system import PrivGraphAISystem
        apply_privgraph_overrides()
        system = PrivGraphAISystem(DEFAULT_CONFIG)
        system.load(PG_GRAPH, PG_ELEMENTS)      # loads graph, builds vector index once
        cap = _RouteCapture()
        base = logging.getLogger("privgraphai")
        base.setLevel(logging.INFO)
        base.addHandler(cap)
        _cache["pg"], _cache["cap"] = system, cap
    cap = _cache["cap"]
    cap.reset()
    res = _cache["pg"].ask(question)
    retrieved = res.get("retrieved", []) or []
    first = cap.routes[0] if cap.routes else "?"
    return {
        "answer": res.get("answer", ""),
        "contexts": [(item.get("content") or "") for item in retrieved],
        # "first->final": the router's own choice, then the strategy after any retry widening
        "route": f"{first}->{res.get('strategy', '')}",
        "retries": max(0, (res.get("retry_count", 0) or 0) - 1),   # same as cli.py
        "sufficient": res.get("sufficient"),
    }


SYSTEMS = {"baseline": ask_baseline, "privgraph": ask_privgraph}


def auto_hit(contexts, keywords: str) -> int:
    """Rough keyword check only - confirm manually in the hit_manual column."""
    blob = " ".join(contexts).lower()
    return int(any(k.strip().lower() in blob for k in keywords.split(";") if k.strip()))


def seed_results(seed_from: Path, systems: list):
    """Start a new results file by copying the rows of some systems from an older one."""
    with open(seed_from, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["system"] in systems]
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    print(f"Seeded {RESULTS.name} with {len(rows)} rows from {seed_from.name}")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def auto_hit_all(contexts, phrases) -> int:
    """Multi-hop check: 1 only if EVERY evidence phrase appears somewhere in the retrieved text."""
    blob = _norm(" ".join(contexts))
    return int(all(_norm(p) in blob for p in phrases if p.strip()))


def load_done():
    if not RESULTS.exists():
        return set()
    with open(RESULTS, newline="", encoding="utf-8-sig") as f:
        return {(r["id"], r["system"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["baseline"], choices=list(SYSTEMS))
    ap.add_argument("--ids", nargs="+", help="only these question ids, e.g. S1 M2")
    ap.add_argument("--limit", type=int, default=0, help="only first N questions")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--questions", default="questions.json", help="question file (see multihop_template.json)")
    ap.add_argument("--results", default="results.csv", help="results file to write (default results.csv)")
    ap.add_argument("--seed-from", help="older results file to copy rows from when starting a new one")
    ap.add_argument("--seed-systems", nargs="+", default=["baseline"])
    ap.add_argument("--answer-prompt-file", help="text file replacing PrivGraphAI's answer prompt")
    ap.add_argument("--pg-graph", help="PrivGraphAI graph file to load (default: the survey graph)")
    ap.add_argument("--pg-elements", help="PrivGraphAI elements file to load (default: the survey elements)")
    ap.add_argument("--force-route", choices=["vector", "graph", "hybrid"], help="ablation: ignore the router")
    ap.add_argument("--no-verify", action="store_true", help="ablation: switch the verifier (and its retry) off")
    ap.add_argument("--evidence-chars", type=int, help="evidence budget in characters (default 6000)")
    args = ap.parse_args()

    global RESULTS, ANSWER_PROMPT_FILE, FORCE_ROUTE, NO_VERIFY, EVIDENCE_CHARS, QUESTIONS, PG_GRAPH, PG_ELEMENTS
    QUESTIONS = HERE / args.questions
    if args.pg_graph:
        PG_GRAPH = str(Path(args.pg_graph).resolve())
    if args.pg_elements:
        PG_ELEMENTS = str(Path(args.pg_elements).resolve())
    FORCE_ROUTE, NO_VERIFY, EVIDENCE_CHARS = args.force_route, args.no_verify, args.evidence_chars
    if args.answer_prompt_file:
        ANSWER_PROMPT_FILE = str(Path(args.answer_prompt_file).resolve())
    RESULTS = HERE / args.results
    if args.seed_from and not RESULTS.exists():
        seed_results(HERE / args.seed_from, args.seed_systems)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    qpath = Path(args.questions)
    if not qpath.exists():
        qpath = HERE / args.questions
    questions = json.loads(qpath.read_text(encoding="utf-8"))
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    if args.limit:
        questions = questions[: args.limit]

    if not args.no_warmup:  # loads models so load time is not counted in the timings
        for s in args.systems:
            print(f"[warm-up {s}] loading models (this can take several minutes) ...")
            try:
                SYSTEMS[s]("Warm-up: what is retrieval-augmented generation?")
            except Exception as e:  # noqa: BLE001
                sys.exit(f"Warm-up for '{s}' failed: {type(e).__name__}: {e}\nFix this before running.")

    done = load_done()
    new_file = not RESULTS.exists()
    with open(RESULTS, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for q in questions:
            for s in args.systems:
                if (q["id"], s) in done:
                    continue
                t0 = time.perf_counter()
                try:
                    out, err = SYSTEMS[s](q["question"]), ""
                except Exception as e:  # noqa: BLE001
                    out, err = {"answer": "", "contexts": []}, f"ERROR {type(e).__name__}: {e}"
                secs = round(time.perf_counter() - t0, 2)
                ctx = out.get("contexts", [])
                hit = (auto_hit_all(ctx, q["evidence"]) if q.get("evidence")
                       else auto_hit(ctx, q.get("hit_keywords", "")))
                w.writerow({
                    "id": q["id"], "type": q["type"], "system": s,
                    "question": q["question"], "answer_key": q["answer_key"],
                    "answer": out.get("answer", ""), "seconds": secs,
                    "route": out.get("route", ""), "retries": out.get("retries", ""),
                    "sufficient": out.get("sufficient", ""),
                    "n_contexts": len(ctx), "context_chars": sum(len(c) for c in ctx),
                    "context_preview": " || ".join(c[:300] for c in ctx[:3]),
                    "hit_auto": hit, "hit_manual": "", "correct": "", "notes": err,
                })
                f.flush()
                print(f"{q['id']:>4} {s:<9} {secs:>7.1f}s  ctx_chars={sum(len(c) for c in ctx)}  hit={hit}  {err}")
    print(f"\nDone. Open {RESULTS.name}, fill 'correct' (1 / 0.5 / 0) and check 'hit_manual', "
          "then run: python summarize_pilot.py")


if __name__ == "__main__":
    main()
