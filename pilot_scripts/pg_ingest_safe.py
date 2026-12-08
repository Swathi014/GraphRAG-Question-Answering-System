"""Run the PrivGraphAI CLI unchanged, but guard against malformed LLM output.

Why: the 3B model sometimes returns a relation whose "target" (or source) is a
list instead of a string. graph_store.add_entity() then crashes on .strip()
and the whole ingest is lost. This wrapper patches the two methods IN MEMORY
ONLY. No file in the PrivGraphAI project is modified.

Usage (run from the PrivGraphAI project folder, venv active):

  python C:\\pilot\\pg_ingest_safe.py ingest C:\\pilot\\survey.pdf ^
      --graph C:\\pilot\\pg_graph.json --elements C:\\pilot\\pg_elements.json

Everything after the script name is passed to `python -m privgraphai.cli`.
Report the printed skip counts in the pilot notes.

It also times the ingestion and samples memory, which gives the "graph-construction time" and
"RAM utilization" numbers promised in the abstract. Peak memory counts this Python process plus
any Ollama processes (needs `pip install psutil` in the venv; skipped if it is missing).
"""
import atexit
import os
import runpy
import sys
import threading
import time

sys.path.insert(0, os.getcwd())  # so `privgraphai` is importable from the project folder

from privgraphai import graph_store  # noqa: E402

KG = graph_store.KnowledgeGraph
_orig_add_entity = KG.add_entity
_orig_add_relation = KG.add_relation
stats = {"relations_skipped": 0, "entity_names_coerced": 0}


def _ok(x):
    return isinstance(x, str) and x.strip() != ""


def safe_add_entity(self, *args, **kwargs):
    if args and not isinstance(args[0], str):
        stats["entity_names_coerced"] += 1
        first = args[0]
        if isinstance(first, (list, tuple)):
            first = " ".join(str(x) for x in first)
        args = (str(first),) + args[1:]
    return _orig_add_entity(self, *args, **kwargs)


def safe_add_relation(self, *args, **kwargs):
    if len(args) >= 3 and not all(_ok(a) for a in args[:3]):
        stats["relations_skipped"] += 1
        return None
    try:
        return _orig_add_relation(self, *args, **kwargs)
    except Exception:  # noqa: BLE001 - skip this one relation, keep the ingest alive
        stats["relations_skipped"] += 1
        return None


KG.add_entity = safe_add_entity
KG.add_relation = safe_add_relation


_t0 = time.perf_counter()
_peak = {"python_mb": 0.0, "ollama_mb": 0.0, "total_mb": 0.0}
_stop = threading.Event()


def _sample_memory():
    try:
        import psutil
    except ImportError:
        return
    me = psutil.Process()
    while not _stop.is_set():
        try:
            py = me.memory_info().rss / 2**20
            ol = 0.0
            for p in psutil.process_iter(["name", "memory_info"]):
                if "ollama" in (p.info["name"] or "").lower() and p.info["memory_info"]:
                    ol += p.info["memory_info"].rss / 2**20
            _peak["python_mb"] = max(_peak["python_mb"], py)
            _peak["ollama_mb"] = max(_peak["ollama_mb"], ol)
            _peak["total_mb"] = max(_peak["total_mb"], py + ol)
        except Exception:  # noqa: BLE001
            pass
        _stop.wait(2.0)


threading.Thread(target=_sample_memory, daemon=True).start()


@atexit.register
def _report():
    _stop.set()
    print(f"\n[pg_ingest_safe] relations skipped: {stats['relations_skipped']}, "
          f"entity names coerced: {stats['entity_names_coerced']}")
    print(f"[pg_ingest_safe] ingestion time: {time.perf_counter() - _t0:.0f} s")
    if _peak["total_mb"]:
        print(f"[pg_ingest_safe] peak memory: {_peak['total_mb']:.0f} MB "
              f"(python {_peak['python_mb']:.0f} MB + ollama {_peak['ollama_mb']:.0f} MB)")
    else:
        print("[pg_ingest_safe] peak memory not measured (pip install psutil to enable)")


sys.argv = ["privgraphai.cli"] + sys.argv[1:]
runpy.run_module("privgraphai.cli", run_name="__main__")
