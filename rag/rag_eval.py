#!/usr/bin/env python3
"""rag_eval.py — Automated Recall@3, MRR@3, NDCG@3, and Zero-Leak RAG Evaluator."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import sqlite3
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hybrid_rag as hr

TOP_K_EVAL = 3


def _path_hit(path: str, expected: str) -> bool:
    return path == expected or path.startswith(expected.rstrip("/") + "/")


def leak_counts(dbp: pathlib.Path) -> tuple[int, int]:
    if not dbp.exists():
        return -1, -1
    conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    try:
        (rb,) = conn.execute("SELECT COUNT(*) FROM chunks WHERE path LIKE '%recycle-bin%'").fetchone()
        qmarks = ",".join("?" * len(hr.SKIP_LEGACY_FILES))
        (leg,) = conn.execute(
            f"SELECT COUNT(*) FROM chunks WHERE path IN ({qmarks})", tuple(hr.SKIP_LEGACY_FILES)
        ).fetchone()
    finally:
        conn.close()
    return int(rb), int(leg)


def evaluate(golden: list[dict], db_path: pathlib.Path) -> dict:
    hits = 0
    rr_sum = 0.0
    ndcg_sum = 0.0
    rows = []
    for item in golden:
        q = item["question"]
        expected = item["expect_any_path"]
        res = hr.query_index(q, top_k=TOP_K_EVAL, db_path=db_path)
        paths = [h[1] for h in res]
        first_rank = None
        for rank, p in enumerate(paths, 1):
            if any(_path_hit(p, e) for e in expected):
                first_rank = rank
                break
        hit = first_rank is not None
        if hit and first_rank is not None:
            hits += 1
            rr_sum += 1.0 / first_rank
            ndcg_sum += 1.0 / math.log2(first_rank + 1.0)
        rows.append({"question": q, "category": item.get("category", "general"), "rank": first_rank, "paths": paths})

    n = len(golden)
    rb_leaks, leg_leaks = leak_counts(db_path)
    return {
        "evaluated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "hits": hits,
        "total": n,
        "recall_at_3": round(hits / n, 4) if n else 0.0,
        "mrr_at_3": round(rr_sum / n, 4) if n else 0.0,
        "ndcg_at_3": round(ndcg_sum / n, 4) if n else 0.0,
        "recycle_leaks": rb_leaks,
        "legacy_leaks": leg_leaks,
        "passed": hits == n and rb_leaks == 0 and leg_leaks == 0,
        "rows": rows,
    }


def cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="hybrid_rag.py eval")
    ap.add_argument("eval_cmd", nargs="?")
    ap.add_argument("--golden", required=True, help="Path to golden_eval.json")
    ap.add_argument("--db", default=str(hr.DB_PATH), help="Path to index.sqlite")
    args = ap.parse_args(argv[1:])
    golden = json.loads(pathlib.Path(args.golden).read_text(encoding="utf-8"))
    rep = evaluate(golden, pathlib.Path(args.db))
    print(
        f"RAG-EVAL hits={rep['hits']}/{rep['total']} mrr={rep['mrr_at_3']:.3f} "
        f"ndcg={rep['ndcg_at_3']:.3f} recycle_leaks={rep['recycle_leaks']} legacy_leaks={rep['legacy_leaks']}"
    )
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(cli(sys.argv))
