#!/usr/bin/env python3
"""rag_router.py — Agentic Rule & Skill Router (Hybrid RRF + per-skill deduplication)."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hybrid_rag as hr

AUTH_TIERS = ("T1-LIVE-SOT", "T2-SOT-KB")
SKILL_PREFIX = "skills/"


def route(q: str, db_path: pathlib.Path | None = None) -> tuple[list[str], list[str]]:
    dbp = db_path or hr.DB_PATH
    if not dbp.exists():
        raise SystemExit("INDEX-MISSING: run `python3 rag/hybrid_rag.py build` first")

    rule_hits = hr.query_index(q, top_k=6, db_path=dbp, tier_filter=AUTH_TIERS)
    live_rules: list[str] = []
    seen_paths: set[str] = set()
    for _sc, path, s_l, e_l, _tier, _era, _body in rule_hits:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        live_rules.append(f"{path}:{s_l}-{e_l}")
        if len(live_rules) >= 3:
            break

    skill_hits = hr.query_index(q, top_k=15, db_path=dbp, path_prefix=SKILL_PREFIX)
    best_per_skill: dict[str, tuple[float, str]] = {}
    for sc, path, _s, _e, _tier, _era, _body in skill_hits:
        p = pathlib.PurePosixPath(path)
        if p.name.upper() != "SKILL.MD":
            continue
        sdir = str(p.parent)
        if sdir not in best_per_skill or sc > best_per_skill[sdir][0]:
            best_per_skill[sdir] = (sc, path)

    recommended = [
        skill_md
        for _sdir, (_sc, skill_md) in sorted(best_per_skill.items(), key=lambda kv: -kv[1][0])[:3]
    ]
    return live_rules, recommended


def cli(argv: list[str]) -> int:
    args = argv[2:] if len(argv) >= 2 and argv[1] == "route" else argv[1:]
    if not args:
        print('usage: hybrid_rag.py route "<task description>"')
        return 2
    live_rules, recommended = route(" ".join(args))
    print("LIVE_RULES:")
    for r in live_rules or ["(none matched)"]:
        print(f"  {r}")
    print("RECOMMENDED_SKILLS:")
    for s in recommended or ["(none matched)"]:
        print(f"  {s}")
    return 0


if __name__ == "__main__":
    sys.exit(cli(sys.argv))
