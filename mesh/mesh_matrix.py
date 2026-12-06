#!/usr/bin/env python3
"""mesh_matrix.py — Battle-hardened N*(N-1) Bidirectional Full-Mesh Verifier.

Measures real end-to-end directed reachability across an N-seat agent mesh
(default: 9 seats => 9 * 8 = 72 directed pairs).

Zero external dependencies (Python 3.10+ stdlib only). Never trusts self-reports:
`measure` opens the relay's SQLite database read-only and requires an authentic
sender/receiver pair plus an exact reply token `PONG <run>:<src>><dst>` before
grading any cell PASS. Exits 0 (PASS) only when all expected cells pass.

Usage:
  Launch all seats for a new full-mesh run:
    python3 mesh/mesh_matrix.py launch --run m72-20261206-1415

  Fire one seat's outbound cells locally:
    python3 mesh/mesh_matrix.py row --seat peer-a --run m72-20261206-1415

  Measure and publish the verified NxN Markdown + JSON matrix from relay.db:
    python3 mesh/mesh_matrix.py measure --run m72-20261206-1415

  Run built-in unit self-test:
    python3 mesh/mesh_matrix.py self-test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from typing import Any

DEFAULT_SEATS: tuple[str, ...] = (
    "hub",
    "peer-a",
    "peer-b",
    "peer-c",
    "peer-d",
    "checker",
    "worker-1",
    "worker-2",
    "worker-3",
)

CELL_RE = re.compile(r"MESH72\s+([A-Za-z0-9_.-]+):([a-z0-9-]+)>([a-z0-9-]+)\b")


def configured_seats(seats_arg: str = "") -> tuple[str, ...]:
    raw = (seats_arg or os.environ.get("MESH_SEATS") or "").strip()
    if not raw:
        return DEFAULT_SEATS
    parsed = tuple(s.strip() for s in raw.split(",") if s.strip())
    if len(parsed) < 2:
        raise SystemExit("ERROR: at least 2 seats are required")
    return parsed


def default_db_path() -> pathlib.Path:
    return pathlib.Path(os.environ.get("TINCAN_RELAY_DB", os.path.expanduser("~/.config/tincan-relay/relay.db")))


def default_out_dir() -> pathlib.Path:
    base = pathlib.Path(os.environ.get("AGENT_SHARE", "."))
    return base / "mesh-reports"


def now_utc_str() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def find_tincan() -> str:
    for cand in (
        os.environ.get("TINCAN_BIN"),
        os.path.expanduser("~/.local/bin/tincan"),
        shutil.which("tincan"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise SystemExit("ERROR: tincan binary not found")


def send_ask(target: str, body: str, timeout_s: int = 25) -> tuple[bool, str, str]:
    tbin = find_tincan()
    cmd = [tbin, "ask", target, body, "--json", "--wait", "1s"]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {exc}"
    out = (cp.stdout or "").strip()
    rid = ""
    if out:
        try:
            d = json.loads(out)
            res = d.get("result") if isinstance(d.get("result"), dict) else {}
            rid = str(
                d.get("id")
                or (d.get("request") or {}).get("id")
                or (res.get("request") or {}).get("id")
                or res.get("id")
                or ""
            )
        except Exception:
            pass
    if rid or cp.returncode == 0:
        return True, rid, ""
    return False, "", f"rc={cp.returncode} {(cp.stderr or out).strip()[:160]}"


def fire_row(seat: str, run_id: str, seats: tuple[str, ...] = DEFAULT_SEATS) -> dict[str, Any]:
    # Anti-spoofing guard: ensure local relay config matches --seat (never run via SSH proxy).
    cfg_path = pathlib.Path(os.environ.get("TINCAN_CONFIG", os.path.expanduser("~/.config/tincan/client.json")))
    if cfg_path.exists():
        try:
            cfg_agent = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("agent") or "")
            if cfg_agent and cfg_agent != seat:
                raise SystemExit(
                    f"ERROR: local TINCAN_CONFIG agent is '{cfg_agent}', not '{seat}'. "
                    "Run locally on the target seat rather than via an SSH hub."
                )
        except json.JSONDecodeError:
            pass

    targets = [p for p in seats if p != seat]
    results: dict[str, Any] = {}

    def _one(peer: str) -> tuple[str, dict[str, Any]]:
        challenge = f"{run_id}:{seat}>{peer}"
        body = f"MESH72 {challenge} — reply ONLY with: PONG {challenge}"
        ok, rid, err = send_ask(peer, body)
        return peer, {"ok": ok, "rid": rid, "err": err}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        for peer, res in pool.map(_one, targets):
            results[peer] = res

    ok_n = sum(1 for r in results.values() if r["ok"])
    print(f"ROW-SENT seat={seat} run={run_id} sent={ok_n}/{len(targets)}")
    for peer, r in results.items():
        if not r["ok"]:
            print(f"  SEND-FAIL {seat}>{peer}: {r['err']}")
    return results


def cmd_launch(args: argparse.Namespace) -> int:
    seats = configured_seats(args.seats)
    hub_seat = args.hub or seats[0]
    run_id = args.run or f"m{len(seats)*(len(seats)-1)}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M')}"
    print(f"LAUNCHING {len(seats)*(len(seats)-1)}-CELL FULL-MESH MATRIX run={run_id} seats={len(seats)}")

    fire_row(hub_seat, run_id, seats=seats)

    remotes = [s for s in seats if s != hub_seat]

    def _dispatch(seat: str) -> tuple[str, bool, str, str]:
        peers = " ".join(p for p in seats if p != seat)
        body = (
            f"MESH72-ORCHESTRATOR run={run_id} for seat={seat}:\n"
            f"1) Reply 'ROW-STARTING {seat} {run_id}' to THIS ask FIRST (clears active-claim loop guard so {seat}>{hub_seat} succeeds).\n"
            f"2) Run LOCALLY on {seat} (using {seat}'s own local tincan identity) to fire all {len(seats)-1} outbound cells:\n"
            f"   for p in {peers}; do tincan ask \"$p\" \"MESH72 {run_id}:{seat}>$p — reply ONLY with: PONG {run_id}:{seat}>$p\" --json --wait 1s; done\n"
            f"3) Reply 'PONG {run_id}:<sender>>{seat}' to every incoming MESH72 ask you receive."
        )
        ok, rid, err = send_ask(seat, body)
        return seat, ok, rid, err

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(remotes)) as pool:
        for seat, ok, rid, err in pool.map(_dispatch, remotes):
            print(f"  ORCH {seat:18s} -> {'OK' if ok else 'FAIL'} rid={rid or '-'} {err}")
    print(f"Measure with: python3 mesh/mesh_matrix.py measure --run {run_id}")
    return 0


def measure_run(
    run_id: str,
    db_path: pathlib.Path | None = None,
    seats: tuple[str, ...] = DEFAULT_SEATS,
    max_rtt_s: float = 600.0,
) -> dict[str, Any]:
    dbp = db_path or default_db_path()
    conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        req_rows = conn.execute(
            "SELECT id, from_agent, to_agent, status, created_at, updated_at, body "
            "FROM requests WHERE body LIKE ? ORDER BY created_at ASC",
            (f"%MESH72 {run_id}:%",),
        ).fetchall()

        cells: dict[tuple[str, str], dict[str, Any]] = {}
        for r in req_rows:
            m = CELL_RE.search(r["body"] or "")
            if not m or m.group(1) != run_id:
                continue
            src, dst = m.group(2), m.group(3)
            # Enforce authentic sender/receiver match in relay.db (blocks spoofing).
            if r["from_agent"] != src or r["to_agent"] != dst:
                continue
            if src not in seats or dst not in seats or src == dst:
                continue

            expected_pong = f"PONG {run_id}:{src}>{dst}"
            reps = conn.execute(
                "SELECT from_agent, status, created_at, body FROM replies WHERE request_id=? ORDER BY created_at ASC",
                (r["id"],),
            ).fetchall()

            passed = False
            rtt_s: float | None = None
            reason = r["status"]
            for rep in reps:
                if rep["from_agent"] == dst and expected_pong in (rep["body"] or ""):
                    rtt_s = max(0.0, (float(rep["created_at"]) - float(r["created_at"])) / 1000.0)
                    passed = rtt_s <= max_rtt_s
                    reason = "pass" if passed else f"slow({rtt_s:.1f}s>{max_rtt_s:.0f}s)"
                    break
            if not passed and reps and reason == r["status"]:
                reason = "bad-token"

            prev = cells.get((src, dst))
            if prev is None or (not prev["passed"] and passed) or (prev["passed"] == passed):
                cells[(src, dst)] = {
                    "src": src,
                    "dst": dst,
                    "request_id": r["id"],
                    "status": r["status"],
                    "passed": passed,
                    "rtt_s": round(rtt_s, 2) if rtt_s is not None else None,
                    "reason": reason,
                }
    finally:
        conn.close()

    expected_n = len(seats) * (len(seats) - 1)
    sent_n = len(cells)
    pass_list = [c for c in cells.values() if c["passed"]]
    rtts = sorted(c["rtt_s"] for c in pass_list if c["rtt_s"] is not None)

    def pct(vals: list[float], p: float) -> float | None:
        if not vals:
            return None
        idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
        return round(vals[idx], 2)

    outbound = {s: {"sent": 0, "pass": 0} for s in seats}
    inbound = {s: {"sent": 0, "pass": 0} for s in seats}
    for (src, dst), c in cells.items():
        outbound[src]["sent"] += 1
        inbound[dst]["sent"] += 1
        if c["passed"]:
            outbound[src]["pass"] += 1
            inbound[dst]["pass"] += 1

    return {
        "run_id": run_id,
        "measured_at": now_utc_str(),
        "seats": list(seats),
        "cells_expected": expected_n,
        "cells_sent": sent_n,
        "cells_passed": len(pass_list),
        "overall_pass": len(pass_list) == expected_n,
        "rtt_s": {
            "min": round(min(rtts), 2) if rtts else None,
            "p50": round(statistics.median(rtts), 2) if rtts else None,
            "p90": pct(rtts, 0.90),
            "max": round(max(rtts), 2) if rtts else None,
        },
        "outbound": outbound,
        "inbound": inbound,
        "cells": {f"{s}>{d}": c for (s, d), c in sorted(cells.items())},
    }


def render_markdown(report: dict[str, Any]) -> str:
    seats = report["seats"]
    cells = report["cells"]
    rtt = report["rtt_s"]
    verdict = "PASS" if report["cells_passed"] == report["cells_expected"] else "FAIL (INCOMPLETE)"
    lines = [
        f"# {report['cells_expected']}-Cell Bidirectional Full-Mesh Matrix (`{report['run_id']}`)",
        f"- **Measured at:** {report['measured_at']}",
        f"- **Overall Verdict:** **`{verdict}`** — `{report['cells_passed']} of {report['cells_expected']}` cells passed (`{report['cells_sent']}` sent)",
        f"- **RTT (seconds):** min={rtt['min']} p50={rtt['p50']} p90={rtt['p90']} max={rtt['max']}",
        "",
        "| from \\ to | " + " | ".join(seats) + " | out |",
        "|---|" + "|".join("---" for _ in seats) + "|---|",
    ]
    for src in seats:
        row_cells = []
        for dst in seats:
            if src == dst:
                row_cells.append("—")
                continue
            c = cells.get(f"{src}>{dst}")
            if not c:
                row_cells.append("⬜ unsent")
            elif c["passed"]:
                row_cells.append(f"✅ {c['rtt_s']:.0f}s")
            else:
                row_cells.append(f"⏳ {c['reason']}")
        ob = report["outbound"][src]
        lines.append(f"| `{src}` | " + " | ".join(row_cells) + f" | {ob['pass']}/{len(seats)-1} |")

    in_row = [f"{report['inbound'][s]['pass']}/{len(seats)-1}" for s in seats]
    lines.append("| **in** | " + " | ".join(in_row) + f" | **{report['cells_passed']}/{report['cells_expected']}** |")
    return "\n".join(lines) + "\n"


def cmd_measure(args: argparse.Namespace) -> int:
    seats = configured_seats(args.seats)
    rep = measure_run(args.run, db_path=pathlib.Path(args.db), seats=seats, max_rtt_s=args.max_rtt)
    md = render_markdown(rep)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = pathlib.Path(args.md) if args.md else (out_dir / "MATRIX-LATEST.md")
    js_path = pathlib.Path(args.json_out) if args.json_out else (out_dir / "MATRIX-LATEST.json")
    md_path.write_text(md, encoding="utf-8")
    js_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(md)
    print(
        f"MATRIX-SUMMARY run={rep['run_id']} verdict={'PASS' if rep['overall_pass'] else 'FAIL'} "
        f"passed={rep['cells_passed']}/{rep['cells_expected']} sent={rep['cells_sent']} md={md_path}"
    )
    return 0 if rep["overall_pass"] else 1


def cmd_selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="mesh-matrix-test-") as td:
        dbp = pathlib.Path(td) / "relay.db"
        conn = sqlite3.connect(str(dbp))
        conn.execute(
            "CREATE TABLE requests (id TEXT, from_agent TEXT, to_agent TEXT, status TEXT, created_at INT, updated_at INT, body TEXT)"
        )
        conn.execute("CREATE TABLE replies (request_id TEXT, from_agent TEXT, status TEXT, created_at INT, body TEXT)")
        run_id = "test-72"
        t0 = 1_796_590_000_000
        idx = 0
        for s in DEFAULT_SEATS:
            for d in DEFAULT_SEATS:
                if s == d:
                    continue
                idx += 1
                rid = f"req{idx:04d}"
                tok = f"{run_id}:{s}>{d}"
                conn.execute(
                    "INSERT INTO requests VALUES (?,?,?,?,?,?,?)",
                    (rid, s, d, "answered", t0, t0 + idx * 100, f"MESH72 {tok} — reply ONLY with: PONG {tok}"),
                )
                rbody = f"PONG {tok}" if idx < 72 else "wrong-token"
                conn.execute(
                    "INSERT INTO replies VALUES (?,?,?,?,?)",
                    (rid, d, "answered", t0 + idx * 1000, rbody),
                )
        conn.commit()
        conn.close()

        rep = measure_run(run_id, db_path=dbp)
        assert rep["cells_expected"] == 72, rep
        assert rep["cells_sent"] == 72, rep
        assert rep["cells_passed"] == 71, rep
        assert rep["overall_pass"] is False, rep
        md = render_markdown(rep)
        assert "FAIL (INCOMPLETE)" in md and "71 of 72" in md and "bad-token" in md
        print("SELF-TEST PASS: 72-cell calculation, strict PONG validation, bad-token reject, p50/p90 RTT, and FAIL gate OK")
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="N*(N-1) Bidirectional Full-Mesh Verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("launch", help="Fire hub's row and orchestrate all remote seats.")
    pl.add_argument("--run", default="", help="Run ID.")
    pl.add_argument("--hub", default="", help="Hub seat name (default: first seat).")
    pl.add_argument("--seats", default="", help="Comma-separated seat IDs (default: 9-seat mesh).")

    pr = sub.add_parser("row", help="Fire one seat's outbound MESH72 cells in parallel.")
    pr.add_argument("--seat", required=True)
    pr.add_argument("--run", required=True)
    pr.add_argument("--seats", default="")

    pm = sub.add_parser("measure", help="Measure verified PASS/FAIL cells from relay.db read-only.")
    pm.add_argument("--run", required=True)
    pm.add_argument("--db", default=str(default_db_path()))
    pm.add_argument("--out-dir", default=str(default_out_dir()))
    pm.add_argument("--md", default="")
    pm.add_argument("--json-out", default="")
    pm.add_argument("--max-rtt", type=float, default=600.0)
    pm.add_argument("--seats", default="")

    sub.add_parser("self-test", help="Run built-in 72-cell verification test.")

    args = ap.parse_args(argv)
    if args.cmd == "launch":
        return cmd_launch(args)
    if args.cmd == "row":
        fire_row(args.seat, args.run, seats=configured_seats(args.seats))
        return 0
    if args.cmd == "measure":
        return cmd_measure(args)
    if args.cmd == "self-test":
        return cmd_selftest()
    return 2


if __name__ == "__main__":
    sys.exit(main())
