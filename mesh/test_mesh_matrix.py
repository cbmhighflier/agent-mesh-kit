#!/usr/bin/env python3
"""Unit & adversarial test suite for mesh/mesh_matrix.py."""
from __future__ import annotations

import json
import os
import pathlib
import sqlite3
import sys
import tempfile
import unittest

MESH_DIR = pathlib.Path(__file__).resolve().parent
if str(MESH_DIR) not in sys.path:
    sys.path.insert(0, str(MESH_DIR))

import mesh_matrix as mm


def _make_relay_db(path: pathlib.Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE requests (id TEXT, from_agent TEXT, to_agent TEXT, status TEXT, created_at INT, updated_at INT, body TEXT)"
    )
    conn.execute("CREATE TABLE replies (request_id TEXT, from_agent TEXT, status TEXT, created_at INT, body TEXT)")
    return conn


class MeshMatrixTests(unittest.TestCase):
    def test_full_72_cell_pass_verdict(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mesh-unit-") as td:
            dbp = pathlib.Path(td) / "relay.db"
            conn = _make_relay_db(dbp)
            t0 = 1_796_590_000_000
            idx = 0
            for s in mm.DEFAULT_SEATS:
                for d in mm.DEFAULT_SEATS:
                    if s == d:
                        continue
                    idx += 1
                    rid = f"r{idx:04d}"
                    tok = f"run-ok:{s}>{d}"
                    conn.execute(
                        "INSERT INTO requests VALUES (?,?,?,?,?,?,?)",
                        (rid, s, d, "answered", t0, t0 + 100, f"MESH72 {tok} — reply ONLY with: PONG {tok}"),
                    )
                    conn.execute(
                        "INSERT INTO replies VALUES (?,?,?,?,?)",
                        (rid, d, "answered", t0 + idx * 500, f"PONG {tok}"),
                    )
            conn.commit()
            conn.close()

            rep = mm.measure_run("run-ok", db_path=dbp)
            self.assertEqual(rep["cells_expected"], 72)
            self.assertEqual(rep["cells_passed"], 72)
            self.assertTrue(rep["overall_pass"])
            md = mm.render_markdown(rep)
            self.assertIn("**`PASS`**", md)
            self.assertIn("72 of 72", md)

    def test_spoofed_sender_and_bad_token_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mesh-unit-") as td:
            dbp = pathlib.Path(td) / "relay.db"
            conn = _make_relay_db(dbp)
            t0 = 1_796_590_000_000
            # Spoofed cell: body claims worker-1>checker, but relay recorded from_agent=hub (SSH proxy bug).
            conn.execute(
                "INSERT INTO requests VALUES (?,?,?,?,?,?,?)",
                ("spoof1", "hub", "checker", "answered", t0, t0 + 50, "MESH72 r1:worker-1>checker"),
            )
            conn.execute(
                "INSERT INTO replies VALUES (?,?,?,?,?)",
                ("spoof1", "checker", "answered", t0 + 500, "PONG r1:worker-1>checker"),
            )
            # Authentic cell with wrong PONG token.
            conn.execute(
                "INSERT INTO requests VALUES (?,?,?,?,?,?,?)",
                ("bad1", "hub", "peer-a", "answered", t0, t0 + 50, "MESH72 r1:hub>peer-a"),
            )
            conn.execute(
                "INSERT INTO replies VALUES (?,?,?,?,?)",
                ("bad1", "peer-a", "answered", t0 + 500, "PONG wrong"),
            )
            conn.commit()
            conn.close()

            rep = mm.measure_run("r1", db_path=dbp)
            self.assertEqual(rep["cells_sent"], 1)  # spoofed cell ignored
            self.assertEqual(rep["cells_passed"], 0)
            self.assertFalse(rep["overall_pass"])
            self.assertEqual(rep["cells"]["hub>peer-a"]["reason"], "bad-token")

    def test_local_identity_guard_blocks_mismatched_seat(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mesh-cfg-") as td:
            cfg = pathlib.Path(td) / "client.json"
            cfg.write_text(json.dumps({"agent": "hub"}), encoding="utf-8")
            old = os.environ.get("TINCAN_CONFIG")
            os.environ["TINCAN_CONFIG"] = str(cfg)
            try:
                with self.assertRaises(SystemExit) as ctx:
                    mm.fire_row("worker-1", "r1")
                self.assertIn("not 'worker-1'", str(ctx.exception))
            finally:
                if old is None:
                    os.environ.pop("TINCAN_CONFIG", None)
                else:
                    os.environ["TINCAN_CONFIG"] = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
