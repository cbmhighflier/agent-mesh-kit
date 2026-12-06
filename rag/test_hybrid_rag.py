#!/usr/bin/env python3
"""Unit & adversarial test suite for Level-3 Local Hybrid RRF RAG."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

RAG_DIR = pathlib.Path(__file__).resolve().parent
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

import hybrid_rag as hr
import rag_eval as reval
import rag_router as rrouter


class HybridRagTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="rag-unit-")
        self.root = pathlib.Path(self._td.name)
        self.index_dir = self.root / "rag_index"
        (self.root / "docs").mkdir(parents=True)
        (self.root / "legacy").mkdir(parents=True)
        (self.root / "recycle-bin").mkdir(parents=True)
        (self.root / "skills/wajo-pod").mkdir(parents=True)
        (self.root / "skills/mesh-verify").mkdir(parents=True)

        (self.root / "docs/LIVE-FACTS.md").write_text(
            "# Live Team Facts\n## Operating Model\nDirector holder is none. Flat peer mesh with non-owner checker.\n",
            encoding="utf-8",
        )
        (self.root / "docs/ROSTER.md").write_text(
            "# Peer Roster\n## Active Seats\npeer-d listens on 192.0.2.40. hub hosts the relay.\n",
            encoding="utf-8",
        )
        (self.root / "docs/WAJO-POD-HOWTO.md").write_text(
            "# Wajo Build Pod\n## Submit\nRun wajo_delegate.py submit so b1, b2, c1 build and fo verifies Accept-sha256.\n",
            encoding="utf-8",
        )
        (self.root / "skills/wajo-pod/SKILL.md").write_text(
            "# Wajo Pod Skill\nOffload bounded build and verify jobs to b1/b2/c1 + fo at zero paid quota.\n",
            encoding="utf-8",
        )
        (self.root / "skills/mesh-verify/SKILL.md").write_text(
            "# Mesh Verify Skill\nRun mesh_matrix.py to verify 72-cell bidirectional PONG reachability.\n",
            encoding="utf-8",
        )
        (self.root / "skills/LOOSE-NOTE.md").write_text(
            "# Not a skill\nLoose markdown file inside skills directory.\n",
            encoding="utf-8",
        )
        (self.root / "legacy/RETIRED-CONSTITUTION.md").write_text(
            "# Retired Constitution\nLegacy single-writer lock sentinel.\n",
            encoding="utf-8",
        )
        (self.root / "recycle-bin/deleted.md").write_text(
            "# Deleted\nRecycle-bin leak sentinel xyzzy999.\n",
            encoding="utf-8",
        )
        hr.build_index(share=self.root, rag_dir=self.index_dir)
        self.db = self.index_dir / "index.sqlite"

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_heading_aware_chunking_preserves_code_fences(self) -> None:
        md = "# Doc\n## Section A\n```python\n# not a heading\nx = 1\n```\nText here.\n## Section B\nMore text.\n"
        chunks = hr.chunk_text(md, "docs/demo.md")
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn("# not a heading", chunks[0][2])
        self.assertIn("Section B", chunks[-1][2])

    def test_paraphrase_and_exact_queries_rank_t1(self) -> None:
        hits = hr.query_index("how do I offload coding tasks without burning paid quota", top_k=3, db_path=self.db)
        paths = [h[1] for h in hits]
        self.assertTrue(
            any(p in ("docs/WAJO-POD-HOWTO.md", "skills/wajo-pod/SKILL.md") for p in paths),
            f"Expected Wajo pod doc in top 3, got {paths}",
        )
        hits2 = hr.query_index("what address does peer-d listen on", top_k=3, db_path=self.db)
        self.assertEqual(hits2[0][1], "docs/ROSTER.md")

    def test_zero_recycle_and_legacy_leaks_and_eval_metrics(self) -> None:
        hits_rb = hr.query_index("xyzzy999 recycle sentinel", top_k=5, db_path=self.db)
        self.assertFalse(any("recycle-bin" in h[1] for h in hits_rb))
        hits_leg = hr.query_index("retired constitution single-writer lock", top_k=5, db_path=self.db)
        self.assertFalse(any(h[1] == "legacy/RETIRED-CONSTITUTION.md" for h in hits_leg))

        golden = [
            {"category": "paraphrase", "question": "who is the boss or manager of the peers", "expect_any_path": ["docs/LIVE-FACTS.md"]},
            {"category": "pod", "question": "how to offload coding work without burning paid quota", "expect_any_path": ["docs/WAJO-POD-HOWTO.md", "skills/wajo-pod/SKILL.md"]},
            {"category": "mesh", "question": "verify 72-cell bidirectional PONG reachability", "expect_any_path": ["skills/mesh-verify/SKILL.md"]},
        ]
        rep = reval.evaluate(golden, self.db)
        self.assertTrue(rep["passed"], rep)
        self.assertEqual(rep["hits"], 3)
        self.assertEqual(rep["recycle_leaks"], 0)
        self.assertEqual(rep["legacy_leaks"], 0)

    def test_router_deduplicates_skills_and_skips_non_skill_files(self) -> None:
        rules, skills = rrouter.route("wajo pod build verify and 72-cell mesh PONG", db_path=self.db)
        self.assertTrue(rules)
        self.assertIn("skills/wajo-pod/SKILL.md", skills)
        self.assertIn("skills/mesh-verify/SKILL.md", skills)
        self.assertFalse(any("LOOSE-NOTE" in s for s in skills))


if __name__ == "__main__":
    unittest.main(verbosity=2)
