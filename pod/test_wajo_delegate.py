#!/usr/bin/env python3
"""Comprehensive 9-test unit and adversarial suite for pod/wajo_delegate.py."""
from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

POD_DIR = pathlib.Path(__file__).resolve().parent
if str(POD_DIR) not in sys.path:
    sys.path.insert(0, str(POD_DIR))

import wajo_delegate as wd


class WajoDelegateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="wajo-unit-")
        self.pod = pathlib.Path(self._td.name)
        self._old_env = os.environ.get("WAJO_POD_DIR")
        os.environ["WAJO_POD_DIR"] = str(self.pod)

    def tearDown(self) -> None:
        if self._old_env is None:
            os.environ.pop("WAJO_POD_DIR", None)
        else:
            os.environ["WAJO_POD_DIR"] = self._old_env
        self._td.cleanup()

    def _submit(self, title: str = "demo", accept: list[str] | None = None, **kw: object) -> pathlib.Path:
        argv = [
            "submit",
            "--from", str(kw.get("from_seat", "peer-a")),
            "--title", title,
            "--task", str(kw.get("task", "Build test artifact")),
            "--builder", str(kw.get("builder", "auto")),
            "--max-retries", str(kw.get("max_retries", 2)),
        ]
        if kw.get("dry_run"):
            argv.append("--dry-run")
        if kw.get("no_check"):
            argv.append("--no-check")
        else:
            for c in (accept if accept is not None else ["true"]):
                argv.extend(["--accept", c])
        rc = wd.main(argv)
        self.assertEqual(rc, 0)
        jobs = sorted((self.pod / "jobs").glob(f"*-{wd.slugify(title)}-*.md"))
        self.assertTrue(jobs, "job file not created")
        return jobs[-1]

    def test_load_aware_builder_balancing(self) -> None:
        with mock.patch.object(wd, "tincan_send", return_value=(True, "req123", "")):
            j1 = self._submit("job1")
            j2 = self._submit("job2")
            j3 = self._submit("job3")
        builders = [wd.parse_job_markdown(j)[0]["Builder"] for j in (j1, j2, j3)]
        self.assertEqual(set(builders), {"b1", "b2", "c1"})

    def test_verify_pass_and_idempotency(self) -> None:
        with mock.patch.object(wd, "tincan_send", return_value=(True, "req1", "")) as msend:
            job = self._submit("pass-job", accept=["echo hello | grep -qx hello"])
            msend.reset_mock()
            rc1 = wd.main(["verify", str(job), "--as-seat", "fo"])
            self.assertEqual(rc1, 0)
            self.assertEqual(msend.call_count, 1)
            self.assertEqual(msend.call_args.args[0], "notify")
            self.assertEqual(msend.call_args.args[1], "peer-a")
            rc2 = wd.main(["verify", str(job), "--as-seat", "fo"])
            self.assertEqual(rc2, 0)
            self.assertEqual(msend.call_count, 1)

    def test_non_owner_guard_blocks_self_check(self) -> None:
        job = self._submit("selfcheck", builder="b1", dry_run=True)
        rc = wd.main(["verify", str(job), "--as-seat", "b1", "--no-notify"])
        self.assertEqual(rc, 2)

    def test_tamper_detection_on_accept_and_task(self) -> None:
        job = self._submit("tamper-acc", accept=["true"], dry_run=True)
        job.write_text(job.read_text(encoding="utf-8").replace("Accept: true", "Accept: echo cheat"), encoding="utf-8")
        self.assertEqual(wd.main(["verify", str(job), "--as-seat", "fo", "--no-notify"]), 1)
        vtxt = (self.pod / "verdicts" / job.name).read_text(encoding="utf-8")
        self.assertIn("Accept-sha256 mismatch", vtxt)

        job2 = self._submit("tamper-task", task="Original spec", accept=["true"], dry_run=True)
        job2.write_text(job2.read_text(encoding="utf-8").replace("Original spec", "Weakened spec"), encoding="utf-8")
        self.assertEqual(wd.main(["verify", str(job2), "--as-seat", "fo", "--no-notify"]), 1)
        vtxt2 = (self.pod / "verdicts" / job2.name).read_text(encoding="utf-8")
        self.assertIn("Spec-sha256 mismatch", vtxt2)

    def test_bounded_rework_then_escalation(self) -> None:
        marker = self.pod / "counter.txt"
        cmd = (
            f"n=$(cat {marker} 2>/dev/null || echo 0); n=$((n+1)); echo $n > {marker}; "
            f"echo attempt-$n; exit 1"
        )
        with mock.patch.object(wd, "tincan_send", return_value=(True, "reqX", "")) as msend:
            job = self._submit("rework-cap", builder="b2", accept=[cmd], max_retries=2)
            msend.reset_mock()
            self.assertEqual(wd.main(["verify", str(job), "--as-seat", "fo"]), 1)
            self.assertEqual(msend.call_args.args[0], "ask")
            self.assertEqual(msend.call_args.args[1], "b2")
            self.assertIn("WAJO-REWORK", msend.call_args.args[2])
            self.assertEqual(wd.main(["verify", str(job), "--as-seat", "fo"]), 1)
            self.assertEqual(msend.call_args.args[0], "ask")
            self.assertEqual(msend.call_args.args[1], "b2")
            self.assertEqual(wd.main(["verify", str(job), "--as-seat", "fo"]), 1)
            self.assertEqual(msend.call_args.args[0], "notify")
            self.assertEqual(msend.call_args.args[1], "peer-a")
            self.assertIn("retries-exhausted", msend.call_args.args[2])

    def test_stuck_repeat_stops_early_and_fo_self_requester_skips_notify(self) -> None:
        with mock.patch.object(wd, "tincan_send", return_value=(True, "reqS", "")) as msend:
            job = self._submit("stuck-loop", builder="b1", accept=["echo same-error && exit 1"], max_retries=6)
            msend.reset_mock()
            self.assertEqual(wd.main(["verify", str(job), "--as-seat", "fo"]), 1)
            self.assertEqual(msend.call_args.args[0], "ask")
            self.assertEqual(wd.main(["verify", str(job), "--as-seat", "fo"]), 1)
            self.assertEqual(msend.call_args.args[0], "notify")
            self.assertIn("stuck-repeat", msend.call_args.args[2])

            job_fo = self._submit("from-fo", from_seat="fo", builder="b2", accept=["true"])
            msend.reset_mock()
            self.assertEqual(wd.main(["verify", str(job_fo), "--as-seat", "fo"]), 0)
            self.assertEqual(msend.call_count, 0)

    def test_timeout_and_secret_redaction(self) -> None:
        fake_key = "wak_" + "supersecret12345"
        with mock.patch.object(wd, "tincan_send", return_value=(True, "reqY", "")) as msend:
            job = self._submit(
                "secret-leak",
                builder="c1",
                accept=[f"echo 'leaked {fake_key} Bearer mytoken999' && exit 1"],
                max_retries=0,
            )
            msend.reset_mock()
            self.assertEqual(wd.main(["verify", str(job), "--as-seat", "fo"]), 1)
            vtxt = (self.pod / "verdicts" / job.name).read_text(encoding="utf-8")
            self.assertNotIn(fake_key, vtxt)
            self.assertNotIn("mytoken999", vtxt)
            self.assertIn("[REDACTED:POD_KEY]", vtxt)
            self.assertNotIn(fake_key, msend.call_args.args[2])

        job_to = self._submit("slow", builder="b1", accept=["sleep 3"], max_retries=0, dry_run=True)
        self.assertEqual(wd.main(["verify", str(job_to), "--as-seat", "fo", "--timeout", "1", "--no-notify"]), 1)
        self.assertIn("timeout after 1s", (self.pod / "verdicts" / job_to.name).read_text(encoding="utf-8"))

    def test_status_json_and_builtin_selftest(self) -> None:
        self._submit("status-demo", dry_run=True)
        self.assertEqual(wd.main(["status", "--json"]), 0)
        self.assertEqual(wd.main(["self-test"]), 0)

    def test_tincan_send_uses_real_ask_and_notify_flags(self) -> None:
        fake_key = "wak_" + "secret123456"
        fake_cp = mock.Mock(returncode=0, stdout='{"id":"abc123"}', stderr="")
        with mock.patch.object(wd, "find_tincan", return_value="/usr/bin/tincan"), \
             mock.patch.object(wd.subprocess, "run", return_value=fake_cp) as mrun:
            ok, rid, err = wd.tincan_send("notify", "peer-a", f"hello {fake_key}")
            self.assertTrue(ok)
            self.assertEqual(rid, "abc123")
            self.assertEqual(err, "")
            argv = mrun.call_args.args[0]
            self.assertEqual(argv[:3], ["/usr/bin/tincan", "ask", "peer-a"])
            self.assertIn("--notify", argv)
            self.assertIn("--json", argv)
            self.assertNotIn(fake_key, argv[3])

            ok2, _, _ = wd.tincan_send("ask", "b1", "work")
            self.assertTrue(ok2)
            argv2 = mrun.call_args.args[0]
            self.assertEqual(argv2[:3], ["/usr/bin/tincan", "ask", "b1"])
            self.assertIn("--wait", argv2)
            self.assertNotIn("--notify", argv2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
