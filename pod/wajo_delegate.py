#!/usr/bin/env python3
"""wajo_delegate.py — Zero-dependency non-owner Build+Verify delegation engine.

Architecture:
  - Builders: b1, b2, c1 (configurable worker seats)
  - Independent Non-Owner Checker: fo (configurable checker seat; checker != builder enforced)
  - Transport: Agent Tincan CLI (or pluggable relay CLI via TINCAN_BIN)

Engineering guarantees:
  1. Concurrency-safe atomic persistence (fcntl.flock + mkstemp/fsync/os.replace + cryptographic job IDs).
  2. Content-addressed immutable contracts (Spec-sha256 + Accept-sha256); fails closed on any tamper.
  3. Strict non-owner verification (checker != builder enforced in code).
  4. Load-aware builder scheduling (least active in-flight jobs, round-robin tiebreak).
  5. Bounded verifier-guided rework loop (default max_retries=6, cap 10) with stuck-repeat early stop.
  6. Idempotent verify (re-verifying an attempt returns the recorded verdict with zero double-notify).
  7. Mandatory secret redaction on all captured commands, output, verdicts, and relay notices.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import os
import pathlib
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

DEFAULT_POD_DIR = pathlib.Path(os.environ.get("AGENT_SHARE", ".")) / "pod"

BUILDERS: tuple[str, ...] = ("b1", "b2", "c1")
DEFAULT_CHECKER = "fo"
DEFAULT_MAX_RETRIES = 6
MAX_RETRIES_LIMIT = 10
DEFAULT_TIMEOUT_S = 30
MAX_OUTPUT_CHARS = 320

SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:wak|wmcp)_[A-Za-z0-9_\-]{6,}\b"), "[REDACTED:POD_KEY]"),
    (re.compile(r"\bam_us_[A-Za-z0-9_\-]{12,}\b"), "[REDACTED:MAIL_KEY]"),
    (re.compile(r"\b(?:xai|sk|ghp|gho|glpat|AIza)[A-Za-z0-9_\-]{16,}\b"), "[REDACTED:API_KEY]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-~+/]+=*"), r"\1[REDACTED:TOKEN]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"), "[REDACTED:JWT]"),
)


def pod_dir() -> pathlib.Path:
    return pathlib.Path(os.environ.get("WAJO_POD_DIR", str(DEFAULT_POD_DIR)))


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def now_utc_str(ts: dt.datetime | None = None) -> str:
    t = ts or now_utc()
    return t.strftime("%Y-%m-%d %H:%M UTC")


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return (s or "job")[:40]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_checks(checks: list[str]) -> list[str]:
    return [c.strip() for c in checks if c and c.strip()]


def accept_hash(checks: list[str]) -> str:
    return sha256_text("\n".join(normalize_checks(checks)))


def redact_secrets(text: str) -> str:
    out = text or ""
    for pat, repl in SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def atomic_write(path: pathlib.Path, content: str, mode: int = 0o664) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


@contextlib.contextmanager
def pod_lock(base: pathlib.Path) -> Iterator[None]:
    base.mkdir(parents=True, exist_ok=True)
    lock_path = base / ".pod.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def ensure_dirs(base: pathlib.Path) -> dict[str, pathlib.Path]:
    dirs = {
        "root": base,
        "jobs": base / "jobs",
        "results": base / "results",
        "verdicts": base / "verdicts",
        "state": base / "state",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(d, 0o2775)
    return dirs


@dataclasses.dataclass(frozen=True)
class CheckResult:
    index: int
    cmd: str
    passed: bool
    rc: int
    duration_ms: int
    output: str

    def format_line(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"Check {self.index}: {status} | rc={self.rc} | {self.duration_ms}ms "
            f"| cmd={redact_secrets(self.cmd)} | out={redact_secrets(self.output)}"
        )


def load_state(state_path: pathlib.Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {}
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_state(state_path: pathlib.Path, state: dict[str, Any]) -> None:
    atomic_write(state_path, json.dumps(state, indent=2, sort_keys=True) + "\n")


def active_builder_loads(state_dir: pathlib.Path) -> dict[str, int]:
    loads = {b: 0 for b in BUILDERS}
    if not state_dir.is_dir():
        return loads
    for sp in state_dir.glob("*.json"):
        try:
            st = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if st.get("status") in ("submitted", "rework", "verifying"):
            b = st.get("builder")
            if b in loads:
                loads[b] += 1
    return loads


def pick_builder(base: pathlib.Path, choice: str) -> str:
    if choice in BUILDERS:
        return choice
    rr_path = base / ".rr-state.json"
    with pod_lock(base):
        rr_idx = 0
        try:
            rr = json.loads(rr_path.read_text(encoding="utf-8"))
            rr_idx = int(rr.get("next", 0)) % len(BUILDERS)
        except Exception:
            rr_idx = 0
        loads = active_builder_loads(base / "state")
        rotated = [BUILDERS[(rr_idx + i) % len(BUILDERS)] for i in range(len(BUILDERS))]
        chosen = min(rotated, key=lambda b: loads[b])
        next_idx = (BUILDERS.index(chosen) + 1) % len(BUILDERS)
        atomic_write(
            rr_path,
            json.dumps({"next": next_idx, "last": chosen, "loads": loads}, indent=2) + "\n",
        )
        return chosen


def find_tincan() -> str | None:
    for cand in (
        os.environ.get("TINCAN_BIN"),
        os.path.expanduser("~/.local/bin/tincan"),
        shutil.which("tincan"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def tincan_send(kind: str, target: str, body: str, timeout_s: int = 25) -> tuple[bool, str, str]:
    tbin = find_tincan()
    if not tbin:
        return False, "", "tincan binary not found"
    safe_body = redact_secrets(body)
    if kind == "notify":
        cmd = [tbin, "ask", target, safe_body, "--notify", "--json"]
    elif kind == "ask":
        cmd = [tbin, "ask", target, safe_body, "--json", "--wait", "1s"]
    else:
        return False, "", f"unsupported tincan kind: {kind}"
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {exc}"
    out = (cp.stdout or "").strip()
    err = (cp.stderr or "").strip()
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
        return True, rid or out[:80], ""
    return False, "", f"rc={cp.returncode} {err or out}"[:240]


def parse_job_markdown(job_path: pathlib.Path) -> tuple[dict[str, str], str, list[str]]:
    txt = job_path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    for key in (
        "Job-ID",
        "Created",
        "Requested-by",
        "Builder",
        "Checker",
        "Max-retries",
        "Result-file",
        "Verdict-file",
        "State-file",
        "Spec-sha256",
        "Accept-sha256",
    ):
        m = re.search(rf"^{re.escape(key)}:\s*(.+)$", txt, re.M)
        if m:
            meta[key] = m.group(1).strip()
    task_m = re.search(r"^## Task\n(.*?)\n## Acceptance Checks", txt, re.S | re.M)
    task_body = task_m.group(1).strip() if task_m else ""
    checks = [m.group(1).strip() for m in re.finditer(r"^Accept:\s*(.+)$", txt, re.M)]
    checks = [c for c in checks if c and not c.startswith("(none")]
    return meta, task_body, checks


def run_check(index: int, cmd: str, timeout_s: int) -> CheckResult:
    t0 = time.monotonic()
    try:
        cp = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout_s)
        dur = int((time.monotonic() - t0) * 1000)
        raw = ((cp.stdout or "") + ("\n" + cp.stderr if cp.stderr else "")).strip()
        clean = redact_secrets(" | ".join(raw.splitlines()[:4]))[:MAX_OUTPUT_CHARS]
        return CheckResult(index=index, cmd=cmd, passed=(cp.returncode == 0), rc=cp.returncode, duration_ms=dur, output=clean)
    except subprocess.TimeoutExpired:
        dur = int((time.monotonic() - t0) * 1000)
        return CheckResult(index=index, cmd=cmd, passed=False, rc=124, duration_ms=dur, output=f"timeout after {timeout_s}s")
    except Exception as exc:
        dur = int((time.monotonic() - t0) * 1000)
        return CheckResult(index=index, cmd=cmd, passed=False, rc=-1, duration_ms=dur, output=redact_secrets(f"{type(exc).__name__}: {exc}")[:MAX_OUTPUT_CHARS])


def cmd_submit(args: argparse.Namespace) -> int:
    base = pod_dir()
    dirs = ensure_dirs(base)

    task_text = (args.task or "").strip()
    if args.spec:
        task_text = pathlib.Path(args.spec).read_text(encoding="utf-8").strip()
    if not task_text:
        print("ERROR: provide --task or --spec", file=sys.stderr)
        return 2
    checks = normalize_checks(args.accept or [])
    if not args.no_check and not checks:
        print("ERROR: provide at least one --accept command (or pass --no-check)", file=sys.stderr)
        return 2
    if args.max_retries < 0 or args.max_retries > MAX_RETRIES_LIMIT:
        print(f"ERROR: --max-retries must be between 0 and {MAX_RETRIES_LIMIT}", file=sys.stderr)
        return 2

    builder = pick_builder(base, args.builder)
    checker = "none" if args.no_check else args.checker
    if not args.no_check and checker == builder:
        print(f"ERROR: non-owner check violated (builder={builder} == checker={checker})", file=sys.stderr)
        return 2

    created_dt = now_utc()
    job_id = f"{created_dt.strftime('%Y%m%d-%H%M%S')}-{slugify(args.title)}-{secrets.token_hex(3)}"
    job_path = dirs["jobs"] / f"{job_id}.md"
    result_path = dirs["results"] / f"{job_id}.md"
    verdict_path = dirs["verdicts"] / f"{job_id}.md"
    state_path = dirs["state"] / f"{job_id}.json"

    spec_sha = sha256_text(task_text)
    asha = accept_hash(checks)

    accept_block = "\n".join(f"Accept: {c}" for c in checks) if checks else "Accept: (none --no-check)"
    doc = (
        f"# Wajo Pod Job: {args.title}\n"
        f"Job-ID: {job_id}\n"
        f"Created: {now_utc_str(created_dt)}\n"
        f"Requested-by: {args.from_seat}\n"
        f"Builder: {builder}\n"
        f"Checker: {checker}\n"
        f"Max-retries: {args.max_retries}\n"
        f"Result-file: {result_path}\n"
        f"Verdict-file: {verdict_path}\n"
        f"State-file: {state_path}\n"
        f"Spec-sha256: {spec_sha}\n"
        f"Accept-sha256: {asha}\n\n"
        f"## Task\n{task_text}\n\n"
        f"## Acceptance Checks (immutable — verified by {checker})\n"
        f"{accept_block}\n"
    )
    atomic_write(job_path, doc)

    state: dict[str, Any] = {
        "job_id": job_id,
        "title": args.title,
        "created_at": created_dt.isoformat(),
        "created_epoch": int(created_dt.timestamp()),
        "requested_by": args.from_seat,
        "builder": builder,
        "checker": checker,
        "max_retries": args.max_retries,
        "attempt": 1,
        "status": "dry-run" if args.dry_run else "submitted",
        "spec_sha256": spec_sha,
        "accept_sha256": asha,
        "job_file": str(job_path),
        "result_file": str(result_path),
        "verdict_file": str(verdict_path),
        "history": [],
    }
    save_state(state_path, state)

    self_script = str(pathlib.Path(__file__).resolve())
    if args.no_check:
        handoff_step = (
            f"3) Notify requester directly: tincan ask {args.from_seat} "
            f"\"WAJO-DONE {job_id}: completed by {builder}. Result: {result_path}\" --notify"
        )
    else:
        handoff_step = (
            f"3) Hand off to independent checker {checker}: tincan ask {checker} "
            f"\"WAJO-CHECK {job_id} (attempt 1): verify {job_path} by running: "
            f"python3 {self_script} verify {job_path} "
            f"and reply with the printed VERDICT line.\""
        )

    wake_body = (
        f"WAJO-JOB {job_id} (Requested-by: {args.from_seat}, Builder: {builder}, Checker: {checker}, Attempt: 1).\n"
        f"1) Read {job_path} and execute the Task cleanly. Do NOT modify the job file (Spec-sha256 and Accept-sha256 are locked).\n"
        f"2) Run every Accept: check locally until all pass, and write summary + proof to {result_path}.\n"
        f"{handoff_step}\n"
        f"4) Reply to this relay ask with 'BUILT {job_id}' (or 'BLOCKED {job_id}: <reason>')."
    )

    if args.dry_run:
        print(
            f"DRY-RUN job_id={job_id} builder={builder} checker={checker} "
            f"spec_sha={spec_sha[:12]} accept_sha={asha[:12]} file={job_path}"
        )
        return 0

    ok, rid, err = tincan_send("ask", builder, wake_body)
    if not ok:
        state["status"] = "send-failed"
        state["history"].append({"at": now_utc_str(), "event": "send-failed", "error": err})
        save_state(state_path, state)
        print(f"ERROR sending relay ask to {builder}: {err}", file=sys.stderr)
        return 1

    state["ask_id"] = rid
    state["history"].append({"at": now_utc_str(), "event": "submitted", "builder": builder, "ask_id": rid})
    save_state(state_path, state)
    print(f"SUBMITTED job_id={job_id} builder={builder} checker={checker} ask_id={rid} file={job_path}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    base = pod_dir()
    dirs = ensure_dirs(base)
    job_path = pathlib.Path(args.job_file)
    if not job_path.is_file():
        print(f"ERROR: job file not found: {job_path}", file=sys.stderr)
        return 2

    meta, task_body, checks = parse_job_markdown(job_path)
    job_id = meta.get("Job-ID") or job_path.stem
    req_by = meta.get("Requested-by") or ""
    builder = meta.get("Builder") or "unknown"
    expected_checker = meta.get("Checker") or DEFAULT_CHECKER
    running_checker = (args.as_seat or os.environ.get("WAJO_CHECK_SEAT") or expected_checker).strip()
    max_retries = int(meta.get("Max-retries") or DEFAULT_MAX_RETRIES)

    if not args.allow_self_check and running_checker == builder:
        print(f"REFUSED: non-owner verification requires checker != builder (both are {running_checker})", file=sys.stderr)
        return 2

    state_path = pathlib.Path(meta.get("State-file") or str(dirs["state"] / f"{job_id}.json"))
    verdict_path = pathlib.Path(meta.get("Verdict-file") or str(dirs["verdicts"] / f"{job_id}.md"))

    with pod_lock(base):
        state = load_state(state_path)
        attempt = int(state.get("attempt") or 1)
        if (
            not args.force
            and state.get("last_verified_attempt") == attempt
            and state.get("status") in ("PASS", "FAIL", "rework")
            and verdict_path.is_file()
        ):
            vstat = "PASS" if state.get("status") == "PASS" else "FAIL"
            print(f"VERDICT {vstat} {job_id} attempt={attempt} cached=true file={verdict_path}")
            return 0 if vstat == "PASS" else 1

        exp_spec_sha = state.get("spec_sha256") or meta.get("Spec-sha256") or ""
        exp_accept_sha = state.get("accept_sha256") or meta.get("Accept-sha256") or ""
        act_spec_sha = sha256_text(task_body)
        act_accept_sha = accept_hash(checks)

        results: list[CheckResult] = []
        tamper_errors: list[str] = []
        if exp_spec_sha and act_spec_sha != exp_spec_sha:
            tamper_errors.append(
                f"Check 0: FAIL | Spec-sha256 mismatch (expected {exp_spec_sha[:12]}, got {act_spec_sha[:12]})"
            )
        if exp_accept_sha and act_accept_sha != exp_accept_sha:
            tamper_errors.append(
                f"Check 0: FAIL | Accept-sha256 mismatch (expected {exp_accept_sha[:12]}, got {act_accept_sha[:12]})"
            )
        if not checks:
            tamper_errors.append("Check 0: FAIL | no Accept: lines found")

        if tamper_errors:
            all_ok = False
            check_lines = tamper_errors
        else:
            for idx, cmd in enumerate(checks, 1):
                results.append(run_check(idx, cmd, args.timeout))
            all_ok = all(r.passed for r in results)
            check_lines = [r.format_line() for r in results]

        verdict = "PASS" if all_ok else "FAIL"
        verified_at = now_utc_str()
        host = socket.gethostname()

        vdoc = (
            f"VERDICT: {verdict}\n"
            f"Job-ID: {job_id}\n"
            f"Attempt: {attempt}/{max_retries + 1}\n"
            f"Verified-at: {verified_at}\n"
            f"Checker: {running_checker} ({host})\n"
            f"Builder: {builder}\n"
            f"Requested-by: {req_by}\n"
            f"Spec-sha256: {act_spec_sha}\n"
            f"Accept-sha256: {act_accept_sha}\n\n"
            + "\n".join(check_lines)
            + "\n"
        )
        vdoc_sha = sha256_text(vdoc)
        vdoc_full = vdoc + f"Verdict-sha256: {vdoc_sha}\n"

        attempt_vpath = dirs["verdicts"] / f"{job_id}.a{attempt}.md"
        atomic_write(attempt_vpath, vdoc_full)
        atomic_write(verdict_path, vdoc_full)

        action_note = "none"
        sig_basis = "\n".join(
            f"{r.index}:{r.passed}:{r.rc}:{r.output}" for r in results
        ) if results else "\n".join(check_lines)
        fail_sig = sha256_text(sig_basis)[:16]
        prev_fail_sig = state.get("last_fail_sig") or ""
        stuck_repeat = (not all_ok) and bool(prev_fail_sig) and (fail_sig == prev_fail_sig)

        self_script = str(pathlib.Path(__file__).resolve())
        if all_ok:
            state["status"] = "PASS"
            state["last_verified_attempt"] = attempt
            if req_by == running_checker:
                action_note = "self-requester(no-notify)"
            elif not args.no_notify and req_by:
                msg = (
                    f"WAJO-VERDICT PASS {job_id} (attempt {attempt}, builder={builder}, checker={running_checker}).\n"
                    f"Verdict: {verdict_path}\n"
                    f"Result: {meta.get('Result-file', '-')}\n"
                    + "\n".join(check_lines[:6])
                )
                ok, _, err = tincan_send("notify", req_by, msg)
                action_note = f"notified({req_by})" if ok else f"notify-err({err})"
        else:
            state["last_fail_sig"] = fail_sig
            can_retry = (
                (not tamper_errors)
                and (not stuck_repeat)
                and (attempt <= max_retries)
                and (not args.no_rework)
            )
            if can_retry:
                next_attempt = attempt + 1
                state["status"] = "rework"
                state["last_verified_attempt"] = attempt
                state["attempt"] = next_attempt
                if not args.no_notify:
                    rework_body = (
                        f"WAJO-REWORK {job_id} (attempt {next_attempt}/{max_retries + 1}, builder={builder}).\n"
                        f"Checker {running_checker} failed attempt {attempt}:\n"
                        + "\n".join(check_lines[:6])
                        + f"\nFix the failure against {job_path} (do NOT edit Accept: lines), update {meta.get('Result-file', '-')}, "
                        f"then run: tincan ask {running_checker} \"WAJO-CHECK {job_id} (attempt {next_attempt}): "
                        f"verify {job_path} via python3 {self_script} verify {job_path}\"."
                    )
                    ok, rid, err = tincan_send("ask", builder, rework_body)
                    action_note = f"rework({builder}:{rid})" if ok else f"rework-err({err})"
                else:
                    action_note = f"rework-queued(attempt={next_attempt})"
            else:
                state["status"] = "FAIL"
                state["last_verified_attempt"] = attempt
                stop_reason = "stuck-repeat" if stuck_repeat else ("tamper" if tamper_errors else "retries-exhausted")
                if req_by == running_checker:
                    action_note = f"self-requester-{stop_reason}(no-notify)"
                elif not args.no_notify and req_by:
                    msg = (
                        f"WAJO-VERDICT FAIL {job_id} ({stop_reason}, attempt {attempt}/{max_retries + 1}, builder={builder}, checker={running_checker}).\n"
                        f"Verdict: {verdict_path}\n"
                        + "\n".join(check_lines[:6])
                    )
                    ok, _, err = tincan_send("notify", req_by, msg)
                    action_note = f"escalated({req_by}:{stop_reason})" if ok else f"notify-err({err})"
                else:
                    action_note = f"final-fail({stop_reason},no-notify)"

        state.setdefault("history", []).append(
            {
                "at": verified_at,
                "event": f"verify-{verdict.lower()}",
                "attempt": attempt,
                "checker": running_checker,
                "verdict_sha12": vdoc_sha[:12],
                "action": action_note,
            }
        )
        save_state(state_path, state)

    print(
        f"VERDICT {verdict} {job_id} attempt={attempt}/{max_retries + 1} "
        f"checks={len(check_lines)} sha={vdoc_sha[:12]} action={action_note} file={verdict_path}"
    )
    return 0 if all_ok else 1


def cmd_status(args: argparse.Namespace) -> int:
    base = pod_dir()
    dirs = ensure_dirs(base)
    rows: list[dict[str, Any]] = []
    for sp in sorted(dirs["state"].glob("*.json"), reverse=True)[: args.limit]:
        try:
            st = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        age_s = max(0, int(time.time()) - int(st.get("created_epoch") or 0))
        rows.append(
            {
                "job_id": st.get("job_id", sp.stem),
                "status": st.get("status", "unknown"),
                "builder": st.get("builder", "-"),
                "checker": st.get("checker", "-"),
                "requested_by": st.get("requested_by", "-"),
                "attempt": st.get("attempt", 1),
                "age_min": round(age_s / 60.0, 1),
            }
        )
    if args.json:
        print(json.dumps({"pod_dir": str(base), "loads": active_builder_loads(dirs["state"]), "jobs": rows}, indent=2))
        return 0
    loads = active_builder_loads(dirs["state"])
    print(f"Wajo Pod ({base}) | Active load: b1={loads['b1']} b2={loads['b2']} c1={loads['c1']} | Jobs shown: {len(rows)}")
    if not rows:
        print("  (no pod jobs yet)")
        return 0
    for r in rows:
        print(
            f"  {r['job_id']:48s} | {r['status']:10s} | b={r['builder']} c={r['checker']} "
            f"| by={r['requested_by']:16s} | att={r['attempt']} | {r['age_min']}m"
        )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    base = pod_dir()
    dirs = ensure_dirs(base)
    jid = args.job_id.removesuffix(".md")
    for label, path in (
        ("JOB", dirs["jobs"] / f"{jid}.md"),
        ("RESULT", dirs["results"] / f"{jid}.md"),
        ("VERDICT", dirs["verdicts"] / f"{jid}.md"),
    ):
        print(f"=== {label}: {path} ===")
        if path.is_file():
            print(path.read_text(encoding="utf-8").strip())
        else:
            print("(absent)")
    return 0


def cmd_selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="wajo-pod-selftest-") as td:
        old = os.environ.get("WAJO_POD_DIR")
        os.environ["WAJO_POD_DIR"] = td
        try:
            ns = argparse.Namespace(
                from_seat="hub", title="selftest", task="Verify self-test", spec="",
                accept=["echo ok | grep -qx ok", f"test -d {td}"], builder="auto",
                checker="fo", max_retries=1, no_check=False, dry_run=True,
            )
            assert cmd_submit(ns) == 0, "submit dry-run failed"
            job = next((pathlib.Path(td) / "jobs").glob("*.md"))
            meta, _, _ = parse_job_markdown(job)
            v_self = argparse.Namespace(
                job_file=str(job), as_seat=meta["Builder"], timeout=10,
                no_notify=True, no_rework=False, force=False, allow_self_check=False,
            )
            assert cmd_verify(v_self) == 2, "self-check should refuse"
            v_ok = argparse.Namespace(
                job_file=str(job), as_seat="fo", timeout=10,
                no_notify=True, no_rework=False, force=False, allow_self_check=False,
            )
            assert cmd_verify(v_ok) == 0, "verify PASS failed"
            assert cmd_verify(v_ok) == 0, "cached verify failed"
            job.write_text(job.read_text(encoding="utf-8").replace("echo ok", "echo tampered"), encoding="utf-8")
            v_tamp = argparse.Namespace(
                job_file=str(job), as_seat="fo", timeout=10,
                no_notify=True, no_rework=False, force=True, allow_self_check=False,
            )
            assert cmd_verify(v_tamp) == 1, "tamper check should FAIL"
            sample_key = "wak_" + "abcdef123456"
            sample_xai = "xai-" + "1234567890abcdef12345"
            red = redact_secrets(f"key={sample_key} Bearer secret_tok_999 {sample_xai}")
            assert "abcdef123456" not in red and "secret_tok_999" not in red and "1234567890" not in red
            print("SELF-TEST PASS: submit, non-owner guard, verify, idempotency, tamper-detect, secret-redaction OK")
            return 0
        finally:
            if old is None:
                os.environ.pop("WAJO_POD_DIR", None)
            else:
                os.environ["WAJO_POD_DIR"] = old


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Delegate bounded build+verify jobs to a non-owner worker pod (b1/b2/c1 + fo)."
    )
    sub = p.add_subparsers(dest="subcmd")

    ps = sub.add_parser("submit", help="Submit a bounded job to the worker pod.")
    ps.add_argument("--from", dest="from_seat", required=True, help="Requesting peer seat ID.")
    ps.add_argument("--title", required=True, help="Short job title/slug.")
    ps.add_argument("--task", default="", help="Inline task instructions.")
    ps.add_argument("--spec", default="", help="Path to a markdown/text task spec file.")
    ps.add_argument("--accept", action="append", default=[], help="Shell command that must exit 0 (repeatable).")
    ps.add_argument("--builder", default="auto", choices=("auto", "b1", "b2", "c1"), help="Target builder (default: least-loaded auto).")
    ps.add_argument("--checker", default=DEFAULT_CHECKER, help="Independent non-owner checker (default: fo).")
    ps.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES, help="Bounded rework retries on FAIL (0-10, default: 6).")
    ps.add_argument("--no-check", action="store_true", help="Skip independent check (read-only lookups only).")
    ps.add_argument("--dry-run", action="store_true", help="Write spec and state without sending relay ask.")

    pv = sub.add_parser("verify", help="Verify a job's immutable Spec + Accept checks.")
    pv.add_argument("job_file", help="Path to pod/jobs/<job-id>.md")
    pv.add_argument("--as-seat", default="", help="Explicit checker seat name.")
    pv.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="Per-check timeout in seconds.")
    pv.add_argument("--no-notify", action="store_true", help="Do not send relay notify/rework.")
    pv.add_argument("--no-rework", action="store_true", help="Escalate immediately on FAIL without rework.")
    pv.add_argument("--force", action="store_true", help="Re-run verification even if already verified.")
    pv.add_argument("--allow-self-check", action="store_true", help="Test-only override of non-owner check.")

    pst = sub.add_parser("status", help="List recent pod jobs and active builder loads.")
    pst.add_argument("--limit", type=int, default=20, help="Max jobs to display.")
    pst.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    psh = sub.add_parser("show", help="Print spec, result, and verdict for one job.")
    psh.add_argument("job_id", help="Job ID (with or without .md).")

    sub.add_parser("self-test", help="Run built-in verification suite in a temp directory.")
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if args.subcmd == "submit":
        return cmd_submit(args)
    if args.subcmd == "verify":
        return cmd_verify(args)
    if args.subcmd == "status":
        return cmd_status(args)
    if args.subcmd == "show":
        return cmd_show(args)
    if args.subcmd == "self-test":
        return cmd_selftest()
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
