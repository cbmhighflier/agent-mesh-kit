# agent-mesh-kit

[![CI](https://github.com/cbmhighflier/agent-mesh-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/cbmhighflier/agent-mesh-kit/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies: stdlib only](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Zero-dependency, battle-tested infrastructure for running a flat peer mesh of autonomous AI agents with a `$0.00` non-owner Build+Verify pod, a Level-3 Local Hybrid RRF RAG engine, and a strict 72-cell bidirectional mesh verifier.**

Built in pure Python 3.10+ stdlib (`sqlite3`, `fcntl`, `hashlib`, `concurrent.futures`, `unittest`) so every module runs identically on a host workstation, a lightweight Linux container, or an ephemeral cloud agent VM—with **zero pip installs, `<25 MB` RAM, `<30 ms` RAG query latency, and `$0.00` infrastructure overhead**.

---

## Why This Exists

Running multiple autonomous coding agents across separate machines quickly surfaces three failure modes that prompt engineering alone does not solve:

1. **Agents grading their own homework** — a builder silently weakens its own acceptance check or loops forever on the same error, burning scarce frontier-model quota.
2. **Lexical-only knowledge retrieval** — flat line-chunked `FTS5` indexes chop Markdown code fences, fail on paraphrases, and let stale archived docs outrank live rules.
3. **Self-reported connectivity** — asking agents "can you reach your peers?" produces false positives (or accidental SSH spoofing) instead of cryptographic proof of bidirectional delivery.

`agent-mesh-kit` solves all three with deterministic, auditable code.

---

## Architecture

```text
                ┌───────────────────────────────────────────────┐
                │            Flat Peer Mesh (N seats)           │
                │   Any peer can talk to any peer over relay    │
                └──────────────┬───────────────┬────────────────┘
                               │               │
         submit bounded job    │               │  query / route / eval
                               ▼               ▼
   ┌─────────────────────────────────┐   ┌─────────────────────────────────┐
   │  pod/wajo_delegate.py           │   │  rag/hybrid_rag.py              │
   │  • Least-loaded worker pick     │   │  • Heading-aware MD chunker     │
   │  • SHA-256 Spec + Accept lock   │   │  • 3-signal RRF (k=60):         │
   │  • Non-owner checker (c != b)   │   │    FTS5 BM25 + Subword TF-IDF   │
   │  • Secret redaction on outputs  │   │    + Concept-bridge cosine      │
   │  • Stuck-repeat early stop      │   │  • Recall@3 / MRR / NDCG eval   │
   └─────────────────────────────────┘   └─────────────────────────────────┘
                               │
                               ▼
   ┌───────────────────────────────────────────────────────────────────────┐
   │  mesh/mesh_matrix.py — 72-Cell (9×8) Bidirectional Full-Mesh Verifier │
   │  • Local-identity anti-spoofing guard + zero-share-mount dispatch     │
   │  • Read-only SQLite relay verification (never trusts self-reports)    │
   │  • Exact PONG <run>:<src>><dst> token match + p50/p90 RTT + PASS/FAIL │
   └───────────────────────────────────────────────────────────────────────┘
```

---

## Modules & Verified Benchmarks

### 1. Non-Owner Build+Verify Delegation Pod (`pod/wajo_delegate.py`)
Offload bounded coding, test, and audit jobs from usage-limited frontier seats to unlimited worker VMs (`b1`, `b2`, `c1`) with mandatory independent verification (`fo`).

- **Atomic persistence:** `fcntl.flock` + `mkstemp`/`fsync`/`os.replace` + cryptographic job IDs.
- **Tamper-proof contracts:** locks `Spec-sha256` and `Accept-sha256` at submit time; verification fails closed on any edit.
- **Strict non-owner guard:** enforces `checker != builder` in code (refuses self-checks with exit code 2).
- **Smart rework loop:** bounded retries (default `6`, cap `10`) with `stuck-repeat` detection that stops early if a builder hits the exact same failure signature twice in a row.
- **Idempotency & secret redaction:** re-verifying an attempt returns the cached verdict with zero double-notify; API keys, bearer tokens, and JWTs are redacted from commands, outputs, verdicts, and relay notices.
- **Verified:** `9/9` adversarial unit tests + built-in `self-test` + live end-to-end `VERDICT: PASS` across separate worker and checker VMs.

### 2. Level-3 Local Hybrid RRF RAG (`rag/hybrid_rag.py`, `rag_eval.py`, `rag_router.py`)
Zero-dependency hybrid retrieval designed for multi-agent shared knowledge bases.

- **3-signal Reciprocal Rank Fusion (`k=60`):**
  1. SQLite `FTS5` BM25 (Porter stemmer, stopword-filtered `AND`-then-`OR`, 200-row pool)
  2. L2-normalized IDF-weighted word + character-trigram sparse cosine vectors
  3. Curated domain concept-bridge cosine vectors (resolves pure paraphrases)
- **Structural chunking:** heading-aware, code-fence-safe Markdown chunker with `[Section: ...]` breadcrumbs (never splits fenced code blocks or emits orphan header chunks).
- **Calibrated authority & era priors:** subtle tiebreaker boost for live source-of-truth docs and post-cutover updates, plus path deduplication and strict exclusion of retired/recycle-bin trees.
- **Production benchmark (525-file live KB, 1,981 chunks, 16.1 MB SQLite):**
  - **Recall@3:** `20/20 (100.0%)`
  - **MRR@3:** `0.783`
  - **NDCG@3:** `0.838`
  - **Leaks:** `0` recycle-bin leaks, `0` retired-doc leaks
  - **Unit tests:** `4/4` PASS

### 3. 72-Cell Bidirectional Full-Mesh Verifier (`mesh/mesh_matrix.py`)
Verifies real end-to-end directed reachability across all `N × (N - 1)` pairs in an agent mesh (e.g., `9 × 8 = 72` directed cells).

- **Zero self-reports:** `measure` opens the relay's SQLite database read-only and requires matching `from_agent`, `to_agent`, and verbatim `PONG <run>:<src>><dst>` challenge token.
- **Hardened from live runs:**
  - Local identity guard refuses execution if the local relay config does not match `--seat` (prevents accidental SSH-proxy spoofing).
  - Orchestrator clears the active-claim loop guard before fan-out and works with zero shared-filesystem mount required.
  - Honest verdict gate: exits `0` (`PASS`) **only** when `passed == expected`; exits `1` (`FAIL (INCOMPLETE)`) otherwise.
- **Live 9-seat mesh stress-test result:** `63 of 72` directed cells verified end-to-end (`min=2.65s`, `p50=40.34s`, `100%` pass rate across all sent cells; 9 remaining gated on human approval of one restricted seat).

---

## Quickstart

Requires **Python 3.10+** (no third-party packages).

```bash
git clone https://github.com/cbmhighflier/agent-mesh-kit.git
cd agent-mesh-kit

# 1. Run all unit & self-tests
python3 pod/test_wajo_delegate.py -v
python3 pod/wajo_delegate.py self-test
python3 rag/test_hybrid_rag.py -v
python3 mesh/test_mesh_matrix.py -v
python3 mesh/mesh_matrix.py self-test
```

### Example: Submit & Verify a Pod Job (Dry-Run)

```bash
export WAJO_POD_DIR=/tmp/demo-pod
python3 pod/wajo_delegate.py submit \
  --from peer-a \
  --title "hello-artifact" \
  --task "Write OK to /tmp/demo-pod/hello.txt" \
  --accept "grep -qx OK /tmp/demo-pod/hello.txt" \
  --dry-run

echo OK > /tmp/demo-pod/hello.txt
python3 pod/wajo_delegate.py verify /tmp/demo-pod/jobs/*hello-artifact*.md --as-seat fo --no-notify
python3 pod/wajo_delegate.py status
```

### Example: Query & Route with Hybrid RAG

```bash
export AGENT_SHARE=/path/to/your/knowledge-base
python3 rag/hybrid_rag.py refresh
python3 rag/hybrid_rag.py query "how to offload coding tasks without burning paid quota"
python3 rag/hybrid_rag.py route "verify non-owner build checks"
```

---

## License

MIT — see [LICENSE](LICENSE).
