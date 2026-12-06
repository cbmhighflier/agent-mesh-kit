#!/usr/bin/env python3
"""hybrid_rag.py — Level-3 Local Hybrid RRF RAG Engine (stdlib-only, $0.00).

Combines three independent retrieval signals via Reciprocal Rank Fusion (RRF, k=60):
  1. SQLite FTS5 BM25 (Porter stemmer, stopword-filtered AND-then-OR, 200-row pool).
  2. L2-normalized IDF-weighted word + character-trigram sparse cosine vectors.
  3. Curated domain concept-bridge cosine similarity (resolves pure paraphrases).

Features:
  - Heading-aware, code-fence-safe Markdown chunking with [Section: ...] breadcrumbs.
  - Calibrated authority tier & post-cutover recency tiebreakers + path deduplication.
  - Strict exclusion of retired legacy files and recycle-bin paths.
  - Zero external dependencies, <25 MB RAM, <30 ms query latency.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
import pathlib
import re
import sqlite3
import sys
import time
from typing import Any

SHARE = pathlib.Path(os.environ.get("AGENT_SHARE", "."))
RAG_DIR = pathlib.Path(os.environ.get("AGENT_RAG_DIR", str(SHARE / "rag_index")))
DB_PATH = RAG_DIR / "index.sqlite"

SKIP_DIRS = {"recycle-bin", ".git", ".safe_write.locks", "__pycache__", "node_modules"}
SKIP_LEGACY_FILES = frozenset({
    "legacy/RETIRED-CONSTITUTION.md",
    "soT/Fleet-Constitution-v1.md",
})
SKIP_NAME_RE = re.compile(r"(\.env$|client\.json$|auth\.json$|token|secret|\.bak$|\.sqlite$|\.db$)", re.I)

CUTOVER_TS = dt.datetime(2026, 12, 6, 20, 41, tzinfo=dt.timezone.utc).timestamp()

T1_LIVE_FILES = frozenset({
    "docs/LIVE-FACTS.md",
    "docs/STATE.md",
    "docs/ROSTER.md",
    "docs/WAJO-POD-HOWTO.md",
    "skills/wajo-pod/SKILL.md",
})

STOPWORDS = frozenset({
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "by", "can",
    "did", "do", "does", "for", "from", "get", "has", "have", "how", "i", "if", "in",
    "into", "is", "it", "its", "me", "my", "now", "of", "on", "or", "our", "out",
    "should", "so", "that", "the", "their", "them", "there", "they", "this", "to",
    "us", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your",
})

CONCEPT_CLUSTERS: tuple[tuple[frozenset[str], tuple[str, ...]], ...] = (
    (
        frozenset({"director", "boss", "leader", "commander", "hierarchy", "manager", "holder", "retired"}),
        ("director", "holder", "none", "retired", "flat", "peer", "mesh", "roster"),
    ),
    (
        frozenset({"delegate", "offload", "free", "unlimited", "cheap", "quota", "coding", "builders", "pod", "wajo"}),
        ("wajo", "pod", "wajo_delegate", "delegate", "b1", "b2", "c1", "fo", "accept", "verify"),
    ),
    (
        frozenset({"verify", "checker", "check", "grade", "review", "tamper", "verdict", "rework", "retry", "retries"}),
        ("fo", "checker", "non_owner", "verify", "accept_sha256", "verdict", "rework", "stuck_repeat"),
    ),
    (
        frozenset({"mesh", "matrix", "ping", "pong", "relay", "reachability", "bidirectional", "spoof"}),
        ("mesh", "matrix", "mesh72", "pong", "relay", "reachability", "rtt"),
    ),
    (
        frozenset({"secret", "secrets", "redact", "leak", "token", "key", "keys"}),
        ("secrets", "redact", "api_key", "mode_600", "never_print"),
    ),
)

RRF_K = 60.0
W_FTS = 1.0
W_VEC = 0.85
W_SEM = 1.10


def doc_tier_and_boost(rel_str: str, mtime: float) -> tuple[str, str, float]:
    """Calibrated authority prior (tiebreaker that respects both exact RRF and T1 authority)."""
    if rel_str in T1_LIVE_FILES:
        tier, boost = "T1-LIVE-SOT", 0.0080
    elif rel_str.startswith("docs/"):
        tier, boost = "T2-SOT-KB", 0.0045
    elif rel_str.startswith("skills/"):
        tier, boost = "T3-SKILL", 0.0030
    else:
        tier, boost = "T4-DOC", 0.0010
    era = "post-cutover" if mtime >= CUTOVER_TS else "pre-cutover"
    if era == "post-cutover":
        boost += 0.0035
    return tier, era, boost


def iter_indexable_files(share: pathlib.Path | None = None) -> list[tuple[pathlib.Path, str]]:
    root_share = share or SHARE
    seen: set[str] = set()
    out: list[tuple[pathlib.Path, str]] = []
    for p in sorted(root_share.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root_share)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if SKIP_NAME_RE.search(p.name):
            continue
        if p.suffix.lower() not in (".md", ".json", ".txt", ".py", ".sh"):
            continue
        rel_s = rel.as_posix()
        if rel_s in SKIP_LEGACY_FILES or rel_s in seen:
            continue
        seen.add(rel_s)
        out.append((p, rel_s))
    return out


def chunk_text(text: str, rel_s: str, max_lines: int = 40) -> list[tuple[int, int, str]]:
    """Heading-aware, code-fence-safe Markdown chunking with section breadcrumbs."""
    lines = text.splitlines()
    if not lines:
        return []
    is_md = rel_s.lower().endswith(".md")
    if not is_md:
        chunks: list[tuple[int, int, str]] = []
        start = 0
        while start < len(lines):
            end = min(len(lines), start + max_lines)
            body = "\n".join(lines[start:end]).strip()
            if body:
                chunks.append((start + 1, end, body))
            if end >= len(lines):
                break
            start = max(start + 1, end - 5)
        return chunks

    headings: list[tuple[int, str]] = []
    chunks = []
    cur_lines: list[str] = []
    cur_start = 1
    in_fence = False

    def breadcrumb() -> str:
        return " > ".join(h[1] for h in headings[-3:]) if headings else ""

    def flush(end_line: int) -> None:
        if not cur_lines:
            return
        body = "\n".join(cur_lines).strip()
        if not body:
            return
        bc = breadcrumb()
        if bc and not body.startswith("#"):
            body = f"[Section: {bc}]\n{body}"
        chunks.append((cur_start, end_line, body))

    for lineno, ln in enumerate(lines, 1):
        if ln.strip().startswith("```"):
            in_fence = not in_fence
        hm = (not in_fence) and re.match(r"^(#{1,4})\s+(.+?)\s*$", ln)
        if hm:
            has_body = any(l.strip() and not re.match(r"^#{1,4}\s+", l) for l in cur_lines)
            if cur_lines and has_body:
                flush(lineno - 1)
                cur_lines = []
                cur_start = lineno
            lvl = len(hm.group(1))
            title = hm.group(2).strip()
            headings = [h for h in headings if h[0] < lvl] + [(lvl, title)]
            if not cur_lines:
                cur_start = lineno
            cur_lines.append(ln)
            continue

        if not cur_lines:
            cur_start = lineno
        cur_lines.append(ln)
        if len(cur_lines) >= max_lines and not in_fence:
            flush(lineno)
            overlap = cur_lines[-4:]
            cur_lines = overlap
            cur_start = max(1, lineno - len(overlap) + 1)

    if cur_lines:
        flush(len(lines))
    return chunks


def tokenize(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9][a-z0-9_./:-]*", (text or "").lower())
    out: list[str] = []
    for tok in raw:
        parts = [p for p in re.split(r"[^a-z0-9]+", tok) if p]
        for p in parts:
            if len(p) >= 2 and p not in STOPWORDS:
                out.append(p)
        if "_" in tok or "-" in tok:
            norm = re.sub(r"[^a-z0-9]+", "_", tok).strip("_")
            if len(norm) >= 3 and norm not in STOPWORDS:
                out.append(norm)
    return out


def char_trigrams(tokens: list[str]) -> list[str]:
    grams: list[str] = []
    for t in tokens:
        if len(t) >= 4:
            padded = f"^{t}$"
            for i in range(len(padded) - 2):
                grams.append(f"~{padded[i:i+3]}")
    return grams


def concept_features(tokens: list[str]) -> list[str]:
    tset = set(tokens)
    feats: list[str] = []
    for triggers, anchors in CONCEPT_CLUSTERS:
        if tset & triggers:
            feats.extend(f"@c:{a}" for a in anchors)
    return feats


def build_feature_counts(path: str, body: str) -> tuple[collections.Counter[str], collections.Counter[str]]:
    path_toks = tokenize(path.replace("/", " "))
    body_toks = tokenize(body)
    vec_c: collections.Counter[str] = collections.Counter()
    for t in path_toks:
        vec_c[t] += 2.5
    for t in body_toks:
        vec_c[t] += 1.0
    for g in char_trigrams(path_toks + body_toks[:80]):
        vec_c[g] += 0.35
    sem_c = collections.Counter(concept_features(path_toks + body_toks))
    return vec_c, sem_c


def l2_normalize(weights: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in weights.values()))
    if norm <= 1e-12:
        return {}
    return {k: round(v / norm, 5) for k, v in weights.items()}


def cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


def build_index(share: pathlib.Path | None = None, rag_dir: pathlib.Path | None = None) -> tuple[int, int]:
    root_share = share or SHARE
    rdir = rag_dir or RAG_DIR
    db_path = rdir / "index.sqlite"
    rdir.mkdir(parents=True, exist_ok=True)

    all_files = iter_indexable_files(root_share)
    raw_chunks: list[dict[str, Any]] = []
    df: collections.Counter[str] = collections.Counter()
    n_files = 0
    for p, rel_s in all_files:
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
            st = p.stat()
        except OSError:
            continue
        tier, era, boost = doc_tier_and_boost(rel_s, st.st_mtime)
        n_files += 1
        for s_line, e_line, body in chunk_text(txt, rel_s):
            vec_c, sem_c = build_feature_counts(rel_s, body)
            for term in vec_c:
                df[term] += 1
            raw_chunks.append({
                "path": rel_s, "start_line": s_line, "end_line": e_line,
                "tier": tier, "era": era, "boost": boost, "mtime": st.st_mtime,
                "body": body, "vec_c": vec_c, "sem_c": sem_c,
            })

    n_chunks = len(raw_chunks)
    idf: dict[str, float] = {
        t: round(math.log((n_chunks + 1.0) / (c + 1.0)) + 1.0, 5)
        for t, c in df.items()
    }

    tmp_db = rdir / "index.sqlite.tmp"
    if tmp_db.exists():
        tmp_db.unlink()
    conn = sqlite3.connect(str(tmp_db))
    conn.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
    conn.execute("CREATE TABLE idf (term TEXT PRIMARY KEY, val REAL)")
    conn.execute(
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, path TEXT, start_line INT, end_line INT, "
        "tier TEXT, era TEXT, boost REAL, mtime REAL, body TEXT, vec_json TEXT, sem_json TEXT)"
    )
    conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(path, tier, body, tokenize='porter unicode61')")
    conn.executemany("INSERT INTO idf(term, val) VALUES (?, ?)", idf.items())

    for ch in raw_chunks:
        tf_idf = {t: (1.0 + math.log(cnt)) * idf.get(t, 1.0) for t, cnt in ch["vec_c"].items()}
        if len(tf_idf) > 96:
            tf_idf = dict(sorted(tf_idf.items(), key=lambda kv: kv[1], reverse=True)[:96])
        vec_norm = l2_normalize(tf_idf)
        sem_norm = l2_normalize({k: float(v) for k, v in ch["sem_c"].items()})
        cur = conn.execute(
            "INSERT INTO chunks(path, start_line, end_line, tier, era, boost, mtime, body, vec_json, sem_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                ch["path"], ch["start_line"], ch["end_line"], ch["tier"], ch["era"],
                ch["boost"], ch["mtime"], ch["body"],
                json.dumps(vec_norm, separators=(",", ":")),
                json.dumps(sem_norm, separators=(",", ":")),
            ),
        )
        cid = cur.lastrowid
        conn.execute("INSERT INTO chunks_fts(rowid, path, tier, body) VALUES (?,?,?,?)", (cid, ch["path"], ch["tier"], ch["body"]))

    conn.execute("INSERT INTO meta VALUES ('engine', 'hybrid-rrf-v3')")
    conn.execute("INSERT INTO meta VALUES ('built_at', ?)", (str(int(time.time())),))
    conn.execute("INSERT INTO meta VALUES ('files', ?)", (str(n_files),))
    conn.execute("INSERT INTO meta VALUES ('chunks', ?)", (str(n_chunks),))
    conn.commit()
    conn.close()
    os.chmod(tmp_db, 0o664)
    tmp_db.replace(db_path)
    return n_files, n_chunks


def sanitize_fts_query(q: str, mode: str = "or") -> str:
    toks = [t for t in re.findall(r"[A-Za-z0-9_]+", (q or "").lower()) if len(t) >= 2 and t not in STOPWORDS]
    if not toks:
        toks = re.findall(r"[A-Za-z0-9_]+", (q or "").lower())
    if not toks:
        return '""'
    dedup = list(dict.fromkeys(toks))[:14]
    op = " AND " if mode == "and" else " OR "
    return op.join(f'"{t}"' for t in dedup)


def query_index(
    q: str,
    top_k: int = 6,
    db_path: pathlib.Path | None = None,
    tier_filter: tuple[str, ...] | None = None,
    path_prefix: str | None = None,
) -> list[tuple[float, str, int, int, str, str, str]]:
    """Hybrid 3-signal RRF search: FTS5 BM25 + Subword TF-IDF Cosine + Concept Vector Cosine."""
    dbp = db_path or DB_PATH
    if not dbp.exists():
        build_index()

    q_toks = tokenize(q)
    q_vec_c: collections.Counter[str] = collections.Counter()
    for t in q_toks:
        q_vec_c[t] += 1.0
    for g in char_trigrams(q_toks):
        q_vec_c[g] += 0.35
    q_sem_c = collections.Counter(concept_features(q_toks))

    conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    try:
        q_terms = list(q_vec_c.keys())
        idf_map: dict[str, float] = {}
        if q_terms:
            qmarks = ",".join("?" * len(q_terms))
            for term, val in conn.execute(f"SELECT term, val FROM idf WHERE term IN ({qmarks})", q_terms):
                idf_map[term] = float(val)
        q_vec = l2_normalize({t: (1.0 + math.log(cnt)) * idf_map.get(t, 1.5) for t, cnt in q_vec_c.items()})
        q_sem = l2_normalize({k: float(v) for k, v in q_sem_c.items()})

        where_extra = []
        params_extra: list[Any] = []
        if tier_filter:
            where_extra.append("c.tier IN (" + ",".join("?" * len(tier_filter)) + ")")
            params_extra.extend(tier_filter)
        if path_prefix:
            where_extra.append("c.path LIKE ?")
            params_extra.append(path_prefix + "%")
        extra_sql = (" AND " + " AND ".join(where_extra)) if where_extra else ""

        fts_ranked: list[int] = []
        seen_fts: set[int] = set()
        for mode in ("and", "or"):
            if len(fts_ranked) >= 120:
                break
            fq = sanitize_fts_query(q, mode=mode)
            if fq == '""':
                continue
            rows = conn.execute(
                f"SELECT c.id FROM chunks_fts JOIN chunks c ON chunks_fts.rowid = c.id "
                f"WHERE chunks_fts MATCH ?{extra_sql} "
                f"ORDER BY bm25(chunks_fts, 2.0, 1.0, 1.0) ASC LIMIT 200",
                [fq, *params_extra],
            ).fetchall()
            for (cid,) in rows:
                if cid not in seen_fts:
                    seen_fts.add(cid)
                    fts_ranked.append(int(cid))

        sql_all = "SELECT id, path, start_line, end_line, tier, era, boost, body, vec_json, sem_json FROM chunks c"
        if where_extra:
            sql_all += " WHERE " + " AND ".join(where_extra)
        all_rows = conn.execute(sql_all, params_extra).fetchall()
    finally:
        conn.close()

    meta_by_id: dict[int, tuple[str, int, int, str, str, float, str]] = {}
    vec_scores: list[tuple[float, int]] = []
    sem_scores: list[tuple[float, int]] = []

    for cid, path, s_l, e_l, tier, era, boost, body, vj, sj in all_rows:
        cid_i = int(cid)
        meta_by_id[cid_i] = (path, int(s_l), int(e_l), tier, era, float(boost), body)
        if q_vec and vj:
            vs = cosine_sparse(q_vec, json.loads(vj))
            if vs > 0.01:
                vec_scores.append((vs, cid_i))
        if q_sem and sj:
            ss = cosine_sparse(q_sem, json.loads(sj))
            if ss > 0.05:
                sem_scores.append((ss, cid_i))

    vec_scores.sort(key=lambda x: x[0], reverse=True)
    sem_scores.sort(key=lambda x: x[0], reverse=True)

    rrf: dict[int, float] = {}
    for rank, cid in enumerate(fts_ranked, 1):
        rrf[cid] = rrf.get(cid, 0.0) + W_FTS / (RRF_K + rank)
    for rank, (_s, cid) in enumerate(vec_scores[:200], 1):
        rrf[cid] = rrf.get(cid, 0.0) + W_VEC / (RRF_K + rank)
    for rank, (_s, cid) in enumerate(sem_scores[:200], 1):
        rrf[cid] = rrf.get(cid, 0.0) + W_SEM / (RRF_K + rank)

    scored: list[tuple[float, str, int, int, str, str, str]] = []
    for cid, base_rrf in rrf.items():
        if cid not in meta_by_id:
            continue
        path, s_l, e_l, tier, era, boost, body = meta_by_id[cid]
        total = (base_rrf + boost) * 100.0
        scored.append((total, path, s_l, e_l, tier, era, body))

    scored.sort(key=lambda x: x[0], reverse=True)
    dedup: list[tuple[float, str, int, int, str, str, str]] = []
    seen_paths: set[str] = set()
    for item in scored:
        if item[1] in seen_paths:
            continue
        seen_paths.add(item[1])
        dedup.append(item)
        if len(dedup) >= top_k:
            break
    return dedup


def main(argv: list[str] | None = None) -> int:
    av = sys.argv[1:] if argv is None else argv
    here = str(pathlib.Path(__file__).resolve().parent)
    if av and av[0] == "eval":
        if here not in sys.path:
            sys.path.insert(0, here)
        import rag_eval
        return rag_eval.cli(["hybrid_rag.py", *av])
    if av and av[0] == "route":
        if here not in sys.path:
            sys.path.insert(0, here)
        import rag_router
        return rag_router.cli(["hybrid_rag.py", *av])

    ap = argparse.ArgumentParser(description="Level-3 Local Hybrid RRF RAG CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("refresh")
    qp = sub.add_parser("query")
    qp.add_argument("q")
    qp.add_argument("-k", type=int, default=5)
    qp.add_argument("--json", action="store_true")
    args = ap.parse_args(av)

    if args.cmd in ("build", "refresh"):
        nf, nc = build_index()
        print(f"HYBRID-RAG-OK engine=hybrid-rrf-v3 files={nf} chunks={nc} db={DB_PATH}")
        return 0
    if args.cmd == "query":
        hits = query_index(args.q, args.k)
        if args.json:
            print(json.dumps(
                [{"score": round(h[0], 3), "cite": f"{h[1]}:{h[2]}-{h[3]}", "tier": h[4], "era": h[5], "snippet": h[6][:400]} for h in hits],
                indent=2,
            ))
        else:
            for idx, (sc, path, s_l, e_l, tier, era, body) in enumerate(hits, 1):
                snip = " ".join(body.splitlines()[:4])[:220]
                print(f"[{idx}] score={sc:.2f} [{tier}|{era}] {path}:{s_l}-{e_l}\n    {snip}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
