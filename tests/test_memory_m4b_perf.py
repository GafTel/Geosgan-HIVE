"""v0.10.0 M4B-K: resource benchmarks for projects/conversations (schema v15).

Synthetic data only, no network, no model calls. Assertions use GENEROUS
bounds (anti-flaky); the printed measurements are the deliverable numbers.
Environment: CPython 3.12, Linux, SQLite stdlib build, WAL mode.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from datetime import UTC, datetime

import pytest

from geosgan_hive.checkpoints import CheckpointStore
from geosgan_hive.memory import (
    ConversationMessageInput,
    ConversationRecordInput,
    ConversationStore,
    HistoryQuery,
    MemoryActorContext,
    Principal,
    ProjectRecordInput,
    ProjectStore,
)

try:  # POSIX only; Windows skips the RSS assertions
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None

NOW = datetime(2026, 7, 7, tzinfo=UTC)
ALICE = MemoryActorContext.for_principal(Principal(kind="user", name="alice"))

_IS_WIN = os.name == "nt"
MAX_SECONDS_10K_APPENDS = 600.0 if _IS_WIN else 120.0
MAX_AVG_APPEND_MS = 50.0 if not _IS_WIN else 200.0
MAX_CONCURRENT_200_MS = 300.0 if _IS_WIN else 90.0
MAX_HISTORY_P99_MS = 2000.0 if _IS_WIN else 500.0
MAX_PEAK_RSS_DELTA_MB = 256.0
MAX_STARTUP_S = 30.0 if _IS_WIN else 10.0
MAX_MIGRATION_S = 60.0 if _IS_WIN else 20.0


def _rss_mb() -> float:
    if resource is None:  # pragma: no cover - Windows
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _db_sizes(path: str) -> dict[str, int]:
    out = {}
    for suffix in ("", "-wal", "-shm"):
        try:
            out[suffix or "db"] = os.path.getsize(path + suffix)
        except OSError:
            out[suffix or "db"] = 0
    return out


def _mk(tmp_path, name="perf.db"):
    p = str(tmp_path / name)
    cp = CheckpointStore(p)
    ps = ProjectStore(store=cp, enabled=True, clock=lambda: NOW)
    cs = ConversationStore(store=cp, enabled=True, clock=lambda: NOW)
    return cp, ps, cs, p


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def test_append_latency_100_1000_10000(tmp_path):
    cp, ps, cs, p = _mk(tmp_path, "grow.db")
    proj = ps.create(ALICE, ProjectRecordInput(title="perf"))
    conv = cs.create(ALICE, ConversationRecordInput(title="c",
                                                     project_id=proj.project_id))
    cid = conv.conversation_id
    results = {}
    done = 0
    for n in (100, 1000, 10_000):
        start = time.perf_counter()
        for i in range(done, n):
            cs.append_user_message(
                ALICE, cid,
                ConversationMessageInput(content=f"synthetic message {i} " + "x" * 200))
        done = n
        elapsed = time.perf_counter() - start
        sizes = _db_sizes(p)
        results[n] = (elapsed, sizes)
        print(f"\n[M4B-K] {n} messages: append_time={elapsed:.2f}s "
              f"avg={elapsed / (n - results.get('prev', (0,))[0] if False else n) * 1000:.2f}ms "
              f"db={sizes['db']}B wal={sizes['-wal']}B shm={sizes['-shm']}B")
    elapsed10k = results[10_000][0] - results[1000][0]
    avg_ms = elapsed10k / 9000 * 1000
    print(f"[M4B-K] 10k cumulative={results[10_000][0]:.2f}s avg10k={avg_ms:.2f}ms")
    assert results[10_000][0] < MAX_SECONDS_10K_APPENDS
    assert avg_ms < MAX_AVG_APPEND_MS
    # growth roughly linear, not quadratic
    db10k = results[10_000][1]["db"]
    db1k = results[1000][1]["db"]
    assert db10k < db1k * 15 + 8 * 1024 * 1024
    assert cs.verify_counters()["ok"]


def test_history_latency_percentiles(tmp_path):
    cp, ps, cs, p = _mk(tmp_path, "hist.db")
    conv = cs.create(ALICE, ConversationRecordInput(title="c"))
    for i in range(2000):
        cs.append_user_message(ALICE, conv.conversation_id,
                               ConversationMessageInput(content=f"msg {i} " + "y" * 100))
    samples: list[float] = []
    after = 0
    pages = 0
    while True:
        t0 = time.perf_counter()
        page = cs.history(ALICE, conv.conversation_id, HistoryQuery(limit=50, after_seq=after))
        samples.append((time.perf_counter() - t0) * 1000)
        pages += 1
        if not page.has_more:
            break
        after = page.next_after_seq
    samples.sort()
    p50, p95, p99 = (_pct(samples, 0.50), _pct(samples, 0.95), _pct(samples, 0.99))
    print(f"\n[M4B-K] history pages={pages} p50={p50:.2f}ms p95={p95:.2f}ms p99={p99:.2f}ms")
    assert pages == 40  # 2000 msgs / 50 per page
    assert p99 < MAX_HISTORY_P99_MS


def test_concurrent_appends_bounded(tmp_path):
    cp, ps, cs, p = _mk(tmp_path, "conc.db")
    conv = cs.create(ALICE, ConversationRecordInput(title="c"))
    cid = conv.conversation_id
    seqs: list[int] = []
    lock = threading.Lock()

    def worker(k):
        for i in range(25):
            m = cs.append_user_message(ALICE, cid,
                                       ConversationMessageInput(content=f"t{k}-{i}"))
            with lock:
                seqs.append(m.seq)

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    elapsed = time.perf_counter() - t0
    print(f"\n[M4B-K] 8 threads x 25 appends: {elapsed:.2f}s, unique seqs={len(set(seqs))}")
    assert sorted(seqs) == list(range(1, 201))
    assert elapsed < MAX_CONCURRENT_200_MS
    assert cs.verify_counters()["ok"]


def test_peak_rss_and_repeated_query_growth(tmp_path):
    if resource is None:  # pragma: no cover - Windows
        pytest.skip("RSS measurement is POSIX-only")
    cp, ps, cs, p = _mk(tmp_path, "rss.db")
    conv = cs.create(ALICE, ConversationRecordInput(title="c"))
    for i in range(1000):
        cs.append_user_message(ALICE, conv.conversation_id,
                               ConversationMessageInput(content=f"m{i} " + "z" * 100))
    rss_after_load = _rss_mb()
    for _ in range(200):  # repeated queries must not grow memory
        cs.history(ALICE, conv.conversation_id, HistoryQuery(limit=50))
        ps.list(ALICE)
    rss_after_queries = _rss_mb()
    print(f"\n[M4B-K] RSS after load={rss_after_load:.1f}MB after 200 queries="
          f"{rss_after_queries:.1f}MB delta={rss_after_queries - rss_after_load:.1f}MB")
    assert rss_after_queries - rss_after_load < MAX_PEAK_RSS_DELTA_MB


def test_startup_impact_on_populated_db(tmp_path):
    cp, ps, cs, p = _mk(tmp_path, "startup.db")
    proj = ps.create(ALICE, ProjectRecordInput(title="p"))
    conv = cs.create(ALICE, ConversationRecordInput(title="c",
                                                     project_id=proj.project_id))
    for i in range(5000):
        cs.append_user_message(ALICE, conv.conversation_id,
                               ConversationMessageInput(content=f"m{i}"))
    cp._conn.close()
    t0 = time.perf_counter()
    cp2 = CheckpointStore(p)          # reopen: schema check on a v15 db
    ps2 = ProjectStore(store=cp2, enabled=True)
    cs2 = ConversationStore(store=cp2, enabled=True)
    elapsed = time.perf_counter() - t0
    sizes = _db_sizes(p)
    print(f"\n[M4B-K] reopen+stores on 5k-message db: {elapsed:.3f}s "
          f"db={sizes['db']}B wal={sizes['-wal']}B")
    assert elapsed < MAX_STARTUP_S
    assert ps2.stats()["projects"] == 1 and cs2.stats()["messages"] == 5000
    cp2._conn.close()


def test_migration_and_backup_duration(tmp_path):
    p = str(tmp_path / "v14big.db")
    cp = CheckpointStore(p)
    conn = cp._conn
    for t in ("projects", "project_members", "conversations",
              "conversation_messages", "project_audit", "conversation_audit"):
        conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.execute("UPDATE meta SET value='14' WHERE key='schema_version'")
    for i in range(1000):  # realistic user data: 1000 runs
        cp.create_run(run_id=f"run_{i}", owner="user:alice", task="t", agent="a",
                      model="fake")
    conn.commit()
    before = os.path.getsize(p)
    cp._conn.close()
    t0 = time.perf_counter()
    cp2 = CheckpointStore(p)  # verified backup + v14 -> v15 migration
    elapsed = time.perf_counter() - t0
    v = conn.execute  # noqa: F841
    conn2 = sqlite3.connect(p)
    version = conn2.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
    n_runs = conn2.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    conn2.close()
    bdir = p + ".backups"
    backups = os.listdir(bdir) if os.path.isdir(bdir) else []
    bsize = sum(os.path.getsize(os.path.join(bdir, b)) for b in backups)
    print(f"\n[M4B-K] migration 1000 runs: {elapsed:.3f}s version={version} "
          f"runs_preserved={n_runs} db {before}B backups={len(backups)} ({bsize}B)")
    assert elapsed < MAX_MIGRATION_S
    assert version == "16" and n_runs == 1000 and backups
    cp2._conn.close()
