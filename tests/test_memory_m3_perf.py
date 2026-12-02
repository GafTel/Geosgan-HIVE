"""v0.10.0 M3-I: retrieval/retrieval-integrity benchmarks. Synthetic data only.

Measures: FTS retrieval p50/p95/p99 at 100/1k/10k records, fallback latency,
authorized-scope ranking overhead, repeated-query memory growth, concurrent
read/write, index rebuild cost, deadline behavior, db+wal+shm sizes, and the
M2 10k-insert latency (quota counters are now O(1) via meta). Generous bounds.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import UTC, datetime

from geosgan_hive.checkpoints import CheckpointStore
from geosgan_hive.memory import (
    MemoryActorContext,
    MemoryType,
    Principal,
    RetrievalLimits,
    search,
)
from geosgan_hive.memory.store import MemoryStore

NOW = datetime(2026, 6, 6, tzinfo=UTC)
ALICE = MemoryActorContext.for_principal(Principal(kind="user", name="alice"))
OP = MemoryActorContext.for_principal(Principal(kind="operator", name="root"))

try:  # POSIX only
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None

_IS_WIN = os.name == "nt"
# Windows CI fsyncs are much slower; bounds stay generous there
MAX_S_10K_INSERT = 600.0 if _IS_WIN else 90.0  # was 76.7s with O(n) quota scans
MAX_S_SEARCH_10K = 10.0
MAX_S_REBUILD_10K = 300.0 if _IS_WIN else 60.0
MAX_REPEAT_RSS_DELTA_MB = 64.0


def _rss_mb() -> float:
    if resource is None:  # pragma: no cover - Windows
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[k]


def _populate(ms, n: int) -> None:
    for i in range(n):
        ms.create(ALICE, {"memory_type": MemoryType.SEMANTIC,
                          "content": f"synthetic record {i} about topic{i % 50} "
                                     + "lorem ipsum dolor " * 8})


def test_insert_latency_after_o1_quota_fix(tmp_path):
    p = str(tmp_path / "q.db")
    cp = CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
    t0 = time.perf_counter()
    _populate(ms, 10_000)
    elapsed = time.perf_counter() - t0
    st = ms.stats()
    print(f"\n[M3-I] 10k inserts (O(1) quota counters): {elapsed:.2f}s "
          f"avg={elapsed / 10000 * 1000:.2f}ms db={st['db_bytes']}B wal={st['wal_bytes']}B "
          f"shm={st['shm_bytes']}B total={st['total_bytes']}B")
    assert elapsed < MAX_S_10K_INSERT


def test_retrieval_latency_percentiles(tmp_path):
    p = str(tmp_path / "r.db")
    cp = CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
    done = 0
    for n in (100, 1000, 10_000):
        _populate(ms, n - done)
        done = n
        lat: list[float] = []
        for k in range(30):
            t0 = time.perf_counter()
            r = search(ms, ALICE, {"text": f"topic{k % 50} lorem"}, limits=RetrievalLimits())
            lat.append((time.perf_counter() - t0) * 1000)
            assert r.diagnostics.result_count > 0
        print(f"\n[M3-I] {n} records: p50={_pct(lat, 50):.2f}ms p95={_pct(lat, 95):.2f}ms "
              f"p99={_pct(lat, 99):.2f}ms (30 queries)")
        if n == 10_000:
            assert _pct(lat, 99) < MAX_S_SEARCH_10K * 1000


def test_fallback_latency_vs_fts(tmp_path):
    p = str(tmp_path / "f.db")
    cp = CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
    _populate(ms, 1000)
    lat_fts = []
    for k in range(20):
        t0 = time.perf_counter()
        search(ms, ALICE, {"text": f"topic{k % 50}"})
        lat_fts.append((time.perf_counter() - t0) * 1000)
    ms_nf = MemoryStore(store=CheckpointStore(str(tmp_path / "nf.db")), enabled=True,
                        clock=lambda: NOW, require_fts=False)
    _populate(ms_nf, 1000)
    lat_fb = []
    for k in range(20):
        t0 = time.perf_counter()
        r = search(ms_nf, ALICE, {"text": f"topic{k % 50}"})
        lat_fb.append((time.perf_counter() - t0) * 1000)
        assert r.diagnostics.fallback_used
    print(f"\n[M3-I] 1k records fallback: p50={_pct(lat_fb, 50):.2f}ms vs "
          f"fts p50={_pct(lat_fts, 50):.2f}ms (NOT claimed equivalent)")
    assert _pct(lat_fb, 95) < 2000  # bounded, not unbounded scan


def test_ranking_overhead_and_repeated_query_growth(tmp_path):
    p = str(tmp_path / "g.db")
    cp = CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
    _populate(ms, 1000)
    rss0 = _rss_mb()
    lat = []
    for k in range(200):  # repeated queries: no cache growth allowed
        t0 = time.perf_counter()
        search(ms, ALICE, {"text": f"topic{k % 50} record"})
        lat.append((time.perf_counter() - t0) * 1000)
    rss1 = _rss_mb()
    print(f"\n[M3-I] 200 repeated queries on 1k records: p50={_pct(lat, 50):.3f}ms "
          f"p95={_pct(lat, 95):.3f}ms RSS delta={rss1 - rss0:.1f}MB")
    if resource is not None:  # RSS is POSIX-only
        assert rss1 - rss0 < MAX_REPEAT_RSS_DELTA_MB


def test_concurrent_reads_and_writes(tmp_path):
    p = str(tmp_path / "c.db")
    cp = CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
    _populate(ms, 500)
    stop = False
    errors: list[str] = []

    def writer():
        i = 0
        while not stop:
            try:
                ms.create(ALICE, {"memory_type": MemoryType.EPISODIC,
                                  "content": f"live write {i}"})
            except Exception as e:  # noqa: BLE001
                errors.append(f"w:{e}")
            i += 1

    def reader():
        while not stop:
            try:
                r = search(ms, ALICE, {"text": "record OR live"})
                assert r.diagnostics.result_count >= 0
            except Exception as e:  # noqa: BLE001
                errors.append(f"r:{e}")

    ts = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(3)]
    for t in ts:
        t.start()
    time.sleep(1.5)
    stop = True
    for t in ts:
        t.join(timeout=30)
    print(f"\n[M3-I] concurrent 1 writer + 3 readers on 500+ records: errors={errors[:2]}")
    assert not errors


def test_rebuild_cost_and_sizes(tmp_path):
    p = str(tmp_path / "b.db")
    cp = CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
    _populate(ms, 10_000)
    cp._conn.execute("DELETE FROM memories_fts")
    cp._conn.commit()
    t0 = time.perf_counter()
    n = ms.rebuild_index(OP, batch=1000)
    elapsed = time.perf_counter() - t0
    st = ms.stats()
    print(f"\n[M3-I] rebuild {n} index rows: {elapsed:.2f}s; db={st['db_bytes']}B "
          f"wal={st['wal_bytes']}B shm={st['shm_bytes']}B total={st['total_bytes']}B "
          f"consistent={ms.index_consistency()['consistent']}")
    assert n == 10_000
    assert elapsed < MAX_S_REBUILD_10K
    assert ms.index_consistency()["consistent"] == 1


def test_deadline_bounds_query_work(tmp_path):
    p = str(tmp_path / "d.db")
    cp = CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW)
    _populate(ms, 5000)
    r = search(ms, ALICE, {"text": "topic"},
               limits=RetrievalLimits(deadline_seconds=30))
    assert r.diagnostics.deadline_hit is False
    print(f"\n[M3-I] 5k-record query ok in {r.diagnostics.elapsed_ms:.2f}ms, "
          f"candidates={r.diagnostics.candidate_count}, "
          f"authorized_matches={r.diagnostics.authorized_match_count}")
