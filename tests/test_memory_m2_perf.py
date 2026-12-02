"""v0.10.0 M2-I: resource benchmarks for the durable memory store.

Synthetic data only, no network, no model calls. Assertions use GENEROUS
bounds (anti-flaky); the printed measurements are the deliverable numbers.
Environment: CPython 3.12, Linux, SQLite stdlib build (FTS5 present unless
noted), WAL mode, tmpfs/disk per CI runner.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import UTC, datetime

import pytest

from geosgan_hive.checkpoints import CheckpointStore

try:  # POSIX only; Windows skips the RSS assertions
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None
from geosgan_hive.memory import MemoryActorContext, Principal
from geosgan_hive.memory.store import MemoryLimits, MemoryStore

NOW = datetime(2026, 3, 3, tzinfo=UTC)
ALICE = MemoryActorContext.for_principal(Principal(kind="user", name="alice"))
OP = MemoryActorContext.for_principal(Principal(kind="operator", name="root"))

#: generous ceilings — these guard against pathological regressions, not perf.
#: Windows CI fsyncs are much slower, so bounds are wider there.
_IS_WIN = os.name == "nt"
MAX_SECONDS_10K_INSERTS = 600.0 if _IS_WIN else 120.0
MAX_SECONDS_10K_UPDATES = 600.0 if _IS_WIN else 120.0
MAX_SECONDS_SWEEP_10K = 300.0 if _IS_WIN else 60.0
MAX_PEAK_RSS_DELTA_MB = 256.0
MAX_AVG_INSERT_MS = 50.0 if not _IS_WIN else 200.0
MAX_FTS_OVERHEAD_FACTOR = 5.0


def _rss_mb() -> float:
    if resource is None:  # pragma: no cover - Windows
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cpu_seconds() -> float:
    t = os.times()
    return t.user + t.system


def _mk(tmp_path, name="perf.db", **kw) -> tuple[CheckpointStore, MemoryStore, str]:
    p = str(tmp_path / name)
    cp = CheckpointStore(p)
    ms = MemoryStore(store=cp, enabled=True, clock=lambda: NOW, **kw)
    return cp, ms, p


def test_migration_size_overhead(tmp_path):
    p = str(tmp_path / "mig.db")
    cp = CheckpointStore(p)
    cp._conn.execute("INSERT INTO meta (key, value) VALUES ('k', 'v')")
    cp._conn.commit()
    before = os.path.getsize(p)
    cp._conn.execute("UPDATE meta SET value='13' WHERE key='schema_version'")
    for t in ("memories", "memory_revisions", "memory_audit", "memories_fts"):
        cp._conn.execute(f"DROP TABLE IF EXISTS {t}")
    cp._conn.commit()
    cp._conn.close()
    before = os.path.getsize(p)
    CheckpointStore(p)  # migrate 13 -> 14
    after = os.path.getsize(p)
    print(f"\n[M2-I] migration db size: {before} -> {after} bytes "
          f"(delta {after - before})")
    assert after >= before
    assert after < before + 2 * 1024 * 1024  # additive tables only, bounded


def test_growth_100_1000_10000(tmp_path):
    cp, ms, p = _mk(tmp_path, "grow.db")
    sizes = {}
    done = 0
    for n in (100, 1000, 10_000):
        start = time.perf_counter()
        for i in range(done, n):
            ms.create(ALICE, {"memory_type": "semantic",
                                "content": f"synthetic record {i} " + "x" * 200})
        done = n
        elapsed = time.perf_counter() - start
        st = ms.stats()
        sizes[n] = (st["db_bytes"], st["content_bytes"], elapsed)
        print(f"\n[M2-I] {n} records: db={st['db_bytes']}B content={st['content_bytes']}B "
              f"insert_time={elapsed:.2f}s avg={elapsed / n * 1000:.2f}ms")
    assert sizes[10_000][2] < MAX_SECONDS_10K_INSERTS
    avg_ms = sizes[10_000][2] / 10_000 * 1000
    assert avg_ms < MAX_AVG_INSERT_MS
    # growth is roughly linear, not quadratic
    assert sizes[10_000][0] < sizes[1000][0] * 15 + 8 * 1024 * 1024


def test_update_latency_and_revision_cap(tmp_path):
    limits = MemoryLimits(max_revisions_per_memory=5)
    cp, ms, _ = _mk(tmp_path, "upd.db", limits=limits)
    rec = ms.create(ALICE, {"memory_type": "semantic", "content": "v0"})
    start = time.perf_counter()
    n = 1000
    for i in range(1, n + 1):
        rec = ms.update(ALICE, rec.memory_id,
                        {"memory_type": "semantic", "content": f"v{i}"},
                        expected_revision=i)
    elapsed = time.perf_counter() - start
    print(f"\n[M2-I] {n} updates: {elapsed:.2f}s avg={elapsed / n * 1000:.2f}ms "
          f"final_rev={rec.revision}")
    assert elapsed < MAX_SECONDS_10K_UPDATES
    assert ms.stats()["revisions"] <= 5  # capped


def test_fts_index_maintenance_cost(tmp_path):
    cp, ms, _ = _mk(tmp_path, "fts.db")
    assert ms.fts_enabled
    cp2, ms2, _ = _mk(tmp_path, "nofts.db", require_fts=False)
    assert not ms2.fts_enabled
    n = 1000
    t0 = time.perf_counter()
    for i in range(n):
        ms.create(ALICE, {"memory_type": "semantic", "content": f"fts record {i} " + "y" * 100})
    t_fts = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(n):
        ms2.create(ALICE, {"memory_type": "semantic", "content": f"fts record {i} " + "y" * 100})
    t_nofts = time.perf_counter() - t0
    print(f"\n[M2-I] {n} inserts with FTS={t_fts:.2f}s without={t_nofts:.2f}s "
          f"overhead={t_fts / max(t_nofts, 1e-9):.2f}x")
    assert t_fts < MAX_FTS_OVERHEAD_FACTOR * max(t_nofts, 1e-9) + 30.0
    assert ms.index_consistency()["consistent"] == 1


def test_peak_and_idle_rss(tmp_path):
    if resource is None:  # pragma: no cover - Windows
        pytest.skip("resource module unavailable on this platform")
    cp, ms, _ = _mk(tmp_path, "rss.db")
    rss_before = _rss_mb()
    for i in range(5000):
        ms.create(ALICE, {"memory_type": "episodic", "content": f"r{i} " + "z" * 300})
    peak = _rss_mb()
    cpu0 = _cpu_seconds()  # idle window starts AFTER the insert burst
    wall0 = time.perf_counter()
    time.sleep(2.0)  # idle window: no background workers may spin
    idle_cpu = _cpu_seconds() - cpu0
    idle_wall = time.perf_counter() - wall0
    rss_after_idle = _rss_mb()
    print(f"\n[M2-I] RSS before={rss_before:.1f}MB peak={peak:.1f}MB "
          f"delta={peak - rss_before:.1f}MB idle_cpu={idle_cpu:.3f}s over {idle_wall:.1f}s "
          f"rss_after_idle={rss_after_idle:.1f}MB")
    assert peak - rss_before < MAX_PEAK_RSS_DELTA_MB
    assert idle_cpu < 2.0  # idle store does no busy work


def test_concurrent_writers_bounded(tmp_path):
    cp, ms, p = _mk(tmp_path, "conc.db")
    n_threads, per_thread = 4, 25
    errors: list[str] = []

    def worker(k):
        m = MemoryStore(p, enabled=True, clock=lambda: NOW)  # independent connection
        try:
            for i in range(per_thread):
                m.create(ALICE, {"memory_type": "semantic",
                                   "content": f"t{k}-{i}"})
        except Exception as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")
        finally:
            m.close()

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(n_threads)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    elapsed = time.perf_counter() - t0
    total = n_threads * per_thread
    got = ms.stats()["by_state"].get("active", 0)
    print(f"\n[M2-I] concurrent: {total} writes from {n_threads} connections in "
          f"{elapsed:.2f}s, stored={got}, errors={errors[:3]}")
    assert not errors
    assert got == total


def test_sweep_cost_bounded(tmp_path):
    cp, ms, _ = _mk(tmp_path, "sweep.db", limits=MemoryLimits(sweep_batch=500))
    n = 2000
    for i in range(n):
        ms.create(ALICE, {"memory_type": "episodic", "content": f"e{i}",
                            "retention": "expiring", "expires_in_seconds": 1})
    # trusted clock moves past expiry (new store, same file)
    later = datetime(2026, 3, 4, tzinfo=UTC)
    cp2 = CheckpointStore(str(tmp_path / "sweep.db"))
    ms3 = MemoryStore(store=cp2, enabled=True, clock=lambda: later,
                      limits=MemoryLimits(sweep_batch=500))
    t0 = time.perf_counter()
    swept = 0
    while True:
        k = ms3.sweep_expired(OP)
        swept += k
        if k == 0:
            break
    elapsed = time.perf_counter() - t0
    print(f"\n[M2-I] sweep: {swept} expired records in {elapsed:.2f}s")
    assert swept == n
    assert elapsed < MAX_SECONDS_SWEEP_10K
