import threading

import pytest
from test_app_api import CL_TOK, make_runtime


def test_rejected_runs_do_not_grow_the_runtime_registry(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch, server_over={
        "max_concurrent_runs": 1, "max_pending_runs": 1,
    })
    release = threading.Event()
    started = threading.Event()

    def hold(*_):
        started.set()
        release.wait(5)

    monkeypatch.setattr(rt, "_execute_run", hold)
    auth = rt.authenticator.authenticate(f"Bearer {CL_TOK}")
    try:
        rt.submit_run(run_id="accepted", task="fixture", agent=None, auth=auth)
        assert started.wait(5)
        rt.submit_run(run_id="accepted", task="fixture", agent=None, auth=auth)
        for index in range(10):
            with pytest.raises(RuntimeError, match="queue full"):
                rt.submit_run(run_id=f"busy-{index}", task="fixture", agent=None, auth=auth)
        assert list(rt._active) == ["accepted"]
        assert list(rt._cancel_events) == ["accepted"]
    finally:
        release.set()
        rt.shutdown()
        rt.store.close()


def test_stale_worker_cannot_mark_cancelled_or_reassigned_run_failed(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, monkeypatch)
    store = rt.store
    try:
        cp = store.create_run(run_id="fixture", owner="first", task="fixture",
                              agent="supervisor", model="ollama/llama3.2")
        store.fail_running_worker("fixture", owner="other", lease_generation=cp.lease_generation,
                                  error="test")
        assert store.get("fixture").state == "running"
        store.cancel("fixture")
        store.fail_running_worker("fixture", owner="first", lease_generation=cp.lease_generation,
                                  error="test")
        assert store.get("fixture").state == "cancelled"
        live = store.create_run(run_id="current", owner="first", task="fixture",
                                agent="supervisor", model="ollama/llama3.2")
        store.fail_running_worker("current", owner="first", lease_generation=live.lease_generation,
                                  error="test")
        failed = store.get("current")
        assert failed.state == "failed"
        assert failed.lease_owner is None
    finally:
        rt.shutdown()
        store.close()
