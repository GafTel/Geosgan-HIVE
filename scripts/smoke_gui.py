"""Run the browser smoke against a local API with scripted model responses."""

import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from geosgan_hive.app import create_app
from geosgan_hive.app.security import token_digest
from geosgan_hive.gateway import ModelGateway
from geosgan_hive.llm import FakeLLM

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path.insert(0, str(ROOT / "tests"))
    from test_app_api import (
        CL_TOK,
        OP_TOK,
        configure_local_model_choices,
        make_runtime,
        seed_recoverable_run,
    )

    with (tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch,
          socket.socket() as sock):
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"
        rt = make_runtime(Path(tmp), patch, with_llm=True, server_over={
            "port": port, "gui_enabled": True, "memory_enabled": True,
            "sensitive_notes_enabled": True,
            "allowed_origins": (origin,), "resource_profile": "lightweight",
        })
        configure_local_model_choices(rt)
        rt.run_gateway_factory = lambda: ModelGateway(tracker=rt.tracker, environ={})
        rt.store.create_run(run_id="smoke-waiting", owner="fixture", task="Offline suspended run",
                            agent="supervisor", model="ollama/llama3.2")
        rt.store.set_run_owner("smoke-waiting", token_digest(CL_TOK))
        rt.store.mark_waiting(
            "smoke-waiting", owner="fixture", error="Synthetic provider wait",
            counters_json="{}", steps_json="[]", route_json="[]", transcript_json=None,
            step_count=0, next_attempt_at="2099-01-01T00:00:00+00:00",
            deadline_at="2099-01-02T00:00:00+00:00",
        )
        seed_recoverable_run(rt, "smoke-eligible")
        pause_released = threading.Event()
        factory = rt.llm_factory
        request_pause = rt.request_pause

        def scripted_pause_factory(agent):
            if agent != "supervisor":
                return factory(agent)
            default = factory(agent)

            def respond(messages):
                if (any(message.content == "Offline manual pause" for message in messages)
                        and len(messages) == 2):
                    if not pause_released.wait(10):
                        raise RuntimeError("The browser did not request the fixture pause")
                    return '{"next":"unknown"}'
                return default.complete(messages)

            return FakeLLM(handler=respond)

        def release_after_request(run_id, *, generation):
            accepted = request_pause(run_id, generation=generation)
            if accepted:
                pause_released.set()
            return accepted

        rt.llm_factory = scripted_pause_factory
        rt.request_pause = release_after_request
        server = uvicorn.Server(uvicorn.Config(
            create_app(rt), host="127.0.0.1", port=port, log_level="warning",
            proxy_headers=False,
        ))
        worker = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
        started = time.monotonic()
        worker.start()
        try:
            while not server.started and time.monotonic() - started < 5:
                time.sleep(.025)
            if not server.started:
                raise RuntimeError("The loopback fixture failed to start")
            print(f"Loopback server start: {time.monotonic() - started:.3f} s", flush=True)
            idle_start = rt.resource_snapshot()
            time.sleep(2)
            idle_end = rt.resource_snapshot()
            cpu_delta = idle_end["application_cpu_seconds"] - idle_start["application_cpu_seconds"]
            print(f"Idle over 2 s: {cpu_delta:.3f} CPU s; "
                  f"{idle_end['application_rss_bytes']} resident bytes; "
                  f"{idle_end['storage_bytes']} database and sidecar bytes.", flush=True)
            subprocess.run(
                ["node", str(ROOT / "scripts" / "smoke_gui.mjs")], cwd=ROOT, timeout=40,
                env={**os.environ, "HIVE_GUI_URL": origin, "HIVE_GUI_CLIENT_TOKEN": CL_TOK,
                     "HIVE_GUI_OPERATOR_TOKEN": OP_TOK},
                check=True,
            )
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            rt.store.close()


if __name__ == "__main__":
    main()
