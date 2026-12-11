"""Measure an installed Ollama model inside a loopback-only Fedora session."""

import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect from Ollama")


def resources(pid):
    status = Path(f"/proc/{pid}/status").read_text()
    return {
        label: int(re.search(rf"^{field}:\s+(\d+)", status, re.MULTILINE)[1])
        for label, field in (("rss_kib", "VmRSS"), ("peak_rss_kib", "VmHWM"))
    }


def validate(args, report):
    if set(os.listdir("/sys/class/net")) != {"lo"}:
        raise ValueError("Run all test processes in a loopback-only network namespace")
    namespace = os.readlink("/proc/self/ns/net")
    for pid in (args.hive_pid, args.ollama_pid):
        if pid <= 0 or os.readlink(f"/proc/{pid}/ns/net") != namespace:
            raise ValueError("Both servers must run in the test network namespace")
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        query = Request(
            "http://127.0.0.1:11434" + path,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with opener.open(query, timeout=args.timeout) as response:
            return json.load(response)

    report["ollama_version"] = request("/api/version")["version"]
    models = request("/api/tags")["models"]
    selected = next((model for model in models if model["name"] == args.model), None)
    if selected is None or selected.get("remote_host") or selected.get("remote_model"):
        raise ValueError("Choose an exact, locally installed model tag")
    report["model_details"] = selected.get("details", {})
    report["model_bytes"] = selected.get("size")
    for run in ("first", "repeat"):
        started = time.monotonic()
        result = request(
            "/api/generate",
            {
                "model": args.model,
                "prompt": "Name one primary color in one word.",
                "stream": False,
                "options": {"num_predict": 16, "num_ctx": 1024, "num_gpu": 0},
            },
        )
        if result.get("done") is not True or not result.get("response", "").strip():
            raise ValueError("Ollama did not complete a nonempty response")
        loaded = next(
            (model for model in request("/api/ps")["models"] if model["name"] == args.model),
            None,
        )
        if loaded is None or loaded.get("size_vram") != 0:
            raise ValueError("CPU-only execution could not be verified")
        report["runs"][run] = {
            "elapsed_seconds": time.monotonic() - started,
            "load_ns": result.get("load_duration"),
            "generation_ns": result.get("eval_duration"),
            "generated_tokens": result.get("eval_count"),
            "ollama_server": resources(args.ollama_pid),
            "hive": resources(args.hive_pid),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exact locally installed tag")
    parser.add_argument("--ollama-pid", type=int, required=True)
    parser.add_argument("--hive-pid", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "schema_version": 1,
        "scope": "direct_ollama_cpu_probe",
        "model": args.model,
        "machine": platform.machine(),
        "logical_cpus_available": len(os.sched_getaffinity(0)),
        "host_memory_kib": int(Path("/proc/meminfo").read_text().split()[1]),
        "runs": {},
        "hive_workflows": "not_executed_by_probe",
    }
    try:
        validate(args, report)
    except (OSError, ValueError, KeyError) as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        print(str(error), file=sys.stderr)
    else:
        report["status"] = "passed"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
