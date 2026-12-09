import json
from pathlib import Path
from types import SimpleNamespace

import litellm

from geosgan_hive.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_CONFIG = REPO_ROOT / "config" / "agents.local.yaml"


def fake_finish_response(**kwargs):
    content = json.dumps({"next": "FINISH", "answer": "done by the team"})
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        model=kwargs.get("model", "ollama/llama3.2"),
    )


def test_cli_runs_offline_with_local_config_and_writes_usage_log(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(litellm, "completion", fake_finish_response)

    def no_cost(completion_response):
        raise ValueError("local model has no known cost")

    monkeypatch.setattr(litellm, "completion_cost", no_cost)
    log = tmp_path / "usage.jsonl"
    rc = main(["do something", "--agents-config", str(LOCAL_CONFIG), "--usage-log", str(log)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Route:" in out
    assert "Final answer:" in out and "done by the team" in out
    assert "Usage summary:" in out
    assert "cost_usd=unknown" in out  # unknown costs shown as unknown, never 0
    assert log.exists()
    lines = log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1  # only the supervisor call happened
    record = json.loads(lines[0])
    assert record["agent"] == "supervisor"
    assert record["provider"] == "ollama"
    assert record["cost_usd"] is None
    assert record["total_tokens"] == 5


def test_cli_missing_config_returns_2_with_error(tmp_path, capsys):
    rc = main(["x", "--agents-config", str(tmp_path / "nope.yaml")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Configuration error" in err


def test_cli_routes_through_agents_with_per_agent_models(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs["model"])
        if "Available agents" in kwargs["messages"][0]["content"]:
            delegations = sum(1 for m in kwargs["messages"] if m["content"] == "researcher output")
            if delegations == 0:
                content = json.dumps({"next": "researcher", "reason": "research first"})
            else:
                content = json.dumps({"next": "FINISH", "answer": "routed answer"})
        else:
            content = "researcher output"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            model=kwargs["model"],
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "completion_cost", lambda completion_response: 0.0001)
    rc = main(["task", "--agents-config", str(LOCAL_CONFIG)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Route: researcher" in out
    assert "routed answer" in out
    # supervisor and researcher both ran on their own (here: same local) model
    assert calls == ["ollama/llama3.2", "ollama/llama3.2", "ollama/llama3.2"]
    assert "cost_usd=$0.000300" in out


def test_cli_async_flag_runs_arun_offline(monkeypatch, capsys):
    async def fake_acompletion(**kwargs):
        content = json.dumps({"next": "FINISH", "answer": "async done"})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1, total_tokens=3),
            model=kwargs.get("model", "ollama/llama3.2"),
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    def no_cost(completion_response):
        raise ValueError("local model has no known cost")

    monkeypatch.setattr(litellm, "completion_cost", no_cost)
    rc = main(["task", "--agents-config", str(LOCAL_CONFIG), "--async"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "async done" in out
    assert "Usage summary:" in out


def test_bundled_team_ignores_ambient_model_overrides(tmp_path, monkeypatch, capsys, no_network):
    import json

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("geosgan_hive.cli.default_state_dir", lambda: tmp_path / "state")
    monkeypatch.setenv("HIVE_SUPERVISOR_MODEL", "openai/gpt-4o")
    monkeypatch.setenv("HIVE_AGENT_DEVELOPER_MODEL", "mistral/mistral-large-latest")
    monkeypatch.setenv("OLLAMA_API_BASE", "https://example.invalid")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.delenv("HIVE_CONFIG", raising=False)
    monkeypatch.delenv("HIVE_CONFIG_PATH", raising=False)

    assert main(["--capabilities", "--json", "--checkpoint", str(tmp_path / "run.db")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["supervisor"]["model"] == "ollama/llama3.2"
    assert {agent["model"] for agent in report["agents"]} == {"ollama/llama3.2"}
    assert report["zero_cost_mode"]["cloud_zero_cost_configured"]


def test_installed_offline_demo(tmp_path, monkeypatch, capsys, no_network):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HIVE_CONFIG", str(tmp_path / "absent.yaml"))
    assert main(["--offline-demo"]) == 0
    assert "Route: researcher" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_explicit_config_environment_alias(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HIVE_CONFIG", str(tmp_path / "missing.yaml"))
    assert main(["task"]) == 2
    assert "missing.yaml" in capsys.readouterr().err


def test_implicit_default_ignores_dotenv_config_path(tmp_path, monkeypatch, capsys, no_network):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HIVE_CONFIG", raising=False)
    monkeypatch.delenv("HIVE_CONFIG_PATH", raising=False)
    monkeypatch.setattr("geosgan_hive.cli.default_state_dir", lambda: tmp_path / "state")
    (tmp_path / ".env").write_text("HIVE_CONFIG=missing.yaml\n", encoding="utf-8")
    assert main(["--capabilities", "--json"]) == 0
    assert "ollama/llama3.2" in capsys.readouterr().out
