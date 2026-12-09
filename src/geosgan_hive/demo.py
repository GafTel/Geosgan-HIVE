"""Scripted collaboration scenario for installed, network-free smoke tests."""

from tempfile import TemporaryDirectory

from .config import load_default_config
from .factory import build_team
from .usage import UsageTracker


class _ScriptedGateway:
    def bind(self, model, *, agent=None, **kwargs):
        return _ScriptedClient(agent)


class _ScriptedClient:
    def __init__(self, agent):
        self.agent = agent

    def complete(self, messages, *, temperature=0.2, run_id=None):
        if self.agent == "researcher":
            return "Scripted specialist finding: the workspace is ready."
        if any(message.agent == "researcher" for message in messages):
            return '{"next":"FINISH","answer":"Scripted specialist response received."}'
        return '{"next":"researcher","reason":"demonstrate a specialist handoff"}'


def run_offline_demo() -> int:
    config = load_default_config().model_copy(update={"cloud": None, "checkpoint": None})
    assert config.tools is not None
    with TemporaryDirectory(prefix="geosgan-hive-demo-") as directory:
        config.tools.workspace_root = directory
        supervisor, _ = build_team(config, _ScriptedGateway(), UsageTracker())
        result = supervisor.run("Demonstrate the local supervisor and specialist workflow.")
    print("Offline demonstration (scripted responses)")
    print("Route:", " -> ".join(result.route))
    print(result.final_answer)
    return int(result.failed or result.suspended or result.route != ["researcher"])
