"""Bounded local execution profiles. Values are caps, independent of model hardware."""

from dataclasses import dataclass

from .agent_config import HiveConfig


@dataclass(frozen=True)
class ResourceProfile:
    runs: int
    pending_runs: int
    parallel_agents: int
    output_tokens: int
    task_chars: int


PROFILES = {
    "lightweight": ResourceProfile(1, 4, 1, 384, 8_000),
    "balanced": ResourceProfile(2, 8, 2, 768, 14_000),
    "performance": ResourceProfile(4, 16, 4, 1_536, 20_000),
}


def apply_profile(config: HiveConfig, profile: ResourceProfile, *, bundled: bool) -> None:
    cap = profile.parallel_agents
    if not bundled:
        cap = min(cap, config.collaboration.max_parallel_agents)
    config.collaboration.max_parallel_agents = cap
    for agent in (config.supervisor, *config.agents):
        current = agent.limits.max_tokens
        agent.limits.max_tokens = min(current, profile.output_tokens) if current else (
            profile.output_tokens
        )
