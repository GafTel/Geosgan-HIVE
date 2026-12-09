from __future__ import annotations

import os
import sys
from functools import lru_cache
from importlib.resources import as_file, files
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from .agent_config import HiveConfig


class Settings(BaseSettings):
    """Global settings read from environment variables with prefix HIVE_ (or a .env file).

    Per-agent model/permissions/limits live in the YAML config (see agent_config),
    not here. Provider API keys are read from their own env vars at call time.
    """

    model_config = SettingsConfigDict(
        env_prefix="HIVE_", env_file=".env", env_file_encoding="utf-8", extra="ignore",
        populate_by_name=True,
    )

    config_path: Path | None = Field(
        default=None, validation_alias=AliasChoices("HIVE_CONFIG", "HIVE_CONFIG_PATH")
    )
    usage_log: Path | None = None
    default_timeout_seconds: float = 60.0
    retry_max_attempts: int = 3
    retry_base_delay_seconds: float = 1.0
    retry_max_delay_seconds: float = 30.0


@lru_cache
def load_settings() -> Settings:
    return Settings()



def load_default_config() -> HiveConfig:
    from .agent_config import load_hive_config

    resource = files("geosgan_hive").joinpath("default-team.yaml")
    with as_file(resource) as path:
        return load_hive_config(path, environ={})


def default_state_dir() -> Path:
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA")
        return (Path(root) if root else Path.home() / "AppData" / "Local") / "GEOSGAN HIVE"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "GEOSGAN HIVE"
    root = os.environ.get("XDG_STATE_HOME")
    path = Path(root) if root else Path.home() / ".local" / "state"
    if not path.is_absolute():
        path = Path.home() / ".local" / "state"
    return path / "geosgan-hive"
