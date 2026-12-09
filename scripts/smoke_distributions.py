"""Install each built distribution in a clean venv and exercise its default CLI."""

import json
import os
import subprocess
import sys
import venv
from pathlib import Path
from tempfile import TemporaryDirectory


def smoke(artifact: Path) -> None:
    with TemporaryDirectory(prefix="geosgan-hive-install-") as tmp:
        root = Path(tmp)
        environment = root / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env = {key: value for key, value in os.environ.items()
               if key not in {"PYTHONPATH", "PYTHONHOME"} and not key.startswith("HIVE_")}
        env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        subprocess.run([python, "-m", "pip", "install", artifact], cwd=root,
                       env=env, check=True)
        empty = root / "empty"
        empty.mkdir()
        state = root / "state"
        env.update(XDG_STATE_HOME=str(state), LOCALAPPDATA=str(state), HOME=str(root))
        cli = [python, "-I", "-m", "geosgan_hive"]
        subprocess.run([*cli, "--offline-demo"], cwd=empty, env=env, check=True, timeout=30)
        result = subprocess.run(
            [*cli, "--capabilities", "--json"], cwd=empty, env=env,
            check=True, capture_output=True, text=True, timeout=30,
        )
        report = json.loads(result.stdout)
        if (report["model_providers"] != ["ollama"]
                or not report["zero_cost_mode"]["cloud_zero_cost_configured"]
                or list(empty.iterdir())):
            raise RuntimeError(f"Unexpected installed default behavior for {artifact.name}")


if __name__ == "__main__":
    dist = Path(sys.argv[1]).resolve()
    for pattern in ("*.whl", "*.tar.gz"):
        [artifact] = dist.glob(pattern)
        smoke(artifact)
