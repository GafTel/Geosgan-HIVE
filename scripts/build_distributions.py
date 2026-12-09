"""Build unsigned source and wheel artifacts for one commit and calculate hashes."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wheelhouse", action="store_true",
                        help="Also resolve binary dependencies for the host Python and platform")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("output must be an empty directory")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    clean_check = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip()
    if clean_check:
        parser.error("build from a clean Git checkout")
    epoch = subprocess.check_output(
        ["git", "show", "-s", "--format=%ct", "HEAD"], cwd=ROOT, text=True,
    ).strip()
    subprocess.run(
        [sys.executable, "-m", "build", "--outdir", output], cwd=ROOT,
        env={**os.environ, "SOURCE_DATE_EPOCH": epoch}, check=True,
    )
    if args.wheelhouse:
        requirements = output / "requirements-api.txt"
        subprocess.run(["uv", "export", "--locked", "--extra", "api", "--no-emit-project",
                        "--format", "requirements-txt", "--output-file", requirements],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(
            [sys.executable, "-m", "pip", "download", "--require-hashes", "--only-binary=:all:",
             "--dest", output / "wheelhouse", "--requirement", requirements],
            cwd=ROOT, check=True,
        )
    (output / "SOURCE-COMMIT").write_text(commit + "\n", encoding="ascii")
    manifest = []
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        manifest.append(f"{digest}  {path.relative_to(output).as_posix()}")
    (output / "SHA256SUMS").write_text("\n".join(manifest) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
