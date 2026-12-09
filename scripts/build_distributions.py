"""Build unsigned source and wheel artifacts for one commit and calculate hashes."""

import argparse
import gzip
import hashlib
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def normalize_sdist(path: Path, epoch: int) -> None:
    """Canonicalize metadata of the sdist produced by the local build frontend."""
    output = path.with_suffix(".canonical")
    try:
        with (tarfile.open(path, "r:gz") as source, output.open("wb") as file,
              gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=epoch) as compressed,
              tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as target):
            for member in sorted(source.getmembers(), key=lambda item: item.name):
                member.mtime = epoch
                member.uid = member.gid = 0
                member.uname = member.gname = "root"
                member.pax_headers = {}
                member.mode = 0o755 if member.isdir() or member.mode & 0o111 else 0o644
                stream = source.extractfile(member) if member.isfile() else None
                if stream is None:
                    target.addfile(member)
                else:
                    with stream:
                        target.addfile(member, stream)
        output.replace(path)
    finally:
        output.unlink(missing_ok=True)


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
    [sdist] = output.glob("*.tar.gz")
    normalize_sdist(sdist, int(epoch))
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
