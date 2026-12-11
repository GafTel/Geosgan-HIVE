#!/usr/bin/env bash
# Instalación de usuario y arranque local del candidato.
set -euo pipefail
umask 077
kit=$(cd -- "$(dirname -- "$0")" && pwd)
app="$kit/.hive-local"
python="$app/venv/bin/python"
export LC_ALL=C

fallar() { printf '%s\n' "$*" >&2; exit 1; }
equipo() {
    uname -sm
    awk '/^(MemTotal|MemAvailable):/ {print}' /proc/meminfo
    df -h "$kit"
    command -v python3.12 || fallar 'Instala Python 3.12 en Fedora antes de continuar.'
    [[ $(uname -m) == x86_64 ]] || fallar 'Este kit se calificó en Fedora x86_64.'
    command -v ollama || printf '%s\n' 'Ollama no está instalado. Puedes instalar HIVE y ejecutar la demostración.'
}
demostracion() {
    (
        cd "$app"
        env -i PATH="$PATH" HOME="$app" XDG_STATE_HOME="$app/state" \
            LITELLM_LOCAL_MODEL_COST_MAP=True "$python" -I -m geosgan_hive --offline-demo
    )
}
case "${1:-equipo}" in
    equipo) equipo ;;
    instalar)
        equipo
        cd "$kit"
        sha256sum --strict -c SHA256SUMS
        [[ ! -e $app ]] || fallar 'Ya existe .hive-local. Usa demo o iniciar.'
        mkdir "$app"
        env -u PYTHONPATH -u PYTHONHOME python3.12 -m venv "$app/venv"
        env -i PATH="$PATH" HOME="$app" "$python" -m pip --isolated install \
            --index-url https://pypi.org/simple --require-hashes --only-binary=:all: \
            -r "$kit/requirements-api.txt"
        "$python" -I -m pip --isolated install --no-index --no-deps \
            "$kit/geosgan_hive-1.0.0rc1-py3-none-any.whl"
        "$python" -I -m pip check
        demostracion
        ;;
    demo) demostracion ;;
    iniciar)
        [[ -x $python ]] || fallar 'Ejecuta instalar primero.'
        cd "$app"
        modelo=${2:-llama3.2}
        [[ $modelo =~ ^llama3[.]2(:[A-Za-z0-9._-]+)?$ ]] || fallar 'Indica una etiqueta local de llama3.2.'
        "$python" -I - "$modelo" <<'PYTHON'
import secrets
import sys
from importlib.resources import files
from pathlib import Path

token_file = Path("tokens")
if not token_file.exists():
    with token_file.open("x") as stream:
        for _ in range(2):
            print(secrets.token_urlsafe(32), file=stream)
config = files("geosgan_hive").joinpath("default-team.yaml").read_text()
config = config.replace("persist_mode: metadata_only", "persist_mode: resumable")
Path("team.yaml").write_text(config.replace("ollama/llama3.2", f"ollama/{sys.argv[1]}"))
PYTHON
        mapfile -t tokens < tokens
        token=${tokens[0]}
        cliente=${tokens[1]}
        printf 'Abre http://127.0.0.1:8377/\nToken de operador (no lo compartas): %s\n' "$token"
        exec env -i PATH="$PATH" HOME="$app" XDG_STATE_HOME="$app/state" \
            LITELLM_LOCAL_MODEL_COST_MAP=True HIVE_API_OPERATOR_TOKEN="$token" \
            HIVE_API_CLIENT_TOKEN="$cliente" "$python" -I -m geosgan_hive \
            --serve --gui --enable-memory --profile lightweight \
            --checkpoint "$app/checkpoints.db" --agents-config "$app/team.yaml"
        ;;
    *) fallar 'Usa equipo, instalar, demo o iniciar.' ;;
esac
