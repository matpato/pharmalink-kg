#!/usr/bin/env bash
# run.sh -- run a script of pharmalink-kg/tools inside the pharmalink-kg Docker image (server rule: every
# operation runs in Docker), so that the files it writes belong to YOU and pronto still imports.
#
# Usage, from ~/pharmalink-kg:   bash tools/run.sh <script.py> [arguments ...]
#   e.g.  bash tools/run.sh count_spl_sections.py /home/mpato/MedJsonify/jsonify/input/xml_files
#
# How: it asks the image where pronto is installed and adds that folder to PYTHONPATH.
#   1. if your user can read that folder, the script runs as your user;
#   2. if not (the image user's home is private), it runs as root inside the container and, afterwards,
#      gives you every file under the current folder that the run created or changed.
# So: write outputs under the folder you run it from (all examples in tools/README.md do).
# Other image: PHARMALINK_IMAGE=pharmalink-kg:v3-20261206 bash tools/run.sh ...
set -e
IMG="${PHARMALINK_IMAGE:-pharmalink-kg:latest}"
SUDO=""
docker info >/dev/null 2>&1 || SUDO="sudo"
TOOLS="$(cd "$(dirname "$0")" && pwd)"
if [ $# -lt 1 ]; then
  echo "usage: bash tools/run.sh <script.py> [arguments ...]   (scripts: $(cd "$TOOLS" && ls *.py | tr '\n' ' '))"
  exit 1
fi
SCRIPT="$1"; shift
[ -f "$TOOLS/$SCRIPT" ] || { echo "no such tool: $TOOLS/$SCRIPT"; exit 1; }
ME="$(id -u):$(id -g)"
D=($SUDO docker run --rm -i -e HOME=/tmp -v "$HOME:$HOME" -w "$PWD" --entrypoint python3)

# folder that holds pronto, as seen by the image's own user (empty if pronto is not installed)
SP="$($SUDO docker run --rm --entrypoint python3 "$IMG" -c \
      'import os, pronto; print(os.path.dirname(os.path.dirname(pronto.__file__)))' 2>/dev/null || true)"

if $SUDO docker run --rm -u "$ME" -e PYTHONPATH="$SP" --entrypoint python3 "$IMG" -c 'import pronto' 2>/dev/null; then
  exec "${D[@]}" -u "$ME" -e PYTHONPATH="$SP" "$IMG" "$TOOLS/$SCRIPT" "$@"
fi

# fallback: run as root, then hand the new or changed files under $PWD back to you
MARK="$(mktemp)"; sleep 1
set +e
"${D[@]}" -u 0 -e PYTHONPATH="$SP" "$IMG" "$TOOLS/$SCRIPT" "$@"
RC=$?
set -e
$SUDO find "$PWD" -newer "$MARK" ! -user "$(id -u)" -exec chown "$ME" {} + 2>/dev/null || true
rm -f "$MARK"
exit $RC