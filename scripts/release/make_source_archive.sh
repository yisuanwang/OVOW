#!/usr/bin/env bash
# Create a source archive from the committed tree only, then audit it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:-$ROOT/dist/OVOW-source.tar.gz}"
[[ "$OUT" = /* ]] || OUT="$ROOT/$OUT"

cd "$ROOT"
[[ -z "$(git status --porcelain)" ]] || {
  echo "[ERROR] refuse to package a dirty working tree" >&2
  exit 1
}

bash scripts/release/check_release.sh
mkdir -p "$(dirname "$OUT")"
git archive --format=tar.gz --prefix=OVOW/ -o "$OUT" HEAD
bash scripts/release/check_archive.sh "$OUT"
echo "Source archive ready: $OUT"
