#!/usr/bin/env bash
# Download the pinned ontologies listed in ontologies.lock and verify their SHA-256.
# Used by the Dockerfile (build time) and by hand. Nothing here is version-specific:
# a new release = new lines in ontologies.lock.
#
#   bash standalone/fetch_ontologies.sh [LOCK_FILE] [TARGET_DIR]
#   defaults: standalone/ontologies/ontologies.lock, the lock file's folder
#
# Lock file: tab-separated, '#' comments, columns
#   key  version  file  url  sha256  licence
# A file already present with the right checksum is not downloaded again.
# Exit 1 on any download failure or checksum mismatch (the bad file is removed).
set -uo pipefail
LOCK="${1:-$(dirname "$(realpath "$0")")/ontologies/ontologies.lock}"
DIR="${2:-$(dirname "$(realpath "$LOCK")")}"
mkdir -p "$DIR"
fail=0
while IFS=$'\t' read -r key version file url sha licence; do
  [[ -z "${key// }" || "$key" == \#* ]] && continue
  dest="$DIR/$file"
  if [ -f "$dest" ] && [ "$(sha256sum "$dest" | cut -d' ' -f1)" = "$sha" ]; then
    echo "ok        $key $version  $file (present)"; continue
  fi
  echo "download  $key $version  $url"
  if ! curl -fsSL --retry 3 -o "$dest.part" "$url"; then
    echo "ERROR     $key: download failed" >&2; rm -f "$dest.part"; fail=1; continue
  fi
  got=$(sha256sum "$dest.part" | cut -d' ' -f1)
  if [ "$sha" = "-" ]; then
    echo "WARNING   $key: no checksum in the lock file; got $got (add it)" >&2
    mv "$dest.part" "$dest"
  elif [ "$got" != "$sha" ]; then
    echo "ERROR     $key: checksum mismatch (expected $sha, got $got)" >&2
    rm -f "$dest.part"; fail=1
  else
    mv "$dest.part" "$dest"; echo "ok        $key $version  $file"
  fi
done < "$LOCK"
exit $fail