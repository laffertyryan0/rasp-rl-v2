#!/usr/bin/env bash
set -euo pipefail
# Cache this directory, not an npm install or candidate-controlled workspace.
root="$1"
version=2.4.5
asset=opencode-linux-x64-baseline.tar.gz
mkdir -p "$root"
if [[ ! -x "$root/opencode" ]]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  curl --fail --silent --show-error --location --retry 3 \
    "https://api.github.com/repos/anomalyco/opencode/releases/tags/v$version" -o "$tmp/release.json"
  curl --fail --silent --show-error --location --retry 3 \
    "https://github.com/anomalyco/opencode/releases/download/v$version/$asset" -o "$tmp/$asset"
  python3 - "$tmp/release.json" "$tmp/$asset" "$asset" <<'PY'
import hashlib,json,pathlib,sys
release,archive,name=sys.argv[1:]
asset=next(a for a in json.load(open(release))['assets'] if a['name']==name)
digest=asset.get('digest')
if digest:
    actual='sha256:'+hashlib.file_digest(open(archive,'rb'),'sha256').hexdigest()
    if actual!=digest: raise SystemExit('OpenCode release digest mismatch')
else:
    print('::warning::Release did not expose an asset digest; relying on pinned HTTPS release and version check.')
PY
  member=$(tar -tzf "$tmp/$asset" | grep -E '(^|/)opencode$')
  tar -xOzf "$tmp/$asset" "$member" > "$root/opencode.tmp"
  chmod 755 "$root/opencode.tmp"
  mv "$root/opencode.tmp" "$root/opencode"
fi
"$root/opencode" --version | tee /dev/stderr | grep -F "$version" >/dev/null
