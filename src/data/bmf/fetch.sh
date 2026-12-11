#!/bin/sh
# Fetch MNIST.in (9.4 MB) for the bmf benchmarks from the cuBool repository,
# instead of HeCBench hosting it. See DATA-NOTICE in this directory.
set -eu
cd "$(dirname "$0")"
f=MNIST.in
[ -f "$f" ] && exit 0

commit=3f4f1561326a33cb2632e4839988265087160ad9
url=https://raw.githubusercontent.com/Funatiq/cuBool/$commit/data/$f
size=9360461
sha256=8f27cb404101e4765d09a73fbfa6a96e6d52476fa783d63ea76c26ed689f1b7f

# Download to a temporary name so an interrupted or corrupt download is
# never mistaken for the real file.
tmp=$f.part
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 60 -o "$tmp" "$url"
[ "$(wc -c < "$tmp")" -eq "$size" ] || { echo "fetch.sh: unexpected size for $f" >&2; exit 1; }
echo "$sha256  $tmp" | sha256sum -c --quiet -
mv "$tmp" "$f"
