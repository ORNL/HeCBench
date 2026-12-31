#!/bin/sh
# Fetch delaunay_n24.egr (470 MB) for the cc benchmarks from the ECL graph
# collection, instead of HeCBench hosting it. See DATA-NOTICE in this
# directory.
set -eu
cd "$(dirname "$0")"
f=delaunay_n24.egr
[ -f "$f" ] && exit 0

url=https://userweb.cs.txstate.edu/~burtscher/research/ECLgraph/$f
size=469761684
sha256=f83a2a13804af152bbae3ef1a776e99b39039073ba3629b34e892e19dc7937eb

# Download to a temporary name so an interrupted or corrupt download is
# never mistaken for the real file.
tmp=$f.part
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 60 -o "$tmp" "$url"
[ "$(wc -c < "$tmp")" -eq "$size" ] || { echo "fetch.sh: unexpected size for $f" >&2; exit 1; }
echo "$sha256  $tmp" | sha256sum -c --quiet -
mv "$tmp" "$f"
