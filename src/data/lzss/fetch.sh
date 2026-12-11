#!/bin/sh
# Fetch QCLOUDf48.bin.f32.errctrl.1e-3 for the lzss benchmarks from the
# GPULZ repository, instead of HeCBench hosting a file that has no stated
# license. See DATA-NOTICE in this directory.
set -eu
cd "$(dirname "$0")"
f=QCLOUDf48.bin.f32.errctrl.1e-3
[ -f "$f" ] && exit 0

commit=314d6cfcfc6c8dbd5ee173859b672528f29d31ab
url=https://raw.githubusercontent.com/hpdps-group/ICS23-GPULZ/$commit/$f
sha256=212a6e08da07fbee74cb30e50439872a229b8e3114428a905302c731acbb6b7e

# Download to a temporary name so an interrupted or corrupt download is
# never mistaken for the real file.
tmp=$f.part
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 60 -o "$tmp" "$url"
echo "$sha256  $tmp" | sha256sum -c --quiet -
mv "$tmp" "$f"
