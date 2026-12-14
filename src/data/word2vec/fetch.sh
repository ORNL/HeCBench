#!/bin/sh
# Fetch text8 (100 MB) for the word2vec benchmarks from Matt Mahoney's
# Large Text Compression Benchmark site, instead of HeCBench hosting it.
# See DATA-NOTICE in this directory.
set -eu
cd "$(dirname "$0")"
f=text8
[ -f "$f" ] && exit 0

url=http://mattmahoney.net/dc/$f.zip
zip_sha256=a6640522afe85d1963ad56c05b0ede0a0c000dddc9671758a6cc09b7a38e5232
sha256=6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7

# Work on temporary names so an interrupted or corrupt download is never
# mistaken for the real file.
trap 'rm -f "$f.zip.part" "$f.part"' EXIT
curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 60 -o "$f.zip.part" "$url"
echo "$zip_sha256  $f.zip.part" | sha256sum -c --quiet -
unzip -p "$f.zip.part" "$f" > "$f.part"
echo "$sha256  $f.part" | sha256sum -c --quiet -
mv "$f.part" "$f"
