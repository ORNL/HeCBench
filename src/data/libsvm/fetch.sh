#!/bin/sh
# Fetch gisette_scale (254 MB) for the gd and kmc benchmarks from the LIBSVM
# dataset collection, instead of HeCBench hosting it. See DATA-NOTICE in
# this directory.
set -eu
cd "$(dirname "$0")"
f=gisette_scale
[ -f "$f" ] && exit 0

url=https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/$f.bz2
bz2_sha256=26d95cd35c9c51d1b25f5741dc95c0482278aab85a90f1920aa6152616b23d41
sha256=1373f866389039d804c2e8a6db5bb2b41c0de54c89eb45cfc74f82c731df38ec

# Work on temporary names so an interrupted or corrupt download is never
# mistaken for the real file.
trap 'rm -f "$f.bz2.part" "$f.part"' EXIT
curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 60 -o "$f.bz2.part" "$url"
echo "$bz2_sha256  $f.bz2.part" | sha256sum -c --quiet -
bzip2 -dc "$f.bz2.part" > "$f.part"
echo "$sha256  $f.part" | sha256sum -c --quiet -
mv "$f.part" "$f"
