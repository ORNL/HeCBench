#!/bin/sh
# Fetch the cudaMap reference files and queries (636 MB download, 2.6 GB
# extracted) for the cm benchmarks from the cudaMap distribution, instead of
# HeCBench hosting them. See DATA-NOTICE in this directory.
set -eu
cd "$(dirname "$0")"
[ -d cudaMap/reffiles-tab ] && [ -d cudaMap/queries ] && [ -d cudaMap/Results ] && exit 0

# cudaMap-reffiles-only.zip in the Google Drive folder behind
# http://purl.oclc.org/NET/cudaMap
url='https://drive.usercontent.google.com/download?id=12tI2Exc7opouT0sjghpw0ffTeBoIMFlP&export=download&confirm=t'
size=635579887
sha256=8f2125f58cccbd63706e3ceba7c09a0c6b6d52c8725cc4a15eba0c342120e3ae

# Work on temporary names so an interrupted or corrupt download is never
# mistaken for the real files.
tmp=cudaMap-reffiles-only.zip.part
trap 'rm -rf "$tmp" cudaMap.part' EXIT
curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 60 -o "$tmp" "$url"
[ "$(wc -c < "$tmp")" -eq "$size" ] || { echo "fetch.sh: unexpected size for cudaMap-reffiles-only.zip" >&2; exit 1; }
echo "$sha256  $tmp" | sha256sum -c --quiet -
rm -rf cudaMap.part cudaMap
unzip -q -d cudaMap.part "$tmp"
mv cudaMap.part/cudaMap cudaMap
