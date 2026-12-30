#!/bin/sh
# Fetch cifar-input.txt (8.8 MB) and cifar-label.bin (30 MB) for snicit
# benchmark D from the upstream SNICIT repository. See DATA-NOTICE.
set -eu
cd "$(dirname "$0")"

base=https://raw.githubusercontent.com/IDEA-CUHK/SNICIT/main/dataset/beyond/CIFAR-10

fetch_file() {
    f=$1
    size=$2
    sha256=$3
    [ -f "$f" ] && return 0

    tmp=$f.part.$$
    trap 'rm -f -- "$tmp"' EXIT
    curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 60 -o "$tmp" "$base/$f"
    [ "$(wc -c < "$tmp")" -eq "$size" ] || { echo "fetch.sh: unexpected size for $f" >&2; exit 1; }
    echo "$sha256  $tmp" | sha256sum -c --quiet -
    mv -f -- "$tmp" "$f"
    trap - EXIT
}

fetch_file cifar-input.txt 9220405 ce5797885bf219ac60a7821b531e5d715c5196acaa917ce2b1f1c3e0eb623e1c
fetch_file cifar-label.bin 30730000 8e2eb146ae340b09e24670f29cabc6326dba54da8789dab6768acf480273f65b
