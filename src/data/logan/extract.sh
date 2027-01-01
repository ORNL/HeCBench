#!/bin/sh
# Extract 100k.txt (1.2 GB) from the DVC-tracked archive 100k.tar.gz for the
# logan benchmarks. See DATA-NOTICE in this directory.
#
# Run by CMake at configure time (FETCHDATA) and by `make run`. It is
# idempotent: it does nothing when 100k.txt is newer than the archive, so a
# configure does not extract 1.2 GB again. The member is written to a unique
# temporary file and renamed only when tar succeeds, so a failed or
# interrupted run never leaves a partial 100k.txt, and concurrent runs (the
# cuda, hip and sycl builds share this directory) do not share a temporary.
set -eu
cd "$(dirname "$0")"
a=100k.tar.gz
f=100k.txt

if [ ! -f "$a" ]; then
    # An extracted file is usable without its archive.
    [ -f "$f" ] && exit 0
    echo "Missing src/data/logan/$a. From the repository root run: dvc pull src/data/logan/$a" >&2
    exit 1
fi
[ "$f" -nt "$a" ] && exit 0

tmp=$(mktemp "$f.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
tar -xOzf "$a" "$f" > "$tmp"
chmod 644 "$tmp"
mv -f -- "$tmp" "$f"
