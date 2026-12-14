#!/bin/sh
# Generate ratings.bin (a synthetic rating matrix of Netflix shape) for the
# mf-sgd benchmarks. The Netflix Prize data cannot be redistributed and is no
# longer available from its original sources. See DATA-NOTICE in this
# directory.
#
#   sh fetch.sh [ratings]     number of ratings, default 20000000 (240 MB)
set -eu
cd "$(dirname "$0")"
f=ratings.bin
[ -f "$f" ] && exit 0

ratings=${1:-20000000}
users=480189   # the dimensions of the Netflix Prize training set
items=17770
seed=1

# Work on temporary names so an interrupted run is never mistaken for the
# real file.
trap 'rm -f "$f.part" gen_ratings.part' EXIT
# $CC is not used: `make CC=nvcc` (or hipcc, icpx) exports it, and those are not C compilers
# for this file. Set HOST_CC to choose a compiler.
hostcc=${HOST_CC:-}
if [ -z "$hostcc" ]; then
    for c in cc gcc clang; do command -v "$c" >/dev/null 2>&1 && { hostcc=$c; break; }; done
fi
[ -n "$hostcc" ] || { echo "fetch.sh: no C compiler found (set HOST_CC)" >&2; exit 1; }
"$hostcc" -O2 -ffp-contract=off -o gen_ratings.part gen_ratings.c -lm
./gen_ratings.part "$users" "$items" "$ratings" "$seed" "$f.part"
mv "$f.part" "$f"
