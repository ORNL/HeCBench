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
${CC:-cc} -O2 -ffp-contract=off -o gen_ratings.part gen_ratings.c -lm
./gen_ratings.part "$users" "$items" "$ratings" "$seed" "$f.part"
mv "$f.part" "$f"
