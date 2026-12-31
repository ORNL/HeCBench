#!/bin/sh
# Fetch p2i_input.dat and p2i_output.dat for the daphne benchmarks from the
# DAPHNE benchmark repository, instead of HeCBench hosting them. See
# DATA-NOTICE in this directory.
set -eu
cd "$(dirname "$0")"
[ -f p2i_input.dat ] && [ -f p2i_output.dat ] && exit 0

commit=7711654fa1b4e10aa1bbdd5c90c4acbe8949ebc0
base=https://raw.githubusercontent.com/esa-tu-darmstadt/daphne-benchmark/$commit/data

# Work on temporary names so an interrupted or corrupt download is never
# mistaken for the real file.
trap 'rm -f p2i_input.dat.gz p2i_output.dat.gz p2i_input.dat.part p2i_output.dat.part' EXIT
fetch() { # name gz-sha256 sha256
    curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 60 -o "$1.dat.gz" "$base/$1.dat.gz"
    echo "$2  $1.dat.gz" | sha256sum -c --quiet -
    gzip -dc "$1.dat.gz" > "$1.dat.part"
    echo "$3  $1.dat.part" | sha256sum -c --quiet -
}
fetch p2i_input 93b042ca9afb1da08ca4f935ae1e6dd9ccdb20e0aa98567947401e6f4e09706d \
    7f6e639c71ea32ef46058844598981c81b725111808a0d50170e154c5144839f
fetch p2i_output fa38130f4f5025f37726684cb808919f3dd5b64c22baf690b2d2f198e840fb30 \
    274f2ebef3884a9dbd67940c91e89877e709c4323c53b0e756a8d9fcee85ed38
mv p2i_input.dat.part p2i_input.dat
mv p2i_output.dat.part p2i_output.dat
