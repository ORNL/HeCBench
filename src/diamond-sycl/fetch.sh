#!/bin/sh
# Fetch the query reads for the diamond benchmarks from ENA, instead of
# HeCBench hosting reads of unknown origin. See DATA-NOTICE in this
# directory.
#
#   long.fastq.gz:  read 1 of ENA/SRA run SRR1616988 (wastewater metagenome,
#                   Illumina HiSeq 2000, 7,997,967 reads of 101 bp), as
#                   ENA serves it (about 604 MB).
#   short.fastq.gz: its first 500 reads.
#
# The download is checked against ENA's MD5. Rerunning the script does
# nothing once both files are in place; an interrupted download resumes.
set -eu
cd "$(dirname "$0")"

run=SRR1616988
stamp=.reads-$run
[ -f "$stamp" ] && [ -f long.fastq.gz ] && [ -f short.fastq.gz ] && exit 0

# Builds of several backends (or several jobs sharing this checkout) may
# run this at once: rerun the script under an exclusive lock, so a second
# caller waits and then finds the files ready. Without flock (e.g. macOS)
# it runs unlocked.
if [ -z "${HECBENCH_FETCH_LOCKED:-}" ] && command -v flock >/dev/null 2>&1; then
    HECBENCH_FETCH_LOCKED=1 exec flock .fetch.lock sh "./$(basename "$0")"
fi

url=https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR161/008/$run/${run}_1.fastq.gz
md5=71c39dc931b4d711ae37478f8fcae402
size=603662189
part=long.fastq.gz.part

rm -f "$stamp"
# Keep a long.fastq.gz that is already the right file (for example after
# an interruption before the stamp was written). Older checkouts may
# hold the previous reads there; those fail the check and are replaced.
if [ -f long.fastq.gz ] && [ "$(wc -c < long.fastq.gz)" -eq "$size" ] &&
   echo "$md5  long.fastq.gz" | md5sum -c --status -; then
    rm -f "$part"
else
    # Resume a partial download. A complete one is not requested again:
    # ENA answers a range past the end with an error, not 416.
    if [ ! -f "$part" ] || [ "$(wc -c < "$part")" -lt "$size" ]; then
        echo "Downloading $url (604 MB)" >&2
        curl -fL --retry 5 --retry-delay 10 -C - -o "$part" "$url"
    fi
    if ! echo "$md5  $part" | md5sum -c --quiet -; then
        rm -f "$part"
        echo "MD5 mismatch for $url; removed the download, rerun to retry" >&2
        exit 1
    fi
    mv -f "$part" long.fastq.gz
fi

gzip -dc long.fastq.gz | head -n 2000 | gzip -n > short.fastq.gz.part
mv -f short.fastq.gz.part short.fastq.gz
touch "$stamp"
