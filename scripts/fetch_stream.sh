#!/bin/bash
# Fetch the STREAM benchmark source (John D. McCalpin, v5.10) into
# third_party/stream/stream.c (git-ignored; STREAM's licence allows
# redistribution, but we keep the upstream file byte-for-byte and verify it).
# Run on the LOGIN node (compute nodes may have no internet):
#     bash scripts/fetch_stream.sh
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://www.cs.virginia.edu/stream/FTP/Code/stream.c
SHA256=a52bae5e175bea3f7832112af9c085adab47117f7d2ce219165379849231692b   # stream.c v5.10 (2013/01/17)
DST=third_party/stream/stream.c
mkdir -p "$(dirname "$DST")"
if [ ! -s "$DST" ]; then
    curl -sSfL --max-time 60 -o "$DST.tmp" "$URL" || wget -q -T 60 -O "$DST.tmp" "$URL"
    mv "$DST.tmp" "$DST"
fi
got=$( (sha256sum "$DST" 2>/dev/null || shasum -a 256 "$DST") | cut -c1-64)
if [ "$got" != "$SHA256" ]; then
    echo "ERROR: $DST sha256 $got, expected $SHA256 (upstream changed?)" >&2
    exit 1
fi
echo "STREAM source: $DST  ($URL, $(grep -o 'stream.c,v [0-9.]*' "$DST" | head -1), sha256 ok)"
