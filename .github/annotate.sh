#!/usr/bin/env bash
# Print a text file as GitHub error annotations so CI failures are readable on the run page.
# Usage: bash .github/annotate.sh <title> <file>
set -euo pipefail
title="$1"
file="$2"
if [ ! -s "$file" ]; then
  exit 0
fi
workdir="$(mktemp -d)"
split -b 3500 "$file" "$workdir/part_"
index=0
for part in "$workdir"/part_*; do
  index=$((index + 1))
  if [ "$index" -gt 9 ]; then
    break
  fi
  body="$(sed -e 's/%/%25/g' -e 's/\r/%0D/g' "$part" | sed -e ':a' -e 'N' -e '$!ba' -e 's/\n/%0A/g')"
  echo "::error title=${title} (${index})::${body}"
done
rm -rf "$workdir"
