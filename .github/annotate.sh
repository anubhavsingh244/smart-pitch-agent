#!/usr/bin/env bash
# Print a text file as GitHub annotations so CI output is readable on the run page.
# Usage: bash .github/annotate.sh <title> <file> [error|warning|notice]
set -euo pipefail
title="$1"
file="$2"
level="${3:-error}"
if [ ! -s "$file" ]; then
  exit 0
fi
workdir="$(mktemp -d)"
# Parts of at most 3500 bytes that end at a line break, unless a single line is longer.
split -C 3500 "$file" "$workdir/part_"
index=0
for part in "$workdir"/part_*; do
  index=$((index + 1))
  if [ "$index" -gt 9 ]; then
    break
  fi
  body="$(sed -e 's/%/%25/g' -e 's/\r/%0D/g' "$part" | sed -e ':a' -e 'N' -e '$!ba' -e 's/\n/%0A/g')"
  echo "::${level} title=${title} (${index})::${body}"
done
rm -rf "$workdir"
