#!/usr/bin/env bash
# save_to_branch.sh <branch> <source_dir> <message>
# Adds/overwrites the files in <source_dir> on <branch>, keeping every other file there.
# Retries on conflict, so parallel workflow runs no longer overwrite each other's files.
set -euo pipefail
BR="$1"; SRC="$(cd "$2" && pwd)"; MSG="$3"
URL="https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
for i in 1 2 3 4 5 6 7 8; do
  W="$(mktemp -d)"; cd "$W"
  if git clone -q --depth 1 -b "$BR" "$URL" . 2>/dev/null; then :; else git init -q -b "$BR"; fi
  cp -f "$SRC"/* . 2>/dev/null || true
  git config user.name waddell-bot; git config user.email waddell-bot@users.noreply.github.com
  git add -A
  git diff --cached --quiet && { echo "nothing new"; exit 0; }
  git commit -qm "$MSG"
  if git push -q "$URL" "HEAD:$BR"; then echo "saved on try $i"; exit 0; fi
  sleep $((RANDOM % 20 + 5 * i))
done
echo "could not save after retries"; exit 1
