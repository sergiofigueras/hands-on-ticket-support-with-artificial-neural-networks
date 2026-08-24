#!/usr/bin/env sh
set -eu

REPOSITORY_URL="${1:-https://github.com/sergiofigueras/support-ticket-ai-benchmark.git}"

if [ -d .git ]; then
  echo "A .git directory already exists; refusing to reinitialize." >&2
  exit 1
fi

npm run check
npm test
npm run verify

git init
git branch -M main
git add .
git commit -m "feat: add support ticket AI benchmark course project"
git remote add origin "$REPOSITORY_URL"
git push -u origin main
