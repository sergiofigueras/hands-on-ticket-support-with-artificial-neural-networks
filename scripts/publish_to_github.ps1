param(
  [string]$RepositoryUrl = "https://github.com/sergiofigueras/support-ticket-ai-benchmark.git"
)

$ErrorActionPreference = "Stop"

if (Test-Path ".git") {
  throw "A .git directory already exists; refusing to reinitialize."
}

npm run check
npm test
npm run verify

git init
git branch -M main
git add .
git commit -m "feat: add support ticket AI benchmark course project"
git remote add origin $RepositoryUrl
git push -u origin main
