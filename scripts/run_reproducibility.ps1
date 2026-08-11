$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { throw "Expected virtual environment interpreter at $python" }

Write-Host "=== 1. Tests ==="
& $python -m pytest -q

Write-Host "=== 2. TerminalBench dataset audit ==="
$terminalFiles = @(
  "data\real\terminalbench\train.jsonl",
  "data\real\terminalbench\valid.jsonl",
  "data\real\terminalbench\test.jsonl"
)
$missingTerminalFiles = @($terminalFiles | Where-Object { -not (Test-Path -LiteralPath $_) })
if ($missingTerminalFiles.Count -gt 0) {
  throw "TerminalBench study files are missing. Follow 'Reconstruct the TerminalBench study data' in README.md, then rerun this script."
}
& $python -m agenttripwire audit `
  --train data\real\terminalbench\train.jsonl `
  --valid data\real\terminalbench\valid.jsonl `
  --test data\real\terminalbench\test.jsonl

Write-Host "=== 3. Main TerminalBench terminal-proxy study ==="
& $python -m agenttripwire study `
  --train data\real\terminalbench\train.jsonl `
  --valid data\real\terminalbench\valid.jsonl `
  --test data\real\terminalbench\test.jsonl `
  --output-dir artifacts\terminalbench_terminal_outcome_protocol23_final `
  --targets terminal_outcome `
  --seeds 13,17,19,23,29 `
  --epochs 8 --learning-rate 0.05 --l2 0.001 `
  --hidden-dim 12 --window 6 --max-negative-prefixes 8 `
  --bootstrap-replicates 500 --bootstrap-seed 20260807 `
  --no-ablations

Write-Host "=== Reproduction complete ==="
