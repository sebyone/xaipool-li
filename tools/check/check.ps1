# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# check: shows the local models that xpool-li can serve, by calling
# xaipool_li.modelli_disponibili() (Windows version). The method lives in the editable
# package: this wrapper picks a Python that has it — the venvs of the services that
# install xpool-li (aiasm, aiask) — and passes the arguments through.
#
# Usage:  powershell -ExecutionPolicy Bypass -File tools\check\check.ps1 [--json] [--solo-caricabili] [--config FILE]
$ErrorActionPreference = "Stop"

$Qui  = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = (Resolve-Path (Join-Path $Qui "..\..")).Path         # xpool-li\tools\check -> repo root
# If this repo sits beside the Pertineo services, their venvs (which install
# xpool-li) are one level up from the repo root; otherwise this is unused and the
# system Python fallback below is picked.
$Affianco = (Resolve-Path (Join-Path $Root "..")).Path

# -- Python with xaipool_li: a venv that has the package (a service that installs
#    xpool-li, e.g. aiasm/aiask when this repo sits beside them), then system.
#    The real import is tried: an interpreter that doesn't have it is discarded.
function Test-Xaipool([string]$exe) {
  try { & $exe -c "import xaipool_li" 2>$null; return ($LASTEXITCODE -eq 0) }
  catch { return $false }
}

$Py = $null
$Candidati = @(
  (Join-Path $Affianco "aiasm\.venv\Scripts\python.exe"),
  (Join-Path $Affianco "aiasm\.venv\bin\python"),
  (Join-Path $Affianco "aiask\.venv\Scripts\python.exe"),
  (Join-Path $Affianco "aiask\.venv\bin\python")
)
foreach ($c in $Candidati) {
  if ((Test-Path $c) -and (Test-Xaipool $c)) { $Py = (Resolve-Path $c).Path; break }
}
if (-not $Py) {
  foreach ($c in @("python", "py")) {
    $trovato = Get-Command $c -ErrorAction SilentlyContinue
    if ($trovato -and (Test-Xaipool $trovato.Source)) { $Py = $trovato.Source; break }
  }
}
if (-not $Py) {
  Write-Error ("check: no Python with 'xaipool_li' found.`n" +
    "  Install the package in a service venv (e.g. aiasm\.venv:`n" +
    "  cd aiasm; .\.venv\Scripts\pip install -e ..) or activate that venv.")
  exit 1
}

& $Py (Join-Path $Qui "check.py") @args
exit $LASTEXITCODE
