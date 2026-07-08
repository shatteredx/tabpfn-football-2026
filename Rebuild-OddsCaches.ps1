<#
.SYNOPSIS
  Rebuild the historical odds caches OFFLINE so they carry the raw-implied columns
  (market_imp_*, market_booksum) that the de-vig report needs.

.DESCRIPTION
  Offline by default: predict.py only re-reads cached raw JSON under
  <historical-odds-dir>\raw\ and rewrites each CSV. No API calls, no key, no credits.

  Place this script in the SAME folder as predict.py (the defaults below assume that).
  Override -PredictPy / -CacheDir if your layout differs.

  Use -Refresh ONLY if you actually want to fetch missing/new snapshots from the API
  (this DOES spend credits and requires $env:ODDS_API_KEY).

.EXAMPLE
  .\Rebuild-OddsCaches.ps1                 # offline rebuild of both tournaments
  .\Rebuild-OddsCaches.ps1 -Refresh        # online: fetch anything missing (spends credits)
#>
param(
    [string] $PredictPy = (Join-Path $PSScriptRoot "predict.py"),
    [string] $CacheDir  = (Join-Path $PSScriptRoot "historical_odds_cache"),
    [switch] $Refresh
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $PredictPy)) { throw "predict.py not found at: $PredictPy (use -PredictPy)" }

# Each tournament -> its own CSV (kept separate; pooled only at report time).
$tournaments = @(
    @{ Name = "WC2022"; Csv = "wc2022.csv"; Start = "2022-11-01"; End = "2022-12-20" },
    @{ Name = "WC2026"; Csv = "wc2026.csv"; Start = "2026-06-01"; End = "2026-07-20" }
)

if ($Refresh) {
    Write-Host "ONLINE mode: missing snapshots WILL be fetched and may spend credits." -ForegroundColor Yellow
    if (-not $env:ODDS_API_KEY -and -not $env:THE_ODDS_API_KEY) {
        throw "Online rebuild needs an API key. Run Set-OddsApiKey.ps1 first, or omit -Refresh."
    }
}
else {
    Write-Host "OFFLINE mode: cache-only, no API calls, no key needed." -ForegroundColor Green
}

foreach ($t in $tournaments) {
    $csvPath = Join-Path $CacheDir $t.Csv
    Write-Host "`n=== Rebuilding $($t.Name) -> $csvPath ===" -ForegroundColor Cyan

    # Build the argument list explicitly, then pass the array to python. PowerShell
    # expands each element as a separate token (robust on 5.1 and 7+).
    $cmdArgs = @(
        $PredictPy,
        "--build-historical-odds",
        "--historical-odds-dir",   $CacheDir,
        "--historical-odds-cache", $csvPath,
        "--historical-start",      $t.Start,
        "--historical-end",        $t.End
    )
    # --historical-refresh is the ONLY thing that lets predict.py touch the network.
    if ($Refresh) { $cmdArgs += "--historical-refresh" }

    python $cmdArgs
    if ($LASTEXITCODE -ne 0) { throw "$($t.Name) rebuild failed (exit $LASTEXITCODE)." }
}

Write-Host "`nDone. Verifying the new columns landed:" -ForegroundColor Green
foreach ($t in $tournaments) {
    $csvPath = Join-Path $CacheDir $t.Csv
    if (Test-Path $csvPath) {
        $header = Get-Content $csvPath -TotalCount 1
        $hasImp = $header -match "market_imp_home_win"
        if ($hasImp) {
            Write-Host ("  {0,-8} OK" -f $t.Name) -ForegroundColor Green
        }
        else {
            Write-Host ("  {0,-8} MISSING market_imp_* (no raw JSON for this set?)" -f $t.Name) -ForegroundColor Red
        }
    }
    else {
        Write-Host ("  {0,-8} no CSV written (0 fixtures matched offline?)" -f $t.Name) -ForegroundColor Red
    }
}
