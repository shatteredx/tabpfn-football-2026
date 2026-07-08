<#
.SYNOPSIS
  Generate the Prior Labs World Cup 2026 submission with your ensemble + market blend.

.DESCRIPTION
  Wrapper around predict.py. The Odds API key is read from $env:ODDS_API_KEY
  automatically (set it once with Set-OddsApiKey.ps1). Place beside predict.py
  (defaults assume that); override -PredictPy otherwise.

  Common predict.py options are exposed as parameters below. Anything not exposed can
  still be passed verbatim through -ExtraArgs. Do NOT also put an exposed flag in
  -ExtraArgs (e.g. don't pass --odds-devig there and via -Devig) or argparse sees it twice.

.PARAMETER Models           Ensemble members (default score_tabpfn tabicl).
.PARAMETER Folds            Walk-forward folds for the honest blend (default 24).
.PARAMETER Warmup           Folds before honest blending starts.
.PARAMETER Devig            Overround removal: proportional | power | shin (default proportional).
.PARAMETER OddsBlend        Late-fusion mode: geo | mean | market.
.PARAMETER MarketWeight     Fixed market weight 0..1 (ignored if -AutoMarketWeight).
.PARAMETER MaxMarketWeight  Implies auto-selection but caps the chosen weight at this value (e.g. 0.95).
.PARAMETER AutoMarketWeight Pick weight/mode from the historical backtest.
.PARAMETER FinalBlend       Combine models for final preds: best | mean | weighted.
.PARAMETER OddsRegions      Bookmaker regions, e.g. us,uk,eu (more = more quota).
.PARAMETER NoOdds           Model-only run; do not fetch or blend market odds.
.PARAMETER Calibrate        Temperature scaling in the blend.
.PARAMETER AuditOutput      Also write the detailed audit CSV.
.PARAMETER AllowPlaceholders Allow bracket placeholders (1L/2J/...) instead of stopping.
.PARAMETER DryRun           Fetch/cache odds, write audit, exit before training.
.PARAMETER ExtraArgs        Any other predict.py args passed verbatim.

.EXAMPLE
  .\Invoke-Predict.ps1
.EXAMPLE
  .\Invoke-Predict.ps1 -Devig shin -AutoMarketWeight
.EXAMPLE
  .\Invoke-Predict.ps1 -NoOdds -Models score_tabpfn,tabicl,xgb -Folds 30
.EXAMPLE
  .\Invoke-Predict.ps1 -OddsBlend geo -MarketWeight 0.95 -AuditOutput
.EXAMPLE
  .\Invoke-Predict.ps1 -ExtraArgs '--tune-dual-elo','--dual-trials','40'
#>
param(
    [string]   $PredictPy = (Join-Path $PSScriptRoot "predict.py"),
    [string[]] $Models = @("score_tabpfn", "tabicl"),
    [int]      $Folds = 24,
    [int]      $Warmup = -1,
    [ValidateSet("proportional", "power", "shin")] [string] $Devig = "proportional",
    [ValidateSet("geo", "mean", "market", "")]     [string] $OddsBlend = "",
    [double]   $MarketWeight = -1,
    [double]   $MaxMarketWeight = -1,
    [switch]   $AutoMarketWeight,
    [ValidateSet("best", "mean", "weighted", "")]  [string] $FinalBlend = "",
    [string]   $OddsRegions = "",
    [string]   $HistoricalOddsCache = "",
    [switch]   $NoOdds,
    [switch]   $Calibrate,
    [switch]   $AuditOutput,
    [switch]   $AllowPlaceholders,
    [switch]   $DryRun,
    [string[]] $ExtraArgs = @()
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $PredictPy)) { throw "predict.py not found at: $PredictPy (use -PredictPy)" }

if (-not $NoOdds -and -not $env:ODDS_API_KEY -and -not $env:THE_ODDS_API_KEY) {
    Write-Host "Warning: no ODDS_API_KEY in environment; live odds fetch will fail." -ForegroundColor Yellow
    Write-Host "         Run Set-OddsApiKey.ps1 -Key <key> -Persist, or use -NoOdds." -ForegroundColor Yellow
}

# Assemble the argument array element-by-element so each token is passed cleanly.
$cmdArgs = @($PredictPy, "--models")
$cmdArgs += $Models
$cmdArgs += @("--folds", $Folds, "--odds-devig", $Devig)
if ($Warmup -ge 0)            { $cmdArgs += @("--warmup", $Warmup) }
if (-not $NoOdds)             { $cmdArgs += "--odds" }
if ($AutoMarketWeight)        { $cmdArgs += "--auto-market-weight" }
if ($MaxMarketWeight -ge 0)   { $cmdArgs += @("--max-market-weight", $MaxMarketWeight) }  # implies auto, capped
if ($MarketWeight -ge 0)      { $cmdArgs += @("--odds-market-weight", $MarketWeight) }
if ($OddsBlend -ne "")        { $cmdArgs += @("--odds-blend", $OddsBlend) }
if ($FinalBlend -ne "")       { $cmdArgs += @("--final-model-blend", $FinalBlend) }
if ($OddsRegions -ne "")      { $cmdArgs += @("--odds-regions", $OddsRegions) }
if ($HistoricalOddsCache -ne "") { $cmdArgs += @("--historical-odds-cache", $HistoricalOddsCache) }
if ($Calibrate)              { $cmdArgs += "--calibrate" }
if ($AuditOutput)            { $cmdArgs += "--audit-output" }
if ($AllowPlaceholders)      { $cmdArgs += "--allow-placeholder-teams" }
if ($DryRun)                 { $cmdArgs += "--odds-dry-run" }
if ($ExtraArgs.Count -gt 0)  { $cmdArgs += $ExtraArgs }

Write-Host "python $($cmdArgs -join ' ')" -ForegroundColor DarkGray
python $cmdArgs
if ($LASTEXITCODE -ne 0) { throw "prediction run failed (exit $LASTEXITCODE)." }
