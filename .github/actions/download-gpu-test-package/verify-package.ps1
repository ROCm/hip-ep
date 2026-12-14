##
## Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
## Licensed under the MIT License.
##

# Checks a downloaded gpu-test-package for lib\ and the ORT wheel, the two
# items every consumer needs. Writes complete=true|false to GITHUB_OUTPUT.
# Without -Final an incomplete package is deleted so it can be downloaded
# again; with -Final it fails the step.
param(
    [Parameter(Mandatory)][string]$Path,
    [string]$DownloadOutcome = "unknown",
    [switch]$Final
)

$missing = @()
if (-not (Test-Path -LiteralPath (Join-Path $Path "lib") -PathType Container)) {
    $missing += "lib\"
}
$wheel = Join-Path $Path "wheels\onnxruntime_directml-*.whl"
if (@(Get-ChildItem -Path $wheel -File -ErrorAction SilentlyContinue).Count -eq 0) {
    $missing += "wheels\onnxruntime_directml-*.whl"
}

if ($missing.Count -eq 0) {
    "complete=true" >> $env:GITHUB_OUTPUT
    exit 0
}

$what = "$Path is missing $($missing -join ', ') (download outcome: $DownloadOutcome)"
if ($Final) {
    Write-Host "::error title=Incomplete GPU test package::$what after a retried download. This is an artifact download problem on runner $env:RUNNER_NAME, not a test failure; re-run the job."
    exit 1
}
Write-Host "::warning title=Incomplete GPU test package::$what; downloading it again."
if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Recurse -Force }
"complete=false" >> $env:GITHUB_OUTPUT
