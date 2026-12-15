##
## Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
## Licensed under the MIT License.
##

# Checks that a downloaded gpu-test-package is complete. Writes
# complete=true|false to GITHUB_OUTPUT. Without -Final an incomplete package is
# deleted so it can be downloaded again; with -Final it fails the step.
#
# A stalled actions/download-artifact can exit with success after extracting
# only part of the zip, so the step outcome proves nothing. Three checks:
#  1. download-path is empty: download-artifact sets it only after every
#     artifact finished, so empty means the download stopped early.
#  2. package-manifest.tsv, written last by the build job, lists every file
#     with its size; each one must be present at that size.
#  3. The items every consumer needs are named explicitly, so the error says
#     what is missing even if the manifest itself did not arrive.
param(
    [Parameter(Mandatory)][string]$Path,
    [string]$DownloadOutcome = "unknown",
    [string]$DownloadPath = "",
    [switch]$Final
)

$ManifestName = "package-manifest.tsv"
$problems = @()

if ([string]::IsNullOrWhiteSpace($DownloadPath)) {
    $problems += "download-artifact did not finish (no download-path output)"
}

if (-not (Test-Path -LiteralPath (Join-Path $Path "lib") -PathType Container)) {
    $problems += "lib\ is missing"
}
foreach ($pattern in @("onnxruntime_directml-*.whl", "onnxruntime_genai_directml-*.whl")) {
    $wheel = Join-Path (Join-Path $Path "wheels") $pattern
    if (@(Get-ChildItem -Path $wheel -File -ErrorAction SilentlyContinue).Count -eq 0) {
        $problems += "wheels\$pattern is missing"
    }
}

$manifest = Join-Path $Path $ManifestName
if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) {
    $problems += "$ManifestName is missing"
} else {
    $bad = @()
    $entries = 0
    foreach ($line in Get-Content -LiteralPath $manifest) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $size, $rel = $line -split "`t", 2
        $entries++
        $file = Join-Path $Path $rel
        $item = Get-Item -LiteralPath $file -ErrorAction SilentlyContinue
        if ($null -eq $item) {
            $bad += "$rel (missing)"
        } elseif ($item.Length -ne [int64]$size) {
            $bad += "$rel ($($item.Length) of $size bytes)"
        }
    }
    if ($entries -eq 0) {
        $problems += "$ManifestName is empty"
    } elseif ($bad.Count -gt 0) {
        $shown = ($bad | Select-Object -First 10) -join ', '
        $more = if ($bad.Count -gt 10) { " and $($bad.Count - 10) more" } else { "" }
        $problems += "$($bad.Count) of $entries manifest files are missing or truncated: $shown$more"
    }
}

if ($problems.Count -eq 0) {
    "complete=true" >> $env:GITHUB_OUTPUT
    exit 0
}

$what = "$Path is incomplete: $($problems -join '; ') (download outcome: $DownloadOutcome)"
if ($Final) {
    Write-Host "::error title=Incomplete GPU test package::$what after a retried download. This is an artifact download problem on runner $env:RUNNER_NAME, not a test failure; re-run the job."
    exit 1
}
Write-Host "::warning title=Incomplete GPU test package::$what; downloading it again."
if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Recurse -Force }
"complete=false" >> $env:GITHUB_OUTPUT
