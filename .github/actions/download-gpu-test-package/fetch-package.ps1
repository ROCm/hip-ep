##
## Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
## Licensed under the MIT License.
##

# Downloads a test package zip that publish-test-package uploaded to
# Artifactory and extracts it into -Path. Writes download-path to
# GITHUB_OUTPUT only when both finished, mirroring actions/download-artifact,
# so verify-package.ps1 can tell a stopped download from a complete one.
# The repository allows anonymous reads, so no credentials are needed.
param(
    [Parameter(Mandatory)][string]$Url,
    [Parameter(Mandatory)][string]$Path
)
$ErrorActionPreference = 'Stop'

# The Windows-bundled curl.exe and tar.exe, not PowerShell's curl alias or a
# Git for Windows tar on PATH: bsdtar extracts zip archives, GNU tar does not.
$curl = Join-Path $env:SystemRoot 'System32\curl.exe'
$tar = Join-Path $env:SystemRoot 'System32\tar.exe'

$zip = Join-Path $env:RUNNER_TEMP ([IO.Path]::GetFileName(([Uri]$Url).AbsolutePath))
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Path | Out-Null

Write-Host "Downloading $Url"
& $curl -fSL --retry 3 --retry-delay 5 --connect-timeout 30 -o $zip $Url
if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE) downloading $Url" }
Write-Host ("Downloaded {0:N0} MB" -f ((Get-Item -LiteralPath $zip).Length / 1MB))

& $tar -xf $zip -C $Path
if ($LASTEXITCODE -ne 0) { throw "tar failed ($LASTEXITCODE) extracting $zip" }
Remove-Item -LiteralPath $zip -Force

"download-path=$((Resolve-Path -LiteralPath $Path).Path)" >> $env:GITHUB_OUTPUT
