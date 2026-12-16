##
## Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
## Licensed under the MIT License.
##
param(
  [Parameter(Mandatory)][string]$ModelDir,
  [Parameter(Mandatory)][string]$PromptFile,
  [ValidateRange(1, 50)][int]$Pairs = 5,
  [string]$Log = 'strix-token-selection.log'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$model = (Resolve-Path -LiteralPath $ModelDir).Path
$prompt = (Resolve-Path -LiteralPath $PromptFile).Path
$logPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Log)
$bin = Join-Path $PSScriptRoot bin
$exe = Join-Path $bin model_benchmark.exe
$env:PATH = "$bin;$env:PATH"
$env:AMDGPU_EP_PATH = Join-Path $bin amdgpu-ep.dll
$env:THEROCK_DIST = $PSScriptRoot
$env:OGA_STRIX_SAMPLING_DIAGNOSTICS = '1'
$env:OGA_STRIX_DEVICE_SELECTION = '0'

Push-Location $bin
try {
  & $exe -i $model --prompt_file $prompt -g 128 -r (2 * $Pairs) -w 2 -b 1 -ml 0 --compare_device_sampling 2>&1 |
    ForEach-Object { "$_" } | Set-Content -LiteralPath $logPath
  if ($LASTEXITCODE -ne 0) { throw "model_benchmark failed. See $logPath" }
} finally {
  Pop-Location
}

$lines = Get-Content -LiteralPath $logPath
$runs = @($lines | Where-Object { $_.StartsWith('SAMPLING_PAIR ') } |
  ForEach-Object { $_.Substring('SAMPLING_PAIR '.Length) | ConvertFrom-Json })
if ($runs.Count -ne 2 * $Pairs) { throw "Expected $Pairs complete pairs. See $logPath" }
$activated = @($lines | Where-Object { $_ -match '^STRIX_GPU_SAMPLING committed=[1-9]d* ' })
# The candidate warmup also reports a record. Require a successful marker for
# that warmup and every measured GPU arm, so an all-CPU run cannot pass.
if ($activated.Count -lt ($Pairs + 1)) { throw "GPU selection did not activate on every candidate run. See $logPath" }

$config = Get-Content -LiteralPath (Join-Path $model 'genai_config.json') -Raw | ConvertFrom-Json
$greedy = -not $config.search.do_sample -or $config.search.top_k -eq 1
$summary = for ($rep = 1; $rep -le $Pairs; $rep++) {
  $cpu = @($runs | Where-Object { $_.rep -eq $rep -and -not $_.device })
  $gpu = @($runs | Where-Object { $_.rep -eq $rep -and $_.device })
  if ($cpu.Count -ne 1 -or $gpu.Count -ne 1 -or $cpu[0].seed -ne $gpu[0].seed -or
      ($cpu[0].input_ids -join ',') -ne ($gpu[0].input_ids -join ',') -or
      $cpu[0].tokens -ne 128 -or $gpu[0].tokens -ne 128 -or $gpu[0].ms -le 0) {
    throw "Invalid pair $rep. See $logPath"
  }
  [pscustomobject]@{
    Pair = $rep
    CpuMsPerToken = [math]::Round($cpu[0].ms, 4)
    GpuMsPerToken = [math]::Round($gpu[0].ms, 4)
    SavedMsPerToken = [math]::Round($cpu[0].ms - $gpu[0].ms, 4)
    TokensPerSecondGainPercent = [math]::Round(100 * ($cpu[0].ms / $gpu[0].ms - 1), 2)
    IdenticalOutputs = ($cpu[0].output_ids -join ',') -eq ($gpu[0].output_ids -join ',')
  }
}
$summary | Format-Table -AutoSize
if ($greedy -and @($summary | Where-Object { -not $_.IdenticalOutputs }).Count) {
  throw "Greedy output did not match. See $logPath"
}
Write-Output "GPU selection reported activity in $($activated.Count) candidate runs, including warmup."
Write-Output "Raw timings, seeds, outputs and activation counts saved to $logPath"
