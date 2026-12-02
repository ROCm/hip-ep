##
## Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
## Licensed under the MIT License.
##

# Helpers for the MIGraphX GPU steps in .github/workflows/windows-gpu-test.yml.
# Dot-source after setting $models (model directory) and changing into the
# gpu-test-package bin directory.

# hip-onnx-runner input arguments: the files in $models\<name>_inputs when
# present, otherwise random inputs with a fixed seed.
function Get-RunnerInputs($name) {
  if (Test-Path "$models\${name}_inputs") { return @('-i', "$models\${name}_inputs") }
  return @('-s', '42')
}

# Runs $name on the EP with gpu_backend=$backend; returns $true when
# it succeeded, the routing log names $expect (a regex) and the first-run log
# names the same backend with every input in GPU memory. Dumps outputs to
# <name>_<backend>_o_dump; the routing line is left in $lastRoute.
function Invoke-Ep($name, $backend, $expect) {
  Remove-Item -Recurse -Force "${name}_o_dump", "${name}_${backend}_o_dump" -ErrorAction SilentlyContinue
  $log = & .\hip-onnx-runner.exe -m "$models\$name.onnx" -d 2 @(Get-RunnerInputs $name) --log-level 1 `
    --provider-options "gpu_backend=$backend" 2>&1 | Out-String
  $rc = $LASTEXITCODE
  $route = $log -split "`n" | Select-String 'hip-ep backend=' | Select-Object -First 1
  $run = $log -split "`n" | Select-String 'hip-ep run backend=' | Select-Object -First 1
  Write-Host "[$name gpu_backend=$backend] routing: $route"
  Write-Host "[$name gpu_backend=$backend] run: $run"
  $script:lastRoute = "$route"
  # The run line proves the graph executed in hip-ep on GPU memory: an
  # unclaimed graph would run on ORT's CPU EP and log no run line.
  if ($rc -ne 0 -or "$route" -notmatch "backend=$expect " -or
      "$run" -notmatch "run backend=$expect " -or "$run" -notmatch 'memory=\[GPU:' -or "$run" -match 'CPU:') {
    Write-Host $log
    Write-Host "[ERROR] $name did not run on backend=$expect with GPU inputs (exit $rc)"
    return $false
  }
  Rename-Item "${name}_o_dump" "${name}_${backend}_o_dump"
  return $true
}

# Cosine, max |diff| and (for 1000-class outputs) top-1 agreement of
# every fp32 output in $epDir against the CPU dump.
# .NET resolves relative paths against the process directory, not
# Push-Location, so build absolute paths.
function Compare-Dump($epDir, $cpuDir) {
  $epDir = Join-Path (Get-Location).Path $epDir
  $cpuDir = Join-Path (Get-Location).Path $cpuDir
  $worst = 1.0; $maxAbs = 0.0; $top1 = 'n/a'
  $files = @(Get-ChildItem "$cpuDir\*_fp32.bin")
  if ($files.Count -eq 0) { Write-Host "[ERROR] no fp32 outputs in $cpuDir"; $worst = [double]::NaN }
  foreach ($f in $files) {
    $epFile = Join-Path $epDir $f.Name
    if (-not (Test-Path $epFile)) { Write-Host "[ERROR] missing $epFile"; $worst = [double]::NaN; continue }
    $a = [IO.File]::ReadAllBytes($epFile)
    $b = [IO.File]::ReadAllBytes($f.FullName)
    if ($a.Length -ne $b.Length) { Write-Host "[ERROR] $($f.Name): $($a.Length) bytes, CPU $($b.Length)"; $worst = [double]::NaN; continue }
    $n = $b.Length / 4
    $x = New-Object float[] $n; [Buffer]::BlockCopy($a, 0, $x, 0, $a.Length)
    $y = New-Object float[] $n; [Buffer]::BlockCopy($b, 0, $y, 0, $b.Length)
    $dot = 0.0; $nx = 0.0; $ny = 0.0; $ix = 0; $iy = 0
    for ($i = 0; $i -lt $n; $i++) {
      $dot += $x[$i] * $y[$i]; $nx += $x[$i] * $x[$i]; $ny += $y[$i] * $y[$i]
      $d = [Math]::Abs($x[$i] - $y[$i]); if ($d -gt $maxAbs) { $maxAbs = $d }
      if ($x[$i] -gt $x[$ix]) { $ix = $i }; if ($y[$i] -gt $y[$iy]) { $iy = $i }
    }
    # An all-zero output matches nothing: report NaN, not cosine 1.
    $cos = if ($nx -gt 0 -and $ny -gt 0) { $dot / [Math]::Sqrt($nx * $ny) } else { [double]::NaN }
    Write-Host ("  {0}: {1} values, cosine={2:F6}, max|diff|={3:G4}" -f $f.Name, $n, $cos, $maxAbs)
    if ([double]::IsNaN($cos) -or $cos -lt $worst) { $worst = $cos }  # keep NaN
    if ($n -eq 1000) { $top1 = "$($ix -eq $iy)" }
  }
  return [pscustomobject]@{ Cos = $worst; MaxAbs = $maxAbs; Top1 = $top1 }
}

# P50 latency in ms from onnxruntime_perf_test (random inputs).
# $ep: hip-ep gpu_backend value, or 'standalone' for the umbrella
# EP's own MIGraphX profile (the baseline for the 5% target).
function Measure-P50($name, $ep) {
  $epArgs = if ($ep -eq 'standalone') {
    @('--plugin_ep_libs', 'AMDGPUExecutionProvider|amdgpu-ep.dll', '--plugin_eps', 'AMDGPUExecutionProvider',
      '--plugin_ep_options', 'profile|migraphx')
  } else {
    @('--plugin_ep_libs', 'hipgpu|hipgpu.dll', '--plugin_eps', 'hipgpu',
      '--plugin_ep_options', "config_file|..\morphizen_config.json gpu_backend|$ep")
  }
  $out = & .\onnxruntime_perf_test.exe @epArgs `
    -C "session.disable_cpu_ep_fallback|1" -t 10 -c 1 -s -I "$models\$name.onnx" 2>&1 | Out-String
  $m = [regex]::Match($out, 'P50 Latency:\s*([0-9.eE+-]+)\s*s')
  if ($LASTEXITCODE -ne 0 -or -not $m.Success) { Write-Host $out; return 'failed' }
  return '{0:N2}' -f ([double]$m.Groups[1].Value * 1000)
}
