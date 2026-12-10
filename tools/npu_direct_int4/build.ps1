param([string]$OutputDirectory = "$PSScriptRoot/build", [string]$RocmDirectory)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$vswhere = "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe"
$vs = & $vswhere -latest -products '*' -property installationPath
if (-not $vs) { throw 'A Visual Studio C++ installation is required' }
$vcvars = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
New-Item -ItemType Directory -Force $OutputDirectory | Out-Null
$output = (Resolve-Path $OutputDirectory).Path
$variants = @('direct', 'reference')
if ($RocmDirectory) {
    $rocm = (Resolve-Path $RocmDirectory).Path
    $command = "call `"$vcvars`" >nul && `"$rocm/bin/clang++.exe`" -O2 --rocm-path=`"$rocm`" " +
        "--offload-arch=gfx1151 -fms-runtime-lib=dll -x hip -c `"$PSScriptRoot/stage_tile_ordered.hip`" -o `"$output/stage_tile_ordered.obj`""
    cmd /c $command
    if ($LASTEXITCODE -ne 0) { throw 'Failed to compile the HIP reorder probe' }
    $variants += 'tile-ordered'
}
foreach ($variant in $variants) {
    $defines = switch ($variant) {
        'reference' { '/DREFERENCE_BFP' }
        'tile-ordered' { '/DTILE_ORDERED_Q4' }
        default { '' }
    }
    $hipObject = if ($variant -eq 'tile-ordered') { "`"$output/stage_tile_ordered.obj`"" } else { '' }
    $hipLibrary = if ($variant -eq 'tile-ordered') { "`"$rocm/lib/amdhip64.lib`"" } else { '' }
    $command = "call `"$vcvars`" >nul && cl /nologo /EHsc /std:c++20 /Zc:__cplusplus /O2 /MD $defines " +
        "/I`"$repo/third_party/xrt/include`" `"$PSScriptRoot/verify.cpp`" " +
        "/Fo`"$output/$variant.obj`" /Fe`"$output/$variant.exe`" $hipObject " +
        "/link `"$repo/third_party/xrt/lib/xrt_coreutil.lib`" $hipLibrary"
    cmd /c $command
    if ($LASTEXITCODE -ne 0) { throw "Failed to compile $variant" }
}
