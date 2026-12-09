param([string]$OutputDirectory = "$PSScriptRoot/build")
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$vswhere = "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe"
$vs = & $vswhere -latest -products '*' -property installationPath
if (-not $vs) { throw 'A Visual Studio C++ installation is required' }
$vcvars = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
New-Item -ItemType Directory -Force $OutputDirectory | Out-Null
$output = (Resolve-Path $OutputDirectory).Path
foreach ($variant in @('direct', 'reference')) {
    $defines = if ($variant -eq 'reference') { '/DREFERENCE_BFP' } else { '' }
    $command = "call `"$vcvars`" >nul && cl /nologo /EHsc /std:c++20 /Zc:__cplusplus /O2 /MD $defines " +
        "/I`"$repo/third_party/xrt/include`" `"$PSScriptRoot/verify.cpp`" " +
        "/Fo`"$output/$variant.obj`" /Fe`"$output/$variant.exe`" " +
        "/link `"$repo/third_party/xrt/lib/xrt_coreutil.lib`""
    cmd /c $command
    if ($LASTEXITCODE -ne 0) { throw "Failed to compile $variant" }
}
