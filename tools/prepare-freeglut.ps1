# Build a private copy of the existing FreeGLUT source with its WGL lookup corrected.
param([Parameter(Mandatory)][string]$Source, [string]$CMake = "cmake")
$ErrorActionPreference = "Stop"
$project = Split-Path $PSScriptRoot
$work = Join-Path $project "build/freeglut-core"
$copy = Join-Path $work "source"
New-Item -ItemType Directory -Force -Path $copy | Out-Null
$original = 'glutExtensionSupported("WGL_EXT_swap_control_tear")'
$corrected = 'fgPlatformExtSupported("WGL_EXT_swap_control_tear")'
$unit = 'src/mswin/fg_display_mswin.c'
$sourceText = [IO.File]::ReadAllText((Resolve-Path (Join-Path $Source $unit)))
if (!$sourceText.Contains($original)) { throw "Expected the FreeGLUT 3.8.0 Win32 source." }
Get-ChildItem -LiteralPath $Source | Where-Object Name -ne '.git' | Copy-Item -Destination $copy -Recurse -Force
[IO.File]::WriteAllText((Join-Path $copy $unit), $sourceText.Replace($original, $corrected))
& $CMake -S $copy -B "$work/obj" -G "Visual Studio 17 2022" -A x64 -DFREEGLUT_BUILD_DEMOS=OFF -DFREEGLUT_BUILD_STATIC_LIBS=OFF -DINSTALL_PDB=OFF
if ($LASTEXITCODE) { throw "FreeGLUT configuration failed." }
& $CMake --build "$work/obj" --config Release --target freeglut
if ($LASTEXITCODE) { throw "FreeGLUT build failed." }
& $CMake --install "$work/obj" --config Release --prefix "$work/package"
if ($LASTEXITCODE) { throw "Project-local staging failed." }
