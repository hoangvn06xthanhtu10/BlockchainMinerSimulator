param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $ProjectRoot "build"

if ($Clean -and (Test-Path $BuildDir)) {
    Write-Host "[BUILD] Cleaning build directory..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $BuildDir
}

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

# Locate Visual Studio vcvars64.bat via vswhere if cl.exe is not already in PATH
$hasCl = Get-Command cl.exe -ErrorAction SilentlyContinue
$hasGxx = Get-Command g++.exe -ErrorAction SilentlyContinue

if ($hasCl) {
    $cmakeCmd = if (Get-Command cmake.exe -ErrorAction SilentlyContinue) { "cmake.exe" } else { "cmake" }
    Push-Location $BuildDir
    try {
        & $cmakeCmd -G Ninja -DCMAKE_BUILD_TYPE=Release ..
        & $cmakeCmd --build . --parallel
    } finally {
        Pop-Location
    }
} elseif (Test-Path "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe") {
    $vsPath = & "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
    if (-not $vsPath) {
        throw "Visual Studio installation not found via vswhere.exe"
    }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    $vsCmake = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    $vsNinja = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"

    Write-Host "[BUILD] Using Visual Studio toolchain at: $vsPath" -ForegroundColor Cyan
    $cmdLine = "`"$vcvars`" >nul && cd /d `"$BuildDir`" && `"$vsCmake`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$vsNinja`" -DCMAKE_BUILD_TYPE=Release `"$ProjectRoot`" && `"$vsCmake`" --build . --parallel"
    cmd /c $cmdLine
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed with exit code $LASTEXITCODE"
    }
} elseif ($hasGxx) {
    Write-Host "[BUILD] Using GCC toolchain: $($hasGxx.Source)" -ForegroundColor Cyan
    Push-Location $BuildDir
    try {
        cmake -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release ..
        cmake --build . --parallel
    } finally {
        Pop-Location
    }
} else {
    throw "No C++20 OpenMP compiler found (MSVC or GCC/Clang required)."
}

Write-Host "[BUILD] Successfully built miner_tests, miner_bench, and miner_demo in $BuildDir" -ForegroundColor Green
