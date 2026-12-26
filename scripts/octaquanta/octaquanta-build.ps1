<#
.SYNOPSIS
  Hardware auto-detecting CMake + Ninja builder for OctaQuanta llama.cpp on Windows.
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "rocm", "cuda", "cpu")]
    [string]$Backend = "auto",
    [string]$GfxArch = "",
    [switch]$FatBuild,
    [int]$Jobs = 0,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
if ($Jobs -le 0) {
    $Jobs = [math]::Max(2, [math]::Min(16, [Environment]::ProcessorCount))
}

function Find-Tool([string]$Name, [string[]]$ExtraPaths) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in $ExtraPaths) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

$vsRoots = @(
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
    "C:\Program Files\Microsoft Visual Studio\2022\Community",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\Community",
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
)

$vcvars = $null
$cmakeExtra = @()
$ninjaExtra = @()
foreach ($r in $vsRoots) {
    if (-not $vcvars) {
        $v = Join-Path $r "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $v) { $vcvars = $v }
    }
    $cmakeExtra += Join-Path $r "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    $ninjaExtra += Join-Path $r "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
}

$cmake = Find-Tool "cmake.exe" $cmakeExtra
$ninja = Find-Tool "ninja.exe" $ninjaExtra
if (-not $cmake) { throw "cmake.exe not found. Install Visual Studio Build Tools or CMake." }
if (-not $ninja) { throw "ninja.exe not found. Install Ninja or VS CMake tools." }
if (-not $vcvars) { throw "vcvars64.bat not found. Install Visual Studio 2019/2022 C++ Build Tools." }

$rocmRoot = $null
$rocmCandidates = @($env:ROCM_PATH, $env:HIP_PATH)
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if ($pyCmd) {
    $pyRoot = Split-Path -Parent (Split-Path -Parent $pyCmd.Source)
    $rocmCandidates += (Join-Path $pyRoot "Lib\site-packages\_rocm_sdk_devel")
}
$rocmCandidates += (Join-Path $RepoRoot "..\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel")
$rocmCandidates += (Join-Path $RepoRoot "..\..\ODC - OCTAQUANTA\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel")
foreach ($candidate in $rocmCandidates) {
    if ($candidate -and (Test-Path (Join-Path $candidate "lib\llvm\bin\clang++.exe"))) {
        $rocmRoot = (Resolve-Path $candidate).Path
        break
    }
}
$nvcc = Find-Tool "nvcc.exe" @()

# Detect backend if auto
if ($Backend -eq "auto") {
    $hasNv = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    $vcs   = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)
    $hasAmd = @($vcs | Where-Object { $_.Name -match "AMD|Radeon" }).Count -gt 0
    if ($hasNv -and $nvcc) {
        $Backend = "cuda"
    } elseif ($hasAmd -and $rocmRoot) {
        $Backend = "rocm"
    } else {
        $Backend = "cpu"
    }
}

Write-Host "[OctaQuanta Build] Backend=$Backend  CMake=$cmake  Ninja=$ninja  Jobs=$Jobs" -ForegroundColor Cyan

$cmakeArgs = New-Object System.Collections.Generic.List[string]
$buildDir  = ""

switch ($Backend) {
    "rocm" {
        if (-not $rocmRoot) { throw "ROCm SDK not found. Set ROCM_PATH or HIP_PATH." }
        if (-not $GfxArch) {
            if ($FatBuild) {
                $GfxArch = "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1151;gfx1200;gfx1201"
            } else {
                $vcs = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "AMD|Radeon" })
                $gName = if ($vcs.Count -gt 0) { [string]$vcs[0].Name } else { "" }
                if ($gName -match "9070|R9700") { $GfxArch = "gfx1201" }
                elseif ($gName -match "9060") { $GfxArch = "gfx1200" }
                elseif ($gName -match "7900|W7900|W7800") { $GfxArch = "gfx1100" }
                elseif ($gName -match "7800|7700") { $GfxArch = "gfx1101" }
                elseif ($gName -match "7600") { $GfxArch = "gfx1102" }
                elseif ($gName -match "6950|6900|6800|W6800") { $GfxArch = "gfx1030" }
                elseif ($gName -match "6750|6700") { $GfxArch = "gfx1031" }
                elseif ($gName -match "6650|6600") { $GfxArch = "gfx1032" }
                elseif ($gName -match "890M|880M|8060S|8050S") { $GfxArch = "gfx1151" }
                elseif ($gName -match "780M|760M|740M") { $GfxArch = "gfx1103" }
                else {
                    throw "Could not auto-detect ROCm gfx target for GPU '$gName'. Re-run with -GfxArch <gfxXXXX> or -FatBuild."
                }
            }
        }
        $buildDir = Join-Path $RepoRoot "build-hip-win-rel"
        $clang   = (Join-Path $rocmRoot "lib\llvm\bin\clang.exe") -replace "\\", "/"
        $clangxx = (Join-Path $rocmRoot "lib\llvm\bin\clang++.exe") -replace "\\", "/"
        $lld     = (Join-Path $rocmRoot "lib\llvm\bin\lld-link.exe") -replace "\\", "/"
        $rcRoot  = $rocmRoot -replace "\\", "/"
        $bcDir   = "$rcRoot/lib/llvm/amdgcn/bitcode"

        $cmakeArgs.Add("-S"); $cmakeArgs.Add($RepoRoot)
        $cmakeArgs.Add("-B"); $cmakeArgs.Add($buildDir)
        $cmakeArgs.Add("-G"); $cmakeArgs.Add("Ninja")
        $cmakeArgs.Add("-DCMAKE_BUILD_TYPE=Release")
        $cmakeArgs.Add("-DCMAKE_C_COMPILER=$clang")
        $cmakeArgs.Add("-DCMAKE_CXX_COMPILER=$clangxx")
        $cmakeArgs.Add("-DCMAKE_HIP_COMPILER=$clang")
        $cmakeArgs.Add("-DCMAKE_LINKER=$lld")
        $cmakeArgs.Add("-DCMAKE_PREFIX_PATH=$rcRoot")
        $cmakeArgs.Add("-DCMAKE_HIP_ARCHITECTURES=$GfxArch")
        $cmakeArgs.Add("-DGPU_TARGETS=$GfxArch")
        $cmakeArgs.Add("-DAMDGPU_TARGETS=$GfxArch")
        $cmakeArgs.Add("-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rcRoot")
        $cmakeArgs.Add("-DCMAKE_HIP_FLAGS=--rocm-path=$rcRoot --rocm-device-lib-path=$bcDir")
        $cmakeArgs.Add("-DGGML_HIP=ON")
        $cmakeArgs.Add("-DGGML_HIP_GRAPHS=ON")
        $cmakeArgs.Add("-DGGML_HIP_NO_VMM=ON")
        $cmakeArgs.Add("-DGGML_CUDA_NO_PEER_COPY=ON")
        $cmakeArgs.Add("-DGGML_CUDA_FA_ALL_QUANTS=OFF")
        $cmakeArgs.Add("-DGGML_NATIVE=OFF")
        $cmakeArgs.Add("-DBUILD_SHARED_LIBS=ON")
        $cmakeArgs.Add("-DLLAMA_BUILD_TESTS=OFF")
        $cmakeArgs.Add("-DLLAMA_BUILD_EXAMPLES=ON")
        $cmakeArgs.Add("-DLLAMA_CURL=OFF")
    }
    "cuda" {
        if (-not $nvcc) { throw "nvcc.exe not found. Install the NVIDIA CUDA Toolkit." }
        $buildDir = Join-Path $RepoRoot "build-cuda-win-rel"
        $cmakeArgs.Add("-S"); $cmakeArgs.Add($RepoRoot)
        $cmakeArgs.Add("-B"); $cmakeArgs.Add($buildDir)
        $cmakeArgs.Add("-G"); $cmakeArgs.Add("Ninja")
        $cmakeArgs.Add("-DCMAKE_BUILD_TYPE=Release")
        $cmakeArgs.Add("-DGGML_CUDA=ON")
        $cmakeArgs.Add("-DGGML_CUDA_NO_PEER_COPY=ON")
        $cmakeArgs.Add("-DBUILD_SHARED_LIBS=ON")
        $cmakeArgs.Add("-DLLAMA_BUILD_TESTS=OFF")
        $cmakeArgs.Add("-DLLAMA_BUILD_EXAMPLES=ON")
        $cmakeArgs.Add("-DLLAMA_CURL=OFF")
    }
    "cpu" {
        $buildDir = Join-Path $RepoRoot "build-cpu-win-rel"
        $cmakeArgs.Add("-S"); $cmakeArgs.Add($RepoRoot)
        $cmakeArgs.Add("-B"); $cmakeArgs.Add($buildDir)
        $cmakeArgs.Add("-G"); $cmakeArgs.Add("Ninja")
        $cmakeArgs.Add("-DCMAKE_BUILD_TYPE=Release")
        $cmakeArgs.Add("-DGGML_HIP=OFF")
        $cmakeArgs.Add("-DGGML_CUDA=OFF")
        $cmakeArgs.Add("-DGGML_NATIVE=OFF")
        $cmakeArgs.Add("-DGGML_AVX2=ON")
        $cmakeArgs.Add("-DGGML_FMA=ON")
        $cmakeArgs.Add("-DGGML_F16C=ON")
        $cmakeArgs.Add("-DBUILD_SHARED_LIBS=ON")
        $cmakeArgs.Add("-DLLAMA_BUILD_TESTS=OFF")
        $cmakeArgs.Add("-DLLAMA_BUILD_EXAMPLES=ON")
        $cmakeArgs.Add("-DLLAMA_CURL=OFF")
    }
}

Write-Host "BuildDir : $buildDir"
Write-Host "Configure: `"$cmake`" $($cmakeArgs -join ' ')"
if ($DryRun) {
    Write-Host "[DryRun] Skipping build." -ForegroundColor Yellow
    exit 0
}

$cmdFile = Join-Path $env:TEMP ("octaquanta-build-{0}.cmd" -f $Backend)
$pathExtra = ""
if ($Backend -eq "rocm" -and $rocmRoot) {
    $coreBin = Join-Path (Split-Path -Parent $rocmRoot) "_rocm_sdk_core\bin"
    $pathExtra = "set `"PATH=$rocmRoot\bin;$rocmRoot\lib\llvm\bin;$coreBin;%PATH%`""
}
$cmakeArgStr = ($cmakeArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join " "
$ninjaDir = Split-Path -Parent $ninja

$batLines = @(
    "@echo off",
    "chcp 65001 >nul",
    "call `"$vcvars`" >nul || exit /b 1",
    "set `"PATH=$ninjaDir;%PATH%`"",
    $pathExtra,
    "`"$cmake`" $cmakeArgStr || exit /b 1",
    "`"$cmake`" --build `"$buildDir`" --config Release --target llama-server llama-cli llama-bench llama-perplexity -j $Jobs || exit /b 1"
)
[System.IO.File]::WriteAllText($cmdFile, ($batLines -join "`r`n"), [System.Text.UTF8Encoding]::new($false))
try {
    & cmd.exe /c "`"$cmdFile`""
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed with exit code $LASTEXITCODE"
    }
    Write-Host "[OctaQuanta Build] SUCCESS: $buildDir\bin" -ForegroundColor Green
} finally {
    Remove-Item $cmdFile -Force -ErrorAction SilentlyContinue
}
