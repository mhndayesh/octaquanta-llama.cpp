<#
.SYNOPSIS
  Hardware auto-detecting CMake + Ninja builder for OctaQuanta llama.cpp on Windows.
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "rocm", "cuda", "sycl", "cpu")]
    [string]$Backend = "auto",
    [string]$GfxArch = "",
    [switch]$FatBuild,
    [switch]$DisableFaAllQuants,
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
if ($env:VIRTUAL_ENV) {
    $rocmCandidates += (Join-Path $env:VIRTUAL_ENV "Lib\site-packages\_rocm_sdk_devel")
}
if ($env:USERPROFILE) {
    $venvRoot = Join-Path $env:USERPROFILE ".venvs"
    if (Test-Path $venvRoot) {
        Get-ChildItem $venvRoot -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            $rocmCandidates += (Join-Path $_.FullName "Lib\site-packages\_rocm_sdk_devel")
        }
    }
}
$rocmCandidates += (Join-Path $RepoRoot "..\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel")
foreach ($candidate in $rocmCandidates) {
    if ($candidate -and (Test-Path (Join-Path $candidate "lib\llvm\bin\clang++.exe"))) {
        $rocmRoot = (Resolve-Path $candidate).Path
        break
    }
}
$nvcc = Find-Tool "nvcc.exe" @()
$oneapiExtra = @()
if ($env:ONEAPI_ROOT) {
    $oneapiExtra += (Join-Path $env:ONEAPI_ROOT "compiler\latest\bin")
}
$oneapiExtra += "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin"
$icx  = Find-Tool "icx.exe"  @($oneapiExtra | ForEach-Object { Join-Path $_ "icx.exe" })
$icpx = Find-Tool "icpx.exe" @($oneapiExtra | ForEach-Object { Join-Path $_ "icpx.exe" })

function Get-AmdGfxArch([string]$GpuName) {
    if ($GpuName -match "MI355|MI350") { return "gfx950" }
    if ($GpuName -match "MI325|MI300") { return "gfx942" }
    if ($GpuName -match "MI250|MI210") { return "gfx90a" }
    if ($GpuName -match "MI100") { return "gfx908" }
    if ($GpuName -match "MI50|MI60|Radeon VII") { return "gfx906" }
    if ($GpuName -match "9070|R9700") { return "gfx1201" }
    if ($GpuName -match "9060") { return "gfx1200" }
    if ($GpuName -match "7900|W7900|W7800") { return "gfx1100" }
    if ($GpuName -match "7800|7700") { return "gfx1101" }
    if ($GpuName -match "7600") { return "gfx1102" }
    if ($GpuName -match "6950|6900|6800|W6800") { return "gfx1030" }
    if ($GpuName -match "6750|6700") { return "gfx1031" }
    if ($GpuName -match "6650|6600") { return "gfx1032" }
    if ($GpuName -match "Radeon Pro 5600M") { return "gfx1011" }
    if ($GpuName -match "5700|5600") { return "gfx1010" }
    if ($GpuName -match "5500") { return "gfx1012" }
    if ($GpuName -match "890M|880M|8060S|8050S") { return "gfx1151" }
    if ($GpuName -match "780M|760M|740M") { return "gfx1103" }
    return ""
}

function Get-RegistryVramMap {
    $map = @{}
    $classPath = "HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    if (-not (Test-Path $classPath)) { return $map }
    Get-ChildItem $classPath -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.PSChildName -match "^\d{4}$") {
            try {
                $props = Get-ItemProperty $_.PSPath -ErrorAction Stop
                $desc  = if ($props.PSObject.Properties["DriverDesc"]) { [string]$props.DriverDesc } else { "" }
                $qw    = if ($props.PSObject.Properties["HardwareInformation.qwMemorySize"]) { $props."HardwareInformation.qwMemorySize" } else { $null }
                if ($desc -and $null -ne $qw) {
                    $bytes = 0L
                    if ($qw -is [byte[]]) {
                        if ($qw.Length -ge 8) { $bytes = [System.BitConverter]::ToInt64($qw, 0) }
                        elseif ($qw.Length -ge 4) { $bytes = [System.BitConverter]::ToUInt32($qw, 0) }
                    } else {
                        $bytes = [int64]$qw
                    }
                    if ($bytes -gt 0) {
                        $gb = [math]::Round($bytes / 1GB, 2)
                        if (-not $map.ContainsKey($desc) -or $gb -gt $map[$desc]) {
                            $map[$desc] = $gb
                        }
                    }
                }
            } catch { }
        }
    }
    return $map
}

function Get-RankedBuildGpus {
    $gpus = New-Object System.Collections.Generic.List[object]
    $nvSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvSmi) {
        try {
            $nvOut = & $nvSmi.Source --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null
            foreach ($line in @($nvOut)) {
                if ($line -and $line -match "^([^,]+),\s*(\d+)") {
                    $gpus.Add([PSCustomObject]@{
                        Vendor  = "NVIDIA"
                        Name    = $Matches[1].Trim()
                        VramGb  = [math]::Round([double]$Matches[2] / 1024.0, 2)
                        GfxArch = ""
                        IsNamed = $true
                    })
                }
            }
        } catch { }
    }
    $vramMap = Get-RegistryVramMap
    try {
        $vcs = @(Get-CimInstance Win32_VideoController -ErrorAction Stop)
        foreach ($vc in $vcs) {
            $name = ([string]$vc.Name).Trim()
            if (-not $name) { continue }
            if ($name -match "Basic Display|Indirect|Virtual|Parsec|Remote Desktop|Citrix|Meta|Miracast") { continue }
            $vendor = "Other"
            if ($name -match "AMD|Radeon") { $vendor = "AMD" }
            elseif ($name -match "NVIDIA|GeForce|RTX|GTX|Quadro|Tesla") { $vendor = "NVIDIA" }
            elseif ($name -match "Intel|Arc|Iris|UHD") { $vendor = "Intel" }
            if ($vendor -eq "NVIDIA" -and @($gpus | Where-Object { $_.Vendor -eq "NVIDIA" }).Count -gt 0) { continue }
            $vramGb = 0.0
            if ($vramMap.ContainsKey($name)) {
                $vramGb = $vramMap[$name]
            } elseif ($vc.AdapterRAM -and [uint64]$vc.AdapterRAM -gt 0) {
                $vramGb = [math]::Round([uint64]$vc.AdapterRAM / 1GB, 2)
            }
            $gfx = if ($vendor -eq "AMD") { Get-AmdGfxArch $name } else { "" }
            $isNamed = ($vendor -eq "NVIDIA") -or ($vendor -eq "AMD" -and $gfx -ne "" -and $name -notmatch "^AMD Radeon(\(TM\))? Graphics$")
            $gpus.Add([PSCustomObject]@{
                Vendor  = $vendor
                Name    = $name
                VramGb  = $vramGb
                GfxArch = $gfx
                IsNamed = $isNamed
            })
        }
    } catch { }
    return @($gpus.ToArray() | Sort-Object -Property @{ Expression = { if ($_.IsNamed) { 1 } else { 0 } }; Descending = $true }, @{ Expression = { $_.VramGb }; Descending = $true })
}

$rankedGpus = @(Get-RankedBuildGpus)

# Detect backend if auto (rank by highest-VRAM GPU with installed toolchain)
if ($Backend -eq "auto") {
    $Backend = "cpu"
    foreach ($g in $rankedGpus) {
        if ($g.Vendor -eq "NVIDIA" -and $nvcc) {
            $Backend = "cuda"
            break
        }
        if ($g.Vendor -eq "AMD" -and $rocmRoot -and ($g.GfxArch -ne "" -or $FatBuild)) {
            $Backend = "rocm"
            break
        }
        if ($g.Vendor -eq "Intel" -and $g.Name -match "Arc|Data Center|Flex|Max" -and $icx -and $icpx) {
            $Backend = "sycl"
            break
        }
    }
    if ($Backend -eq "cpu") {
        if ($nvcc -and @($rankedGpus | Where-Object { $_.Vendor -eq "NVIDIA" }).Count -gt 0) { $Backend = "cuda" }
        elseif ($rocmRoot -and @($rankedGpus | Where-Object { $_.Vendor -eq "AMD" }).Count -gt 0) { $Backend = "rocm" }
        elseif ($icx -and $icpx -and @($rankedGpus | Where-Object { $_.Vendor -eq "Intel" -and $_.Name -match "Arc|Data Center|Flex|Max" }).Count -gt 0) { $Backend = "sycl" }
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
                $amdRanked = @($rankedGpus | Where-Object { $_.Vendor -eq "AMD" })
                $primaryAmd = if ($amdRanked.Count -gt 0) { $amdRanked[0] } else { $null }
                if ($primaryAmd -and $primaryAmd.GfxArch) {
                    $GfxArch = $primaryAmd.GfxArch
                } else {
                    $gName = if ($primaryAmd) { $primaryAmd.Name } else { "" }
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
        $faAll = if ($DisableFaAllQuants) { "OFF" } else { "ON" }
        $cmakeArgs.Add("-DGGML_HIP=ON")
        $cmakeArgs.Add("-DGGML_HIP_GRAPHS=ON")
        $cmakeArgs.Add("-DGGML_HIP_NO_VMM=ON")
        $cmakeArgs.Add("-DGGML_CUDA_NO_PEER_COPY=ON")
        $cmakeArgs.Add("-DGGML_CUDA_FA_ALL_QUANTS=$faAll")
        $cmakeArgs.Add("-DGGML_NATIVE=OFF")
        $cmakeArgs.Add("-DBUILD_SHARED_LIBS=ON")
        $cmakeArgs.Add("-DLLAMA_BUILD_TESTS=OFF")
        $cmakeArgs.Add("-DLLAMA_BUILD_EXAMPLES=ON")
        $cmakeArgs.Add("-DLLAMA_CURL=OFF")
    }
    "cuda" {
        if (-not $nvcc) { throw "nvcc.exe not found. Install the NVIDIA CUDA Toolkit." }
        $faAll = if ($DisableFaAllQuants) { "OFF" } else { "ON" }
        $buildDir = Join-Path $RepoRoot "build-cuda-win-rel"
        $cmakeArgs.Add("-S"); $cmakeArgs.Add($RepoRoot)
        $cmakeArgs.Add("-B"); $cmakeArgs.Add($buildDir)
        $cmakeArgs.Add("-G"); $cmakeArgs.Add("Ninja")
        $cmakeArgs.Add("-DCMAKE_BUILD_TYPE=Release")
        $cmakeArgs.Add("-DGGML_CUDA=ON")
        $cmakeArgs.Add("-DGGML_CUDA_NO_PEER_COPY=ON")
        $cmakeArgs.Add("-DGGML_CUDA_FA_ALL_QUANTS=$faAll")
        $cmakeArgs.Add("-DBUILD_SHARED_LIBS=ON")
        $cmakeArgs.Add("-DLLAMA_BUILD_TESTS=OFF")
        $cmakeArgs.Add("-DLLAMA_BUILD_EXAMPLES=ON")
        $cmakeArgs.Add("-DLLAMA_CURL=OFF")
    }
    "sycl" {
        if (-not $icx -or -not $icpx) { throw "icx.exe / icpx.exe not found. Install Intel oneAPI DPC++ and source setvars.bat." }
        $buildDir = Join-Path $RepoRoot "build-sycl-win-rel"
        $icxPath  = $icx  -replace "\\", "/"
        $icpxPath = $icpx -replace "\\", "/"
        $cmakeArgs.Add("-S"); $cmakeArgs.Add($RepoRoot)
        $cmakeArgs.Add("-B"); $cmakeArgs.Add($buildDir)
        $cmakeArgs.Add("-G"); $cmakeArgs.Add("Ninja")
        $cmakeArgs.Add("-DCMAKE_BUILD_TYPE=Release")
        $cmakeArgs.Add("-DCMAKE_C_COMPILER=$icxPath")
        $cmakeArgs.Add("-DCMAKE_CXX_COMPILER=$icpxPath")
        $cmakeArgs.Add("-DGGML_SYCL=ON")
        $cmakeArgs.Add("-DGGML_SYCL_F16=ON")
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
    $sitePkg = Split-Path -Parent $rocmRoot
    $extraDirs = New-Object System.Collections.Generic.List[string]
    foreach ($d in @((Join-Path $rocmRoot "bin"), (Join-Path $rocmRoot "lib\llvm\bin"), (Join-Path $sitePkg "_rocm_sdk_core\bin"), (Join-Path $sitePkg "_rocm_sdk_libraries\bin"), (Join-Path $sitePkg "torch\lib"))) {
        if ((Test-Path $d) -and -not $extraDirs.Contains($d)) { $extraDirs.Add($d) }
    }
    Get-ChildItem $sitePkg -Directory -Filter "_rocm_sdk_libraries_*" -ErrorAction SilentlyContinue | ForEach-Object {
        $b = Join-Path $_.FullName "bin"
        if ((Test-Path $b) -and -not $extraDirs.Contains($b)) { $extraDirs.Add($b) }
    }
    if ($extraDirs.Count -gt 0) {
        $pathExtra = "set `"PATH=$($extraDirs -join ';');%PATH%`""
    }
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
    if ($Backend -eq "rocm" -and $GfxArch) {
        $binOut = Join-Path $buildDir "bin"
        if (Test-Path $binOut) {
            [System.IO.File]::WriteAllText((Join-Path $binOut "rocm-targets.txt"), $GfxArch, [System.Text.UTF8Encoding]::new($false))
        }
    }
    Write-Host "[OctaQuanta Build] SUCCESS: $buildDir\bin" -ForegroundColor Green
} finally {
    Remove-Item $cmdFile -Force -ErrorAction SilentlyContinue
}
