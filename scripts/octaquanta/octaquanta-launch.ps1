<#
.SYNOPSIS
  Hardware auto-detecting launcher for OctaQuanta (ODCE8) llama-server.

.DESCRIPTION
  Detects CPU, RAM, and GPU (AMD ROCm / NVIDIA CUDA / Intel / CPU), selects
  the best available llama-server.exe binary, discovers or downloads a Qwen4
  OctaQuanta GGUF model, applies tuned flags, starts llama-server, waits for
  /health, and opens the built-in Web Chat UI in the default browser.
#>
[CmdletBinding()]
param(
    [string]$Model = "",
    [ValidateSet("auto", "rocm", "cuda", "sycl", "cpu")]
    [string]$Backend = "auto",
    [int]$Port = 8080,
    [int]$Ctx = 4096,
    [int]$GpuLayers = 99,
    [switch]$NoBrowser,
    [switch]$DetectOnly,
    [switch]$DryRun,
    [switch]$NoMtp,
    [string]$ModelsDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Determine package/repo root (two levels up from scripts\octaquanta\)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir   = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
if (-not $ModelsDir) {
    $ModelsDir = Join-Path $RootDir "models"
}

$HF_BASE      = "https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF/resolve/main"
$HF_MUSE_BASE = "https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF/resolve/main"
$HF_VARIANTS = @(
    @{
        Key    = "muse15_s4k"
        RepoBase = $HF_MUSE_BASE
        Label  = "muse15_s4k                      (14.80 GB / 13.78 GiB) - Muse-Glimmer-1.5-30B 4-bit S4_K (6.776 PPL, beats Meta INT4!)"
        Shards = @("muse15_s4k.gguf")
    },
    @{
        Key    = "muse15_qtip30" # gitleaks:allow
        RepoBase = $HF_MUSE_BASE
        Label  = "muse15_qtip30                   (11.68 GB / 10.87 GiB) - Muse-Glimmer-1.5-30B QTIP-3.0 (6.952 PPL, 1x 16 GB)"
        Shards = @("muse15_qtip30.gguf")
    },
    @{
        Key    = "muse15_qtip_mix" # gitleaks:allow
        RepoBase = $HF_MUSE_BASE
        Label  = "muse15_qtip_mix                 (10.94 GB / 10.19 GiB) - Muse-Glimmer-1.5-30B 2.5/3.0 Mix (7.044 PPL, 1x 16 GB)"
        Shards = @("muse15_qtip_mix.gguf")
    },
    @{
        Key    = "muse15_qtip25" # gitleaks:allow
        RepoBase = $HF_MUSE_BASE
        Label  = "muse15_qtip25                   (10.11 GB / 9.42 GiB)  - Muse-Glimmer-1.5-30B QTIP-2.5 (7.251 PPL, 1x 16 GB)"
        Shards = @("muse15_qtip25.gguf")
    },
    @{
        Key    = "muse15_e8p12"
        RepoBase = $HF_MUSE_BASE
        Label  = "muse15_e8p12                    (8.55 GB / 7.96 GiB)   - Muse-Glimmer-1.5-30B E8P12 2-bit (fastest 1,250/44.2 t/s!)"
        Shards = @("muse15_e8p12.gguf")
    },
    @{
        Key    = "qwen4_v5_mix_e8p12_qtip30"
        Label  = "qwen4_v5_mix_e8p12_qtip30       (25.8 GB total, 14.3 GB s1) - Best 1x 16 GB all-rounder (7.331 PPL)"
        Shards = @(
            "qwen4_v5_mix_e8p12_qtip30/qwen4_v5_mix_e8p12_qtip30-00001-of-00002.gguf",
            "qwen4_v5_mix_e8p12_qtip30/qwen4_v5_mix_e8p12_qtip30-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_e8p12"
        Label  = "qwen4_v5_e8p12                  (24.0 GB total, 12.5 GB s1) - Fastest/smallest 1x 16 GB (100.2 t/s MTP)"
        Shards = @(
            "qwen4_v5_e8p12/qwen4_v5_e8p12-00001-of-00002.gguf",
            "qwen4_v5_e8p12/qwen4_v5_e8p12-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_qtip25"
        Label  = "qwen4_v5_qtip25                 (26.0 GB total, 14.5 GB s1) - Best 1x 16 GB WT2 PPL (7.299)"
        Shards = @(
            "qwen4_v5_qtip25/qwen4_v5_qtip25-00001-of-00002.gguf",
            "qwen4_v5_qtip25/qwen4_v5_qtip25-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_qtip30"
        Label  = "qwen4_v5_qtip30                 (28.0 GB total, 16.5 GB s1) - Near-FP8 (7.237 PPL, 24 GB+ / 2x 16 GB -sm layer)"
        Shards = @(
            "qwen4_v5_qtip30/qwen4_v5_qtip30-00001-of-00002.gguf",
            "qwen4_v5_qtip30/qwen4_v5_qtip30-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_mix_e8p12_qtip30_mtp25"
        Label  = "qwen4_v5_mix_e8p12_qtip30_mtp25 (25.5 GB total, 14.1 GB s1) - Mix calibrated MTP (-283 MB, 54% accept)"
        Shards = @(
            "qwen4_v5_mix_e8p12_qtip30_mtp25/qwen4_v5_mix_e8p12_qtip30_mtp25-00001-of-00002.gguf",
            "qwen4_v5_mix_e8p12_qtip30_mtp25/qwen4_v5_mix_e8p12_qtip30_mtp25-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_e8p12_mtp25"
        Label  = "qwen4_v5_e8p12_mtp25            (23.7 GB total, 12.2 GB s1) - E8P12 calibrated MTP (-283 MB VRAM)"
        Shards = @(
            "qwen4_v5_e8p12_mtp25/qwen4_v5_e8p12_mtp25-00001-of-00002.gguf",
            "qwen4_v5_e8p12_mtp25/qwen4_v5_e8p12_mtp25-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_qtip25_mtp25"
        Label  = "qwen4_v5_qtip25_mtp25           (25.7 GB total, 14.2 GB s1) - QTIP-2.5 calibrated MTP (97.6 t/s, 67% accept)"
        Shards = @(
            "qwen4_v5_qtip25_mtp25/qwen4_v5_qtip25_mtp25-00001-of-00002.gguf",
            "qwen4_v5_qtip25_mtp25/qwen4_v5_qtip25_mtp25-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_ultra"
        Label  = "qwen4_v5_ultra                  (31.8 GB total, 20.3 GB s1) - 4-bit S4_K, beats FP8 (7.166 PPL, 24 GB+ / 2x 16 GB -sm layer)"
        Shards = @(
            "qwen4_v5_ultra/qwen4_v5_ultra-00001-of-00002.gguf",
            "qwen4_v5_ultra/qwen4_v5_ultra-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_fast_mix"
        Label  = "qwen4_v5_fast_mix               (25.6 GB total, 14.1 GB s1) - E8P12+S4_K, fastest 1x 16 GB MTP (109.9 t/s, 7.374 PPL)"
        Shards = @(
            "qwen4_v5_fast_mix/qwen4_v5_fast_mix-00001-of-00002.gguf",
            "qwen4_v5_fast_mix/qwen4_v5_fast_mix-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_ultra_lite"
        Label  = "qwen4_v5_ultra_lite             (29.3 GB total, 17.8 GB s1) - QTIP-3.0+S4_K, beats FP8 (7.199 PPL, 87.0 t/s MTP2, 24 GB+ / 2x 16 GB)"
        Shards = @(
            "qwen4_v5_ultra_lite/qwen4_v5_ultra_lite-00001-of-00002.gguf",
            "qwen4_v5_ultra_lite/qwen4_v5_ultra_lite-00002-of-00002.gguf"
        )
    },
    @{
        Key    = "qwen4_v5_qtip30_mtp25"
        Label  = "qwen4_v5_qtip30_mtp25           (27.7 GB total, 16.2 GB s1) - QTIP-3.0 calibrated MTP (61.0 t/s 2x GPU, 63% accept)"
        Shards = @(
            "qwen4_v5_qtip30_mtp25/qwen4_v5_qtip30_mtp25-00001-of-00002.gguf",
            "qwen4_v5_qtip30_mtp25/qwen4_v5_qtip30_mtp25-00002-of-00002.gguf"
        )
    }
)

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
    # Win32_VideoController.AdapterRAM overflows uint32 above 4 GiB.
    # Read 64-bit HardwareInformation.qwMemorySize from Display class keys instead.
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
            } catch {
                # Ignore unreadable subkeys
            }
        }
    }
    return $map
}

function Get-OctaQuantaHardware {
    $cpuName  = "Unknown CPU"
    $physCores = [Environment]::ProcessorCount
    $logCores  = [Environment]::ProcessorCount
    $ramTotalGb = 0.0
    $ramFreeGb  = 0.0

    try {
        $cpus = @(Get-CimInstance Win32_Processor -ErrorAction Stop)
        if ($cpus.Count -gt 0) {
            $cpuName   = ($cpus[0].Name).Trim()
            $physSum   = ($cpus | Measure-Object -Property NumberOfCores -Sum).Sum
            $logSum    = ($cpus | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum
            if ($physSum -gt 0) { $physCores = [int]$physSum }
            if ($logSum  -gt 0) { $logCores  = [int]$logSum }
        }
    } catch { }

    try {
        $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
        $ramTotalGb = [math]::Round(($os.TotalVisibleMemorySize * 1KB) / 1GB, 2)
        $ramFreeGb  = [math]::Round(($os.FreePhysicalMemory * 1KB) / 1GB, 2)
    } catch { }

    $gpus = New-Object System.Collections.Generic.List[object]

    # 1. Probe NVIDIA via nvidia-smi (most accurate VRAM + exact CUDA device index)
    $nvSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvSmi) {
        try {
            $nvOut = & $nvSmi.Source --query-gpu=index,name,memory.total --format=csv,noheader,nounits 2>$null
            foreach ($line in @($nvOut)) {
                if ($line -and $line -match "^\s*(\d+),\s*([^,]+),\s*(\d+)") {
                    $gIdx  = [int]$Matches[1]
                    $gName = $Matches[2].Trim()
                    $gGb   = [math]::Round([double]$Matches[3] / 1024.0, 2)
                    $gpus.Add([PSCustomObject]@{
                        Vendor      = "NVIDIA"
                        Name        = $gName
                        VramGb      = $gGb
                        GfxArch     = ""
                        DeviceIndex = $gIdx
                    })
                }
            }
        } catch { }
    }

    # 2. Probe Win32_VideoController + 64-bit registry VRAM
    $vramMap = Get-RegistryVramMap
    $amdIdx = 0
    $nvIdx = 0
    $otherIdx = 0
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

            # Skip NVIDIA duplicates if already populated from nvidia-smi
            if ($vendor -eq "NVIDIA" -and @($gpus | Where-Object { $_.Vendor -eq "NVIDIA" }).Count -gt 0) {
                continue
            }

            $vramGb = 0.0
            if ($vramMap.ContainsKey($name)) {
                $vramGb = $vramMap[$name]
            } elseif ($vc.AdapterRAM -and [uint64]$vc.AdapterRAM -gt 0) {
                $vramGb = [math]::Round([uint64]$vc.AdapterRAM / 1GB, 2)
            }

            $devIdx = 0
            if ($vendor -eq "AMD") { $devIdx = $amdIdx; $amdIdx++ }
            elseif ($vendor -eq "NVIDIA") { $devIdx = $nvIdx; $nvIdx++ }
            else { $devIdx = $otherIdx; $otherIdx++ }

            $gfx = if ($vendor -eq "AMD") { Get-AmdGfxArch $name } else { "" }
            $gpus.Add([PSCustomObject]@{
                Vendor      = $vendor
                Name        = $name
                VramGb      = $vramGb
                GfxArch     = $gfx
                DeviceIndex = $devIdx
            })
        }
    } catch { }

    [object[]]$gpuArray = @($gpus.ToArray() | Sort-Object -Property `
        @{ Expression = { if (($_.Vendor -eq "NVIDIA") -or ($_.Vendor -eq "AMD" -and $_.GfxArch -ne "" -and $_.Name -notmatch "^AMD Radeon(\(TM\))? Graphics$")) { 1 } else { 0 } }; Descending = $true }, `
        @{ Expression = { $_.VramGb }; Descending = $true })
    return [PSCustomObject]@{
        CpuName       = $cpuName
        PhysicalCores = $physCores
        LogicalCores  = $logCores
        RamTotalGb    = $ramTotalGb
        RamFreeGb     = $ramFreeGb
        Gpus          = $gpuArray
    }
}

function Get-RocmRuntimeDirs([string]$ServerExe) {
    $dirs = New-Object System.Collections.Generic.List[string]
    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $addDir = {
        param([string]$Candidate)
        if ([string]::IsNullOrWhiteSpace($Candidate)) { return }
        if (Test-Path $Candidate) {
            try {
                $full = (Resolve-Path $Candidate -ErrorAction Stop).Path
                if ($seen.Add($full)) { $dirs.Add($full) }
            } catch { }
        }
    }

    $roots = New-Object System.Collections.Generic.List[string]
    if ($ServerExe) {
        $binDir = Split-Path -Parent $ServerExe
        $buildDir = Split-Path -Parent $binDir
        $cachePath = Join-Path $buildDir "CMakeCache.txt"
        if (Test-Path $cachePath) {
            try {
                Get-Content $cachePath -ErrorAction Stop | ForEach-Object {
                    if ($_ -match '^CMAKE_HIP_COMPILER_ROCM_ROOT:[^=]*=(.+)$') {
                        $roots.Add($Matches[1].Trim())
                    } elseif ($_ -match '^CMAKE_PREFIX_PATH:[^=]*=(.+)$') {
                        foreach ($p in ($Matches[1].Trim() -split ';')) {
                            if ($p) { $roots.Add($p.Trim()) }
                        }
                    }
                }
            } catch { }
        }
    }
    $hasDllOnSearchPath = {
        param([string]$DllName, [string[]]$ExtraDirs)
        foreach ($d in $ExtraDirs) {
            if ($d -and (Test-Path (Join-Path $d $DllName))) { return $true }
        }
        foreach ($d in ($env:PATH -split ';')) {
            if ($d -and (Test-Path (Join-Path $d $DllName))) { return $true }
        }
        return $false
    }

    $binDir = if ($ServerExe) { Split-Path -Parent $ServerExe } else { "" }
    $baseCheckDirs = @()
    if ($binDir) { $baseCheckDirs += $binDir }
    foreach ($r in $roots) {
        $norm = $r -replace '/', '\'
        & $addDir (Join-Path $norm "bin")
        & $addDir (Join-Path $norm "lib\llvm\bin")
        $parent = Split-Path -Parent $norm
        if ($parent -and (Test-Path $parent)) {
            & $addDir (Join-Path $parent "_rocm_sdk_core\bin")
            & $addDir (Join-Path $parent "_rocm_sdk_core\lib\llvm\bin")
            & $addDir (Join-Path $parent "_rocm_sdk_devel\bin")
            & $addDir (Join-Path $parent "_rocm_sdk_libraries\bin")
            & $addDir (Join-Path $parent "torch\lib")
            Get-ChildItem $parent -Directory -Filter "_rocm_sdk_libraries_*" -ErrorAction SilentlyContinue | ForEach-Object {
                & $addDir (Join-Path $_.FullName "bin")
            }
        }
    }

    $needFallback = (-not (& $hasDllOnSearchPath "amdhip64_7.dll" ($baseCheckDirs + $dirs.ToArray()))) -or
                    (-not (& $hasDllOnSearchPath "hipblas.dll" ($baseCheckDirs + $dirs.ToArray())))
    if ($needFallback) {
        $fallbackRoots = New-Object System.Collections.Generic.List[string]
        foreach ($envRoot in @($env:ROCM_PATH, $env:HIP_PATH)) {
            if ($envRoot) { $fallbackRoots.Add($envRoot) }
        }
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($pyCmd) {
            $pyDir = Split-Path -Parent $pyCmd.Source
            $pyLeaf = Split-Path -Leaf $pyDir
            $pyRoot = if ($pyLeaf -ieq "Scripts") { Split-Path -Parent $pyDir } else { $pyDir }
            $fallbackRoots.Add((Join-Path $pyRoot "Lib\site-packages\_rocm_sdk_devel"))
            $fallbackRoots.Add((Join-Path $pyRoot "Lib\site-packages\_rocm_sdk_core"))
        }
        if ($env:VIRTUAL_ENV) {
            $fallbackRoots.Add((Join-Path $env:VIRTUAL_ENV "Lib\site-packages\_rocm_sdk_devel"))
            $fallbackRoots.Add((Join-Path $env:VIRTUAL_ENV "Lib\site-packages\_rocm_sdk_core"))
        }
        if ($env:USERPROFILE) {
            $venvRoot = Join-Path $env:USERPROFILE ".venvs"
            if (Test-Path $venvRoot) {
                Get-ChildItem $venvRoot -Directory -ErrorAction SilentlyContinue | ForEach-Object {
                    $fallbackRoots.Add((Join-Path $_.FullName "Lib\site-packages\_rocm_sdk_devel"))
                    $fallbackRoots.Add((Join-Path $_.FullName "Lib\site-packages\_rocm_sdk_core"))
                }
            }
        }
        foreach ($r in $fallbackRoots) {
            $norm = $r -replace '/', '\'
            & $addDir (Join-Path $norm "bin")
            & $addDir (Join-Path $norm "lib\llvm\bin")
            $parent = Split-Path -Parent $norm
            if ($parent -and (Test-Path $parent)) {
                & $addDir (Join-Path $parent "_rocm_sdk_core\bin")
                & $addDir (Join-Path $parent "_rocm_sdk_core\lib\llvm\bin")
                & $addDir (Join-Path $parent "_rocm_sdk_devel\bin")
                & $addDir (Join-Path $parent "_rocm_sdk_libraries\bin")
                & $addDir (Join-Path $parent "torch\lib")
                Get-ChildItem $parent -Directory -Filter "_rocm_sdk_libraries_*" -ErrorAction SilentlyContinue | ForEach-Object {
                    & $addDir (Join-Path $_.FullName "bin")
                }
            }
        }
    }
    return @($dirs.ToArray())
}

function Find-BackendServer([string]$Name) {
    $candidates = @()
    switch ($Name) {
        "rocm" {
            $candidates = @(
                (Join-Path $RootDir "bin\rocm\llama-server.exe"),
                (Join-Path $RootDir "build-hip-win-rel\bin\llama-server.exe"),
                (Join-Path $RootDir "build-hip-win-rdna234\bin\llama-server.exe"),
                (Join-Path $RootDir "build-hip-win\bin\llama-server.exe")
            )
        }
        "cuda" {
            $candidates = @(
                (Join-Path $RootDir "bin\cuda\llama-server.exe"),
                (Join-Path $RootDir "build-cuda-win-rel\bin\llama-server.exe"),
                (Join-Path $RootDir "build-cuda-win\bin\llama-server.exe")
            )
        }
        "sycl" {
            $candidates = @(
                (Join-Path $RootDir "bin\sycl\llama-server.exe"),
                (Join-Path $RootDir "build-sycl-win-rel\bin\llama-server.exe"),
                (Join-Path $RootDir "build-sycl-win\bin\llama-server.exe")
            )
        }
        "cpu" {
            $candidates = @(
                (Join-Path $RootDir "bin\cpu\llama-server.exe"),
                (Join-Path $RootDir "build-cpu-win-rel\bin\llama-server.exe"),
                (Join-Path $RootDir "build-cpu-win\bin\llama-server.exe"),
                (Join-Path $RootDir "llama-server.exe")
            )
        }
    }
    foreach ($p in $candidates) {
        if (Test-Path $p) { return (Resolve-Path $p).Path }
    }
    return $null
}

function Get-SourceBuildGfxArch([string]$ServerExe) {
    # Source builds live at <build>\bin\llama-server.exe with CMakeCache.txt at <build>\CMakeCache.txt
    # Bundled multi-arch releases may ship rocm-targets.txt next to llama-server.exe
    $binDir   = Split-Path -Parent $ServerExe
    $manifest = Join-Path $binDir "rocm-targets.txt"
    if (Test-Path $manifest) {
        return (Get-Content $manifest -Raw -ErrorAction SilentlyContinue).Trim()
    }
    $buildDir = Split-Path -Parent $binDir
    $cache    = Join-Path $buildDir "CMakeCache.txt"
    if (-not (Test-Path $cache)) { return "" }
    $line = Select-String -Path $cache -Pattern "^CMAKE_HIP_ARCHITECTURES:[^=]*=(.+)$" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($line) { return $line.Matches[0].Groups[1].Value.Trim() }
    return ""
}

function Resolve-OctaQuantaBinary([object]$Hw, [string]$Requested) {
    $rocmExe = Find-BackendServer "rocm"
    $cudaExe = Find-BackendServer "cuda"
    $syclExe = Find-BackendServer "sycl"
    $cpuExe  = Find-BackendServer "cpu"

    $amdGfx1201 = @($Hw.Gpus | Where-Object { $_.Vendor -eq "AMD" -and $_.GfxArch -eq "gfx1201" })
    $amdAny     = @($Hw.Gpus | Where-Object { $_.Vendor -eq "AMD" })
    $nvAny      = @($Hw.Gpus | Where-Object { $_.Vendor -eq "NVIDIA" })
    $intelAny   = @($Hw.Gpus | Where-Object { $_.Vendor -eq "Intel" -and $_.Name -match "Arc|Data Center|Flex|Max" })

    if ($Requested -ne "auto") {
        $chosen = Find-BackendServer $Requested
        if (-not $chosen) {
            throw "Requested backend '$Requested' binary (llama-server.exe) was not found under $RootDir."
        }
        $gpuObj = $null
        if ($Requested -eq "rocm" -and $amdAny.Count -gt 0) { $gpuObj = $amdAny[0] }
        elseif ($Requested -eq "cuda" -and $nvAny.Count -gt 0) { $gpuObj = $nvAny[0] }
        elseif ($Requested -eq "sycl" -and $intelAny.Count -gt 0) { $gpuObj = $intelAny[0] }
        return [PSCustomObject]@{
            Backend = $Requested
            Exe     = $chosen
            Gpu     = $gpuObj
            Note    = "Manually selected backend '$Requested'"
        }
    }

    $builtTargets = ""
    $amdMatched = $null
    if ($amdAny.Count -gt 0 -and $rocmExe) {
        $builtTargets = Get-SourceBuildGfxArch $rocmExe
        if ($builtTargets) {
            foreach ($g in $amdAny) {
                if ($g.GfxArch -and $builtTargets -match [regex]::Escape($g.GfxArch)) {
                    $amdMatched = $g
                    break
                }
            }
        }
        if (-not $amdMatched -and $amdGfx1201.Count -gt 0 -and -not $builtTargets) {
            $amdMatched = $amdGfx1201[0]
        }
    }
    $nvMatched = if ($nvAny.Count -gt 0 -and $cudaExe) { $nvAny[0] } else { $null }

    if ($amdMatched -and $nvMatched) {
        if ($amdMatched.VramGb -ge $nvMatched.VramGb) {
            return [PSCustomObject]@{
                Backend = "rocm"
                Exe     = $rocmExe
                Gpu     = $amdMatched
                Note    = "Matched AMD $($amdMatched.GfxArch) ($($amdMatched.VramGb) GB) with ROCm binary ($builtTargets)"
            }
        }
        return [PSCustomObject]@{
            Backend = "cuda"
            Exe     = $cudaExe
            Gpu     = $nvMatched
            Note    = "Matched NVIDIA ($($nvMatched.VramGb) GB) with CUDA binary"
        }
    }
    if ($amdMatched) {
        $tNote = if ($builtTargets) { " ($builtTargets)" } else { "" }
        return [PSCustomObject]@{
            Backend = "rocm"
            Exe     = $rocmExe
            Gpu     = $amdMatched
            Note    = "Matched AMD $($amdMatched.GfxArch) with ROCm binary$tNote"
        }
    }
    if ($nvMatched) {
        return [PSCustomObject]@{
            Backend = "cuda"
            Exe     = $cudaExe
            Gpu     = $nvMatched
            Note    = "Matched NVIDIA GPU with CUDA binary"
        }
    }
    if ($intelAny.Count -gt 0 -and $syclExe) {
        return [PSCustomObject]@{
            Backend = "sycl"
            Exe     = $syclExe
            Gpu     = $intelAny[0]
            Note    = "Matched Intel Arc/XPU GPU with SYCL binary (host-emulated parity verified & CI-wired)"
        }
    }

    $note = "Using universal CPU (AVX2) backend"
    if ($nvAny.Count -gt 0 -and -not $cudaExe) {
        $note = "NVIDIA GPU detected, but no CUDA binary is bundled in this ZIP; falling back to CPU (run scripts\octaquanta\octaquanta-build.ps1 from source for CUDA)."
    } elseif ($intelAny.Count -gt 0 -and -not $syclExe) {
        $note = "Intel Arc/XPU GPU detected, but no SYCL binary is bundled in this ZIP; falling back to CPU (run scripts\octaquanta\octaquanta-build.ps1 -Backend sycl from source for native Intel SYCL)."
    } elseif ($amdAny.Count -gt 0 -and -not $amdMatched) {
        $tgtLabel = if ($builtTargets) { $builtTargets } else { "none" }
        $note = "AMD GPU ($($amdAny[0].Name)) does not match ROCm build targets ($tgtLabel); falling back to CPU (run scripts\octaquanta\octaquanta-build.ps1 from source to target your GPU)."
    } elseif (-not $rocmExe -and -not $cudaExe -and -not $cpuExe) {
        return $null
    }

    if ($cpuExe) {
        return [PSCustomObject]@{
            Backend = "cpu"
            Exe     = $cpuExe
            Gpu     = $null
            Note    = $note
        }
    }
    if ($rocmExe) {
        return [PSCustomObject]@{
            Backend = "rocm"
            Exe     = $rocmExe
            Gpu     = $(if ($amdAny.Count -gt 0) { $amdAny[0] } else { $null })
            Note    = "No CPU binary found; using ROCm binary"
        }
    }
    return $null
}

function Find-LocalModels {
    $searchRoots = @($ModelsDir, $RootDir)
    if ($env:USERPROFILE) {
        $lmPath = Join-Path $env:USERPROFILE ".lmstudio\models\octaquanta"
        if (Test-Path $lmPath) { $searchRoots += $lmPath }
    }
    $found = New-Object System.Collections.Generic.List[string]
    $seen  = @{}
    foreach ($sr in $searchRoots) {
        if (-not (Test-Path $sr)) { continue }
        $depth = if ($sr -eq $RootDir) { 2 } else { 4 }
        $files = Get-ChildItem -Path $sr -Filter "*.gguf" -Recurse -Depth $depth -ErrorAction SilentlyContinue
        foreach ($f in $files) {
            # Skip non-primary shards (keep 00001-of-NNNNN and single-file GGUFs)
            if ($f.Name -match "-\d{5}-of-\d{5}\.gguf$" -and $f.Name -notmatch "-00001-of-\d{5}\.gguf$") {
                continue
            }
            $full = $f.FullName
            if (-not $seen.ContainsKey($full.ToLower())) {
                $seen[$full.ToLower()] = $true
                $found.Add($full)
            }
        }
    }
    return @($found)
}

function Invoke-HfVariantDownload([hashtable]$Variant) {
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if (-not $curl) {
        throw "curl.exe not found. Please download manually from https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF"
    }
    $base = if ($Variant.ContainsKey("RepoBase") -and $Variant.RepoBase) { $Variant.RepoBase } else { $HF_BASE }
    $destFolder = Join-Path $ModelsDir $Variant.Key
    New-Item -ItemType Directory -Force -Path $destFolder | Out-Null
    Write-Host ""
    Write-Host "[Download] Fetching $($Variant.Key) into $destFolder ..." -ForegroundColor Cyan
    foreach ($rel in $Variant.Shards) {
        $url  = "$base/$rel"
        $file = Split-Path -Leaf $rel
        $out  = Join-Path $destFolder $file
        Write-Host "  -> $file"
        & $curl.Source -L -C - --fail --progress-bar -o $out $url
        if ($LASTEXITCODE -ne 0) {
            throw "Failed downloading $url (curl exit $LASTEXITCODE). Re-run to resume."
        }
    }
    $firstShard = Join-Path $destFolder (Split-Path -Leaf $Variant.Shards[0])
    Write-Host "[Download] Done: $firstShard" -ForegroundColor Green
    return $firstShard
}

function Select-ModelPath([string]$ExplicitModel) {
    if ($ExplicitModel) {
        if (-not (Test-Path $ExplicitModel)) {
            throw "Model file not found: $ExplicitModel"
        }
        return (Resolve-Path $ExplicitModel).Path
    }

    $local = @(Find-LocalModels)
    Write-Host ""
    Write-Host "=== Select Model ===" -ForegroundColor Cyan
    if ($resolved -and $resolved.Gpu) {
        $vGb = [double]$resolved.Gpu.VramGb
        $dCnt = @($hw.Gpus | Where-Object { $_.Vendor -eq $resolved.Gpu.Vendor -and $_.VramGb -ge 4 }).Count
        $rec = if ($vGb -ge 22.0 -or ($dCnt -ge 2 -and $vGb -ge 15.0)) {
            "qwen4_v5_ultra / qwen4_v5_qtip30 (MoE) or muse15_s4k (Dense, beats Meta INT4!)"
        } elseif ($vGb -ge 14.5) {
            "muse15_s4k / muse15_e8p12 (Dense 30B) or qwen4_v5_mix_e8p12_qtip30 / qwen4_v5_qtip25 (MoE 35B) - all fit 1x 16 GB VRAM"
        } else {
            "muse15_e8p12 (7.96 GiB Dense) or qwen4_v5_e8p12_mtp25 (smallest VRAM footprint for <=12 GB cards)"
        }
        Write-Host ("[Recommended for your hardware] {0}" -f $rec) -ForegroundColor DarkCyan
    }
    $idx = 1
    $choices = @()
    foreach ($m in $local) {
        $szGb = [math]::Round((Get-Item $m).Length / 1GB, 2)
        Write-Host ("  [{0}] Local: {1}  ({2} GB shard)" -f $idx, (Split-Path -Leaf $m), $szGb)
        $choices += @{ Type = "local"; Value = $m }
        $idx++
    }
    foreach ($v in $HF_VARIANTS) {
        Write-Host ("  [{0}] Download: {1}" -f $idx, $v.Label)
        $choices += @{ Type = "download"; Value = $v }
        $idx++
    }
    Write-Host ("  [{0}] Enter custom .gguf path" -f $idx)
    $choices += @{ Type = "custom"; Value = $null }

    while ($true) {
        $raw = Read-Host "Enter choice (1-$($choices.Count))"
        $num = 0
        if ([int]::TryParse($raw, [ref]$num) -and $num -ge 1 -and $num -le $choices.Count) {
            $sel = $choices[$num - 1]
            switch ($sel.Type) {
                "local"    { return $sel.Value }
                "download" { return (Invoke-HfVariantDownload $sel.Value) }
                "custom"   {
                    $custom = (Read-Host "Full path to .gguf file").Trim('"')
                    if (Test-Path $custom) { return (Resolve-Path $custom).Path }
                    Write-Host "File not found: $custom" -ForegroundColor Yellow
                }
            }
        } else {
            Write-Host "Please enter a number between 1 and $($choices.Count)." -ForegroundColor Yellow
        }
    }
}

# --- Main ---
Write-Host ""
Write-Host "=====================================================" -ForegroundColor DarkCyan
Write-Host "  OctaQuanta (ODCE8) - Auto-Detect Chat Launcher" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor DarkCyan

$hw = Get-OctaQuantaHardware
Write-Host ("CPU : {0} ({1} cores / {2} threads)" -f $hw.CpuName, $hw.PhysicalCores, $hw.LogicalCores)
Write-Host ("RAM : {0} GB total ({1} GB free)" -f $hw.RamTotalGb, $hw.RamFreeGb)
if ($hw.Gpus.Count -eq 0) {
    Write-Host "GPU : None detected"
} else {
    foreach ($g in $hw.Gpus) {
        $archText = if ($g.GfxArch) { " [$($g.GfxArch)]" } else { "" }
        $vramText = if ($g.VramGb -gt 0) { " ($($g.VramGb) GB VRAM)" } else { "" }
        Write-Host ("GPU : [{0}] {1}{2}{3}" -f $g.Vendor, $g.Name, $vramText, $archText)
    }
}

$resolved = Resolve-OctaQuantaBinary $hw $Backend
if (-not $resolved) {
    Write-Host ""
    Write-Host "[Error] No compiled llama-server.exe found." -ForegroundColor Red
    $buildScript = Join-Path $ScriptDir "octaquanta-build.ps1"
    if (Test-Path $buildScript) {
        Write-Host "Run $buildScript to auto-build for your PC." -ForegroundColor Yellow
    }
    exit 1
}

Write-Host ""
Write-Host ("Backend : {0} ({1})" -f $resolved.Backend.ToUpper(), $resolved.Note) -ForegroundColor Green
Write-Host ("Binary  : {0}" -f $resolved.Exe)

if ($DetectOnly) {
    exit 0
}

$modelPath = Select-ModelPath $Model
$modelLeaf = Split-Path -Leaf $modelPath

# Build tuned launch arguments
$serverArgs = New-Object System.Collections.Generic.List[string]
$serverArgs.Add("-m");     $serverArgs.Add($modelPath)
$serverArgs.Add("-c");     $serverArgs.Add([string]$Ctx)
$serverArgs.Add("--host"); $serverArgs.Add("127.0.0.1")
$serverArgs.Add("--port"); $serverArgs.Add([string]$Port)

$envVars = @{}
if ($resolved.Backend -eq "cpu") {
    $serverArgs.Add("-ngl"); $serverArgs.Add("0")
    $serverArgs.Add("--no-repack")
    $serverArgs.Add("-t"); $serverArgs.Add([string]$hw.PhysicalCores)
} else {
    $serverArgs.Add("-ngl"); $serverArgs.Add([string]$GpuLayers)
    $serverArgs.Add("--flash-attn"); $serverArgs.Add("on")
    $envVars["ODCE8_HOT_CACHE_MB"] = if ($env:ODCE8_HOT_CACHE_MB) { $env:ODCE8_HOT_CACHE_MB } else { "auto" }
    $envVars["ODCE8_TIERED_HEAD"]  = if ($env:ODCE8_TIERED_HEAD)  { $env:ODCE8_TIERED_HEAD }  else { "32768" }
    $envVars["ODCE8_MTP_HEAD_Q4"]  = if ($env:ODCE8_MTP_HEAD_Q4)  { $env:ODCE8_MTP_HEAD_Q4 }  else { "1" }
    $envVars["ODCE8_AUTOTUNE"]     = if ($env:ODCE8_AUTOTUNE)     { $env:ODCE8_AUTOTUNE }     else { "auto" }

    $isMuse15     = ($modelLeaf -match "muse15|muse.?glimmer")
    $isLargeModel = (-not $isMuse15) -and ($modelLeaf -match "OQ3_HQ|ultra" -or ($modelLeaf -match "qtip30" -and $modelLeaf -notmatch "mix_e8p12_qtip30"))
    $gpuVramGb = if ($resolved.Gpu) { [double]$resolved.Gpu.VramGb } else { 0.0 }
    if ($isMuse15 -and $gpuVramGb -gt 0 -and $gpuVramGb -le 16.5) {
        $serverArgs.Add("-ub"); $serverArgs.Add("512")
        Write-Host "[OctaQuanta] Muse-Glimmer-1.5-30B on <=16 GB Windows WDDM: setting -ub 512 to prevent WDDM eviction." -ForegroundColor Cyan
    }
    $vendorGpus = @()
    $eligibleGpus = @()
    $visEnvName = ""
    if ($resolved.Backend -eq "rocm") {
        $vendorGpus = @($hw.Gpus | Where-Object { $_.Vendor -eq "AMD" })
        $tgtPath = Join-Path (Split-Path -Parent $resolved.Exe) "rocm-targets.txt"
        $builtTargets = @()
        if (Test-Path $tgtPath) {
            $builtTargets = @((Get-Content $tgtPath -Raw) -split "[\s,;]+" | Where-Object { $_ -ne "" })
        }
        $eligibleGpus = @($vendorGpus | Where-Object {
            $_.VramGb -ge 4 -and ($builtTargets.Count -eq 0 -or ($_.GfxArch -and ($builtTargets -contains $_.GfxArch)))
        })
        $visEnvName = "HIP_VISIBLE_DEVICES"
    } elseif ($resolved.Backend -eq "cuda") {
        $vendorGpus = @($hw.Gpus | Where-Object { $_.Vendor -eq "NVIDIA" })
        $eligibleGpus = @($vendorGpus | Where-Object { $_.VramGb -ge 4 })
        $visEnvName = "CUDA_VISIBLE_DEVICES"
    }
    $discreteCount = @($eligibleGpus).Count

    $useMultiGpuLayer = $false
    if ($visEnvName -and -not [Environment]::GetEnvironmentVariable($visEnvName)) {
        if ($discreteCount -ge 2 -and $isLargeModel -and $gpuVramGb -le 16.5) {
            $useMultiGpuLayer = $true
            $serverArgs.Add("-sm"); $serverArgs.Add("layer")
            if ($eligibleGpus.Count -lt $vendorGpus.Count) {
                $envVars[$visEnvName] = ($eligibleGpus | ForEach-Object { [string]$_.DeviceIndex }) -join ","
            }
            Write-Host ("[OctaQuanta] Multi-GPU ({0}x {1:N1} GB) detected with {2}: enabling -sm layer across compatible GPUs." -f $discreteCount, $gpuVramGb, $modelLeaf) -ForegroundColor Cyan
        } elseif ($discreteCount -ge 1 -and ($eligibleGpus.Count -lt $vendorGpus.Count -or $discreteCount -ge 2)) {
            $envVars[$visEnvName] = if ($resolved.Gpu) { [string]$resolved.Gpu.DeviceIndex } else { [string]$eligibleGpus[0].DeviceIndex }
        }
    }

    if (-not $useMultiGpuLayer -and $gpuVramGb -gt 0 -and $gpuVramGb -le 13.0 -and $modelLeaf -match "Qwen4") {
        $serverArgs.Add("-ctk"); $serverArgs.Add("q8_0")
        $serverArgs.Add("-ctv"); $serverArgs.Add("q8_0")
        Write-Host ("[OctaQuanta Tip] {0:N1} GB GPU detected: enabling -ctk/-ctv q8_0 to save VRAM. Recommended variant: e8p12_mtp25." -f $gpuVramGb) -ForegroundColor Yellow
    } elseif (-not $useMultiGpuLayer -and $isLargeModel -and $resolved.Gpu -and $gpuVramGb -le 16.5) {
        $serverArgs.Add("-ctk"); $serverArgs.Add("q8_0")
        $serverArgs.Add("-ctv"); $serverArgs.Add("q8_0")
        Write-Host "[OctaQuanta Tip] 16 GB GPU detected with ${modelLeaf}: enabling -ctk/-ctv q8_0. For full speed on qtip30/ultra, use 2x GPU (-sm layer) or a 13.1-13.5 GiB Tier 2 variant (mix/qtip25/e8p12)." -ForegroundColor Yellow
    }
    if ($modelLeaf -match "Qwen4" -and -not $NoMtp) {
        $serverArgs.Add("--spec-type"); $serverArgs.Add("draft-mtp")
        $serverArgs.Add("--spec-draft-n-max"); $serverArgs.Add("2")
    }
    Write-Host ("[OctaQuanta] Auto-optimizations: HOT_CACHE={0}, TIERED_HEAD={1} (S-004), MTP_HEAD_Q4={2} (S-005), AUTOTUNE={3}. Override any with =0. Guide: docs/AGENT_SETUP.md" -f $envVars["ODCE8_HOT_CACHE_MB"], $envVars["ODCE8_TIERED_HEAD"], $envVars["ODCE8_MTP_HEAD_Q4"], $envVars["ODCE8_AUTOTUNE"]) -ForegroundColor Cyan
}

$binDir = Split-Path -Parent $resolved.Exe
$extraPathDirs = New-Object System.Collections.Generic.List[string]
$extraPathDirs.Add($binDir)
if ($resolved.Backend -eq "rocm") {
    foreach ($rd in (Get-RocmRuntimeDirs $resolved.Exe)) {
        if (-not $extraPathDirs.Contains($rd)) { $extraPathDirs.Add($rd) }
    }
}

Write-Host ""
Write-Host ("Model : {0}" -f $modelPath)
if ($envVars.Count -gt 0) {
    $envSummary = ($envVars.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join " "
    Write-Host ("Env   : {0}" -f $envSummary)
}
Write-Host ("Args  : {0}" -f ($serverArgs -join " "))
if ($resolved.Backend -eq "rocm" -and $extraPathDirs.Count -gt 1) {
    Write-Host ("PATH+ : {0}" -f (($extraPathDirs | Select-Object -Skip 1) -join ";"))
}

if ($DryRun) {
    Write-Host "[DryRun] Skipping server launch." -ForegroundColor Yellow
    exit 0
}

# Prepend binary directory and discovered runtime DLL directories to PATH
$env:PATH = (($extraPathDirs.ToArray()) -join ";") + ";$env:PATH"
foreach ($kv in $envVars.GetEnumerator()) {
    Set-Item -Path "Env:\$($kv.Key)" -Value $kv.Value
}

$logFile = Join-Path $env:TEMP ("octaquanta-server-{0}.log" -f $Port)
$errFile = Join-Path $env:TEMP ("octaquanta-server-{0}.err.log" -f $Port)
Remove-Item $logFile, $errFile -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "[OctaQuanta] Starting llama-server on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
$quotedArgs = @($serverArgs | ForEach-Object {
    if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
})
$proc = Start-Process -FilePath $resolved.Exe `
    -ArgumentList $quotedArgs `
    -WorkingDirectory $binDir `
    -RedirectStandardOutput $logFile `
    -RedirectStandardError $errFile `
    -PassThru -NoNewWindow

try {
    $healthy = $false
    $healthUrl = "http://127.0.0.1:$Port/health"
    for ($i = 0; $i -lt 180; $i++) {
        if ($proc.HasExited) {
            Write-Host ""
            Write-Host "[Error] llama-server exited early (code $($proc.ExitCode))." -ForegroundColor Red
            if (Test-Path $errFile) { Get-Content $errFile -Tail 40 }
            if (Test-Path $logFile) { Get-Content $logFile -Tail 20 }
            exit 1
        }
        try {
            $resp = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
            if ($resp.StatusCode -eq 200) {
                $healthy = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }

    if (-not $healthy) {
        Write-Host "[Error] Timed out waiting for llama-server /health." -ForegroundColor Red
        if (Test-Path $errFile) { Get-Content $errFile -Tail 40 }
        exit 1
    }

    $uiUrl = "http://127.0.0.1:$Port"
    Write-Host "[OctaQuanta] Ready! Chat UI: $uiUrl  |  OpenAI API: $uiUrl/v1" -ForegroundColor Green
    Write-Host "[OctaQuanta] Press Ctrl+C (or close this window) to stop the server." -ForegroundColor DarkGray

    if (-not $NoBrowser) {
        Start-Process $uiUrl | Out-Null
    }

    while (-not $proc.HasExited) {
        Start-Sleep -Milliseconds 500
    }
} finally {
    if ($proc -and -not $proc.HasExited) {
        Write-Host ""
        Write-Host "[OctaQuanta] Stopping llama-server ..." -ForegroundColor Yellow
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        $proc.WaitForExit(5000) | Out-Null
    }
}
