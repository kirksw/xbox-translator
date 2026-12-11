<#
.SYNOPSIS
    Standalone deterministic benchmark runner for xbox-translator + ViceHook (larp_bench.asi).

.EXAMPLE
    .\tools\bench\bench-xbox.ps1 -GameExe "C:\Path\To\game_scarlett_master.exe" -Runs 2 -Tag baseline
    Runs 2 consecutive 600-tick heavy `city_drive` passes (release, Frame Gen OFF, hitch logging at 33.3 ms).

.EXAMPLE
    .\tools\bench\bench-xbox.ps1 -Compare @('target\bench-runs\a.csv', 'target\bench-runs\b.csv')
    Compares existing benchmark CSV files without launching the game.
#>
[CmdletBinding()]
param(
    [string]$GameExe = $env:LARP_GAME_EXE,
    [int]$Runs = 1,
    [string]$Tag = 'bench',
    [string]$Mode = 'city_drive',
    [int]$Frames = 600,
    [int]$Warmup = 120,
    [int]$Vehicles = 36,
    [int]$Peds = 28,
    [double]$Ambient = 0.0,
    [string]$Weather = 'am_thunder_storm',
    [int]$Hour = 18,
    [int]$Minute = 30,
    [string]$Anchor = '-472.83,1237.09,8.00',
    [double]$HitchMs = 33.3,
    [switch]$Tracy,
    [switch]$TracyFine,
    [switch]$NoTracyCapture,
    [switch]$Build,
    [string[]]$Set = @(),
    [int]$TimeoutSec = 240,
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path,
    [string]$OutDir = '',
    [string[]]$Compare = @()
)

$ErrorActionPreference = 'Stop'

function Get-Percentile {
    param([double[]]$Sorted, [double]$P)
    if ($Sorted.Count -eq 0) { return 0.0 }
    $idx = [int][Math]::Round(($Sorted.Count - 1) * $P)
    if ($idx -lt 0) { $idx = 0 }
    if ($idx -ge $Sorted.Count) { $idx = $Sorted.Count - 1 }
    return $Sorted[$idx]
}

function Summarize-BenchCsv {
    param([string]$CsvPath, [string]$Label)
    $rows = Import-Csv -Path $CsvPath
    if (-not $rows -or $rows.Count -eq 0) {
        throw "CSV '$CsvPath' has no rows."
    }
    $n = $rows.Count
    $fms = @($rows | ForEach-Object { [double]$_.frame_ms })
    $sorted = @($fms | Sort-Object)
    $avgMs = ($fms | Measure-Object -Average).Average
    $avgFps = if ($avgMs -gt 0) { 1000.0 / $avgMs } else { 0.0 }
    $medMs = Get-Percentile -Sorted $sorted -P 0.50
    $p95Ms = Get-Percentile -Sorted $sorted -P 0.95
    $p99Ms = Get-Percentile -Sorted $sorted -P 0.99
    $maxMs = $sorted[$sorted.Count - 1]
    $ge33 = @($fms | Where-Object { $_ -ge 33.3 }).Count * 100.0 / $n
    $ge50 = @($fms | Where-Object { $_ -ge 50.0 }).Count * 100.0 / $n
    $avgDraws = ($rows | ForEach-Object { [double]$_.draws } | Measure-Object -Average).Average
    $avgThin = ($rows | ForEach-Object { [double]$_.thin_wait_ms } | Measure-Object -Average).Average
    $avgHeap = ($rows | ForEach-Object { [double]$_.heap_wait_ms } | Measure-Object -Average).Average
    $avgTex = ($rows | ForEach-Object { [double]$_.tex_send_ms } | Measure-Object -Average).Average
    $avgPrep = ($rows | ForEach-Object { [double]$_.prep_ms } | Measure-Object -Average).Average
    $avgGpu = ($rows | ForEach-Object { [double]$_.gpu_wait_ms } | Measure-Object -Average).Average
    [PSCustomObject]@{
        Label    = $Label
        Frames   = $n
        AvgFPS   = [Math]::Round($avgFps, 2)
        AvgMs    = [Math]::Round($avgMs, 2)
        MedMs    = [Math]::Round($medMs, 2)
        P95Ms    = [Math]::Round($p95Ms, 2)
        P99Ms    = [Math]::Round($p99Ms, 2)
        MaxMs    = [Math]::Round($maxMs, 2)
        Ge33Pct  = [Math]::Round($ge33, 1)
        Ge50Pct  = [Math]::Round($ge50, 1)
        AvgDraws = [Math]::Round($avgDraws, 0)
        ThinMs   = [Math]::Round($avgThin, 2)
        HeapMs   = [Math]::Round($avgHeap, 2)
        TexMs    = [Math]::Round($avgTex, 2)
        PrepMs   = [Math]::Round($avgPrep, 2)
        GpuMs    = [Math]::Round($avgGpu, 2)
        Csv      = $CsvPath
    }
}

if ($Compare.Count -ge 2) {
    $summaries = @()
    foreach ($p in $Compare) {
        $summaries += Summarize-BenchCsv -CsvPath $p -Label ([System.IO.Path]::GetFileNameWithoutExtension($p))
    }
    $summaries | Format-Table Label, Frames, AvgFPS, AvgMs, MedMs, P95Ms, P99Ms, MaxMs, Ge33Pct, AvgDraws, ThinMs, HeapMs, TexMs, PrepMs, GpuMs -AutoSize
    exit 0
}

if (-not $GameExe -or -not (Test-Path -LiteralPath $GameExe -PathType Leaf)) {
    throw "Pass -GameExe 'C:\Path\To\game_scarlett_master.exe' (or set `$env:LARP_GAME_EXE)."
}

if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot 'target\bench-runs'
}

$profileDir = if ($Tracy) { 'tracy' } else { 'release' }
$larpExe = Join-Path $RepoRoot "target\$profileDir\larp.exe"
$shaderDir = Join-Path $RepoRoot 'target\shader-replace'

if ($Build) {
    Push-Location $RepoRoot
    try {
        if ($Tracy) {
            & cargo build --profile tracy -p larp --features tracy
        } else {
            & cargo build --release -p larp
        }
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed (exit $LASTEXITCODE)." }
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path -LiteralPath $larpExe -PathType Leaf)) {
    throw "larp.exe not found at '$larpExe'. Build it first or pass -Build."
}

$modsDir = Join-Path $env:LOCALAPPDATA 'larp\mods'
foreach ($req in @('ViceHook.dll', 'larp_bench.asi')) {
    if (-not (Test-Path (Join-Path $modsDir $req))) {
        throw "Missing '$req' in '$modsDir'. Build and install ViceHook + larp_bench.asi first (see tools/bench/README.md)."
    }
}

$tracyCaptureExe = $null
if ($Tracy -and -not $NoTracyCapture) {
    $toolsDir = Join-Path $env:LOCALAPPDATA 'larp\tools'
    if (Test-Path $toolsDir) {
        $tracyCaptureExe = Get-ChildItem -Path $toolsDir -Recurse -Filter 'tracy-capture.exe' -ErrorAction SilentlyContinue |
            Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $tracyCaptureExe) {
        $cmd = Get-Command 'tracy-capture.exe' -ErrorAction SilentlyContinue
        if ($cmd) { $tracyCaptureExe = $cmd.Source }
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$logDir = Join-Path $env:LOCALAPPDATA 'larp\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$commit = (git -C $RepoRoot rev-parse --short HEAD 2>$null).Trim()
if (-not $commit) { $commit = 'unknown' }

$inputScript = Join-Path $OutDir 'bench-boot-input.txt'
@"
# Auto-enter Story Mode once pipeline prewarm completes
14s press A 200
18s press A 200
22s press A 200
26s press A 200
32s press A 200
38s press A 200
44s press A 200
50s press A 200
"@ | Set-Content -Path $inputScript -Encoding ASCII

$profileTag = if ($Tracy) { if ($TracyFine) { 'tracy-fine' } else { 'tracy' } } else { 'release' }
$results = @()

for ($r = 1; $r -le $Runs; $r++) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $baseName = "${Tag}-${profileTag}-${commit}-r${r}-${stamp}"
    $csvPath = Join-Path $OutDir "${baseName}.csv"
    $tracyPath = Join-Path $OutDir "${baseName}.tracy"
    $logPath = Join-Path $logDir "xbox-bench-${Tag}-${stamp}.log"
    Write-Host "=== Run $r/$Runs ($Tag | $profileTag @ $commit) -> $csvPath ===" -ForegroundColor Cyan

    $envOverrides = [ordered]@{
        LARP_SHADER_REPLACE        = $shaderDir
        LARP_BENCH_ACTIVE          = '1'
        LARP_BENCH_MODE            = $Mode
        LARP_BENCH_OUT             = $csvPath
        LARP_BENCH_EXIT            = '1'
        LARP_BENCH_ANCHOR          = $Anchor
        LARP_BENCH_HOUR            = "$Hour"
        LARP_BENCH_MIN             = "$Minute"
        LARP_BENCH_WEATHER         = $Weather
        LARP_BENCH_VEHICLES        = "$Vehicles"
        LARP_BENCH_PEDS            = "$Peds"
        LARP_BENCH_AMBIENT         = "$Ambient"
        LARP_BENCH_WARMUP          = "$Warmup"
        LARP_BENCH_FRAMES          = "$Frames"
        LARP_INPUT_SCRIPT          = $inputScript
        LARP_FRAME_GENERATION      = 'off'
        LARP_HITCH_MS              = "$HitchMs"
        LARP_BINK_SKIP             = 'intro'
        LARP_BG_ISOLATE            = '1'
        LARP_HEAP_GPU_UPLOAD       = '1'
        LARP_THIN_THREADS          = '6'
        LARP_OPT_ASYNC_WORLD_PSOS  = '1'
        LARP_SCOPED_COPY_BARRIER   = '1'
        LARP_OPT_SLOT_BLOCKS       = '1'
        LARP_DSTORAGE_IO           = 'handles'
        LARP_DSTORAGE_WORKERS      = 'auto'
    }
    if ($TracyFine) { $envOverrides['LARP_TRACY_FINE'] = '1' }
    foreach ($pair in $Set) {
        if ($pair -match '^([^=]+)=(.*)$') {
            $envOverrides[$Matches[1]] = $Matches[2]
        } else {
            throw "Invalid -Set entry '$pair' (expected KEY=VALUE)."
        }
    }

    $savedEnv = @{}
    foreach ($k in $envOverrides.Keys) {
        $savedEnv[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
        [Environment]::SetEnvironmentVariable($k, $envOverrides[$k], 'Process')
    }

    $captureProc = $null
    try {
        if ($tracyCaptureExe) {
            Write-Host "Starting tracy-capture -> $tracyPath" -ForegroundColor Yellow
            $captureProc = Start-Process -FilePath $tracyCaptureExe -ArgumentList @('-f', '-o', $tracyPath) -PassThru -NoNewWindow
            Start-Sleep -Milliseconds 500
        }

        $proc = Start-Process -FilePath $larpExe -ArgumentList @('run', $GameExe, '--execute', '--console', 'series-x') -RedirectStandardOutput $logPath -RedirectStandardError "$logPath.err" -PassThru
        $exited = $proc.WaitForExit($TimeoutSec * 1000)
        if (-not $exited) {
            Write-Warning "Run $r timed out after ${TimeoutSec}s — killing larp.exe."
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            continue
        }
    } finally {
        foreach ($k in $savedEnv.Keys) {
            [Environment]::SetEnvironmentVariable($k, $savedEnv[$k], 'Process')
        }
        if ($captureProc) {
            if (-not $captureProc.WaitForExit(15000)) {
                Write-Warning "tracy-capture did not flush within 15s — stopping it."
                Stop-Process -Id $captureProc.Id -Force -ErrorAction SilentlyContinue
            }
            if (Test-Path $tracyPath) {
                $mb = [Math]::Round((Get-Item $tracyPath).Length / 1MB, 1)
                Write-Host "Saved Tracy capture: $tracyPath ($mb MB)" -ForegroundColor Green
            }
        }
    }

    if (Test-Path $csvPath) {
        $results += Summarize-BenchCsv -CsvPath $csvPath -Label "${Tag}-r${r}"
    } else {
        Write-Warning "Run $r finished (exit $($proc.ExitCode)) without producing '$csvPath'."
    }
    if ($r -lt $Runs) {
        Start-Sleep -Seconds 3
    }
}

if ($results.Count -gt 0) {
    Write-Host ""
    Write-Host "=== Deterministic Benchmark Results ($profileTag @ $commit | mode=$Mode | hitch=${HitchMs}ms | veh=$Vehicles ped=$Peds weather=$Weather frames=$Frames) ===" -ForegroundColor Green
    $results | Format-Table Label, Frames, AvgFPS, AvgMs, MedMs, P95Ms, P99Ms, MaxMs, Ge33Pct, AvgDraws, ThinMs, HeapMs, TexMs, PrepMs, GpuMs -AutoSize
}
