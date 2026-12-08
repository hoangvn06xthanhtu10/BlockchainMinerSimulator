param(
    [switch]$Rebuild,
    [double]$TargetBlockTime = 2.0,
    [int]$BlockchainBlocks = 25
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$BenchExe = Join-Path $ProjectRoot "build\miner_bench.exe"
$DemoExe  = Join-Path $ProjectRoot "build\miner_demo.exe"
$TestExe  = Join-Path $ProjectRoot "build\miner_tests.exe"
$ResultsDir = Join-Path $ProjectRoot "results"

if ($Rebuild -or -not (Test-Path $BenchExe)) {
    & (Join-Path $ProjectRoot "build.ps1")
}

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null

# 1. Verify full cryptographic & OpenMP correctness
$env:OMP_CANCELLATION = "true"
Remove-Item Env:\OMP_PROC_BIND -ErrorAction SilentlyContinue
Remove-Item Env:\OMP_PLACES -ErrorAction SilentlyContinue

Write-Host "`n[1/4] Running Correctness Test Suite..." -ForegroundColor Cyan
& $TestExe
if ($LASTEXITCODE -ne 0) { throw "Correctness test suite failed!" }

# 2. Run Main Benchmark Suites 1..5 (Scaling, SHA256d, Early Stop, False Sharing, Scheduling, Difficulty)
Write-Host "`n[2/4] Running Core OpenMP + AVX2 Benchmark Suites..." -ForegroundColor Cyan
& $BenchExe --suite all --out-dir $ResultsDir
if ($LASTEXITCODE -ne 0) { throw "Benchmark suite failed!" }

# 3. Run Suite 6: Thread Affinity across isolated OpenMP child processes
Write-Host "`n[3/4] Running Thread Affinity Survey (OMP_PROC_BIND x OMP_PLACES)..." -ForegroundColor Cyan
$AffinityCsv = Join-Path $ResultsDir "affinity.csv"
if (Test-Path $AffinityCsv) { Remove-Item -Force $AffinityCsv }

$AffinityCases = @(
    @{ Label = "default_os";     Bind = "false";  Places = "" },
    @{ Label = "close_cores";    Bind = "close";  Places = "cores" },
    @{ Label = "spread_cores";   Bind = "spread"; Places = "cores" },
    @{ Label = "close_threads";  Bind = "close";  Places = "threads" }
)

foreach ($ac in $AffinityCases) {
    $env:OMP_CANCELLATION = "true"
    $env:OMP_PROC_BIND = $ac.Bind
    if ($ac.Places -ne "") {
        $env:OMP_PLACES = $ac.Places
    } else {
        Remove-Item Env:\OMP_PLACES -ErrorAction SilentlyContinue
    }
    & $BenchExe --suite affinity --out-dir $ResultsDir --affinity-label $ac.Label --append
    if ($LASTEXITCODE -ne 0) { throw "Affinity benchmark failed for $($ac.Label)" }
}

Remove-Item Env:\OMP_PROC_BIND -ErrorAction SilentlyContinue
Remove-Item Env:\OMP_PLACES -ErrorAction SilentlyContinue

# 4. Run Mini-Blockchain Auto-Difficulty Simulation & Generate High-DPI Charts
Write-Host "`n[4/4] Running Mini-Blockchain Auto-Difficulty Simulation & Chart Rendering..." -ForegroundColor Cyan
& $DemoExe --blocks $BlockchainBlocks --initial-diff 24 --target-time $TargetBlockTime --interval 5 --simulate-hashdrop --csv (Join-Path $ResultsDir "blockchain_simulation.csv")
if ($LASTEXITCODE -ne 0) { throw "Mini-Blockchain simulation failed!" }

python (Join-Path $ProjectRoot "scripts\generate_charts.py") $TargetBlockTime
if ($LASTEXITCODE -ne 0) { throw "Chart generation failed!" }

Write-Host "`n[DONE] All CSV datasets and charts are available in: $ResultsDir" -ForegroundColor Green
