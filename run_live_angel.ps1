param(
    [switch]$Scheduled,
    [switch]$Stop
)

$ErrorActionPreference = "Stop"

$ProjectDir = $PSScriptRoot
$PythonExe = "C:\Program Files\Python314\python.exe"
$ScriptArgs = "main.py --mode live --broker angel"

if ($Stop) {
    Stop-ScheduledTask -TaskName "Nifty50_Live_Angel_Start" -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like "*main.py*--mode live*--broker angel*" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    exit 0
}

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found at: $PythonExe"
}

Set-Location -Path $ProjectDir

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

# Avoid duplicate instances if already running
$existing = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like "*main.py*--mode live*--broker angel*" }

if ($existing) {
    Write-Output "Live trading script is already running (PID: $($existing.ProcessId -join ', ')). Exiting."
    exit 0
}

if (-not $Scheduled) {
    & $PythonExe main.py --mode live --broker angel
    exit $LASTEXITCODE
}

$now = Get-Date
$isWeekday = $now.DayOfWeek -in @(
    [System.DayOfWeek]::Monday,
    [System.DayOfWeek]::Tuesday,
    [System.DayOfWeek]::Wednesday,
    [System.DayOfWeek]::Thursday,
    [System.DayOfWeek]::Friday
)
$stopTime = $now.Date.AddHours(16) # 4:00 PM local time

$logsDir = Join-Path $ProjectDir "logs"
if (-not (Test-Path $logsDir)) {
    New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
}

$dateTag = $now.ToString("yyyy-MM-dd")
$timeTag = $now.ToString("HHmmss")
$schedulerLog = Join-Path $logsDir "scheduler_$dateTag.log"
$stdoutLog = Join-Path $logsDir "live_angel_${dateTag}_${timeTag}.log"
$stderrLog = Join-Path $logsDir "live_angel_${dateTag}_${timeTag}_err.log"

if (-not $isWeekday -or $now -ge $stopTime) {
    Add-Content -Path $schedulerLog -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Outside Mon-Fri 09:00-16:00 window. Skipping launch."
    exit 0
}

Add-Content -Path $schedulerLog -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Starting: $PythonExe $ScriptArgs (stdout: $stdoutLog)"

$proc = Start-Process `
    -FilePath $PythonExe `
    -ArgumentList $ScriptArgs `
    -WorkingDirectory $ProjectDir `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -WindowStyle Hidden `
    -PassThru

try {
    while (-not $proc.HasExited) {
        if ((Get-Date) -ge $stopTime) {
            Add-Content -Path $schedulerLog -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Reached 16:00 cutoff. Stopping process PID $($proc.Id)."
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            break
        }
        Start-Sleep -Seconds 10
        $proc.Refresh()
    }
}
finally {
    if ($proc -and -not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
    Add-Content -Path $schedulerLog -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Live trading process stopped (PID $($proc.Id))."
}
