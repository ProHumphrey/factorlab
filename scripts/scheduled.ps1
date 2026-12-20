# Run one live.py command on a schedule and append its output to <DATA_DIR>\live\logs\<command>.log
# Called by the Windows scheduled tasks that register_tasks.ps1 creates.
param(
    [Parameter(Mandatory)][ValidateSet("plan", "trade", "reconcile")][string]$Command
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
# logs live with the data: DATA_DIR from .env, else .\data
$dataDir = Join-Path $root "data"
$envFile = Join-Path $root ".env"
if (Test-Path $envFile) {
    $line = Select-String -Path $envFile -Pattern '^\s*DATA_DIR\s*=\s*(.+?)\s*$' | Select-Object -First 1
    if ($line) {
        $value = $line.Matches[0].Groups[1].Value.Trim('"', "'")
        $dataDir = if ([IO.Path]::IsPathRooted($value)) { $value } else { Join-Path $root $value }
    }
}
$logDir = Join-Path $dataDir "live\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir "$Command.log"

"`n===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Command =====" | Out-File -Append -Encoding utf8 $log
$env:PYTHONUNBUFFERED = "1"
# trade runs as a dry run only: --submit is refused with --only-on-schedule
& uv run python scripts/live.py $Command --only-on-schedule *>&1 |
    ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $log
"exit code $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
exit $LASTEXITCODE
