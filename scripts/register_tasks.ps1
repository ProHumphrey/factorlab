# Register (or with -Remove, unregister) the factorlab scheduled tasks for the current user.
# Times are set in US Eastern (market) time and converted to this PC's time zone:
#
#   plan       weekdays 17:00 ET  makes the month's plan once its signal date has passed
#   trade      weekdays 10:30 ET  dry run on the execution day only (never submits)
#   reconcile  weekdays 17:30 ET  records fills and the daily equity history
#
# If this PC isn't on Eastern time, US and local daylight-saving changes don't line
# up for a few weeks a year and runs shift by an hour. That's safe: a plan that runs
# before the close finds nothing new and catches up the next day, and a dry run
# between 09:30 and 11:30 ET is still well before the 15:45 order cutoff.
# Missed runs (PC asleep or off) start when the PC is next available.
param([switch]$Remove)

$folder = "\factorlab\"
$names = "plan", "trade", "reconcile"

if ($Remove) {
    foreach ($n in $names) {
        Unregister-ScheduledTask -TaskPath $folder -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue
    }
    "Removed factorlab tasks."
    return
}

$eastern = [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")
$local = [TimeZoneInfo]::Local
function ConvertFrom-Eastern([string]$hhmm) {
    $et = [datetime]::ParseExact("$((Get-Date).ToString('yyyy-MM-dd')) $hhmm", "yyyy-MM-dd HH:mm", $null)
    [TimeZoneInfo]::ConvertTime($et, $eastern, $local).ToString("HH:mm")
}

$script = Join-Path $PSScriptRoot "scheduled.ps1"
$root = Split-Path -Parent $PSScriptRoot
$eastTimes = @{ plan = "17:00"; trade = "10:30"; reconcile = "17:30" }
$times = @{}
foreach ($n in $names) { $times[$n] = ConvertFrom-Eastern $eastTimes[$n] }
"PC time zone: $($local.Id)"
$days = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

foreach ($n in $names) {
    $action = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory $root `
        -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`" -Command $n"
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $times[$n]
    Register-ScheduledTask -TaskPath $folder -TaskName $n -Action $action -Trigger $trigger `
        -Settings $settings -Description "factorlab live paper trading: $n" -Force | Out-Null
    "Registered $folder$n weekdays at $($times[$n]) local ($($eastTimes[$n]) ET)"
}
"Logs: <DATA_DIR from .env>\live\logs"
