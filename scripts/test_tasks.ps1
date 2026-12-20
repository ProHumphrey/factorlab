# Start each factorlab scheduled task once and show the end of its log.
# Safe to run any time: plan/trade do nothing unless it's their day, trade never submits.
$names = "plan", "trade", "reconcile"
foreach ($n in $names) {
    Start-ScheduledTask -TaskPath "\factorlab\" -TaskName $n
    do { Start-Sleep -Seconds 3 } while ((Get-ScheduledTask -TaskPath "\factorlab\" -TaskName $n).State -eq "Running")
    $info = Get-ScheduledTaskInfo -TaskPath "\factorlab\" -TaskName $n
    "=== $n  last result: $($info.LastTaskResult)"
}
$log = "C:\Users\humph\factorlab-data\live\logs"
foreach ($n in $names) { "--- $n.log"; Get-Content (Join-Path $log "$n.log") -Tail 6 }
