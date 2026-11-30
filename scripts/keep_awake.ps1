# Keeps Windows from going to sleep while a long job runs. No admin rights, no settings changed.
# Uses SetThreadExecutionState (the same API video players use). The display may still turn off and lock.
# Usage: powershell -File keep_awake.ps1 -Minutes 180     (stop early: close the window / kill the process)
param([int]$Minutes = 180)
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
$end = (Get-Date).AddMinutes($Minutes)
Write-Output "keep-awake ON until $($end.ToString('HH:mm'))"
while ((Get-Date) -lt $end) {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
    Start-Sleep -Seconds 60
}
[void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
Write-Output "keep-awake OFF"
