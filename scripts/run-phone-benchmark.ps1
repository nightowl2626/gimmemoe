param(
    [Parameter(Mandatory = $true)][string]$Root,
    [Parameter(Mandatory = $true)][string]$ModelFile,
    [Parameter(Mandatory = $true)][ValidateSet('baseline','stream')][string]$Mode,
    [Parameter(Mandatory = $true)][string]$RunDirectory,
    [int]$CooldownSeconds = 30,
    [switch]$Quiet
)

$remoteModel = "/sdcard/Android/data/com.armmoe.demo/files/models/$ModelFile"
$apkPath = ((adb shell pm path com.armmoe.demo | Select-Object -First 1).Trim() -replace '^package:', '')
$lib = $apkPath -replace '/base\.apk$', '/lib/arm64'
$snapshot = @'
date -u +%FT%TZ
echo THERMAL_ZONES
for z in /sys/class/thermal/thermal_zone*; do
  [ -r "$z/type" ] && printf "%s|" "$z" && cat "$z/type" && printf "=" && cat "$z/temp"
done
echo BATTERY
dumpsys battery
echo THERMALSERVICE
dumpsys thermalservice
echo CPU_FREQ
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -r "$p/scaling_cur_freq" ] && printf "%s|" "$p" && cat "$p/scaling_cur_freq" && printf "/" && cat "$p/scaling_min_freq" && printf "/" && cat "$p/scaling_max_freq"
done
'@

New-Item -ItemType Directory -Force -Path $RunDirectory | Out-Null
function Capture-State([string]$label) {
    $snapshot | adb shell | Set-Content -Encoding utf8 (Join-Path $RunDirectory "$label.txt")
}

Capture-State 'before'
if ($CooldownSeconds -gt 0) { Start-Sleep -Seconds $CooldownSeconds }
$args = "-m '$remoteModel' -p 'Explain in one sentence why the sky is blue.' -n 16 -c 128 -t 4 --json-telemetry"
if ($Mode -eq 'stream') { $args += ' --stream --expert-cache-mb 2048' }
$command = "export LD_LIBRARY_PATH=$lib; $lib/libarmmoe-cli.so $args"
Set-Content -Encoding utf8 (Join-Path $RunDirectory 'command.txt') $command
$started = [DateTime]::UtcNow.ToString('o')
Set-Content -Encoding utf8 (Join-Path $RunDirectory 'started.txt') $started
if ($Quiet) {
    adb shell $command 2>&1 | Tee-Object -FilePath (Join-Path $RunDirectory 'run.log') | Out-Null
} else {
    adb shell $command 2>&1 | Tee-Object -FilePath (Join-Path $RunDirectory 'run.log')
}
$exitCode = $LASTEXITCODE
Set-Content -Encoding utf8 (Join-Path $RunDirectory 'exit-code.txt') $exitCode
Capture-State 'after'
Set-Content -Encoding utf8 (Join-Path $RunDirectory 'finished.txt') ([DateTime]::UtcNow.ToString('o'))
