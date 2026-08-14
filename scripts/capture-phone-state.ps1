param(
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [string]$Label = "snapshot"
)

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$timestamp = (Get-Date).ToUniversalTime().ToString("o")
$rawPath = Join-Path $OutputDirectory "$Label.txt"
$csvPath = Join-Path $OutputDirectory "thermal-frequency.csv"

$zones = @{}
$zonePaths = adb shell 'ls -d /sys/class/thermal/thermal_zone* 2>/dev/null'
foreach ($zonePath in $zonePaths) {
    $zonePath = $zonePath.Trim()
    if (-not $zonePath) { continue }
    $type = (adb shell "cat $zonePath/type 2>/dev/null").Trim()
    $temp = (adb shell "cat $zonePath/temp 2>/dev/null").Trim()
    if ($type -or $temp) { $zones[$zonePath] = "$type=$temp" }
}

$battery = (adb shell 'dumpsys battery').Trim()
$thermal = (adb shell 'dumpsys thermalservice').Trim()
$policies = @()
$policyPaths = adb shell 'ls -d /sys/devices/system/cpu/cpufreq/policy* 2>/dev/null'
foreach ($policyPath in $policyPaths) {
    $policyPath = $policyPath.Trim()
    if (-not $policyPath) { continue }
    $cur = (adb shell "cat $policyPath/scaling_cur_freq 2>/dev/null").Trim()
    $min = (adb shell "cat $policyPath/scaling_min_freq 2>/dev/null").Trim()
    $max = (adb shell "cat $policyPath/scaling_max_freq 2>/dev/null").Trim()
    $policies += "$([IO.Path]::GetFileName($policyPath))=$cur/$min/$max"
}

@("timestamp_utc=$timestamp", "thermal_zones:", ($zones.GetEnumerator() | ForEach-Object { "$($_.Key): $($_.Value)" }), "battery:", $battery, "thermalservice:", $thermal, "cpu_frequency_policies:", $policies) | Add-Content $rawPath

$batteryTemp = (($battery -split "`n" | Where-Object { $_ -match "temperature:" } | Select-Object -First 1) -replace ".*temperature:\s*", "").Trim()
$batteryLevel = (($battery -split "`n" | Where-Object { $_ -match "level:" } | Select-Object -First 1) -replace ".*level:\s*", "").Trim()
$charging = (($battery -split "`n" | Where-Object { $_ -match "AC powered:|USB powered:|Wireless powered:" }) -replace ".*:\s*", "") -join "/"
$thermalStatus = (($thermal -split "`n" | Where-Object { $_ -match "Thermal Status|Status:" } | Select-Object -First 1) -replace ".*:\s*", "").Trim()
$zoneField = (($zones.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Value)" }) -join ";") -replace ",", ";"
$policyField = ($policies -join ";") -replace ",", ";"
if (-not (Test-Path $csvPath)) { "timestamp_utc,battery_temp_raw,battery_level,charging,thermal_status,thermal_zones,cpu_policies" | Set-Content $csvPath }
"$timestamp,$batteryTemp,$batteryLevel,$charging,$thermalStatus,$zoneField,$policyField" | Add-Content $csvPath
