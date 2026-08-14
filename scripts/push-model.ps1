param(
  [Parameter(Mandatory=$true)]
  [string]$ModelPath,
  [string]$Package = "com.armmoe.demo"
)

if (-not (Test-Path -LiteralPath $ModelPath)) {
  throw "Model not found: $ModelPath"
}

$device = adb devices | Select-String -Pattern "device$" | Select-Object -First 1
if (-not $device) {
  throw "No adb device detected"
}

$remoteDir = "/sdcard/Android/data/$Package/files/models"
adb shell mkdir -p $remoteDir
adb push $ModelPath $remoteDir/
Write-Host "Pushed to $remoteDir/$(Split-Path $ModelPath -Leaf)"
