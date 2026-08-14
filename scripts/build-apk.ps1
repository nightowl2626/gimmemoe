$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$androidDir = Join-Path $repoRoot "android"
$java = Join-Path $env:ProgramFiles "Android\Android Studio\jbr\bin\java.exe"

if (-not (Test-Path -LiteralPath $java)) {
  $java = "java"
}

if (-not $env:GRADLE_USER_HOME) {
  $env:GRADLE_USER_HOME = "C:\tmp\gradle"
}

Push-Location $androidDir
& $java -classpath "gradle\wrapper\gradle-wrapper.jar" org.gradle.wrapper.GradleWrapperMain :app:assembleDebug
Pop-Location
