param(
  [string]$NdkPath = $env:ANDROID_NDK_HOME,
  [string]$CMakePath = $env:CMAKE_EXE
)

if (-not $NdkPath) {
  $sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } elseif ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT } else { "C:\Android\Sdk" }
  $NdkPath = Get-ChildItem -Path (Join-Path $sdk "ndk") -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending |
    Select-Object -First 1 -ExpandProperty FullName
}

if (-not $NdkPath) {
  throw "Set ANDROID_NDK_HOME or pass -NdkPath"
}

if (-not $CMakePath) {
  $sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } elseif ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT } else { "C:\Android\Sdk" }
  $CMakePath = Get-ChildItem -Path (Join-Path $sdk "cmake") -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending |
    ForEach-Object { Join-Path $_.FullName "bin\cmake.exe" } |
    Where-Object { Test-Path -LiteralPath $_ } |
    Select-Object -First 1
}

if (-not $CMakePath) {
  $CMakePath = "cmake"
}

$ninja = Join-Path (Split-Path -Parent $CMakePath) "ninja.exe"
$makeProgram = @()
if (Test-Path -LiteralPath $ninja) {
  $makeProgram = @("-DCMAKE_MAKE_PROGRAM=$ninja")
}

& $CMakePath -S . -B build/android-arm64 -G Ninja `
  @makeProgram `
  -DCMAKE_TOOLCHAIN_FILE="$NdkPath/build/cmake/android.toolchain.cmake" `
  -DANDROID_ABI=arm64-v8a `
  -DANDROID_PLATFORM=android-28 `
  -DARMMOE_WITH_LLAMA=ON `
  -DBUILD_SHARED_LIBS=ON `
  -DGGML_NATIVE=OFF `
  -DGGML_BACKEND_DL=ON `
  -DGGML_CPU_ALL_VARIANTS=ON `
  -DGGML_OPENMP=OFF `
  -DGGML_CPU_REPACK=OFF `
  -DLLAMA_CURL=OFF
& $CMakePath --build build/android-arm64 --config Release

$jniLibs = "android/app/src/main/jniLibs/arm64-v8a"
New-Item -ItemType Directory -Force -Path $jniLibs | Out-Null

$cli = Get-ChildItem -Path build/android-arm64 -Recurse -File |
  Where-Object { $_.Name -eq "armmoe-cli" -or $_.Name -eq "armmoe-cli.so" } |
  Select-Object -First 1

if (-not $cli) {
  throw "armmoe-cli was not produced by the Android native build"
}

Copy-Item -LiteralPath $cli.FullName -Destination "$jniLibs/libarmmoe-cli.so" -Force

Get-ChildItem -Path build/android-arm64 -Recurse -File -Include "*.so" |
  Where-Object { $_.Name -ne "libarmmoe-cli.so" } |
  ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $jniLibs -Force }

Write-Host "Staged native runtime in $jniLibs"
