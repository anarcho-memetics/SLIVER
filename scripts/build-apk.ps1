# Builds the release APK for sliver_android and prints the adb install command.
#
# Required environment variables (set in your Windows user environment or shell profile):
#   JAVA_HOME           JDK 21
#   ANDROID_HOME        Android SDK root
#   ANDROID_NDK_ROOT    NDK root
#
# Run from anywhere:  pwsh scripts/build-apk.ps1

$ErrorActionPreference = "Stop"

foreach ($name in "JAVA_HOME", "ANDROID_HOME", "ANDROID_NDK_ROOT") {
    if (-not (Get-Item "Env:$name" -ErrorAction SilentlyContinue)) { throw "Set $name first" }
}
$env:ANDROID_SDK_ROOT     = $env:ANDROID_HOME
$env:NDK_HOME             = $env:ANDROID_NDK_ROOT
$env:CARGO_APK2_JAVA_HOME = $env:JAVA_HOME
$env:CARGO_APK2_SDK_HOME  = $env:ANDROID_HOME
$env:Path                 = "$env:JAVA_HOME\bin;$env:Path"

$root   = Split-Path $PSScriptRoot -Parent
$crate  = Join-Path $root "crates\sliver_android"
$apkDir = Join-Path $root "target\release\apk"

Push-Location $root
try {
    Write-Host "==> cargo test --workspace" -ForegroundColor Cyan
    cargo test --workspace
    if ($LASTEXITCODE -ne 0) { throw "tests failed: refusing to build the APK" }

    Write-Host "==> cargo apk2 build --release" -ForegroundColor Cyan
    Push-Location $crate
    cargo apk2 build --release @args
    $built = $LASTEXITCODE
    Pop-Location
    if ($built -ne 0) { throw "cargo apk2 build failed" }
} finally { Pop-Location }

$apks = Get-ChildItem -Path $apkDir -Filter "*.apk"
if ($apks.Count -eq 0) { throw "No APK found in $apkDir" }

Write-Host "==> APKs in target/release/apk/:" -ForegroundColor Green
foreach ($apk in $apks) {
    Write-Host ("    {0}  ({1} MB)" -f $apk.Name, [math]::Round($apk.Length / 1MB, 2))
    Write-Host ("    adb install -r `"{0}`"" -f $apk.FullName)
}