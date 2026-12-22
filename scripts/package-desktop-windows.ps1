# Package native Windows x64 NSIS installer: dist/Phollama-v<VER>-windows-x64-setup.exe (+ .sha256).
param(
    [string]$BuildDir = "build/desktop-win",
    [string]$OutDir = "dist"
)
$ErrorActionPreference = "Stop"

$ver = (Get-Content -Raw "VERSION").Trim()
$tag = "v$ver"
$stage = Join-Path $OutDir "desktop-win-stage"
$exeName = "Phollama-$tag-windows-x64-setup.exe"
$outFile = Join-Path $OutDir $exeName
$sumsFile = "$outFile.sha256"

if (-not (Test-Path (Join-Path $BuildDir "Phollama.exe"))) {
    throw "Missing $BuildDir/Phollama.exe"
}
if (-not (Test-Path (Join-Path $BuildDir "PhollamaDesktop.exe"))) {
    throw "Missing $BuildDir/PhollamaDesktop.exe"
}

python3 desktop/assets/generate_icons.py desktop/assets

if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item (Join-Path $BuildDir "Phollama.exe") $stage -Force
Copy-Item (Join-Path $BuildDir "PhollamaDesktop.exe") $stage -Force
Get-ChildItem -Path $BuildDir -Filter "*.dll" -File -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item $_.FullName $stage -Force
}
Copy-Item "LICENSE" $stage -Force
Copy-Item "CHANGELOG.md" $stage -Force

if (Test-Path $outFile) { Remove-Item -Force $outFile }
makensis "/DVERSION=$ver" "/DSRC_DIR=$stage" "/DOUT_FILE=$outFile" "desktop\packaging\windows\phollama-setup.nsi"
Remove-Item -Recurse -Force $stage

$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $outFile).Hash.ToLowerInvariant()
"$hash  $exeName" | Set-Content -NoNewline -Encoding ASCII $sumsFile
Write-Host "Packaged $outFile ($hash)"
