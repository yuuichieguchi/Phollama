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

$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    $pyCmd = Get-Command python3 -ErrorAction SilentlyContinue
}
if (-not $pyCmd) {
    throw "Python interpreter not found (python or python3 required to generate icons)."
}
& $pyCmd.Source desktop/assets/generate_icons.py desktop/assets
if ($LASTEXITCODE -ne 0) {
    throw "generate_icons.py failed with exit code $LASTEXITCODE"
}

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

$makensisCmd = Get-Command makensis -ErrorAction SilentlyContinue
$makensisPath = if ($makensisCmd) {
    $makensisCmd.Source
} elseif (Test-Path "C:\Program Files (x86)\NSIS\makensis.exe") {
    "C:\Program Files (x86)\NSIS\makensis.exe"
} else {
    throw "makensis not found on PATH or at C:\Program Files (x86)\NSIS\makensis.exe"
}

$absStage = (Resolve-Path $stage).Path
$absOutFile = [System.IO.Path]::GetFullPath($outFile)
$absIconFile = (Resolve-Path "desktop/assets/phollama.ico").Path
$absNsiFile = (Resolve-Path "desktop/packaging/windows/phollama-setup.nsi").Path

& $makensisPath "/DVERSION=$ver" "/DSRC_DIR=$absStage" "/DOUT_FILE=$absOutFile" "/DICON_FILE=$absIconFile" $absNsiFile
if ($LASTEXITCODE -ne 0) {
    throw "makensis failed with exit code $LASTEXITCODE"
}
Remove-Item -Recurse -Force $stage

$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $absOutFile).Hash.ToLowerInvariant()
"$hash  $exeName`n" | Set-Content -NoNewline -Encoding ASCII $sumsFile
Write-Host "Packaged $outFile ($hash)"
