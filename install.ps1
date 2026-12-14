# Phollama Windows Installer (PowerShell)
$ErrorActionPreference = "Stop"

$Repo = "yuuichieguchi/Phollama"
$InstallDir = Join-Path $env:LOCALAPPDATA "Phollama\bin"
$Version = if ($env:PHOLLAMA_VERSION) { $env:PHOLLAMA_VERSION } else { "latest" }

Write-Host "Installing Phollama for Windows x86_64..." -ForegroundColor Cyan

if ($Version -eq "latest") {
    $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ "User-Agent" = "Phollama-Installer" }
    $Tag = $Release.tag_name
} else {
    $Tag = $Version
}

$Artifact = "phollama-windows-x86_64.zip"
$DownloadUrl = "https://github.com/$Repo/releases/download/$Tag/$Artifact"
$SumsUrl = "https://github.com/$Repo/releases/download/$Tag/SHA256SUMS.txt"

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("phollama-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $Artifact
    Write-Host "Downloading $DownloadUrl ..."
    Invoke-WebRequest -Uri $DownloadUrl -OutFile $ZipPath

    $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"
    Invoke-WebRequest -Uri $SumsUrl -OutFile $SumsPath
    $ExpectedLine = Get-Content $SumsPath | Where-Object { $_ -match [regex]::Escape($Artifact) } | Select-Object -First 1
    if ($ExpectedLine) {
        $ExpectedHash = ($ExpectedLine -split "\s+")[0].ToLowerInvariant()
        $ActualHash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($ActualHash -ne $ExpectedHash) {
            throw "SHA-256 checksum mismatch! Expected $ExpectedHash, got $ActualHash"
        }
        Write-Host "SHA-256 verified: $ActualHash" -ForegroundColor Green
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
    Copy-Item (Join-Path $TmpDir "Phollama.exe") (Join-Path $InstallDir "Phollama.exe") -Force

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not ($UserPath -split ";" | Where-Object { $_ -eq $InstallDir })) {
        $NewPath = if ([string]::IsNullOrEmpty($UserPath)) { $InstallDir } else { "$UserPath;$InstallDir" }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:Path = "$env:Path;$InstallDir"
    }

    Write-Host "Phollama $Tag installed to $InstallDir\Phollama.exe" -ForegroundColor Green
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
