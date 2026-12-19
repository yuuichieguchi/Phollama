param(
    [string]$BuildDir = 'build/windows-cuda'
)

$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $repoRoot

$buildAbs = if ([IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $repoRoot $BuildDir }
$appDir = Join-Path $buildAbs 'app'

$requiredFiles = @(
    @{ Src = (Join-Path $appDir 'Phollama.exe'); Dst = 'Phollama.exe' },
    @{ Src = (Join-Path $appDir 'cudart64_12.dll'); Dst = 'cudart64_12.dll' },
    @{ Src = (Join-Path $appDir 'cublas64_12.dll'); Dst = 'cublas64_12.dll' },
    @{ Src = (Join-Path $appDir 'cublasLt64_12.dll'); Dst = 'cublasLt64_12.dll' },
    @{ Src = (Join-Path $repoRoot 'README.md'); Dst = 'README.md' },
    @{ Src = (Join-Path $repoRoot 'LICENSE'); Dst = 'LICENSE' },
    @{ Src = (Join-Path $repoRoot 'CHANGELOG.md'); Dst = 'CHANGELOG.md' },
    @{ Src = (Join-Path $repoRoot 'third_party/llama.cpp/LICENSE'); Dst = 'LICENSE-llama.cpp' },
    @{ Src = (Join-Path $buildAbs 'LICENSE-curl'); Dst = 'LICENSE-curl' }
)

foreach ($item in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $item.Src)) {
        throw "Missing required file for packaging: $($item.Src)"
    }
}

$distDir = Join-Path $repoRoot 'dist'
New-Item -ItemType Directory -Force -Path $distDir | Out-Null

$archiveName = 'phollama-windows-x86_64-cuda.zip'
$archivePath = Join-Path $distDir $archiveName
$sumsPath = "$archivePath.sha256"

if (Test-Path -LiteralPath $archivePath) { Remove-Item -Force -LiteralPath $archivePath }
if (Test-Path -LiteralPath $sumsPath) { Remove-Item -Force -LiteralPath $sumsPath }

$stage = Join-Path ([IO.Path]::GetTempPath()) ('phollama-win-cuda-stage-' + [guid]::NewGuid().ToString('N'))
$verify = Join-Path ([IO.Path]::GetTempPath()) ('phollama-win-cuda-verify-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $stage | Out-Null
try {
    foreach ($item in $requiredFiles) {
        Copy-Item -Force -LiteralPath $item.Src -Destination (Join-Path $stage $item.Dst)
    }

    Write-Host "==> Creating $archivePath..."
    $names = $requiredFiles | ForEach-Object { $_.Dst }
    Push-Location $stage
    try {
        & cmake -E tar cf $archivePath --format=zip -- @names
        if ($LASTEXITCODE -ne 0) { throw 'Failed to create zip archive.' }
    } finally {
        Pop-Location
    }

    $hash = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $archiveName" | Out-File -FilePath $sumsPath -Encoding ascii -NoNewline
    Add-Content -LiteralPath $sumsPath -Value "`n" -NoNewline

    Write-Host "==> Verifying self-contained archive extraction..."
    New-Item -ItemType Directory -Force -Path $verify | Out-Null
    Expand-Archive -LiteralPath $archivePath -DestinationPath $verify -Force
    $origPath = $env:Path
    try {
        $filtered = ($origPath -split ';') | Where-Object { $_ -and ($_ -notmatch 'NVIDIA GPU Computing Toolkit\\CUDA') }
        $env:Path = ($filtered -join ';')
        $verOut = & (Join-Path $verify 'Phollama.exe') --version
        if ($LASTEXITCODE -ne 0) { throw "Extracted Phollama.exe --version failed (exit $LASTEXITCODE)" }
        Write-Host "Extracted binary version: $verOut"
    } finally {
        $env:Path = $origPath
    }

    Write-Host "==> Packaged $archivePath ($hash)"
} finally {
    Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $verify -Recurse -Force -ErrorAction SilentlyContinue
}
