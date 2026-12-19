# Install the native x86-64 build (CUDA 12 auto-selected on NVIDIA GPUs, or CPU) in the current user's profile.
# Set $env:PHOLLAMA_BACKEND to 'auto' (default), 'cuda', or 'cpu'.
& {
    $ErrorActionPreference = 'Stop'
    $repo = 'yuuichieguchi/Phollama'
    $cpuArtifact = 'phollama-windows-x86_64.zip'
    $cudaArtifact = 'phollama-windows-x86_64-cuda.zip'
    $cudaDlls = @('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')
    $installDir = Join-Path $env:LOCALAPPDATA 'Phollama\bin'
    $version = $env:PHOLLAMA_VERSION
    $backend = $env:PHOLLAMA_BACKEND
    if (-not $backend) { $backend = 'auto' }
    $backend = $backend.ToLowerInvariant()
    if ($backend -ne 'auto' -and $backend -ne 'cuda' -and $backend -ne 'cpu') {
        throw "Invalid PHOLLAMA_BACKEND '$backend' (expected 'auto', 'cuda', or 'cpu')."
    }
    $selector = 'latest'
    if ($version -and $version -ne 'latest') {
        if ($version -notmatch '^v?\d+\.\d+\.\d+([+-][\w.-]+)?$') { throw 'Invalid PHOLLAMA_VERSION' }
        $selector = 'tags/v' + $version.TrimStart('v')
    }
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repo/releases/$selector"
    $names = @($release.assets.name)
    $hasCpu = ($names -contains $cpuArtifact) -and ($names -contains "$cpuArtifact.sha256")
    $hasCuda = ($names -contains $cudaArtifact) -and ($names -contains "$cudaArtifact.sha256")
    $hasNvidia = $false
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $hasNvidia = $true
    } elseif ($env:SystemRoot -and (Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\nvcuda.dll'))) {
        $hasNvidia = $true
    }
    if ($backend -eq 'cuda') {
        if (-not $hasCuda) {
            throw "Release $($release.tag_name) has no complete Windows CUDA package ($cudaArtifact). Check https://github.com/$repo/releases or set `$env:PHOLLAMA_BACKEND='cpu'."
        }
        $artifact = $cudaArtifact
    } elseif ($backend -eq 'cpu') {
        if (-not $hasCpu) {
            throw "Release $($release.tag_name) has no complete Windows package. Check https://github.com/$repo/releases."
        }
        $artifact = $cpuArtifact
    } else {
        if ($hasNvidia -and $hasCuda) {
            $artifact = $cudaArtifact
        } elseif ($hasCpu) {
            $artifact = $cpuArtifact
        } else {
            throw "Release $($release.tag_name) has no complete Windows package. Check https://github.com/$repo/releases."
        }
    }
    $base = "https://github.com/$repo/releases/download/$($release.tag_name)"
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        $zip = Join-Path $tmp $artifact
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$artifact.sha256" -OutFile "$zip.sha256"
        $line = (Get-Content -Raw -LiteralPath "$zip.sha256").Trim()
        if ($line -notmatch ('^([0-9a-f]{64})  ' + [regex]::Escape($artifact) + '$')) {
            throw 'Invalid Windows checksum file.'
        }
        $expected = $Matches[1]
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$artifact" -OutFile $zip
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) {
            throw 'Windows package SHA-256 mismatch.'
        }
        Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force
        $exe = Join-Path $tmp 'Phollama.exe'
        $reported = & $exe --version
        if ($LASTEXITCODE -ne 0 -or ($reported -split ' ')[1] -ne $release.tag_name) {
            throw "The downloaded executable did not report $($release.tag_name)."
        }
        New-Item -ItemType Directory -Force -Path $installDir | Out-Null
        if ($artifact -eq $cudaArtifact) {
            Get-ChildItem -LiteralPath $tmp -Filter '*.dll' -File | ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination $installDir -Force
            }
        } else {
            foreach ($dll in $cudaDlls) {
                $stale = Join-Path $installDir $dll
                if (Test-Path -LiteralPath $stale) {
                    Remove-Item -LiteralPath $stale -Force -ErrorAction SilentlyContinue
                }
            }
        }
        Copy-Item -LiteralPath $exe -Destination $installDir -Force
        $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
        if (($userPath -split ';') -notcontains $installDir) {
            [Environment]::SetEnvironmentVariable('Path', "$installDir;$userPath", 'User')
        }
        if (($env:Path -split ';') -notcontains $installDir) { $env:Path = "$installDir;$env:Path" }
        $kind = if ($artifact -eq $cudaArtifact) { 'CUDA 12' } else { 'CPU' }
        Write-Host "Installed $reported ($kind) in $installDir"
        if ($artifact -eq $cudaArtifact -and -not $hasNvidia) {
            Write-Host 'Note: NVIDIA driver not detected. Install a CUDA 12 compatible driver for GPU acceleration.'
        }
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
