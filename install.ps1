# Install the native x86-64 CPU build in the current user's profile.
& {
    $ErrorActionPreference = 'Stop'
    $repo = 'yuuichieguchi/Phollama'
    $artifact = 'phollama-windows-x86_64.zip'
    $installDir = Join-Path $env:LOCALAPPDATA 'Phollama\bin'
    $version = $env:PHOLLAMA_VERSION
    $selector = 'latest'
    if ($version -and $version -ne 'latest') {
        if ($version -notmatch '^v?\d+\.\d+\.\d+([+-][\w.-]+)?$') { throw 'Invalid PHOLLAMA_VERSION' }
        $selector = 'tags/v' + $version.TrimStart('v')
    }
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repo/releases/$selector"
    $names = @($release.assets.name)
    if ($names -notcontains $artifact -or $names -notcontains "$artifact.sha256") {
        throw "Release $($release.tag_name) has no complete Windows package. Check https://github.com/$repo/releases."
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
        Copy-Item -LiteralPath $exe -Destination $installDir -Force
        $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
        if (($userPath -split ';') -notcontains $installDir) {
            [Environment]::SetEnvironmentVariable('Path', "$installDir;$userPath", 'User')
        }
        if (($env:Path -split ';') -notcontains $installDir) { $env:Path = "$installDir;$env:Path" }
        Write-Host "Installed $reported in $installDir"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
