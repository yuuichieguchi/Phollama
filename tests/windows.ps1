# Exercise the actual installer against the CI artifact before publication.
param(
    [string]$Artifact = 'phollama-windows-x86_64.zip'
)
$ErrorActionPreference = 'Stop'
$testTag = 'v' + (Get-Content -Raw "$PSScriptRoot/../VERSION").Trim()
if ($env:GITHUB_EVENT_NAME -eq 'release' -and $env:GITHUB_REF_NAME -ne $testTag) {
    throw 'The release tag does not match VERSION.'
}
$zipName = $Artifact
$isCuda = ($zipName -like '*-cuda.zip')
$dist = (Resolve-Path "$PSScriptRoot/../dist").Path
$root = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
$previousPath = [Environment]::GetEnvironmentVariable('Path', 'User')
$previousLocal = $env:LOCALAPPDATA
$previousModels = $env:PHOLLAMA_MODELS
$previousBackend = $env:PHOLLAMA_BACKEND
$previousProcessPath = $env:Path
$env:LOCALAPPDATA = $root
$env:PHOLLAMA_MODELS = Join-Path $root 'models'
if ($isCuda) {
    $env:PHOLLAMA_BACKEND = 'cuda'
} else {
    $env:PHOLLAMA_BACKEND = 'cpu'
}
$server = $null
$scenario = 'missing'
function Invoke-RestMethod {
    param($Uri)
    $assets = @(@{name=$zipName})
    if ($scenario -ne 'missing') { $assets += @{name="$zipName.sha256"} }
    return @{ tag_name=$testTag; assets=$assets }
}
function Invoke-WebRequest {
    param([switch]$UseBasicParsing, $Uri, $OutFile)
    $file = $Uri.Split('/')[-1]
    Copy-Item -LiteralPath (Join-Path $dist $file) -Destination $OutFile
    if ($scenario -eq 'corrupt' -and $file -eq $zipName) {
        Add-Content -LiteralPath $OutFile -Value 'corrupted'
    }
}
try {
    $installer = Join-Path $PSScriptRoot '../install.ps1'
    foreach ($scenario in @('missing','corrupt')) {
        try {
            & $installer
            throw 'Installer accepted invalid assets'
        } catch {
            if ($scenario -eq 'missing' -and $_ -notmatch 'no complete Windows') { throw }
            if ($scenario -eq 'corrupt' -and $_ -notmatch 'SHA-256 mismatch') { throw }
        }
    }
    if (-not $IsWindows) {
        Write-Host 'Installer rejection tests passed. Executable tests require Windows.'
        return
    }
    $scenario = 'valid'
    & $installer
    $binDir = Join-Path $root 'Phollama\bin'
    $exe = Join-Path $binDir 'Phollama.exe'
    if ((Get-Command Phollama.exe).Source -ne $exe) { throw 'Installed program is not on PATH' }
    if ($isCuda) {
        foreach ($dll in @('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')) {
            if (-not (Test-Path -LiteralPath (Join-Path $binDir $dll))) {
                throw "Missing CUDA runtime DLL in install dir: $dll"
            }
        }
    }
    & $exe doctor --json | ConvertFrom-Json | Out-Null
    if ($LASTEXITCODE) { throw 'doctor failed' }
    & $exe init-toy --out "$root/toy.phuf" --quant q8_0
    if ($LASTEXITCODE) { throw 'init-toy failed' }
    & $exe pull ([uri](Resolve-Path "$root/toy.phuf").Path).AbsoluteUri --out "$root/model.phuf"
    if ($LASTEXITCODE) { throw 'local pull failed' }
    $server = Start-Process -FilePath $exe -ArgumentList 'serve model.phuf --port 11435' -WorkingDirectory $root -PassThru -NoNewWindow
    $base = 'http://127.0.0.1:11435'
    $ready = $null
    for ($i = 0; $i -lt 60; $i++) {
        if ($server.HasExited) { throw 'Server exited during startup' }
        try { $ready = Microsoft.PowerShell.Utility\Invoke-RestMethod "$base/ready" -TimeoutSec 2; break }
        catch { Start-Sleep -Milliseconds 250 }
    }
    if (!$ready.ready -or !$ready.pull_supported) { throw 'Server did not become ready with pull support' }
    $ui = Microsoft.PowerShell.Utility\Invoke-WebRequest "$base/"
    if ($ui.Content -notmatch 'Phollama') { throw 'Missing Web UI' }
    $request = @{ model='photon-toy-2level'; messages=@(@{role='user'; content='Describe this model.'}); max_tokens=8; temperature=0 } | ConvertTo-Json -Depth 4
    $reply = Microsoft.PowerShell.Utility\Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $request -TimeoutSec 30
    if (!$reply.choices.Count) { throw 'Missing completion' }
    if ($env:GITHUB_EVENT_NAME -eq 'release') {
        & $exe pull qwen2.5-coder:0.5b
        if ($LASTEXITCODE) { throw 'Quick Start HTTPS pull failed' }
        $gguf = Get-ChildItem -LiteralPath $env:PHOLLAMA_MODELS -Filter '*.gguf' | Select-Object -First 1
        if (!$gguf) { throw 'Pulled GGUF model not found in PHOLLAMA_MODELS' }
        & $exe run $gguf.FullName -p 'Write a Python function to sum two numbers.' --max-tokens 16
        if ($LASTEXITCODE) { throw 'GGUF generation failed' }
    }
} finally {
    if ($server -and !$server.HasExited) { $server.Kill(); $server.WaitForExit() }
    if ($IsWindows) { [Environment]::SetEnvironmentVariable('Path', $previousPath, 'User') }
    $env:LOCALAPPDATA = $previousLocal
    $env:PHOLLAMA_MODELS = $previousModels
    $env:PHOLLAMA_BACKEND = $previousBackend
    $env:Path = $previousProcessPath
    Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
}
