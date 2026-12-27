param(
    [string]$BuildDir = 'build/windows-cuda',
    [string]$CudaArchs = '',
    [int]$Jobs = 0
)

$ErrorActionPreference = 'Stop'

if (Test-Path 'C:\Program Files\Git\bin\bash.exe') {
    $env:Path = "C:\Program Files\Git\bin;$env:Path"
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $repoRoot

foreach ($tool in @('cl.exe', 'cmake', 'ninja', 'nvcc')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' not found on PATH. Run from an x64 MSVC Developer Command Prompt with CUDA Toolkit on PATH."
    }
}

if (-not (Test-Path 'third_party/llama.cpp/CMakeLists.txt')) {
    throw 'third_party/llama.cpp submodule is not initialized.'
}

$cudaRoot = $env:CUDA_PATH
if (-not $cudaRoot) {
    $nvccPath = (Get-Command nvcc).Source
    $cudaRoot = Split-Path (Split-Path $nvccPath -Parent) -Parent
}
$cudaBin = Join-Path $cudaRoot 'bin'
foreach ($dll in @('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')) {
    $dllPath = Join-Path $cudaBin $dll
    if (-not (Test-Path $dllPath)) {
        throw "Required CUDA 12 runtime DLL not found: $dllPath"
    }
}

if ($Jobs -le 0) {
    $cpuCount = [int]$env:NUMBER_OF_PROCESSORS
    if ($cpuCount -le 0) { $cpuCount = 4 }
    $Jobs = $cpuCount
}

$buildAbs = if ([IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $repoRoot $BuildDir }
New-Item -ItemType Directory -Force -Path $buildAbs | Out-Null

$curlVersion = '8.24.0'
$curlSha256 = 'fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174'
$curlArchive = Join-Path $buildAbs "curl-$curlVersion.tar.xz"
$curlSrc = Join-Path $buildAbs "curl-$curlVersion"
$curlBuild = Join-Path $buildAbs 'curl-build'
$depsDir = Join-Path $buildAbs 'deps'
$appDir = Join-Path $buildAbs 'app'

$curlConfig = Join-Path $depsDir 'lib\cmake\CURL\CURLConfig.cmake'
$curlLib = Join-Path $depsDir 'lib\libcurl.lib'
$depsLicense = Join-Path $depsDir 'LICENSE-curl'
$outLicense = Join-Path $buildAbs 'LICENSE-curl'

if ((Test-Path -LiteralPath $curlConfig) -and (Test-Path -LiteralPath $curlLib) -and (Test-Path -LiteralPath $depsLicense)) {
    Write-Host "==> Reusing cached static libcurl $curlVersion from $depsDir..."
    Copy-Item -Force -LiteralPath $depsLicense -Destination $outLicense
} else {
    if (-not (Test-Path $curlArchive)) {
        Write-Host "==> Downloading curl-$curlVersion.tar.xz..."
        Invoke-WebRequest -UseBasicParsing -Uri "https://curl.se/download/curl-$curlVersion.tar.xz" -OutFile "$curlArchive.part"
        Move-Item -Force -LiteralPath "$curlArchive.part" -Destination $curlArchive
    }

    $actualHash = (Get-FileHash -LiteralPath $curlArchive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $curlSha256) {
        throw "SHA-256 mismatch for curl-$curlVersion.tar.xz (expected $curlSha256, got $actualHash)"
    }

    if (-not (Test-Path $curlSrc)) {
        Write-Host "==> Extracting curl-$curlVersion.tar.xz..."
        Push-Location $buildAbs
        try {
            & cmake -E tar xf $curlArchive
            if ($LASTEXITCODE -ne 0) { throw 'Failed to extract curl source archive.' }
        } finally {
            Pop-Location
        }
    }

    Write-Host "==> Building static libcurl (Schannel, MSVC)..."
    & cmake -S $curlSrc -B $curlBuild -G Ninja `
        -DCMAKE_BUILD_TYPE=Release `
        "-DCMAKE_INSTALL_PREFIX=$depsDir" `
        -DBUILD_SHARED_LIBS=OFF `
        -DBUILD_CURL_EXE=OFF `
        -DBUILD_TESTING=OFF `
        -DCURL_USE_SCHANNEL=ON `
        -DCURL_USE_OPENSSL=OFF `
        -DCURL_DISABLE_LDAP=ON `
        -DCURL_DISABLE_LDAPS=ON `
        -DCURL_USE_LIBPSL=OFF `
        -DCURL_USE_LIBSSH2=OFF `
        -DCURL_ZLIB=OFF `
        -DCURL_BROTLI=OFF `
        -DCURL_ZSTD=OFF `
        -DUSE_NGHTTP2=OFF `
        -DCURL_USE_LIBIDN2=OFF `
        -DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=ON `
        -DBUILD_LIBCURL_DOCS=OFF `
        -DBUILD_MISC_DOCS=OFF
    if ($LASTEXITCODE -ne 0) { throw 'libcurl CMake configure failed.' }

    & cmake --build $curlBuild --target install --parallel $Jobs
    if ($LASTEXITCODE -ne 0) { throw 'libcurl build failed.' }

    Copy-Item -Force -LiteralPath (Join-Path $curlSrc 'COPYING') -Destination $depsLicense
    Copy-Item -Force -LiteralPath $depsLicense -Destination $outLicense
}

if (-not $CudaArchs) {
    $nvccVerText = (& nvcc --version 2>$null | Out-String)
    if ($nvccVerText -match 'release (\d+)\.(\d+)') {
        $cudaMaj = [int]$Matches[1]
        $cudaMin = [int]$Matches[2]
        if ($cudaMaj -gt 12 -or ($cudaMaj -eq 12 -and $cudaMin -ge 8)) {
            $CudaArchs = '75-virtual;80-virtual;86-real;89-real;120a-real'
        } else {
            $CudaArchs = '75-virtual;80-virtual;86-real;89-real'
        }
    } else {
        $CudaArchs = '75-virtual;80-virtual;86-real;89-real'
    }
}

$cmakeArgs = @(
    '-S', $repoRoot,
    '-B', $appDir,
    '-G', 'Ninja',
    '-DCMAKE_BUILD_TYPE=Release',
    '-DPHOLLAMA_ENABLE_LLAMACPP=ON',
    '-DPHOLLAMA_ENABLE_CURL=ON',
    '-DPHOLLAMA_ENABLE_CUDA=ON',
    '-DPHOLLAMA_PORTABLE_BUILD=ON',
    '-DPHOLLAMA_BUILD_DESKTOP=ON',
    "-DCURL_DIR=$depsDir/lib/cmake/CURL",
    "-DCMAKE_PREFIX_PATH=$depsDir",
    '-DCMAKE_REQUIRE_FIND_PACKAGE_CURL=ON',
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchs"
)

$haveCcache = [bool](Get-Command ccache -ErrorAction SilentlyContinue)
if ($haveCcache) {
    $env:CCACHE_BASEDIR = $repoRoot
    $env:CCACHE_NOHASHDIR = '1'
    $env:CCACHE_SLOPPINESS = 'time_macros,include_file_mtime,include_file_ctime,pch_defines'
    $cmakeArgs += '-DCMAKE_C_COMPILER_LAUNCHER=ccache'
    $cmakeArgs += '-DCMAKE_CXX_COMPILER_LAUNCHER=ccache'
    $cmakeArgs += '-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache'
    Write-Host "==> ccache enabled (base=$repoRoot)"
}

Write-Host "==> Configuring portable Windows x86-64 CUDA build in $appDir (archs=$CudaArchs)..."
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw 'Phollama CMake configure failed.' }

Write-Host "==> Building phollama_core and llama (fail-fast C++ check, -j$Jobs)..."
& cmake --build $appDir --target phollama_core llama --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw 'C++ build (phollama_core/llama) failed.' }

Write-Host "==> Building Phollama.exe, PhollamaDesktop.exe, and test_nvme_vkv.exe (-j$Jobs)..."
& cmake --build $appDir --target Phollama PhollamaDesktop phollama_test_nvme_vkv --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw 'Phollama / PhollamaDesktop / test_nvme_vkv build failed.' }

if ($haveCcache) {
    Write-Host '==> ccache stats:'
    & ccache -s
}

Write-Host "==> Staging CUDA 12 runtime DLLs from $cudaBin..."
foreach ($dll in @('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')) {
    Copy-Item -Force -LiteralPath (Join-Path $cudaBin $dll) -Destination (Join-Path $appDir $dll)
}

$exePath = Join-Path $appDir 'Phollama.exe'
if (-not (Test-Path $exePath)) {
    throw "Expected executable missing: $exePath"
}
$desktopExePath = Join-Path $appDir 'PhollamaDesktop.exe'
if (-not (Test-Path $desktopExePath)) {
    throw "Expected desktop executable missing: $desktopExePath"
}

Write-Host "==> Verifying Phollama.exe startup without CUDA on PATH..."
$origPath = $env:Path
try {
    $filtered = ($origPath -split ';') | Where-Object { $_ -and ($_ -notmatch 'NVIDIA GPU Computing Toolkit\\CUDA') }
    $env:Path = ($filtered -join ';')
    $verOut = & $exePath --version
    if ($LASTEXITCODE -ne 0) { throw "Phollama.exe --version failed (exit $LASTEXITCODE)" }
    Write-Host "Version: $verOut"
    & $exePath doctor --json | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Phollama.exe doctor --json failed (exit $LASTEXITCODE)" }
} finally {
    $env:Path = $origPath
}

Write-Host "==> Windows CUDA build complete: $exePath"
