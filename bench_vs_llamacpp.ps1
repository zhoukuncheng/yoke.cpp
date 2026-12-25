# yoke.cpp vs llama.cpp reproducible head-to-head benchmark runner
param(
    [string]$ModelDir = $(if ($env:YOKE_MODEL_DIR) { $env:YOKE_MODEL_DIR } else { "$env:USERPROFILE\jan\llamacpp\models" }),
    [string]$LlamaServer = $(if ($env:LLAMA_SERVER_EXE) { $env:LLAMA_SERVER_EXE } else { "" })
)

$ErrorActionPreference = "Stop"
$exe = "$PSScriptRoot\build\yoke.exe"

if (-not (Test-Path $exe)) {
    & powershell -ExecutionPolicy Bypass -File "$PSScriptRoot\build.ps1"
}

if (-not $LlamaServer) {
    $found = Get-ChildItem -Path "$env:USERPROFILE\jan\llamacpp\backends" -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
    if ($found) { $LlamaServer = $found }
}

$pyArgs = @("$PSScriptRoot\tests\bench_vs_llamacpp.py", "--model-dir", $ModelDir)
if ($LlamaServer) {
    Write-Host "Comparing yoke.exe against: $LlamaServer (--no-mmap)"
    $pyArgs += @("--llama-server", $LlamaServer)
} else {
    Write-Host "llama-server.exe not found; running yoke.exe benchmarks only (pass -LlamaServer <path> for head-to-head)."
}

& python @pyArgs
