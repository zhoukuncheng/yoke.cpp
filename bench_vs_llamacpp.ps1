# yoke.cpp reproducible benchmark suite
param(
    [string]$ModelDir = $(if ($env:YOKE_MODEL_DIR) { $env:YOKE_MODEL_DIR } else { "$env:USERPROFILE\jan\llamacpp\models" })
)

$ErrorActionPreference = "Stop"
$exe = "$PSScriptRoot\build\yoke.exe"
$e4b = Join-Path $ModelDir "gemma-4-E4B-it-IQ4_XS\model.gguf"
$g12 = Join-Path $ModelDir "gemma-4-12b-it-IQ4_XS\model.gguf"
$q12 = Join-Path $ModelDir "Qwen3_6-12B-IQ-IQ4_XS\model.gguf"

if (-not (Test-Path $exe)) {
    & powershell -ExecutionPolicy Bypass -File "$PSScriptRoot\build.ps1"
}

if (Test-Path $e4b) {
    Write-Host "============================================================"
    Write-Host "1. Gemma-4-E4B (8K ctx, INT8 Tensor Core Prefill + Graph + NVMe PLE)"
    Write-Host "============================================================"
    & $exe -m $e4b -c 8192 -n 96 --bench --bench-prompt 266
}

if (Test-Path $g12) {
    Write-Host "`n============================================================"
    Write-Host "2. Gemma-4-12B (8K ctx, INT8 Tensor Core Prefill + 4-bit KV)"
    Write-Host "============================================================"
    & $exe -m $g12 -c 8192 -n 96 --kv-q4 --bench --bench-prompt 266

    Write-Host "`n============================================================"
    Write-Host "3. Gemma-4-12B (32K ctx, Single-GPU Graph + 4-bit KV)"
    Write-Host "============================================================"
    & $exe -m $g12 -c 32768 -n 96 --kv-q4 --bench --bench-prompt 266

    Write-Host "`n============================================================"
    Write-Host "4. Gemma-4-12B Tight-VRAM (32K ctx, Dual-GPU: ffn=15% + lm=15% + kv-q4)"
    Write-Host "============================================================"
    & $exe -m $g12 -c 32768 -n 96 --igpu-split 0.15 --igpu-stride 1 --lm-igpu-split 0.15 --kv-q4 --bench --bench-prompt 266
}

if (Test-Path $q12) {
    Write-Host "`n============================================================"
    Write-Host "5. Qwen3.6-12B (8K ctx, Single-GPU Gated DeltaNet + NVMe token_embd)"
    Write-Host "============================================================"
    & $exe -m $q12 -c 8192 -n 96 --bench --bench-prompt 193

    Write-Host "`n============================================================"
    Write-Host "6. Qwen3.6-12B Dual-GPU LM-Split (8K ctx, lm=15% on iGPU + kv-q4)"
    Write-Host "============================================================"
    & $exe -m $q12 -c 8192 -n 96 --lm-igpu-split 0.15 --kv-q4 --bench --bench-prompt 193

    Write-Host "`n============================================================"
    Write-Host "7. Qwen3.6-12B Tight-VRAM (8K ctx, Dual-GPU: ffn=15% + lm=15% + kv-q4)"
    Write-Host "============================================================"
    & $exe -m $q12 -c 8192 -n 96 --igpu-split 0.15 --igpu-stride 1 --lm-igpu-split 0.15 --kv-q4 --bench --bench-prompt 193
}

Write-Host "`n============================================================"
Write-Host "8. Yoke 3-Tier Sparse MoE Expert Hot-Cache Benchmark"
Write-Host "============================================================"
if (Test-Path $q12) {
    & $exe --bench-moe -m $q12
} else {
    & $exe --bench-moe
}
