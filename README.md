# Yoke (`yoke.cpp`)

**Yoke** is a zero-dependency C++17 heterogeneous LLM inference engine designed for **memory- and VRAM-constrained dual-GPU laptops & PCs** (e.g., 16 GiB RAM + 8 GiB discrete GPU + integrated UMA GPU + NVMe SSD).

Like a traditional **yoke** harnessing two draft animals to pull in parallel, `yoke.cpp` yokes your **NVIDIA discrete GPU (CUDA)**, **AMD/Intel integrated GPU (Zero-Copy UMA OpenCL)**, and **NVMe SSD (Direct I/O LRU Streaming)** together concurrently within a single unified CUDA Graph—breaking the 8 GiB VRAM wall without WDDM shared-memory thrashing or OS page-cache RAM bloat.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)
![Dependencies](https://img.shields.io/badge/Build%20Deps-Zero-success.svg)

---

## Why `yoke.cpp`?

Most consumer gaming/creator laptops ship with **two GPUs** (e.g., an 8 GiB NVIDIA RTX dGPU + an AMD Radeon or Intel Arc iGPU) and **16 GiB of system RAM**:

- When a 12B+ model or 32K context window exceeds 8 GiB VRAM, standard engines either spill allocations into **WDDM shared PCIe memory** (collapsing decode throughput by 2–4×) or split layers sequentially across devices over PCIe.
- `mmap`-ing multi-gigabyte GGUF files on a 16 GiB laptop pins 2–6 GiB of OS page cache in RAM, starving browsers, IDEs, and the integrated GPU's unified memory pool.
- Loading `cublas64` alone consumes ~520 MiB of process RAM and ~300 MiB of GPU VRAM for fatbins and workspaces.

`yoke.cpp` solves all three bottlenecks from first principles:

1. **Horizontal Tensor-Parallel Dual-GPU Yoking (`--igpu-split`, `--lm-igpu-split`)**: Instead of sequential layer handoffs, Yoke splits FFN (`W_gate` / `W_up` rows, `W_down` columns) and LM-head vocabulary rows *horizontally*. While the NVIDIA dGPU computes ~85% of a layer at ~345 GB/s GDDR6 bandwidth, the integrated GPU computes the remaining ~15% **simultaneously** in zero-copy Unified Memory (`CL_MEM_ALLOC_HOST_PTR` / `CL_MEM_USE_HOST_PTR`).
2. **Unified Single-CUDA-Graph Decode**: The entire token decode pass—including Dual-GPU synchronization—is captured into a **single `CUgraphExec`**, coordinating with the iGPU worker via cache-coherent pinned mapped host atomic flags (`CU_MEMHOSTALLOC_DEVICEMAP`) with microsecond latency.
3. **Zero-cuBLAS Native Ampere INT8/FP16 Tensor Core Prefill**: Custom inline-PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`IQ4_XS` / `Q5_K` × `Q8_1`) and `mma.sync.m16n8k16` (`FP16`/`BF16`) GEMM kernels deliver **>1,080 tok/s** prompt prefill with **0 external CUDA libraries** and **0 MiB cuBLAS VRAM/RAM overhead**.
4. **SoA Quantized Layouts + Ampere `prmt`/`lop3`/`dp4a` LUT**: Quantized weights are repacked at load time into Structure-of-Arrays (`qs`, `qh`, `hdr`) for 100% coalesced 128-byte warp transactions and conflict-free register LUT dequantization, paired with Split-K vectorized `__dp4a` FlashDecode (`Q8_0` and 4-bit `--kv-q4` KV cache).
5. **Direct NVMe SSD Row Streaming & 3-Tier Sparse MoE Cache**: Massive cold lookup tables (e.g., Gemma 4's 984 MiB Per-Layer Embedding table or Qwen3.6's 644 MiB untied `token_embd.weight`) stay on NVMe SSD behind a tiny LRU row cache (`ReadFile` / `pread`), keeping total process RAM at **218–260 MiB**. For Sparse MoE models (`--bench-moe`), Yoke implements a 3-Tier **dGPU VRAM (Hot) + iGPU UMA (Warm) + NVMe Direct I/O (Cold)** expert cache with TinyLFU-assisted eviction.

---

## Architecture

```mermaid
flowchart LR
    GGUF["GGUF Model on NVMe SSD"] -->|"Hot Transformer Weights (SoA)"| DGPU["Tier 1: NVIDIA dGPU VRAM<br/>Unified CUDA Graph + SM86 mma.sync INT8 TC"]
    GGUF -->|"10-20% Horizontal FFN / LM-Head<br/>or Warm MoE Experts"| IGPU["Tier 2: AMD / Intel iGPU<br/>Zero-Copy UMA OpenCL (Wave32)"]
    GGUF -->|"Direct ReadFile / pread<br/>Cold Embeddings / PLE / Cold Experts"| NVME["Tier 3: NVMe LRU Row Cache<br/>(< 260 MiB Process RAM)"]

    NVME -->|"Mapped Pinned Host"| DGPU
    DGPU <-->|"Zero-Copy Mapped Atomic Sync<br/>(Concurrent Execution)"| IGPU
    DGPU --> API["CLI / OpenAI HTTP Server<br/>(/v1/chat/completions SSE)"]
```

---

## Benchmarks vs `llama.cpp`

Tested on a thin-and-light dual-GPU laptop:
- **CPU / RAM**: AMD Ryzen 7 6800H, **16 GiB LPDDR5 RAM**
- **GPU 0 (dGPU)**: **NVIDIA GeForce RTX 3070 Ti Laptop GPU** (8 GiB GDDR6, 46 SMs, SM 8.6)
- **GPU 1 (iGPU)**: **AMD Radeon 680M** (RDNA2 `gfx1035`, Shared UMA OpenCL)
- **Baseline**: `llama.cpp` build `b9967` (CUDA 13.1 backend, `-fa on`), verified **24/24 bit-exact greedy token parity**

| Workload (`IQ4_XS` GGUF) | Engine | Prefill (`tok/s`) | Decode (`tok/s`) | Process RAM (`MiB`) | dGPU VRAM (`MiB`) | Speedup vs `llama.cpp` |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma-4-E4B** (`8K` ctx) | `llama.cpp` (CUDA 13) | 467.9 | 69.03 | 2,265 | 4,768 | 1.00× |
| **Gemma-4-E4B** (`8K` ctx) | **`yoke`** | **1,089.4** | **89.05** | **254** | **3,401** | **2.33× prefill / 1.29× decode (-8.9× RAM)** |
| **Gemma-4-12B** (`8K` ctx) | `llama.cpp` (CUDA 13) | 608.8 | 41.32 | 510 | 7,170 | 1.00× |
| **Gemma-4-12B** (`8K` ctx, `--kv-q4`) | **`yoke`** | **657.1** | **43.90** | **236** | **6,690** | **1.08× prefill / 1.06× decode (-480 MiB VRAM)** |
| **Gemma-4-12B** (`32K` long ctx) | `llama.cpp` (`-ctk q4_0 -ctv q4_0`) | 577.0 | 19.91 | 1,622 | 7,351 *(WDDM spill)* | 1.00× |
| **Gemma-4-12B** (`32K` ctx, `--kv-q4`) | **`yoke`** | **651.2** | **42.70** | **236** | **7,140** *(0 spill)* | **2.14× decode (-6.9× RAM)** |
| **Qwen3.6-12B** (`8K` ctx, Hybrid DeltaNet) | `llama.cpp` (CUDA 13) | 599.2 | 43.21 | 835 | 7,282 | 1.00× |
| **Qwen3.6-12B** (`8K` ctx) | **`yoke`** *(NVMe `token_embd`)* | **605.4** | **47.22** | **218** | **6,620** | **1.09× decode (-662 MiB VRAM, -3.8× RAM)** |
| **Qwen3.6-12B** *(Tight ~5.4 GiB VRAM cap)* | `llama.cpp` (`-ngl 18` CPU offload) | 275.4 | 14.48 | 2,490 | 5,480 | 1.00× |
| **Qwen3.6-12B** *(Tight VRAM Dual-GPU)* | **`yoke`** (`--igpu-split 0.15 --lm-igpu-split 0.15 --kv-q4`) | — | **30.00** | **1,240** *(UMA)* | **5,363** | **2.07× decode** |
| **15 GiB Sparse MoE** (`48L×128E` top-8) | Naive PCIe Offload Baseline | — | 20.41 | — | — | 1.00× |
| **15 GiB Sparse MoE** (`--bench-moe`) | **`yoke` 3-Tier** *(VRAM + iGPU UMA + NVMe)* | — | **27.57** | — | — | **1.35× decode** |

---

## Supported Architectures & Quantizations

- **Architectures**:
  - **`gemma4`** (Google Gemma 4 E2B / E4B / 12B / 27B — Sliding Window + Global Attention, Per-Layer Token Embeddings, Shared KV layers, Logit Softcapping)
  - **`qwen35`** (Qwen3.5 & Qwen3.6 Hybrid Architecture — Gated DeltaNet Recurrent SSM layers + Full Gated-Q Partial-RoPE Attention layers, untied `Q6_K` LM Head)
  - **3-Tier Sparse MoE Engine (`YokeMoECache`)** — Heterogeneous Tier-1 VRAM + Tier-2 Zero-Copy UMA + Tier-3 Direct NVMe SwiGLU expert execution (`--bench-moe`)
- **GGUF Quantizations**: `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16`, `F32`
- **KV Cache Formats**: `Q8_0` (default) and `Q4_0`-style 4-bit (`--kv-q4`)

---

## Building from Source

`yoke.cpp` has **zero external build-time library dependencies**—you do **not** even need the CUDA SDK headers/libraries at compile time. `nvcuda.dll`, `nvrtc64`, and `OpenCL.dll` are dynamically loaded at runtime and kernels are JIT-compiled to your exact GPU SM architecture.

### Requirements
- Windows x64 with an NVIDIA GPU driver installed (`nvcuda.dll` + `nvrtc64_130_0.dll` or `nvrtc64_120_0.dll` from CUDA Runtime 12/13)
- Optional: AMD Radeon or Intel integrated GPU with OpenCL runtime (`OpenCL.dll`) for Dual-GPU `--igpu-split` / `--lm-igpu-split`
- A C++17 compiler (MinGW-w64 GCC 11+, Clang, or MSVC)

### Option 1: PowerShell One-Liner (MinGW-w64 GCC)
```powershell
.\build.ps1
```
Produces `build\yoke.exe`.

### Option 2: CMake (MinGW / Ninja / Visual Studio)
```powershell
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

---

## Usage

### 1. CLI Text Generation
```powershell
# Single-GPU fast inference (automatic NVMe streaming for cold embedding/PLE tables)
.\build\yoke.exe -m path\to\gemma-4-E4B-it-IQ4_XS.gguf -p "Explain quantum tunneling in simple terms:" -n 128

# 32K Long-Context on an 8 GiB GPU using 4-bit KV cache
.\build\yoke.exe -m path\to\gemma-4-12b-it-IQ4_XS.gguf -c 32768 --kv-q4 -p "Summarize the architecture of modern GPUs:" -n 256

# Dual-GPU Yoking (offload 15% of FFN + 15% of LM-head to AMD/Intel iGPU concurrently)
.\build\yoke.exe -m path\to\Qwen3_6-12B-IQ4_XS.gguf --igpu-split 0.15 --lm-igpu-split 0.15 --kv-q4 -p "Write a lock-free ring buffer in C++17:" -n 256 --temp 0.6
```

### 2. OpenAI-Compatible HTTP Server (`--serve`)
Start a local drop-in OpenAI API server compatible with **OpenAI Python/JS SDKs**, **Open WebUI**, **Jan**, **Continue**, and **Cursor**:

```powershell
.\build\yoke.exe -m path\to\Qwen3_6-12B-IQ4_XS.gguf --kv-q4 --serve --host 127.0.0.1 --port 8080
```

Query with `curl` (supports both JSON and `stream: true` Server-Sent Events):
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6",
    "messages": [{"role": "user", "content": "你好！请用三句话介绍异构双显卡推理的优势。"}],
    "max_tokens": 128,
    "temperature": 0.6,
    "stream": true
  }'
```

### 3. Reproducible Benchmarks
```powershell
# Standardized throughput benchmark
.\build\yoke.exe -m path\to\model.gguf -c 8192 -n 96 --bench --bench-prompt 266

# 3-Tier Sparse MoE (VRAM + Zero-Copy iGPU UMA + Direct NVMe) hardware benchmark
.\build\yoke.exe --bench-moe

# Run full benchmark suite against local models directory
.\bench_vs_llamacpp.ps1 -ModelDir "C:\path\to\models"
```

### CLI Options Reference
| Flag | Description | Default |
| :--- | :--- | :--- |
| `-m, --model <path>` | Path to `.gguf` model file | *(required)* |
| `-p, --prompt <text>` | Input prompt text | `"The capital of France is"` |
| `-n, --n-predict <int>` | Maximum tokens to generate | `64` |
| `-c, --ctx <int>` | Context window size | `8192` |
| `--kv-q4` | 4-bit quantized KV cache (halves KV VRAM & bandwidth) | `false` (`Q8_0`) |
| `--igpu-split <0..0.8>` | Horizontal FFN fraction yoked to integrated GPU (UMA OpenCL) | `0.0` |
| `--igpu-stride <int>` | Split every `N`-th layer across dGPU + iGPU | `1` |
| `--lm-igpu-split <0..0.8>` | Horizontal LM-head vocabulary fraction yoked to integrated GPU | `0.0` |
| `--nvme-cache-mb <int>` | Host RAM cap (MiB) for NVMe SSD LRU row cache | `256` |
| `--no-graph` | Disable CUDA Graph capture during decode | `false` |
| `--temp <float>` | Sampling temperature (`<= 0` uses fast device-side greedy argmax) | `0.0` |
| `--top-k <int>` / `--top-p <f>` / `--min-p <f>` | Top-K, Top-P nucleus, and Min-P sampling filters | `40` / `0.95` / `0.05` |
| `--repeat-penalty <f>` | Repetition penalty over recent context | `1.0` |
| `--serve` | Launch OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`) | `false` |
| `--host <ip>` / `--port <int>` | HTTP server bind address and port | `127.0.0.1` / `8080` |
| `--bench` / `--bench-moe` | Run standardized dense or 3-Tier Sparse MoE throughput benchmark | `false` |
| `--profile` | Print per-stage microsecond kernel execution breakdown | `false` |

---

## Project Structure

```text
yoke.cpp/
├── src/
│   ├── main.cpp                 # CLI entry point, auto-architecture dispatcher & benchmark runner
│   ├── gguf.hpp                 # Zero-mmap GGUF v2/v3 parser, DirectFile NVMe I/O, LRU cache & BPE tokenizer
│   ├── quant.hpp                # IQ4_XS / Q4_K / Q5_K / Q6_K SoA repacking & horizontal slice extractors
│   ├── cuda_runtime.hpp         # Dynamic CUDA Driver API + NVRTC JIT loader (zero CUDA SDK build dep)
│   ├── cuda_kernels.hpp         # SoA prmt+lop3+dp4a GEMV, Split-K FlashDecode & super-fused norm kernels
│   ├── cuda_kernels_extra.hpp   # Inline-PTX SM86 mma.sync INT8/FP16 Tensor Core GEMM & Qwen3.6 DeltaNet kernels
│   ├── igpu_opencl.hpp          # Dynamic OpenCL loader & RDNA2/Arc Wave32 zero-copy UMA kernels
│   ├── engine_base.hpp          # Polymorphic engine interface, Top-K/Top-P/Min-P sampler & UTF-8 stream buffer
│   ├── gemma4_engine.hpp        # Gemma 4 engine (PLE NVMe streaming, SWA+Global KV, Dual-GPU CUDA Graph)
│   ├── qwen35_engine.hpp        # Qwen3.5 / Qwen3.6 engine (Hybrid Gated DeltaNet SSM + Gated-Q Full Attention)
│   ├── moe_cache.hpp            # 3-Tier (VRAM + iGPU UMA + NVMe) Sparse MoE Expert Hot-Cache & benchmark
│   └── http_server.hpp          # Zero-dependency OpenAI-compatible HTTP + SSE streaming server
├── CMakeLists.txt               # Cross-compiler CMake build configuration
├── build.ps1                    # Fast MinGW-w64 one-step build script
├── bench_vs_llamacpp.ps1        # Reproducible benchmark suite
└── LICENSE                      # MIT License
```

---

## Acknowledgements

- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) for pioneering the GGUF ecosystem and K-quant / I-quant block formats.
- Tiered GPU-host-SSD caching & MoE locality research (including *Strata* and *FlashDecoding*) that inspired Yoke's Direct NVMe LRU streaming and 3-Tier UMA expert cache.

## License

Released under the [MIT License](LICENSE).
