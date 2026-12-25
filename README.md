# Yoke (`yoke.cpp`)

**Yoke** is a zero-build-dependency C++17 CUDA inference engine designed for **8 GiB VRAM / 16 GiB RAM laptops** running **Gemma 4** and **Qwen3.5 / Qwen3.6** (`IQ4_XS` GGUF) models, with optional **Dual-GPU (NVIDIA CUDA + AMD/Intel Zero-Copy UMA OpenCL)** horizontal splitting for tight-VRAM headroom.

By combining a **single-CUDA-Graph decode pass**, **SoA quantized layouts + Ampere `prmt`/`lop3`/`dp4a` LUT**, **zero-cuBLAS inline-PTX `mma.sync` INT8/FP16 Tensor Core prefill**, and **zero-`mmap` on-demand SSD row streaming** for massive cold embedding/PLE tables, `yoke.cpp` cuts host RAM footprint by **4.9×–11.5×** compared to `llama.cpp --no-mmap` (`218–256 MiB` vs `1,160–2,958 MiB`) while beating or matching `llama.cpp` on decode throughput.

[![CI](https://github.com/zhoukuncheng/yoke.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/zhoukuncheng/yoke.cpp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)
![Dependencies](https://img.shields.io/badge/Build%20Deps-Zero-success.svg)

---

## Core Design Highlights

1. **Zero-`mmap` On-Demand SSD Row Streaming (`NvmeRowCache`)**: Large cold lookup tables—such as Gemma-4-E4B's **1,848 MiB** Per-Layer Token Embedding (`per_layer_token_embd.weight`) and Qwen3.6-12B's **644 MiB** untied `token_embd.weight`—stay on disk and are fetched on-demand per token via Win32 `ReadFile` (`OVERLAPPED`) / POSIX `pread` behind a bounded LRU cache. Total process RAM stays at **218–256 MiB** even on 12B models (vs `1,160–2,958 MiB` in `llama.cpp --no-mmap`).
2. **Zero-cuBLAS Native Ampere SM 8.0+ Tensor Core Prefill**: Custom inline-PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`IQ4_XS` / `Q5_K` × `Q8_1`) and `mma.sync.m16n8k16` (`FP16`/`BF16`) GEMM kernels require **zero external CUDA libraries** at build or runtime—avoiding the ~300 MiB VRAM and ~520 MiB host RAM overhead of `cublas64`.
3. **Single-CUDA-Graph Decode & SoA Quantized GEMV**: Weights are repacked at load time into Structure-of-Arrays (`qs`, `qh`, `hdr`) for coalesced 128-byte warp loads and conflict-free register LUT dequantization (`__byte_perm` + `lop3` + `__dp4a`), fused with Split-K vectorized FlashDecode (`Q8_0` and 4-bit `--kv-q4` KV cache) inside a single `CUgraphExec`.
4. **Optional Dual-GPU Horizontal Yoking (`--igpu-split`, `--lm-igpu-split`)**: When a 12B model + desktop apps exceed 8 GiB VRAM, Yoke can split 10–15% of FFN columns/rows and LM-head vocabulary horizontally onto an AMD Radeon / Intel iGPU via zero-copy OpenCL UMA (`CL_MEM_ALLOC_HOST_PTR` / `CL_MEM_USE_HOST_PTR`), coordinated via mapped host atomic flags inside the same CUDA Graph.
5. **OpenAI-Compatible Local Server (`--serve`)**: Zero-dependency HTTP + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) with Gemma 4 `<|channel>thought...<channel|>` and Qwen `<think>...</think>` streaming parser (`reasoning_content` separation), multi-byte UTF-8 boundary buffering, and multi-turn prefix KV cache reuse.

---

## Architecture

```mermaid
flowchart LR
    GGUF["GGUF Model on SSD"] -->|"Hot Transformer Weights (SoA)"| DGPU["NVIDIA dGPU VRAM (SM 8.0+)<br/>Single CUDA Graph + mma.sync INT8 TC"]
    GGUF -->|"Optional 10-15% FFN / LM-Head<br/>(Tight-VRAM Relief Valve)"| IGPU["AMD / Intel iGPU (Optional)<br/>Zero-Copy UMA OpenCL (Wave32)"]
    GGUF -->|"On-Demand ReadFile / pread<br/>Cold Embeddings / PLE Table"| LRU["Bounded Host LRU Row Cache<br/>(218-256 MiB Process RAM)"]

    LRU -->|"Mapped Pinned Host"| DGPU
    DGPU <-->|"Mapped Atomic Flags + Watchdog"| IGPU
    DGPU --> API["CLI / OpenAI HTTP Server<br/>(/v1/chat/completions SSE)"]
```

---

## Benchmarks vs `llama.cpp`

All measurements below were reproduced directly by [`tests/bench_vs_llamacpp.py`](tests/bench_vs_llamacpp.py) (`.\bench_vs_llamacpp.ps1`) on the same laptop:
- **Hardware**: AMD Ryzen 7 6800H, **16 GiB LPDDR5 RAM**, **NVIDIA GeForce RTX 3070 Ti Laptop GPU** (8 GiB GDDR6, SM 8.6, 46 SMs), **AMD Radeon 680M** (RDNA2 `gfx1035`, UMA OpenCL).
- **Baseline**: `llama.cpp` build **`b9967`** (`CUDA 13`, `-fa on`, **`--no-mmap`** so host RAM Working Set is compared apples-to-apples without OS `mmap` page-cache inflation).
- **Parity**: Verified **8/8 exact tokenizer parity** (Chinese, English, Python/C++ indentation, contractions, emojis) and **24/24 bit-exact greedy token parity** via [`tests/test_parity.py`](tests/test_parity.py).
- **VRAM note**: GPU VRAM values are total device memory reported by `nvidia-smi` / `cuMemGetInfo` (includes ~1.4 GiB Windows desktop baseline on both engines).

| Workload (`IQ4_XS` GGUF) | Engine | Prefill (`tok/s`) | Decode (`tok/s`) | Process RAM (`MiB`) | Total GPU VRAM (`MiB`) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma-4-E4B** (`c=8192`, `pp266`, `tg64`) | `llama.cpp` (`--no-mmap`) | 567.5 | 73.68 | 2,929 | 4,771 | Baseline |
| **Gemma-4-E4B** (`c=8192`, `pp266`, `tg63`) | **`yoke`** | **1,075.0** | **85.54** | **255** | **4,084** | **1.89× pp / 1.16× tg / -11.5× RAM / -687 MiB VRAM** |
| **Gemma-4-E4B** (`c=8192`, **`pp4096`**, `tg64`) | `llama.cpp` (`--no-mmap`) | **2,200.8** | 69.64 | 2,958 | 4,774 | FA2 tiled prefill wins at 4K |
| **Gemma-4-E4B** (`c=8192`, **`pp4096`**, `tg63`) | **`yoke`** | 879.6 | **69.86** | **256** | **4,084** | **Decode parity, -11.5× RAM, -690 MiB VRAM** |
| **Gemma-4-12B** (`c=8192`, **`pp4096`**, `q4kv`) | `llama.cpp` (`--no-mmap`) | **1,090.6** | 33.09 | 1,160 | 7,787 | `-ctk q4_0 -ctv q4_0` |
| **Gemma-4-12B** (`c=8192`, **`pp4096`**, `--kv-q4`) | **`yoke`** | 294.2 | **34.20** | **242** | 7,992 | **1.03× decode / -4.8× RAM** |
| **Gemma-4-12B** (`c=32768`, **`pp4096`**, `q4kv`) | `llama.cpp` (`--no-mmap`) | **1,066.4** | 32.25 | 1,185 | 7,820 | `-ctk q4_0 -ctv q4_0` |
| **Gemma-4-12B** (`c=32768`, **`pp4096`**, `--kv-q4`) | **`yoke`** (Single-GPU) | 288.8 | **34.08** | **242** | 8,078 | **1.06× decode / -4.9× RAM** |
| **Gemma-4-12B** (`c=32768`, **`pp4096`**, `--kv-q4`) | **`yoke`** (Dual-GPU `10% s2 + 15% lm`) | 272.7 | 26.34 | 623 | **7,742** | Frees ~336 MiB dGPU VRAM for desktop apps |
| **Qwen3.6-12B** (`c=8192`, **`pp4096`**) | `llama.cpp` (`--no-mmap`) | **1,183.5** | 39.02 | 1,355 | 7,459 | Hybrid DeltaNet + Full Attn |
| **Qwen3.6-12B** (`c=8192`, **`pp4096`**) | **`yoke`** (Single-GPU) | 476.3 | **42.36** | **218** | 7,720 | **1.09× decode / -6.2× RAM** (644 MiB embd on SSD) |
| **Qwen3.6-12B** *(Tight VRAM offload, `pp266`)* | `llama.cpp` (`-ngl 18`, `--no-mmap`) | 424.0 | 11.39 | 2,987 | 5,952 | CPU offload baseline when dGPU is constrained |
| **Qwen3.6-12B** *(Tight VRAM Dual-GPU, `pp266`)* | **`yoke`** (`15% ffn + 15% lm`, `--kv-q4`) | **538.2** | **25.67** | **1,406** | 7,696* | **2.25× faster decode than `-ngl 18` CPU offload** |

*\*Note on VRAM in the final row: `yoke`'s `5,177 MiB` weights + `27 MiB` KV + `56 MiB` SSM + `76 MiB` scratch = **`5,336 MiB` allocated** (633 MiB offloaded to iGPU UMA); the remaining ~2.3 GiB in `nvidia-smi` total is Windows/CUDA context overhead.*

### Honest Trade-Offs & Current Limitations
- **Long-prompt (`pp4096+`) prefill**: `yoke`'s prefill attention kernel (`flash_prefill_attn`) is currently non-tiled ($O(L^2)$ global KV reads per query), so `llama.cpp -fa on` (FlashAttention-2 tiled Tensor Cores) is **2.5×–3.7× faster on 4K+ token single-shot prefills**. For multi-turn chat in `--serve`, Yoke mitigates this via **exact prefix KV cache reuse** so subsequent turns only prefill the new user message. Tiled FlashAttention-2 prefill is next on the roadmap.
- **When to use Dual-GPU (`--igpu-split` / `--lm-igpu-split`)**: Because an integrated GPU (~34 GB/s UMA) has ~1/10th the memory bandwidth of a discrete RTX 3070 Ti (~345 GB/s), **Single-GPU is always faster when the model fits comfortably in VRAM**. Dual-GPU horizontal splitting is designed as a **VRAM-overflow relief valve** when desktop apps/browsers or 32K KV caches push an 8 GiB card into WDDM spill or CPU offload (delivering ~26–33 tok/s vs ~11 tok/s CPU offload).

---

## Requirements & Supported Models / Quantizations

### Hardware & OS Requirements
- **OS**: Windows x64 (`nvcuda.dll`, `nvrtc64`, `OpenCL.dll`, WinSock2). Unit tests (`tests/test_unit.cpp`) also build and run on Linux.
- **GPU**: **NVIDIA Ampere or newer (Compute Capability $\ge 8.0$, e.g. RTX 30/40/50 series)** — required for native `mma.sync.aligned.m16n8k32` INT8 Tensor Core kernels (verified at startup).
- **Runtime DLLs**: NVIDIA display driver (`nvcuda.dll`) + CUDA Runtime 12/13 NVRTC DLL (`nvrtc64_130_0.dll` or `nvrtc64_120_0.dll`). **No CUDA SDK is required at compile time.**
- **Optional iGPU**: AMD Radeon or Intel integrated GPU with OpenCL runtime (`OpenCL.dll`) for `--igpu-split` / `--lm-igpu-split`.

### Supported GGUF Architectures & Exact Quantization Matrix
Yoke validates tensor quantization types strictly at load time and fails fast with a clear error on unsupported layouts:

| Architecture | Target GGUF | Attention / FFN Down | FFN Gate & Up | Token Embd / LM Head | PLE Table |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`gemma4`** (E2B / E4B / 12B / 27B) | `IQ4_XS` GGUF | `IQ4_XS` or `Q5_K` | `IQ4_XS` | `Q4_K` (tied) | `Q5_K` (on-demand SSD) |
| **`qwen35`** (Qwen3.5 / Qwen3.6 Hybrid) | `IQ4_XS` GGUF | `IQ4_XS` or `Q5_K` | `IQ4_XS` | `token_embd`: `IQ4_XS`/`Q4_K`/`Q5_K` (SSD)<br/>`output.weight`: `Q6_K` | N/A |

- **KV Cache Formats**: `Q8_0` (default) or 4-bit `Q4_0`-style (`--kv-q4`).

---

## Building from Source

### Option 1: PowerShell One-Liner (MinGW-w64 GCC)
```powershell
.\build.ps1
```
Builds `build\yoke.exe` and `build\yoke_tests.exe` with `-Wall -Wextra`.

### Option 2: CMake (MinGW / Ninja / Visual Studio)
```powershell
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

---

## Usage

### 1. CLI Text Generation
```powershell
# Gemma-4-E4B (Single-GPU, ~255 MiB RAM, ~85 tok/s)
.\build\yoke.exe -m path\to\gemma-4-E4B-it-IQ4_XS.gguf -p "<|turn>user`nExplain quantum tunneling simply.<turn|>`n<|turn>model`n" -n 128 --temp 0.6

# Gemma-4-12B with 16K context & 4-bit KV cache (~242 MiB RAM)
.\build\yoke.exe -m path\to\gemma-4-12b-it-IQ4_XS.gguf -c 16384 --kv-q4 -p "Summarize modern GPU memory hierarchy:" -n 256 --temp 0.6

# Tight-VRAM Dual-GPU relief mode (10% of every 2nd FFN layer + 15% LM-head on AMD/Intel iGPU)
.\build\yoke.exe -m path\to\gemma-4-12b-it-IQ4_XS.gguf -c 32768 --kv-q4 --igpu-split 0.10 --igpu-stride 2 --lm-igpu-split 0.15 --serve --port 8080
```

### 2. OpenAI-Compatible HTTP Server (`--serve`)
Compatible with **Jan**, **Open WebUI**, **OpenAI Python/JS SDKs**, **Continue**, and **Cursor**:

```powershell
.\build\yoke.exe -m path\to\gemma-4-12b-it-IQ4_XS.gguf -c 16384 --kv-q4 --serve --host 127.0.0.1 --port 8080
```

> **Security note**: `--host` defaults to `127.0.0.1` (`localhost` also resolves strictly to `127.0.0.1`; invalid addresses are rejected). Only pass `--host 0.0.0.0` on trusted networks, as the local HTTP server does not enforce API-key authentication.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma4",
    "messages": [{"role": "user", "content": "你好！请用三句话介绍异构双显卡推理的优势。"}],
    "temperature": 0.6,
    "stream": true
  }'
```

---

## Testing & Verification

```powershell
# 1. Cross-platform unit tests (tokenizer, O(n log n) BPE speed, host validation, UTF-8 & thinking parser)
.\build\yoke_tests.exe

# 2. End-to-end tokenizer parity (8/8 cases), 24-token greedy parity vs llama.cpp, & KV disconnect isolation
python tests\test_parity.py

# 3. Reproducible head-to-head benchmarks vs llama.cpp (--no-mmap, short & 4K prompts)
.\bench_vs_llamacpp.ps1 -ModelDir "C:\path\to\models" -LlamaServer "C:\path\to\llama-server.exe"
```

---

## Experimental: 3-Tier Sparse MoE Expert Cache Microbenchmark (`--bench-moe`)

`src/moe_cache.hpp` prototypes a 3-Tier heterogeneous Sparse MoE expert cache (**Tier-1 dGPU VRAM Hot Slab + Tier-2 Zero-Copy iGPU UMA Warm Pool + Tier-3 On-Demand SSD Cold Stream**).

> **Important scope caveat**: `yoke --bench-moe` is an **experimental hardware microbenchmark**, NOT an end-to-end MoE model loader. It executes real CUDA & OpenCL `IQ4_XS` SwiGLU expert kernels over a **synthetic routing trace** (hardcoded 78% Tier-1 / 19% Tier-2 / 3% Tier-3 hit rates across a 192-slot active working set, ~460 MiB) without router or attention layers. Full end-to-end MoE GGUF model loading is on the roadmap.

---

## Project Structure

```text
yoke.cpp/
├── src/
│   ├── main.cpp                 # CLI entry point, argument validation & auto-architecture dispatcher
│   ├── gguf.hpp                 # GGUF v2/v3 parser, zero-mmap file reader, LRU cache, O(n log n) BPE & Qwen Unicode pre-tokenizer
│   ├── quant.hpp                # IQ4_XS / Q4_K / Q5_K / Q6_K SoA repacking & horizontal slice extractors
│   ├── cuda_runtime.hpp         # Dynamic CUDA Driver API + NVRTC JIT loader (SM >= 8.0 check, zero cuBLAS)
│   ├── cuda_kernels.hpp         # SoA prmt+lop3+dp4a GEMV, Split-K FlashDecode & watchdog-guarded sync kernels
│   ├── cuda_kernels_extra.hpp   # Inline-PTX SM86 mma.sync INT8/FP16 Tensor Core GEMM & Qwen3.6 DeltaNet kernels
│   ├── igpu_opencl.hpp          # Dynamic OpenCL loader with full error checking & RDNA2/Arc Wave32 UMA kernels
│   ├── engine_base.hpp          # Polymorphic engine interface, Top-K/Top-P/Min-P sampler & UTF-8 stream buffer
│   ├── gemma4_engine.hpp        # Gemma 4 engine (on-demand SSD PLE, SWA+Global KV, Dual-GPU CUDA Graph + TC prefill)
│   ├── qwen35_engine.hpp        # Qwen3.5 / Qwen3.6 engine (Hybrid Gated DeltaNet SSM + Gated-Q Full Attention)
│   ├── moe_cache.hpp            # [Experimental] 3-Tier Sparse MoE expert cache microbenchmark
│   └── http_server.hpp          # Zero-dependency OpenAI HTTP + SSE server (thinking parser, KV prefix reuse)
├── tests/
│   ├── test_unit.cpp            # Cross-platform C++17 unit tests (CI-verified on Linux & Windows)
│   ├── test_parity.py           # Tokenizer + 24-token greedy parity vs llama.cpp & KV disconnect isolation test
│   └── bench_vs_llamacpp.py     # Reproducible head-to-head benchmark harness (yoke vs llama-server --no-mmap)
├── .github/workflows/ci.yml     # GitHub Actions CI (Linux GCC unit tests + Windows CMake build & tests)
├── CMakeLists.txt               # Cross-compiler CMake build & CTest configuration
├── build.ps1                    # MinGW-w64 one-step build script
├── bench_vs_llamacpp.ps1        # PowerShell wrapper for reproducible llama.cpp head-to-head benchmarks
└── LICENSE                      # MIT License
```

---

## Roadmap
- [ ] Tiled FlashAttention-2 Tensor Core prefill kernel (closing the `pp4096+` prefill gap vs `llama.cpp -fa on`)
- [ ] Full end-to-end Sparse MoE GGUF loader (e.g., Qwen3-30B-A3B / Qwen3.5 MoE) wired to `YokeMoECache`
- [ ] Broaden quantization support (`Q4_K_M` / `Q5_K_M` FFN fused kernels) and Linux CUDA/ROCm port

## Acknowledgements

- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) for pioneering the GGUF format, K-quant / I-quant block specifications, and open benchmarks.
- Tiered GPU-host-SSD caching & FlashDecoding literature that inspired Yoke's zero-`mmap` row streaming and Split-K decode attention.

## License

Released under the [MIT License](LICENSE).
