#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include <algorithm>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace yoke {

using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUgraph = void*;
using CUgraphExec = void*;
using CUresult = int;
using nvrtcProgram = void*;
using nvrtcResult = int;
using cublasHandle_t = void*;
using cublasStatus_t = int;

static constexpr int CUBLAS_OP_N = 0;
static constexpr int CUBLAS_OP_T = 1;
static constexpr int CUDA_R_32F  = 0;
static constexpr int CUDA_R_16F  = 2;
static constexpr int CUBLAS_COMPUTE_16F = 64;
static constexpr int CUBLAS_COMPUTE_32F = 68;
static constexpr int CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99;

static constexpr unsigned int CU_MEMHOSTALLOC_PORTABLE  = 0x01;
static constexpr unsigned int CU_MEMHOSTALLOC_DEVICEMAP = 0x02;
static constexpr unsigned int CU_MEMHOSTALLOC_WRITECOMBINED = 0x04;
static constexpr unsigned int CU_STREAM_NON_BLOCKING    = 0x01;
static constexpr unsigned int CU_EVENT_DISABLE_TIMING   = 0x02;
static constexpr int CU_STREAM_CAPTURE_MODE_GLOBAL      = 0;

// Dynamic loader for nvcuda.dll + nvrtc64_130_0.dll (ZERO build-time CUDA lib dependency!)
class CudaRuntime {
public:
    HMODULE hCuda = nullptr;
    HMODULE hNvrtc = nullptr;
    HMODULE hCublas = nullptr;
    cublasHandle_t cublas = nullptr;
    bool has_cublas = false;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUstream stream_main = nullptr;
    CUstream stream_copy = nullptr;
    CUmodule mod = nullptr;
    std::vector<CUmodule> extra_mods;
    std::string device_name;
    int sm_count = 0;
    int cc_major = 8, cc_minor = 6;
    size_t total_vram = 0;
    size_t allocated_vram = 0;
    std::vector<CUdeviceptr> dev_allocs_;
    std::vector<void*> host_allocs_;

    CudaRuntime() = default;
    CudaRuntime(const CudaRuntime&) = delete;
    CudaRuntime& operator=(const CudaRuntime&) = delete;

    ~CudaRuntime() {
        if (ctx) {
            if (cuCtxSetCurrent) cuCtxSetCurrent(ctx);
            if (has_cublas && cublas && cublasDestroy_v2) cublasDestroy_v2(cublas);
            for (CUdeviceptr p : dev_allocs_) {
                if (p && cuMemFree_v2) cuMemFree_v2(p);
            }
            for (void* hp : host_allocs_) {
                if (hp && cuMemFreeHost) cuMemFreeHost(hp);
            }
            if (cuModuleUnload) {
                for (CUmodule em : extra_mods) if (em) cuModuleUnload(em);
                if (mod) cuModuleUnload(mod);
            }
            if (stream_copy && cuStreamDestroy_v2) cuStreamDestroy_v2(stream_copy);
            if (stream_main && cuStreamDestroy_v2) cuStreamDestroy_v2(stream_main);
            if (cuCtxDestroy_v2) cuCtxDestroy_v2(ctx);
            ctx = nullptr;
        }
        if (hCublas) { FreeLibrary(hCublas); hCublas = nullptr; }
        if (hNvrtc)  { FreeLibrary(hNvrtc);  hNvrtc  = nullptr; }
        if (hCuda)   { FreeLibrary(hCuda);   hCuda   = nullptr; }
    }

    // Function pointers
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceTotalMem_v2)(size_t*, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult (*cuCtxSynchronize)() = nullptr;
    CUresult (*cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyDtoD_v2)(CUdeviceptr, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemHostGetDevicePointer_v2)(CUdeviceptr*, void*, unsigned int) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy_v2)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventSynchronize)(CUevent) = nullptr;
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, void*, void**) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuStreamBeginCapture_v2)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, uint64_t) = nullptr;
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = nullptr;
    CUresult (*cuGraphDestroy)(CUgraph) = nullptr;

    // NVRTC
    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;

    // cuBLAS 13 dynamic symbols (for Ampere FP16 Tensor Core tiled Prefill!)
    cublasStatus_t (*cublasCreate_v2)(cublasHandle_t*) = nullptr;
    cublasStatus_t (*cublasDestroy_v2)(cublasHandle_t) = nullptr;
    cublasStatus_t (*cublasSetStream_v2)(cublasHandle_t, CUstream) = nullptr;
    cublasStatus_t (*cublasGemmEx)(
        cublasHandle_t, int, int, int, int, int,
        const void*, const void*, int, int,
        const void*, int, int,
        const void*, void*, int, int,
        int, int) = nullptr;

    std::unordered_map<std::string, CUfunction> funcs;

    template<typename T>
    static void load_sym(HMODULE h, const char* name, T& dst) {
        dst = reinterpret_cast<T>(reinterpret_cast<void*>(GetProcAddress(h, name)));
        if (!dst) throw std::runtime_error(std::string("Missing symbol: ") + name);
    }

    static void check(CUresult r, const char* where) {
        if (r != 0) throw std::runtime_error(std::string("CUDA error ") + std::to_string(r) + " at " + where);
    }

    void init(int device_id = 0) {
        hCuda = LoadLibraryA("nvcuda.dll");
        if (!hCuda) throw std::runtime_error("Failed to load nvcuda.dll");

        // Try loading NVRTC from CUDA_PATH or common paths
        const char* cuda_path = std::getenv("CUDA_PATH");
        std::vector<std::string> candidates;
        if (cuda_path) {
            candidates.push_back(std::string(cuda_path) + "\\bin\\x64\\nvrtc64_130_0.dll");
            candidates.push_back(std::string(cuda_path) + "\\bin\\nvrtc64_130_0.dll");
            candidates.push_back(std::string(cuda_path) + "\\bin\\nvrtc64_120_0.dll");
        }
        candidates.push_back("nvrtc64_130_0.dll");
        candidates.push_back("nvrtc64_120_0.dll");
        static const char* CUDA_DIRS[] = {
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.3\\bin\\x64\\",
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2\\bin\\x64\\",
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.1\\bin\\x64\\",
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.0\\bin\\x64\\",
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin\\",
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin\\"
        };
        for (const char* dir : CUDA_DIRS) {
            candidates.push_back(std::string(dir) + "nvrtc64_130_0.dll");
            candidates.push_back(std::string(dir) + "nvrtc64_120_0.dll");
        }
        for (const auto& c : candidates) {
            hNvrtc = LoadLibraryA(c.c_str());
            if (hNvrtc) break;
        }
        if (!hNvrtc) throw std::runtime_error("Failed to load nvrtc64 DLL");

        load_sym(hCuda, "cuInit", cuInit);
        load_sym(hCuda, "cuDeviceGet", cuDeviceGet);
        load_sym(hCuda, "cuDeviceGetName", cuDeviceGetName);
        load_sym(hCuda, "cuDeviceTotalMem_v2", cuDeviceTotalMem_v2);
        load_sym(hCuda, "cuDeviceGetAttribute", cuDeviceGetAttribute);
        load_sym(hCuda, "cuCtxCreate_v2", cuCtxCreate_v2);
        load_sym(hCuda, "cuCtxSetCurrent", cuCtxSetCurrent);
        load_sym(hCuda, "cuCtxDestroy_v2", cuCtxDestroy_v2);
        load_sym(hCuda, "cuCtxSynchronize", cuCtxSynchronize);
        load_sym(hCuda, "cuMemGetInfo_v2", cuMemGetInfo_v2);
        load_sym(hCuda, "cuMemAlloc_v2", cuMemAlloc_v2);
        load_sym(hCuda, "cuMemFree_v2", cuMemFree_v2);
        load_sym(hCuda, "cuMemsetD8_v2", cuMemsetD8_v2);
        load_sym(hCuda, "cuMemsetD8Async", cuMemsetD8Async);
        load_sym(hCuda, "cuMemcpyHtoD_v2", cuMemcpyHtoD_v2);
        load_sym(hCuda, "cuMemcpyDtoH_v2", cuMemcpyDtoH_v2);
        load_sym(hCuda, "cuMemcpyDtoD_v2", cuMemcpyDtoD_v2);
        load_sym(hCuda, "cuMemcpyHtoDAsync_v2", cuMemcpyHtoDAsync_v2);
        load_sym(hCuda, "cuMemcpyDtoHAsync_v2", cuMemcpyDtoHAsync_v2);
        load_sym(hCuda, "cuMemHostAlloc", cuMemHostAlloc);
        load_sym(hCuda, "cuMemFreeHost", cuMemFreeHost);
        load_sym(hCuda, "cuMemHostGetDevicePointer_v2", cuMemHostGetDevicePointer_v2);
        load_sym(hCuda, "cuStreamCreate", cuStreamCreate);
        load_sym(hCuda, "cuStreamDestroy_v2", cuStreamDestroy_v2);
        load_sym(hCuda, "cuStreamSynchronize", cuStreamSynchronize);
        load_sym(hCuda, "cuEventCreate", cuEventCreate);
        load_sym(hCuda, "cuEventDestroy_v2", cuEventDestroy_v2);
        load_sym(hCuda, "cuEventRecord", cuEventRecord);
        load_sym(hCuda, "cuEventSynchronize", cuEventSynchronize);
        load_sym(hCuda, "cuStreamWaitEvent", cuStreamWaitEvent);
        load_sym(hCuda, "cuModuleLoadData", cuModuleLoadData);
        cuModuleUnload = reinterpret_cast<decltype(cuModuleUnload)>(reinterpret_cast<void*>(GetProcAddress(hCuda, "cuModuleUnload")));
        load_sym(hCuda, "cuModuleGetFunction", cuModuleGetFunction);
        load_sym(hCuda, "cuLaunchKernel", cuLaunchKernel);
        load_sym(hCuda, "cuStreamBeginCapture_v2", cuStreamBeginCapture_v2);
        load_sym(hCuda, "cuStreamEndCapture", cuStreamEndCapture);
        load_sym(hCuda, "cuGraphInstantiateWithFlags", cuGraphInstantiateWithFlags);
        load_sym(hCuda, "cuGraphLaunch", cuGraphLaunch);
        load_sym(hCuda, "cuGraphExecDestroy", cuGraphExecDestroy);
        load_sym(hCuda, "cuGraphDestroy", cuGraphDestroy);

        load_sym(hNvrtc, "nvrtcCreateProgram", nvrtcCreateProgram);
        load_sym(hNvrtc, "nvrtcCompileProgram", nvrtcCompileProgram);
        load_sym(hNvrtc, "nvrtcGetProgramLogSize", nvrtcGetProgramLogSize);
        load_sym(hNvrtc, "nvrtcGetProgramLog", nvrtcGetProgramLog);
        load_sym(hNvrtc, "nvrtcGetPTXSize", nvrtcGetPTXSize);
        load_sym(hNvrtc, "nvrtcGetPTX", nvrtcGetPTX);
        load_sym(hNvrtc, "nvrtcDestroyProgram", nvrtcDestroyProgram);

        check(cuInit(0), "cuInit");
        check(cuDeviceGet(&dev, device_id), "cuDeviceGet");
        char nbuf[256] = {};
        cuDeviceGetName(nbuf, 256, dev);
        device_name = nbuf;
        cuDeviceTotalMem_v2(&total_vram, dev);
        cuDeviceGetAttribute(&sm_count, 16, dev);
        cuDeviceGetAttribute(&cc_major, 75, dev);
        cuDeviceGetAttribute(&cc_minor, 76, dev);

        // CU_CTX_MAP_HOST = 0x08 (enable zero-copy pinned mapped host memory!)
        check(cuCtxCreate_v2(&ctx, 0x08, dev), "cuCtxCreate");
        check(cuStreamCreate(&stream_main, CU_STREAM_NON_BLOCKING), "cuStreamCreate main");
        check(cuStreamCreate(&stream_copy, CU_STREAM_NON_BLOCKING), "cuStreamCreate copy");
        // Note: Native Ampere mma.sync.m16n8k32 INT8 Tensor Core kernels are used by default
        // (saves ~300 MiB VRAM, ~520 MiB RAM, and ~350 ms cold cuBLAS cubin JIT!).
        // Call init_cublas() explicitly if cuBLAS FP16 fallback is requested.
    }

    bool init_cublas() {
        if (has_cublas) return true;
        const char* cuda_path = std::getenv("CUDA_PATH");
        std::vector<std::string> cb_cands;
        if (cuda_path) {
            cb_cands.push_back(std::string(cuda_path) + "\\bin\\x64\\cublas64_13.dll");
            cb_cands.push_back(std::string(cuda_path) + "\\bin\\cublas64_13.dll");
        }
        cb_cands.push_back("cublas64_13.dll");
        cb_cands.push_back("cublas64_12.dll");
        cb_cands.push_back("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.3\\bin\\x64\\cublas64_13.dll");
        cb_cands.push_back("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.0\\bin\\x64\\cublas64_13.dll");
        cb_cands.push_back("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin\\cublas64_12.dll");
        for (const auto& c : cb_cands) {
            hCublas = LoadLibraryA(c.c_str());
            if (hCublas) break;
        }
        if (hCublas) {
            cublasCreate_v2    = reinterpret_cast<decltype(cublasCreate_v2)>(reinterpret_cast<void*>(GetProcAddress(hCublas, "cublasCreate_v2")));
            cublasDestroy_v2   = reinterpret_cast<decltype(cublasDestroy_v2)>(reinterpret_cast<void*>(GetProcAddress(hCublas, "cublasDestroy_v2")));
            cublasSetStream_v2 = reinterpret_cast<decltype(cublasSetStream_v2)>(reinterpret_cast<void*>(GetProcAddress(hCublas, "cublasSetStream_v2")));
            cublasGemmEx       = reinterpret_cast<decltype(cublasGemmEx)>(reinterpret_cast<void*>(GetProcAddress(hCublas, "cublasGemmEx")));
            if (cublasCreate_v2 && cublasGemmEx && cublasCreate_v2(&cublas) == 0) {
                if (cublasSetStream_v2) cublasSetStream_v2(cublas, stream_main);
                has_cublas = true;
            }
        }
        return has_cublas;
    }

    // Row-major Y[B, M_total] sub-block [0..B, row_off..row_off+M_tile] = X_fp16[B, K] @ W_fp16[M_tile, K]^T
    void gemm_f16_f32_tc(CUdeviceptr d_w_f16, CUdeviceptr d_x_f16, CUdeviceptr d_y_f32,
                         int M_tile, int B, int K, int M_total, int row_off, float beta = 0.0f) {
        float alpha = 1.0f;
        CUdeviceptr y_ptr = d_y_f32 + (size_t)row_off * 4;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            M_tile, B, K,
            &alpha,
            reinterpret_cast<const void*>(d_w_f16), CUDA_R_16F, K,
            reinterpret_cast<const void*>(d_x_f16), CUDA_R_16F, K,
            &beta,
            reinterpret_cast<void*>(y_ptr), CUDA_R_32F, M_total,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != 0) throw std::runtime_error("cublasGemmEx failed: " + std::to_string(st));
    }

    // Same as above, writing FP16 output (FP32 accumulate -> FP16 output, halves scratch VRAM & doubles BW!)
    void gemm_f16_f16_tc(CUdeviceptr d_w_f16, CUdeviceptr d_x_f16, CUdeviceptr d_y_f16,
                         int M_tile, int B, int K, int M_total, int row_off, float beta = 0.0f) {
        float alpha = 1.0f;
        CUdeviceptr y_ptr = d_y_f16 + (size_t)row_off * 2;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            M_tile, B, K,
            &alpha,
            reinterpret_cast<const void*>(d_w_f16), CUDA_R_16F, K,
            reinterpret_cast<const void*>(d_x_f16), CUDA_R_16F, K,
            &beta,
            reinterpret_cast<void*>(y_ptr), CUDA_R_16F, M_total,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != 0) throw std::runtime_error("cublasGemmEx(f16) failed: " + std::to_string(st));
    }

    void compile_kernels(const char* src, const std::vector<std::string>& func_names) {
        nvrtcProgram prog = nullptr;
        if (nvrtcCreateProgram(&prog, src, "yoke_kernels.cu", 0, nullptr, nullptr) != 0)
            throw std::runtime_error("nvrtcCreateProgram failed");

        std::string arch_opt = "--gpu-architecture=compute_" + std::to_string(cc_major * 10 + cc_minor);
        const char* cuda_path = std::getenv("CUDA_PATH");
        std::string inc_opt = "-I";
        inc_opt += (cuda_path ? std::string(cuda_path) : std::string("C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.3")) + "\\include";

        const char* opts[3] = { arch_opt.c_str(), "--use_fast_math", inc_opt.c_str() };
        nvrtcResult rc = nvrtcCompileProgram(prog, 3, opts);
        if (rc != 0) {
            size_t lsz = 0;
            nvrtcGetProgramLogSize(prog, &lsz);
            std::string log(lsz, '\0');
            nvrtcGetProgramLog(prog, &log[0]);
            nvrtcDestroyProgram(&prog);
            throw std::runtime_error("NVRTC compile error:\n" + log);
        }
        size_t ptx_sz = 0;
        nvrtcGetPTXSize(prog, &ptx_sz);
        std::vector<char> ptx(ptx_sz);
        nvrtcGetPTX(prog, ptx.data());
        nvrtcDestroyProgram(&prog);

        CUmodule m = nullptr;
        check(cuModuleLoadData(&m, ptx.data()), "cuModuleLoadData");
        if (!mod) mod = m; else extra_mods.push_back(m);
        for (const auto& fn : func_names) {
            CUfunction f = nullptr;
            check(cuModuleGetFunction(&f, m, fn.c_str()), fn.c_str());
            funcs[fn] = f;
        }
    }

    CUdeviceptr alloc(size_t bytes) {
        if (bytes == 0) return 0;
        // Align to 256 bytes
        bytes = (bytes + 255) & ~255ULL;
        CUdeviceptr ptr = 0;
        check(cuMemAlloc_v2(&ptr, bytes), "cuMemAlloc");
        allocated_vram += bytes;
        dev_allocs_.push_back(ptr);
        return ptr;
    }

    CUdeviceptr alloc_zero(size_t bytes) {
        CUdeviceptr p = alloc(bytes);
        if (p) check(cuMemsetD8_v2(p, 0, bytes), "cuMemsetD8");
        return p;
    }

    void free_dev(CUdeviceptr ptr) {
        if (ptr) {
            cuMemFree_v2(ptr);
            dev_allocs_.erase(std::remove(dev_allocs_.begin(), dev_allocs_.end(), ptr), dev_allocs_.end());
        }
    }

    void* alloc_mapped_host(size_t bytes, CUdeviceptr& out_dev_ptr) {
        void* hptr = nullptr;
        check(cuMemHostAlloc(&hptr, bytes, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP), "cuMemHostAlloc");
        std::memset(hptr, 0, bytes);
        check(cuMemHostGetDevicePointer_v2(&out_dev_ptr, hptr, 0), "cuMemHostGetDevicePointer");
        host_allocs_.push_back(hptr);
        return hptr;
    }

    void h2d(CUdeviceptr dst, const void* src, size_t bytes) {
        if (bytes) check(cuMemcpyHtoD_v2(dst, src, bytes), "h2d");
    }
    void d2h(void* dst, CUdeviceptr src, size_t bytes) {
        if (bytes) check(cuMemcpyDtoH_v2(dst, src, bytes), "d2h");
    }
    void h2d_async(CUdeviceptr dst, const void* src, size_t bytes, CUstream s = nullptr) {
        if (bytes) check(cuMemcpyHtoDAsync_v2(dst, src, bytes, s ? s : stream_main), "h2d_async");
    }
    void d2h_async(void* dst, CUdeviceptr src, size_t bytes, CUstream s = nullptr) {
        if (bytes) check(cuMemcpyDtoHAsync_v2(dst, src, bytes, s ? s : stream_main), "d2h_async");
    }

    void launch(const char* name, unsigned int gx, unsigned int gy, unsigned int gz,
                unsigned int bx, unsigned int by, unsigned int bz,
                unsigned int smem, void** args, CUstream s = nullptr) {
        CUfunction f = funcs.at(name);
        check(cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, s ? s : stream_main, args, nullptr), name);
    }

    void sync(CUstream s = nullptr) {
        check(cuStreamSynchronize(s ? s : stream_main), "cuStreamSynchronize");
    }

    std::pair<size_t, size_t> vram_info() const {
        size_t free_b = 0, total_b = 0;
        cuMemGetInfo_v2(&free_b, &total_b);
        return {free_b, total_b};
    }
};

} // namespace yoke
