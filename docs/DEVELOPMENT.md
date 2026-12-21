# Development notes

## Build troubleshooting

| Problem | Fix |
|---------|-----|
| `find_package(hip)` failed (no `hip-config.cmake`) | Add `-DCMAKE_PREFIX_PATH=/opt/rocm` |
| `enable_language(CUDA)` needs nvcc (AMD-only image) | Gate inkling2 CUDA blocks on `NOT STRATA_HIP_GFX906` |
| `__forceinline__` unknown to HIP/clang | Replace with `__attribute__((always_inline)) __attribute__((weak))` |
| Duplicate symbols `kv_fp8_to_f32`, etc. | `__attribute__((weak))` on `STRATA_KVF8_HD` macro |
| WMMA GEMM entry points missing (no matrix cores on gfx803) | Stub out `strata_wmma_gemm_*`, `strata_pf_gemm_*`, etc. |
| CUDA→HIP compat mappings missing | Add `#define` mappings in `strata_hip.h` (`cudaDevAttrIntegrated`, `cudaMemset2DAsync`, `cudaDevP2PAttrNativeAtomicSupported`, `cudaDeviceGetP2PAttribute`, `cudaDeviceGetPCIBusId`, `cudaErrorInvalidValue`) |
| `gemm_r9700.inc` (gfx1201, wave32) included on gfx803 | Gate on `!defined(STRATA_HIP_GFX906)` |
| `r9700_gemm::try_launch` calls on gfx803 | Gate with `&& !defined(STRATA_HIP_GFX906)` |
| `v_fma_mixlo_f16` asm on gfx803 | Add `|| defined(__gfx803__)` to gfx900 exclusion |
| `HIPBLAS_COMPUTE_32F` undeclared (ROCm 5.7 hipblas) | Remap to `HIPBLAS_R_32F`, `HIPBLAS_R_16F`, `HIPBLAS_R_16B` |
| sccache compile errors | Add `-DGGML_CCACHE=OFF` |
| `warpSize != 32` refusal on wave64 card | Gate with `#if !defined(STRATA_HIP_GFX906)` |

## Dual-GPU layer split

On HIP/gfx803 there is no `--expert-cache-remote` (CUDA-only). The only way to use
both cards is `--serve` mode with `--layer-split N`, which distributes model
layers across GPU 0 and GPU 1. On Polaris this crosses PCIe (no NVLink), so
inter-GPU layer traffic is slower than keeping everything on one card, but it lets
you run models whose combined expert cache would not fit on a single GPU's VRAM.

`--layer-split N` takes the first layer of GPU 1 (e.g. `--layer-split 20` for
40 layers means GPU 0 runs layers 0–19, GPU 1 runs layers 20–39).

## Measured decode speeds

| Mode | Speed | RAM | Notes |
|------|-------|-----|-------|
| Single-shot `strata generate` | ~6.2 tok/s | 16 GB | File-tier experts (mmap) |
| HTTP server + layer split | ~18-19 tok/s | 16 GB | Expert cache hit rate climbs with each request |
