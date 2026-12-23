# strata-gfx803

Run [Strata](https://github.com/Niko1221/Strata) on AMD **gfx803 (Polaris)** GPUs —
RX 4xx / RX 5xx class cards (e.g. RX 570, RX 580) — using **ROCm 5.7**.

Strata upstream only ships gfx1100-class (wave32) HIP engines. gfx803 is wave64,
so this port reuses upstream's `STRATA_HIP_GFX906` wave64 compat path (the same
one [xxDoman](https://github.com/xxDoman/strata-gfx906) documented for gfx906)
with gfx803-specific patches for the `__device__` global-variable crash on Polaris.

## What works

| Check | Result |
|-------|--------|
| Build (`docker build`) | ✅ Succeeds (~30 min) |
| Dual gfx803 GPUs visible | ✅ (`rocminfo` lists RX 570 + RX 580) |
| `strata --help` | ✅ Full output |
| Model loads and session starts | ✅ Engine 0.1.88 |
| Inference (single-shot `strata generate`) | ✅ EXIT 0 |
| Decode speed (single-shot, file-tier experts) | ~6.2 tok/s (16 GB RAM) |
| Decode speed (HTTP server, layer split) | ~18-19 tok/s (16 GB RAM) |
| **HTTP server (`--serve`)** | ✅ OpenAI-/Anthropic-compatible API |
| **Dual-GPU layer split (`--layer-split`)** | ✅ Layers split across GPU 0 and GPU 1 |

## Quick start

### 1. Configure your environment

Copy `.env.example` to `.env` and edit it for your system:

```bash
cp .env.example .env
# Edit .env: set MODEL_DIR to your model directory absolute path
```

**Important:** `MODEL_DIR` should be the **parent directory** of your model pack folder — not the model folder itself.

The container mounts `${MODEL_DIR}:/models:ro`, so inside the container your
model files live at `/models/$STRATA_MODEL_SUBDIR/` (the subdirectory is set by
`STRATA_MODEL_SUBDIR` in `.env`, default `qwen4-35b-a3b-q4km-strata`). The
server config template (`strata-gfx803.json`) references paths like
`/models/$STRATA_MODEL_SUBDIR/pack`, so `MODEL_DIR` must be one level up.

To swap models without rebuilding the image, change `STRATA_MODEL_SUBDIR`,
`STRATA_MODEL_NAME` and `STRATA_PLE_GGUF` in `.env` (or export them before
running) and restart the container.

Example directory layout on your host:

```
~/public-strata-gfx803/
  models/                              <-- this is your MODEL_DIR
    qwen4-35b-iq3xxs-strata/           <-- model pack directory
      pack/
        native_experts.txt
        dense.bin
        index.txt
        tokenizer/
          vocab.json
      trunk40.gguf
      Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-00001-of-00002.gguf
      Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-00002-of-00002.gguf
      expert-profile.bin
```

Example `.env`:

```bash
MODEL_DIR=/home/yourname/public-strata-gfx803/models
STRATA_PORT=8080
LAYER_SPLIT=20
MAX_CONTEXT=4096
STRATA_ARENA_HOSTMALLOC=1
```

The `.env` file controls:

| Variable | Purpose | Default |
|----------|---------|---------|
| `MODEL_DIR` | Absolute path to your model directory on the host | (required) |
| `STRATA_PORT` | Host port for the HTTP server | 8080 |
| `LAYER_SPLIT` | First layer of GPU 1 (e.g. 20 for a 40-layer model) | 20 |
| `MAX_CONTEXT` | Strata context window in tokens | 4096 |
| `RENDER_GROUP` | Host render group GID | 992 |
| `VIDEO_GROUP` | Host video group GID | 44 |
| `STRATA_ARENA_HOSTMALLOC` | Use host malloc for expert arena (may improve speed on 16 GB RAM) | 1 |
| `STRATA_GPU_MODE` | `multi` (both GPUs) or `single` (one GPU) | `multi` |
| `STRATA_GPU` | Comma-separated GPU ids (e.g. `0,1`, `0`, `1`) | `0,1` |
| `STRATA_KV_TYPE` | KV cache quantization: `fp16` or `int8` | `fp16` |
| `STRATA_RESIDENT_EXPERTS` | `1` to keep all experts resident in RAM (needs ~17 GB RAM) | `0` |

The remaining variables (`HSA_OVERRIDE_GFX_VERSION`, `ROCM_ARCH`, etc.) are
Strata/ROCm settings you typically don't need to change.

Both `docker-compose.yml` and `run.sh` read `.env` automatically, so you only
need to edit that one file.

### 2. Build the image

From the `strata-gfx803/` directory:

```bash
docker build -f Dockerfile_rocm57_strata -t strata-gfx803:v1 .
```

Build time is ~30 minutes (with `-j1`). Use `--build-arg JOBS=N` to change
parallelism; on 16 GB systems, higher values risk OOM.

### 3. Prepare model files

You need a Strata i-quant pack (IQ3_XXS, IQ3_S, or IQ2_XS) with a
`native_experts.txt` file. These run on AVX-2 CPUs (Zen 1 and newer).
The Q2_0 pack requires AVX-512 and will not run on older CPUs.

Example: [lethalbeats/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-GGUF](https://huggingface.co/lethalbeats/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-GGUF)

Building the pack requires the [Strata source](https://github.com/Niko1221/Strata)
checked out as `strata-src/` (you only need this for pack building, not for
running the server):

```bash
# From inside your model directory: ~/public-strata-gfx803/models/qwen4-35b-iq3xxs-strata/
cd models/qwen4-35b-iq3xxs-strata

# 1. Clone Strata source (one-time, for pack building tools)
git clone https://github.com/Niko1221/Strata.git strata-src

# 2. Split shard 1 into a 40-layer trunk view
python strata-src/terminal/tools/qwen4_split_gguf.py \
  --gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-00001-of-00002.gguf \
  --out trunk40.gguf

# 3. Build the i-quant Strata pack (creates pack/tokenizer/, native_experts.txt, etc.)
python strata-src/terminal/tools/iq_pack.py \
  --gguf trunk40.gguf --out pack --compat-bf16

# 4. Build the expert profile (required by --spec)
python3 strata-src/terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile.bin

# When finished, your directory should look like:
#   models/qwen4-35b-iq3xxs-strata/
#     pack/                      (created by iq_pack.py)
#     trunk40.gguf               (created by qwen4_split_gguf.py)
#     expert-profile.bin         (created by make_profile.py)
#     Qwen4-35B-...-00001-of-00002.gguf   (downloaded from HF)
#     Qwen4-35B-...-00002-of-00002.gguf   (downloaded from HF)
```

> **Important:** Your `.env` `MODEL_DIR` should point to `models/` (the parent of
> your model pack folder), not the model directory itself. The container mounts
> `${MODEL_DIR}:/models`, so inside the container your files are at
> `/models/$STRATA_MODEL_SUBDIR/` (set by `STRATA_MODEL_SUBDIR` in `.env`).

### 4. Run

**Single-shot generation:**

```bash
./run.sh --tokens "1,2,3,4,5"
```

**HTTP server with GPU selection (OpenAI-compatible API):**

```bash
# Multi-GPU: both cards with layer split (default .env: STRATA_GPU=0,1)
./run.sh --serve

# Single-GPU: pick one card (set STRATA_GPU_MODE=single, STRATA_GPU=0 or 1 in .env)
./run.sh --serve  # uses STRATA_GPU from .env
```

Set `STRATA_GPU_MODE=single` and `STRATA_GPU=1` in `.env` to run on only GPU 1.
Recommended for 16 GB systems: `STRATA_KV_TYPE=int8` (uses less VRAM, better
prompt throughput) and `STRATA_RESIDENT_EXPERTS=0` (resident experts exhaust
16 GB RAM and slow things down).

The server exposes an OpenAI-/Anthropic-compatible HTTP API on `http://localhost:8080`:

| Endpoint | Description |
|----------|-------------|
| `GET /v1/models` | List available models |
| `POST /v1/chat/completions` | OpenAI-compatible chat (stream + non-stream) |
| `POST /v1/completions` | OpenAI-compatible completions |
| `POST /v1/messages` | Anthropic-compatible messages |
| `GET /health` | Health check |

Example:

```bash
curl http://localhost:8080/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt":"Hello","max_tokens":4}'
```

Connect OpenWebUI or any OpenAI-compatible client to `http://localhost:8080/v1`.

> **Warning:** The server JSON (`strata-gfx803.json`) sets `"host": "0.0.0.0"` inside the container. When using `docker-compose.yml`, the port is bound to `127.0.0.1` only, so the API is not exposed on your LAN. If you run the container directly with `docker run -p 8080:8080`, the API will be exposed on all interfaces with no authentication — do not expose it on untrusted networks.

> **Note:** `./run.sh` accepts raw token IDs via `--tokens`, not plain text.
> Tokenize your text with your own tokenizer before passing IDs to `--tokens`.

### 5. GPU passthrough

The container needs direct access to both GPUs. `docker-compose.yml` already passes
through `/dev/dri` and `/dev/kfd` with groups 992 (render) and 44 (video). Make sure
your user is in those groups on the host:

```bash
sudo usermod -aG render,video $USER
# Then log out and back in for group changes to take effect
```

### RAM note

With 16 GB system RAM, Strata's expert arena (12.84 GiB) doesn't fully fit, so
experts are read from disk via mmap — slower but works. With 32+ GB RAM, the
arena fits in memory and decode is faster.

On 16 GB systems, `STRATA_ARENA_HOSTMALLOC=1` (the default) lets the expert
arena use host malloc instead of pinned GPU memory, which potentially improves
decode speed.

You can also increase `MAX_CONTEXT` in `.env` (default 4096) for longer
contexts, at the cost of more VRAM/RAM per request.

## Benchmark comparison

Results below are from a first-run baseline comparing Strata against
llama.cpp on the same hardware (dual gfx803, RX 570 + RX 580). The models
and engines differ, so treat these as illustrative rather than definitive.

| Metric | Strata | llama.cpp |
|--------|--------|-----------|
| Model | Qwen4-35B-A3B-Q3 | Qwen4-35B-A3B-Q3 |
| Context window | 12288 tokens | 12288 tokens |
| Prompt 1: Prefill | ~19.1 tok/s | ~41 tok/s |
| Prompt 1: Decode | ~22.1 tok/s | ~20 tok/s |
| Prompt 2: Prefill | ~246 tok/s | ~121 tok/s |
| Prompt 2: Decode | ~20 tok/s | ~19 tok/s |
| Expert cache hit | 98-99% | N/A |

**Constraints:**
- **Different engines:** Strata uses its own MoE expert-cache engine; llama.cpp uses its own MoE implementation with recency caching. They are not directly comparable.
- **Settings may vary:** Each engine was run with its own default settings; results may change with different flags.
- **First run baseline:** This is a single set of measurements. Your results may vary with different hardware, models, or settings.

## Dual-GPU layer split

On HIP/gfx803 there is no `--expert-cache-remote` (CUDA-only). The only way to use
both cards is `--serve` mode with `--layer-split N`, which distributes model
layers across GPU 0 and GPU 1. On Polaris this crosses PCIe (no NVLink), so
inter-GPU layer traffic is slower than keeping everything on one card, but it lets
you run models whose combined expert cache would not fit on a single GPU's VRAM.

`--layer-split N` takes the first layer of GPU 1 (e.g. `--layer-split 20` for
40 layers means GPU 0 runs layers 0–19, GPU 1 runs layers 20–39). It is NOT a
count of layers per card — do not use `--layer-split 0,1`.

## Files in this project

| File | Purpose |
|------|---------|
| `.env.example` | Template for `.env` — copy to `.env` and set `MODEL_DIR` |
| `Dockerfile_rocm57_strata` | ROCm 5.7 + Strata build with gfx803 patches (`-D__gfx803__=1`, `-DSTRATA_GEOMETRY=q4_lite`, `-DSTRATA_NATIVE_EXPERTS=ON`) |
| `docker-compose.yml` | Compose service with GPU passthrough (`/dev/dri`, `/dev/kfd`), port binding to localhost, `--serve` + `--layer-split 20`. Reads `.env` automatically. |
| `run.sh` | Wrapper: single-shot generate or `--serve` mode with `--layer-split`. Reads `.env` automatically; model selection via `STRATA_MODEL_SUBDIR` / `STRATA_MODEL_NAME` / `STRATA_PLE_GGUF`. |
| `strata-gfx803.json` | Server config template for terminal/serve/server.py (COPY'd into the image; model paths are `%%MODEL_SUBDIR%%`, `%%PLE_GGUF%%`, `%%MODEL_NAME%%` placeholders substituted at container startup) |
| `patches/kernels.cu` | Patched: gates HIP `__device__` globals off `__gfx803__` |
| `patches/gemm.cu` | Patched: gates HIP `__device__` globals off `__gfx803__` |
| `expert-profile.bin` | Uniform 40×256 expert profile (needed by `--spec`). Regenerate with `make_profile.py` if needed. |
| `README.md` | This file |
| `LICENSE` | MIT License |

## AI assistance disclosure

This port was written with coding assistance from **OpenCode** and **Nemotron3.5 Super VL via OpenRouter**. The Dockerfile, compose file, run script, server configs, patches, and documentation were generated with LLM assistance and should be reviewed before use in production.

## Credits and references

- **Strata** — [Niko1221/Strata](https://github.com/Niko1221/Strata): the MoE inference engine being ported.
- **strata-gfx906** — [xxDoman/strata-gfx906](https://github.com/xxDoman/strata-gfx906): the template for this port. Proves the wave64 HIP compat path (`STRATA_HIP_GFX906`) works on gfx906, which shares wave64 with gfx803.
- **gfx803_rocm** — [robertrosenbusch/gfx803_rocm](https://github.com/robertrosenbusch/gfx803_rocm): ROCm on Polaris (gfx803).
- **gfx803_rocm57_pt23** — [robertrosenbusch/gfx803_rocm57_pt23](https://github.com/robertrosenbusch/gfx803_rocm57_pt23): ROCm 5.7 + PyTorch 2.3 on Polaris, source of the gfx803 environment variables used in this Dockerfile.
- **Strata issue #8332** — [Niko1221/Strata#8332](https://github.com/Niko1221/Strata/issues/8332): an open issue in the Strata repo covering related work in a different approach. Noted here for awareness; no connection or fix is implied.
- **vramcalculator/strata-gfx803** — [vramcalculator/strata-gfx803](https://github.com/vramcalculator/strata-gfx803): a parallel effort running Strata on gfx803. Not borrowed from; noted here as related work in a different approach.

### Model credits

- **Qwen** — base Qwen language model used by the Qwen4-35B-A3B family.
- **ISTA-DASLab** — GSQ-RCO quantization of Qwen4-35B-A3B.
- **Unsloth** — second shard (PLE table) of the Qwen4-35B-A3B-GSQ-RCO model family.
- **lethalbeats** — Strata-compatible repack (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-GGUF`) used in testing.

## License

Strata engine: MIT (see Niko1221/Strata). Model files: per their respective licenses — check the model card before use. This port: MIT.
