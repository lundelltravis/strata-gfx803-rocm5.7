#!/bin/bash
# Run Strata on gfx803 (Polaris) cards via strata-rocm57 container.
#
# Model: lethalbeats/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-GGUF (i-quant IQ3_XXS, AVX2-compatible)
# Pack built from trunk40.gguf via strata-src/terminal/tools/iq_pack.py --compat-bf16
#
# Prerequisites:
#   - docker compose strata-rocm57 service is built (image strata-gfx803:v1)
#   - Both gfx803 GPUs passed through (/dev/dri, /dev/kfd, groups 992/44)
#   - numpy + regex installed on host (for pack building)
#
# Usage:
#   ./run.sh --serve                      # start OpenAI-compatible HTTP server
#   ./run.sh --serve --layer-split 20     # explicit layer split at layer 20 (default: 20)
#   ./run.sh --tokens "1,2,3,4,5"         # use raw token IDs directly
#   ./run.sh --tokens-file /path/to/tokens.txt
#
# NOTE: --serve starts terminal/serve/server.py which wraps `strata --serve` and
# exposes an OpenAI-/Anthropic-compatible HTTP API. Query from the host:
#   curl http://localhost:$STRATA_PORT/v1/completions -H "Content-Type: application/json" \
#     -d '{"prompt":"Hello","max_tokens":4}'
#
# Text prompts (e.g. ./run.sh "Hello") are NOT supported. Use --tokens with raw
# token IDs, or run a tokenizer outside Strata to convert text to IDs first.
#
# Model files needed under MODEL_DIR/qwen4-35b-iq3xxs-strata/:
#   Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-00001-of-00002.gguf   shard 1 (model weights)
#   Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-00002-of-00002.gguf   shard 2 (PLE table)
#   trunk40.gguf                                              40-layer trunk view (split from shard 1)
#   pack/                                                     Strata pack (native_experts.txt, dense.bin, index.txt, tokenizer/)
#   pack/native_experts.txt                                   expert layout table (AVX2-compatible i-quant)
#   expert-profile.bin                                        uniform 40x256 expert profile (required by --spec)

set -euo pipefail

# Load .env if present (copy .env.example to .env and edit for your system)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  . "${SCRIPT_DIR}/.env"
  set +a
fi

# MODEL_DIR is the parent of the model pack folder (e.g. qwen4-35b-iq3xxs-strata/).
# The container mounts ${MODEL_DIR}:/models:ro, so inside the container
# model files live at /models/$STRATA_MODEL_SUBDIR/.
MODEL_DIR="${MODEL_DIR:-<YOUR_MODEL_DIR>}"

# --- Model selection (runtime toggle - change to swap models without rebuilding) ---
# STRATA_MODEL_SUBDIR: subdirectory under MODEL_DIR containing pack/, trunk40.gguf,
#   PLE table and expert-profile.bin.
STRATA_MODEL_SUBDIR="${STRATA_MODEL_SUBDIR:-qwen4-35b-a3b-q4km-strata}"
# STRATA_MODEL_NAME: model name reported by the server (e.g. in /v1/models).
STRATA_MODEL_NAME="${STRATA_MODEL_NAME:-qwen4-35b-a3b-q4km-strata}"
# STRATA_PLE_GGUF: PLE table GGUF filename inside the model subdirectory.
STRATA_PLE_GGUF="${STRATA_PLE_GGUF:-Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf}"

MODEL_SUBDIR="$MODEL_DIR/$STRATA_MODEL_SUBDIR"
PACK_DIR="$MODEL_SUBDIR/pack"
PLE_GGUF="$MODEL_SUBDIR/$STRATA_PLE_GGUF"
TRUNK_GGUF="$MODEL_SUBDIR/trunk40.gguf"
EXPERT_PROFILE="$MODEL_SUBDIR/expert-profile.bin"
COMPOSE_FILE="$(cd "$(dirname "$0")" && pwd)/docker-compose.yml"

# Export variables that compose needs
export LAYER_SPLIT="${LAYER_SPLIT:-20}"
export MAX_CONTEXT="${MAX_CONTEXT:-4096}"
export STRATA_PORT="${STRATA_PORT:-8080}"
export STRATA_GPU_MODE="${STRATA_GPU_MODE:-multi}"
export STRATA_GPU="${STRATA_GPU:-0,1}"
export STRATA_MODEL_SUBDIR
export STRATA_MODEL_NAME
export STRATA_PLE_GGUF

# ---------- parse args ----------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --serve)
      SERVE=1; shift ;;
    --layer-split)
      LAYER_SPLIT="$2"; shift 2 ;;
    --tokens)
      TOKENS="$2"; shift 2 ;;
    --tokens-file)
      TOKENS_FILE="$2"; shift 2 ;;
    --*)
      echo "Unknown option: $1" >&2; exit 2 ;;
    *)
      PROMPT="$1"; shift ;;
  esac
done

if [[ -n "${TOKENS_FILE:-}" ]]; then
  TOKENS="$(tr -d '\n' < "$TOKENS_FILE" | tr -s ' ' ',' | sed 's/^,//;s/,$//')"
elif [[ -n "${PROMPT:-}" ]]; then
  echo "ERROR: text prompts are not supported; use --tokens with raw token IDs" >&2
  echo "Example: $0 --tokens \"1,2,3,4,5\"" >&2
  exit 1
fi

# ---------- sanity checks ----------
if [[ "$MODEL_DIR" == "<YOUR_MODEL_DIR>" ]]; then
  echo "ERROR: MODEL_DIR not set. Copy .env.example to .env and edit MODEL_DIR" >&2
  exit 1
fi
if [[ ! -f "$PACK_DIR/native_experts.txt" ]]; then
  echo "ERROR: pack not built (missing native_experts.txt) at $PACK_DIR" >&2
  echo "Build it with: python3 strata-src/terminal/tools/iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16" >&2
  exit 1
fi
if [[ ! -f "$PLE_GGUF" ]]; then
  echo "ERROR: PLE table (shard 2) not found at $PLE_GGUF" >&2
  exit 1
fi
if [[ ! -f "$TRUNK_GGUF" ]]; then
  echo "ERROR: trunk40.gguf not found at $TRUNK_GGUF" >&2
  exit 1
fi
if [[ ! -f "$EXPERT_PROFILE" ]]; then
  echo "ERROR: expert-profile.bin not found at $EXPERT_PROFILE" >&2
  echo "Build it with: python3 strata-src/terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile.bin" >&2
  exit 1
fi

if [[ $SERVE -eq 1 ]]; then
  echo "=== Strata HTTP server on gfx803 ==="
  echo "Mode:          serve (OpenAI/Anthropic-compatible HTTP API)"
  echo "Listen:        http://127.0.0.1:$STRATA_PORT  (host: http://localhost:$STRATA_PORT)"
  echo "Pack dir:      $PACK_DIR"
  echo "Trunk GGUF:    $TRUNK_GGUF"
  echo "PLE table:     $PLE_GGUF"
  echo "Expert profile: $EXPERT_PROFILE"
  echo "GPU mode:      $STRATA_GPU_MODE"
  echo "GPUs:          $STRATA_GPU"
  echo "Layer split:   $LAYER_SPLIT"
  echo ""

  # Inside the container, models are mounted at /models (see docker-compose.yml volumes).
  cd "$MODEL_DIR"
  docker compose -f "$COMPOSE_FILE" run --rm --service-ports strata-rocm57
else
  if [[ -z "${TOKENS:-}" ]]; then
    echo "Usage: $0 --tokens \"1,2,3\" | --tokens-file path.txt" >&2
    echo "       $0 --serve [--layer-split 20]" >&2
    exit 1
  fi

  echo "=== Strata run on gfx803 ==="
  echo "Pack dir:     $PACK_DIR"
  echo "Trunk GGUF:   $TRUNK_GGUF"
  echo "PLE table:    $PLE_GGUF"
  echo "Expert profile: $EXPERT_PROFILE"
  echo "Tokens:       $TOKENS"
  echo ""

  # Inside the container, models are mounted at /models (see docker-compose.yml volumes).
  cd "$MODEL_DIR"
  docker compose -f "$COMPOSE_FILE" run --rm strata-rocm57 \
    /usr/local/bin/strata \
      --pack /models/$STRATA_MODEL_SUBDIR/pack \
      --native /models/$STRATA_MODEL_SUBDIR/trunk40.gguf \
      --native-dense-gguf /models/$STRATA_MODEL_SUBDIR/trunk40.gguf \
      --ple-gguf /models/$STRATA_MODEL_SUBDIR/$STRATA_PLE_GGUF \
      --expert-cache auto \
      --expert-profile /models/$STRATA_MODEL_SUBDIR/expert-profile.bin \
      --gpu "$STRATA_GPU" \
      --layer-split "$LAYER_SPLIT" \
      --prefill 4096 \
      --spec 2 \
      --max-context "$MAX_CONTEXT" \
      --kv fp16 \
      --tokens "$TOKENS"
fi
