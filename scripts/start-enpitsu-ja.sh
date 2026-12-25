#!/usr/bin/env bash
# MI50 deployment profile. Use the host build and the same image as scripts/build.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ! -f scripts/local.env ]] || source scripts/local.env
: "${G9_IMAGE:?Set G9_IMAGE in scripts/local.env to the pinned Ruby image}"
volume=/run/media/t-saka/ボリューム
mountpoint -q "$volume" || { echo "Not mounted: $volume" >&2; exit 1; }
models="$volume/AI/share/llm_models"
base=yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-GGUF/Qwen4-35B-A3B-Enpitsu-JA-UD-Q4_K_XL
target=$base-00001-of-00002.gguf
ple=$base-00002-of-00002.gguf
shared=shared/Qwen4-35B-A3B
mtp=$shared/mtp/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf
vision=$shared/vision/mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-F16-from-BF16.gguf
for file in "$target" "$ple" "$mtp" "$vision"; do
    [[ -s "$models/$file" && -r "$models/$file" ]] || { echo "Missing model: $models/$file" >&2; exit 1; }
done
[[ -x build/bin/g9-server ]] || { echo "Run bash scripts/build.sh g9-server first" >&2; exit 1; }
mi50=$(readlink -e /dev/dri/by-path/pci-0000:03:00.0-render)
# A missing or unavailable disk cache must not block ordinary inference.
cache_args=()
if args=$(python3 scripts/ruby_kv.py --docker-args) && [[ -n "$args" ]]; then
    mapfile -t cache_args <<< "$args"
else
    echo 'Disk prefix cache unavailable. Continuing without it.' >&2
fi
# Enpitsu defaults to high reasoning without --no-think. Explicit requests take priority.
exec docker run -d --rm --name ruby-merge-test -p 127.0.0.1:18083:8080 -p 127.0.0.1:18081:8080 \
    "${cache_args[@]}" --device=/dev/kfd --device="$mi50" \
    -v "$models:/models:ro" -v "$PWD/build/bin/g9-server:/usr/local/bin/g9-server:ro" \
    -e G9_MTP_BUDGET=1 -e G9_MTP_BUDGET_PAIR=1 -e G9_MTP_BUDGET_ROWS=16 -e G9_MTP_BUDGET_OVERLAP=1 \
    -e G9_MTP_BUDGET_COST="${G9_MTP_BUDGET_COST:-1}" -e G9_MTP_DRAFT_BATCH=1 -e G9_MTP_TOPK_BATCH=1 \
    -e G9_QWEN4_VERIFY8_GDN=1 -e G9_QWEN4_MOE_DOWN_VERIFY8=1 -e G9_HC_UH=2 -e G9_HC_FN=3 -e G9_GU_G=2 \
    -e G9_QWEN4_Q8_VERIFY_WIDE=1 -e G9_QWEN4_Q6_VERIFY_TILE=1 -e G9_QWEN4_VERIFY_GROUPS=1 \
    -e G9_QWEN4_VERIFY_HC=1 -e G9_QWEN4_VERIFY_PLE=1 -e G9_QWEN4_VERIFY_COMMIT=1 -e G9_QWEN4_VERIFY_KV_SHARE=1 \
    -e G9_PLE="/models/$ple" -e G9_LOOKUP=0 -e G9_SPEC_ADAPT=0 -e G9_PCHUNK=2048 \
    -e G9_QWEN4_K_MOE_GATE_UP_SHARE=1 -e G9_QWEN4_K_MOE_Q6_DOWN_V4=1 \
    -e G9_QWEN4_K_MOE_FUSE=1 -e G9_QWEN4_K_MOE_FFN=1 -e G9_QWEN4_K_MOE_V4_SLOAD=1 \
    -e G9_QWEN4_K_MOE_V4_SLOAD_SHORT=1 -e G9_QWEN4_ROW_NT6=1 -e G9_QWEN4_SSM_OUT_NT6=1 \
    -e G9_HC_MATCH_SLOW="${G9_HC_MATCH_SLOW:-7}" \
    -e G9_HC_BF16_FUSE=1 -e G9_HC_BF16_FUSE_NT3=1 -e G9_HC_BF16_FUSE_NT6=1 \
    -e G9_HC_Q8_UP_SHARE=1 -e G9_ATTENTION_LORA_QKVZ_FUSE=1 \
    -e G9_ATTENTION_LORA_QKV_FUSE=1 -e G9_ATTENTION_LORA_SSM_OUT_FUSE=1 \
    -e G9_VISION_GPU=1 -e G9_VISION_FA72=1 \
    "$G9_IMAGE" g9-server "/models/$target" --host 0.0.0.0 --port 8080 \
    --slots 4 --ctx 32768 --mtp 4 --mtp-file "/models/$mtp" --kv q8_0 \
    --alias Qwen4-35B-A3B-Enpitsu-JA --mmproj "/models/$vision"
