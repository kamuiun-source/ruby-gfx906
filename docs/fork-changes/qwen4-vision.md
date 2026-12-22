# Qwen4 image input

For a native launch, set `model_dir` to the host model directory and
point Ruby at the shared BF16 vision projector:

```sh
G9_PLE=/path/to/MODEL-ple.gguf build/bin/g9-server /path/to/MODEL-trunk.gguf \
  --ctx 131072 --kv f16 --mtp 2 --no-think \
  --mmproj "$model_dir/shared/Qwen4-35B-A3B/vision/mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-BF16.gguf"
```

The example uses the Japanese-tuned MXFP4 model with a split PLE file.
With Ruby's Docker entrypoint, `MMPROJ` can supply the same projector
path inside the container. The server accepts PNG or JPEG attachments
as base64 data URLs in OpenAI-compatible `image_url` content parts. See
the [client examples](../clients.md) for the request format.

OpenCode can send an image attachment through the custom OpenAI-compatible
provider. The selected model needs `image` in its input capabilities.
OpenCode v2 accepts `"capabilities": {"input": ["text", "image"]}` in
the model's entry in `opencode.json` when an explicit override is needed.

The encoder runs on the CPU by default. The Qwen4 image prefill uses the model's
PLE image token for each embedding row and applies the encoder's
M-RoPE grid in both attention and the QSA indexer. MTP also consumes
the image rows before generating text. Repeated images can reuse the
encoder output and matching prompt prefixes while Ruby is running.

## GPU image encoder

Configure the existing build directory with ggml's HIP backend, then
rebuild the server. Run these commands in the same ROCm environment used
to configure the build directory.

```sh
cmake -S . -B build -DGGML_HIP=ON
cmake --build build --target g9-server
```

Add `G9_VISION_GPU=1` to the server launch with `--mmproj` to put the
vision encoder and projector on Ruby's HIP device. With Docker, pass
`-e G9_VISION_GPU=1`. Set it to `0` or leave it unset to run the encoder
on the CPU with the same binary. `GGML_HIP` controls which backend is
built, and defaults to `OFF` in a fresh build. `G9_VISION_GPU` selects
the encoder's device at startup. Image loading and preprocessing still
run on the CPU. Ruby logs the encoder backend and the time spent encoding
uncached images separately from the full image preparation time.

### gfx906 head-dimension-72 Flash Attention

With the HIP image encoder enabled, set `G9_VISION_FA72=1` before
starting Ruby to use the gfx906 specialization of the 72-dimensional
tile kernel. Set it to `0` or leave it unset to use the original path.
In Docker, pass `-e G9_VISION_FA72=1`. The tuned path applies to unmasked,
single-image attention with equal query and key lengths of at least
4,096 patches, head dimension 72, FP32 queries, and FP16 keys and
values. It removes mask and attention-sink handling from the compiled
kernel, and preserves the reference tile geometry and key splits. The
first tuned launch is logged as `G9_VISION_FA72`.

## MI50 server with Enpitsu-JA and shared model files

For the current [Enpitsu-JA MTP launch](enpitsu-ja-mtp.md), use `scripts/start-enpitsu-ja.sh`. The example below is for the earlier single-slot DFlash2 setup.

Set `model_dir` to the host directory mounted at `/models` and set
`render_node` to the MI50 render device. Run from the checkout with the
HIP-enabled `build/bin/g9-server` already built. The two Enpitsu-JA shards
stay in the Enpitsu-JA directory. The FP16 projector and DFlash2 drafter
come from the shared directory.

```sh
model_dir=/absolute/path/to/llm_models
render_node=/dev/dri/renderD128
enpitsu=/models/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA-GGUF
trunk="$enpitsu/Qwen4-35B-A3B-Enpitsu-JA-UD-Q4_K_XL-00001-of-00002.gguf"
ple="$enpitsu/Qwen4-35B-A3B-Enpitsu-JA-UD-Q4_K_XL-00002-of-00002.gguf"
shared=/models/shared/Qwen4-35B-A3B
projector="$shared/vision/mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-F16-from-BF16.gguf"
drafter="$shared/dflash2/Qwen4-35B-A3B-Dflash2-Q8_0.gguf"
ruby_image=ghcr.io/g0ldd1/ruby-gfx906@sha256:d889f94596fa86e68e1d6a600c07dcce38a8bc917aceab28c1fe26fa1b824813

docker run -d --name ruby-enpitsu-ja-dflash3-shared-vision \
  --device /dev/kfd --device "$render_node" \
  --mount "type=bind,source=$model_dir,target=/models,readonly" \
  --mount "type=bind,source=$PWD/build/bin/g9-server,target=/usr/local/bin/g9-server,readonly" \
  -p 127.0.0.1:18081:8080 \
  -e "G9_PLE=$ple" -e G9_PCHUNK=2048 \
  -e "G9_DFLASH2=$drafter" -e G9_DFLASH2_DEPTH=3 -e G9_DFLASH2_KV_REUSE=1 \
  -e G9_DFLASH2_P_MIN=0.4 \
  -e G9_QWEN4_K_MOE_FUSE=1 -e G9_QWEN4_K_MOE_FFN=1 \
  -e G9_QWEN4_K_MOE_V4_SLOAD=1 -e G9_QWEN4_K_MOE_Q6_DOWN_V4=1 \
  -e G9_QWEN4_K_MOE_V4_SLOAD_SHORT=1 \
  -e G9_QWEN4_K_MOE_GATE_UP_SHARE=1 \
  -e G9_HC_BF16_FUSE=1 -e G9_HC_BF16_FUSE_NT3=1 -e G9_HC_Q8_UP_SHARE=1 \
  -e G9_VISION_GPU=1 -e G9_VISION_FA72=1 \
  "$ruby_image" g9-server "$trunk" --host 0.0.0.0 --port 8080 \
  --ctx 131072 --kv f16 --no-think --alias Qwen4-35B-A3B \
  --mmproj "$projector"
```

This launch uses DFlash2 width 3 for greedy text requests. Image requests
use regular decoding. For the separate external MTP configuration, see
the [Qwen4 LoRA startup notes](qwen4-output-lora.md).

## MI50 server with MXFP4 MMQ

Set `model_dir` to the host directory mounted at
`/models`. Set `trunk`, `ple`, and `projector` to the model paths inside
that mount, and set `render_node` to the MI50 render device. Run from
the checkout with the HIP-enabled `build/bin/g9-server` already built.

```sh
model_dir=/absolute/path/to/llm_models
trunk=/models/path/to/MODEL-trunk.gguf
ple=/models/path/to/MODEL-ple.gguf
projector=/models/shared/Qwen4-35B-A3B/vision/mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-F16-from-BF16.gguf
render_node=/dev/dri/renderD128
ruby_image=ghcr.io/g0ldd1/ruby-gfx906@sha256:d889f94596fa86e68e1d6a600c07dcce38a8bc917aceab28c1fe26fa1b824813

docker run -d --name ruby-qwen4-vision-interactive-f16-fa72-exact-mmq-shared \
  --device /dev/kfd --device "$render_node" \
  --mount "type=bind,source=$model_dir,target=/models,readonly" \
  --mount "type=bind,source=$PWD/build/bin/g9-server,target=/usr/local/bin/g9-server,readonly" \
  -p 127.0.0.1:18081:8080 \
  -e "G9_PLE=$ple" -e G9_PCHUNK=2048 -e G9_MMQ_MXFP4=1 \
  -e G9_MXFP4_GATE_UP=1 -e G9_MXFP4_DOWN=1 -e G9_MXFP4_ROUTER_FUSE=1 \
  -e G9_BF16_HC_NT3=1 -e G9_HC_BF16_FUSE=1 -e G9_HC_BF16_FUSE_NT3=1 \
  -e G9_HC_BF16_FUSE_LOG=1 -e G9_VISION_GPU=1 -e G9_VISION_FA72=1 \
  "$ruby_image" g9-server "$trunk" --host 0.0.0.0 --port 8080 \
  --ctx 131072 --kv f16 --mtp 2 --no-think --alias Qwen4-35B-A3B \
  --mmproj "$projector"
```

Keep `G9_MOE_LOOP` unset, including in any env file supplied to Docker.
See the [text speed and output checks](qwen4-mxfp4-mmq.md#mi50-server-comparison-with-and-without-the-moe-loop)
for the measured effects of this setting.

## MI50 verification

On one MI50 32 GiB, tested the Qwen4 MXFP4 trunk and split PLE at a
131,072-token context with F16 KV and greedy sampling. MTP widths 0
and 2 gave the same responses in all of these cases:

| Input | Response |
|---|---|
| Red triangle | `red triangle` |
| Blue circle | `blue circle` |
| Red triangle and blue circle in one turn | `Red triangle, blue circle` |
| Follow-up to the red triangle image | `The symbol is a red triangle.` |
| Alternate follow-up from the same image turn | `red triangle` |
| Blue circle after a long text prefix (2,947 prompt tokens) | `blue circle` |

The alternate follow-up restored 305 cached tokens at both widths,
including the image. The long-prefix case put the image beyond the
2,051-token threshold for QSA block selection. These were functional
checks with synthetic images.

OpenCode 2.4.2's session API attached a PNG to a prompt using the
`ruby/Qwen4-35B-A3B` provider and returned a reply identifying a
blue circle. Ruby recorded one image in the request and used MTP
width 2 for generation. The response also included a tool-call block
as plain text.

### MI50 CPU and GPU encoder A/B

Measured on 2026-12-06 with the same HIP-enabled Ruby binary and BF16
projector in both conditions, using a 131,072-token context, F16 KV,
and MTP width 2. Each condition started a fresh server and submitted
the same two PNG files in the same order. Both images were uncached.
Encoder times are from `mtmd_encode_chunk`. The VRAM peak is device-wide
usage sampled every 10 ms during each request.

| Image | CPU encode | MI50 encode | Speedup | CPU peak VRAM | MI50 peak VRAM |
|---|---:|---:|---:|---:|---:|
| 512 × 512 | 990.0 ms | 496.1 ms | 2.0× | 24.62 GiB | 25.70 GiB |
| 1920 × 1080 | 20,148.6 ms | 2,326.4 ms | 8.7× | 24.68 GiB | 25.96 GiB |

At 1920 × 1080, the full HTTP request took 26.20 s with CPU encoding
and 8.31 s with MI50 encoding. The highest observed VRAM usage was
1.28 GiB greater with MI50 encoding. Both modes identified the red
triangle and blue circle with the same responses.

### MI50 head-dimension-72 Flash Attention A/B

Measured on 2026-12-06 with the same MI50, HIP binary, FP16 `--mmproj`,
and 1920 × 1080 blue-circle PNG. Both settings used a 131,072-token
context, F16 KV, and MTP width 2. Each trial used a fresh server, with
a separate 512 × 512 image for warm-up. The 1920 × 1080 image was
uncached. The trial order was off, on, on, off.

| Metric | `G9_VISION_FA72=0` | `G9_VISION_FA72=1` | Change |
|---|---:|---:|---:|
| Image encoder, server mean | 1,983.7 ms | 1,923.2 ms | −3.05% |
| Language-model prefill, server mean | 5,942.7 ms | 5,951.4 ms | +0.15% |
| Full HTTP request, mean | 7,998.6 ms | 7,921.6 ms | −0.96% |
| Isolated Attention at 8,160 patches and 16 heads, median of 7 | 50.994 ms | 48.779 ms | −4.34% |

The isolated Attention benchmark used synthetic tensors with the same
shape. Its 9,400,320 FP32 outputs matched bit for bit. On the real
image, all 4,177,920 image embedding values and all 248,320 logits
from the first generation step also matched bit for bit. All four
server trials returned `blue circle`.

### MI50 image prefill with the MoE loop unset

Reused the same 1920 × 1080 PNG, prompt, FP16 `--mmproj`, and server
binary on 2026-12-06. Both launches used the HIP encoder,
`G9_VISION_FA72=1`, `G9_MMQ_MXFP4=1`, a 2,048-token prefill chunk,
a 131,072-token context, F16 KV, and MTP depth 2. The loop-unset run
used the same separate 512 × 512 warm-up image. The measured request
had zero image-encoder and prompt cache hits. It prefills 2,086
prompt tokens, including 2,040 image embedding rows.

| Metric | `G9_MOE_LOOP=1` (previous mean of two) | `G9_MOE_LOOP` unset (one run) |
|---|---:|---:|
| Image encoding | 1.923 s | 1.920 s |
| Language-model prefill after encoding | 5.951 s | 1.809 s |
| Language-model prefill throughput | 351 tok/s | 1,153 tok/s |
| Full HTTP request | 7.922 s | 3.825 s |

The language-model prefill was 3.29× faster. Both configurations
answered `blue circle`.
