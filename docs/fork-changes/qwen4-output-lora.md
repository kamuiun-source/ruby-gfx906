# Qwen4 output LoRA

Set `G9_OUTPUT_LORA` to an adapter GGUF path when starting `g9-server`
or `g9-gen`. Leave the variable unset or empty for the base model.
Ruby loads the adapter once and adds `B × (A × hidden)` scaled by
`alpha / rank` to the logits on the GPU. The model GGUF is read-only.
The correction also applies to the shared MTP output head, including
when MTP uses a reduced vocabulary.

The LPFchan Multilingual Fix LoRA v2.0 supplies a rank-29 F16 GGUF
for `output.weight`. It can be used with Qwen4-35B-A3B fine-tunes
that preserve the original vocabulary and token ordering. The adapter
loader checks the architecture, tensor types and dimensions. It accepts
output-only F16 GGUF adapters through rank 32.
[Multilingual Fix LoRA model card](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)

## Start with split PLE, external MTP, and Vision

Set `trunk` and `ple` to the split GGUFs, `adapter` to the F16 LoRA
GGUF, `draft` to the Qwen4 Q8_0 MTP GGUF, and `projector` to the Qwen4
FP16 Vision GGUF. Use an existing HIP-enabled `build/bin/g9-server`.

```sh
env -u G9_MOE_LOOP G9_PLE="$ple" G9_OUTPUT_LORA="$adapter" \
  G9_PCHUNK=2048 G9_VISION_GPU=1 G9_VISION_FA72=1 \
  build/bin/g9-server "$trunk" --host 127.0.0.1 --port 18081 \
  --ctx 131072 --kv f16 --mtp 2 --mtp-file "$draft" \
  --mmproj "$projector" --no-think --alias Qwen4-35B-A3B
```

For Docker, use the [MI50 server launch](qwen4-vision.md#mi50-server-with-mxfp4-mmq)
for the model and binary mounts, HIP devices, and loopback port binding.
Set these five paths relative to the `/models` mount, use `--host 0.0.0.0`
and container port `8080`, and pass the environment variables above with
`-e`. The client continues to use `http://127.0.0.1:18081/v1`.
A successful adapter load logs `qwen4: loaded output LoRA` with its rank
and scale. Ruby reads PLE from host memory with both single-file and
split-file models.

The dealignai `Qwen4-35B-A3B-Q4_K_M.gguf` does not carry an embedded
MTP head. To enable MTP, use `--mtp 2 --mtp-file /models/shared/Qwen4-35B-A3B/mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf`.
The tested ggml-org sidecar has the same tokenizer tokens and BPE merges
as the dealignai trunk. For GPU vision, add `--mmproj /models/shared/Qwen4-35B-A3B/vision/mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-F16-from-BF16.gguf`
and set `G9_VISION_GPU=1`. The same Qwen4 FP16 projector used with the
MXFP4 model worked with this Q4_K_M model as well.

## MI50 validation

For the single-file dealignai model, the PLE tensor was copied into a
separate `-ple.gguf` and the 881 remaining tensors into `-trunk.gguf`.
All tensor payloads matched the original GGUF by SHA-256. The separate
GGUFs use the original quantizations and vocabulary.

On MI50, the split model with the rank-29 LPFchan adapter matched the
CPU reference for `base_logits + B × (A × hidden)` over 744,960 logits
from three actual model positions. Maximum absolute error was
`5.06e-7`. The HTTP server with the split model and adapter also
completed Japanese and English prompts at a 131,072-token context.

With the external Q8_0 MTP head and HIP vision encoder, six greedy
prompts produced identical text at MTP widths 0 and 2. The image request
correctly identified the symbol as `青い円`. MTP width 2 decoded the
Japanese story at 69.9 tok/s and the English prompt at 85.7 tok/s,
compared with 77.9 and 78.0 tok/s at width 0. Draft acceptance varied
by prompt. These measurements used the output LoRA in both conditions.

Two Japanese prompts were also compared with the LoRA unset at MTP
width 0. The story without LoRA mixed in `platform_6`, an English
clause, and `一个`. With LoRA, the same prompt still produced `Doors`.
The gardening instructions without LoRA included `的时候` and hit the
512-token limit. With LoRA, they completed in 502 tokens and still
included `Extent` and `cutting`. These examples show that the adapter
can reduce some mixing while leaving other leakage on this fine-tune.

This Q4_K_M uses existing K-quant prefill kernels and grouped expert
matvecs. Its Q4_K shared experts and mixed Q4_K/Q6_K down projections
fall outside the current Qwen4 fused MoE decode kernel. The Q8_0 draft
head also uses the existing general expert path.
