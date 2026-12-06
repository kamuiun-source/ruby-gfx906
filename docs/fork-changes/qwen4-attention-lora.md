# Qwen4 Attention and DeltaNet LoRA

Set `G9_ATTENTION_LORA` to the HanaLLM `adapter_model.safetensors`
path when starting `g9-server` or `g9-gen`. Keep its matching
`adapter_config.json` alongside it. The loader reads both files at
startup. The flag defaults to unset. It applies the F32 PEFT factors
to Qwen4-35B-A3B text projections after the normal projection on the
GPU. The base GGUF stays read-only.

HanaLLM targets the Q/K/V/output projections in full attention and
the QKV, gate, and output projections of DeltaNet. The loader maps
the PEFT names to Ruby and converts the DeltaNet value-head order to
the same order used by Qwen4 GGUF conversion. It applies the factors
during prefill, decode, and MTP verification. The external draft
layer itself carries none of these trained factors.
[HanaLLM model card](https://huggingface.co/HanaLLM/Qwen4-35B-A3B-Japanese-QLoRA)
· [Qwen GGUF conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py)

The [LPFchan output LoRA](qwen4-output-lora.md) can be set independently
via `G9_OUTPUT_LORA`. When both flags are set, the attention adapter
updates internal projections and the output adapter adjusts the
resulting logits. To compare HanaLLM on and off, keep the output
adapter setting the same and restart with `G9_ATTENTION_LORA` set or
unset. Both flags accept paths inside the model mount when using Docker.

```sh
G9_PLE="$ple" G9_ATTENTION_LORA="$hana_adapter" G9_OUTPUT_LORA="$lpf_adapter" \
G9_PCHUNK=2048 G9_VISION_GPU=1 G9_VISION_FA72=1 \
  build/bin/g9-server "$trunk" --host 127.0.0.1 --port 18081 \
  --ctx 131072 --kv f16 --mtp 2 --mtp-file "$draft" \
  --mmproj "$projector" --no-think --alias Qwen4-35B-A3B
```

## MI50 validation

On 2026-12-06, the MI50 served the dealignai Q4_K_M trunk with split
PLE, 128K context, F16 KV and the local Q8_0 draft head at MTP width 2.
The same binary generated six Japanese responses at temperature 0 and
seed 12345 with the LPFchan adapter enabled in both runs. HanaLLM loaded
130 projections at rank 16 and scale 2. All 12 responses ended normally.

| Prompt | HanaLLM off, LPFchan on | Both adapters |
|---|---|---|
| Short story | `Doors` | No English words observed |
| Gardening instructions | `Extent`, `cutting` | No English words observed |
| Translation | No English words observed | No English words observed |
| Explanation | No English words observed | No English words observed |
| Dialogue | `Yeah`, `お在家` | No English words observed |
| Storyboard | No English words observed | No English words observed, awkward `目光` remained |

The standalone HanaLLM configuration also responded to the story,
gardening and translation prompts. Its gardening answer reached the
640-token request cap. With both adapters, the server correctly answered
`青い円です。` for the 1920 × 1080 vision fixture and logged ROCm encoding
and MTP cycles. This was a small output check on the dealignai fine-tune.
