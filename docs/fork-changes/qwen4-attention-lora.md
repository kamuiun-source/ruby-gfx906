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

## Batched DeltaNet QKV/Z adapters

Set `G9_ATTENTION_LORA_QKVZ_FUSE=1` before startup to batch the QKV and Z
LoRAs in eligible short decode and MTP batches. For Docker, pass
`-e G9_ATTENTION_LORA_QKVZ_FUSE=1` before the image name. The flag defaults
to off. Set it to `0` or omit it to use the existing launches. Keep
`G9_ATTENTION_LORA` set to load the adapter.

The two low-rank projections share one launch and the two output
additions share another. Each adapter retains its own FP32 intermediate
and the same reduction and FMA order. Dispatch supports both separate
base QKV/Z projections and the existing merged base projection.
The original path handles wide batches and layers with only one of the
two adapters.

### MI50 QKV/Z batching A/B

The test used the same 512 prompt token IDs, 128 generated tokens,
MTP width 2, F16 KV, and a 131,072-token context. Both HanaLLM and
LPFchan remained enabled, as did MoE router/FFN fusion and the BF16
HyperConnections fusion with three-token weight sharing.

All 248,320 logits per row matched bit for bit on eight rows: one
prefill, three direct decode, one draft, and three verification.
For a three-token verification, ROCm tracing counted 120 to 60
QKV/Z adapter launches and 260 to 200 total HanaLLM launches.
The summed GPU time for the HanaLLM kernels went from 2.45 to
1.93 ms in that trace.

| QKV/Z batching | Decode trials (tok/s) | Mean (tok/s) | Median (tok/s) |
| --- | --- | ---: | ---: |
| Off | 115.7, 122.0, 121.7, 121.6 | 120.25 | 121.65 |
| On | 124.9, 124.6, 124.4, 124.3 | 124.55 | 124.50 |

The trial order was off/on/on/off followed by on/off/off/on. Mean
decode throughput improved by 3.6% and median throughput by
2.3%. All eight runs returned the same text and used
48 MTP cycles with an 85.4% draft acceptance rate.

## Batched Attention Q/K/V adapters

Set `G9_ATTENTION_LORA_QKV_FUSE=1` at startup. For Docker, pass
`-e G9_ATTENTION_LORA_QKV_FUSE=1` before the image name. The flag defaults
to off. Use `0` or omit it for the baseline. It requires the attention
adapter loaded by `G9_ATTENTION_LORA` and can be used independently of
the DeltaNet QKV/Z flag.

For short Attention batches, the Q, K, and V LoRAs share one low-rank
projection launch and one output-addition launch. Each adapter retains
its own intermediate and the reference reduction and FMA order.
Layers missing any of the three adapters and wide prefill batches use
the existing path.

### MI50 Attention Q/K/V batching A/B

Both arms used the same 512 prompt token IDs and generated 128 tokens
with MTP width 2, F16 KV, and a 131,072-token context. Both LoRAs,
DeltaNet QKV/Z batching, MoE router and FFN fusion, and both BF16
HyperConnections optimizations remained enabled.

All 248,320 logits matched bit for bit across eight rows covering
prefill, direct decode, draft, and three-token verification. The
ROCm trace counted 60 to 20 Attention Q/K/V adapter launches per
verification and 200 to 160 total HanaLLM launches. Their summed GPU
time went from 1.91 to 1.63 ms in the captured verification.

The first four runs per arm, each loading the model afresh, averaged
118.08 tok/s off and 122.33 tok/s on. Throughput varied across these
runs, so the second A/B measured repeated prompts after warm-up
within each model session.

The warm runs alternated off/on/on/off across model sessions. Each
session ran two warm-ups and three measured repeats. All generated
text and MTP statistics matched across sessions, with 48 MTP cycles
and 85.4% draft acceptance per repeat.

| Attention Q/K/V batching | Warm decode samples (tok/s) | Mean (tok/s) | Mean verify body (ms/cycle) |
| --- | --- | ---: | ---: |
| Off | 124.7, 124.7, 124.7, 125.0, 125.0, 125.0 | 124.85 | 18.22 |
| On | 126.7, 126.7, 126.8, 126.6, 126.7, 126.7 | 126.70 | 17.92 |

After warm-up, mean decode throughput improved by 1.5%.
