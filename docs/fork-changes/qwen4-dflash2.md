# Qwen4 DFlash2

Set `G9_DFLASH2` to the RadixArk Qwen4-35B-A3B DFlash2 Q8_0 GGUF
path before starting Ruby. The default is off. Set
`G9_DFLASH2_DEPTH` to the maximum number of proposed tokens, from 1 to
5. The default is 5. Width 5 verifies up to six rows including the
already selected token.

```sh
G9_DFLASH2="$draft" G9_DFLASH2_DEPTH=5 \
  build/bin/g9-server "$target" --ctx 131072 --kv f16 --no-think

G9_DFLASH2="$draft" G9_DFLASH2_DEPTH=5 \
  build/bin/g9-gen "$target" --chat --no-think --temp 0 -p "$prompt" -n 256
```

In Docker, pass both variables with `-e` before the image and mount the
draft GGUF. Keep existing target settings such as `G9_PLE` for split
models. DFlash2 requires the HIP ggml backend and runs with one server
slot. Omit `--mtp`. On the server, temperature-zero text requests use
DFlash2. Requests with images or positive temperature use plain decode.
DFlash2 text requests prefill from the start to rebuild the draft KV.

Ruby captures the mixed input to the token mixer at layers 20, 24, 28,
32 and 36 (zero-based). The ROCm drafter uses the bundled llama.cpp
DFlash2 graph, and obtains the embedding and output weights from the
target GGUF when the drafter omits them. A pinned host buffer stages
features, and the drafter receives only committed target rows. Ruby
checks draft tokens against the target's greedy predictions and
commits the accepted prefix in target KV, DeltaNet and PLE state.

The [tested Q8_0 GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF/blob/0f8c3565aecedec3d233f20a5bd5ffb1f7b4fa1a/dflash2/Qwen4-35B-A3B-Dflash2-Q8_0.gguf)
has SHA-256 `485982f25cb5664ae57eb875ca6a3150d1ba3639e276611e01ce805cf67875ca`.
The Qwen4 feature source follows [llama.cpp PR #33695](https://github.com/ggml-org/llama.cpp/pull/33695).

## MI50 validation

At a 131,072-token context with F16 KV, the six-row `--check-n`
probe compared partial commits against one-token decode. All 248,320
FP32 logits matched bit for bit across the 41 compared positions on
Soya MXFP4 and again on dealignai Q4_K_M with both LoRAs and its
existing optimizations enabled. To run the probe, provide the same
startup variables and add `--check-n` to `g9-gen`. The probe reserves
six verification rows without loading the drafter.

On Soya MXFP4, width 5 and ordinary decode generated identical text
in a 512-input/128-output-token run and in a 3,200-input/32-output-token
run. The longer run crossed the drafter's 2,048-token window.

The server A/B used six short English prompts (99–358 input tokens)
on Soya MXFP4, with 256 output tokens per request, temperature zero
and 128K F16 KV configured. Each arm ran once per prompt and reused
zero prompt tokens. The existing MXFP4 and BF16 HyperConnections
flags remained enabled. Generated text matched ordinary decode in all
six prompts for each speculative mode.

| Decode mode | Six-prompt mean (tok/s) | Code editing (tok/s) | Draft acceptance |
| --- | ---: | ---: | ---: |
| Ordinary decode | 93.43 | 92.77 | |
| MTP width 2 | 136.02 | 150.08 | |
| DFlash2 width 3 | 132.96 | 169.88 | 62.5% |
| DFlash2 width 5 | 109.73 | 163.12 | 46.6% |

DFlash2 widths 3 and 5 improved code editing over MTP width 2 by
13.2% and 8.7%, respectively. MTP width 2 led the six-prompt mean.
