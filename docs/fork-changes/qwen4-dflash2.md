# Qwen4 DFlash2

## Startup settings

Ruby reads two DFlash2-specific environment variables. The minimum
configuration sets `G9_DFLASH2` to the RadixArk Qwen4-35B-A3B DFlash2
Q8_0 GGUF path. Width 5 verifies up to six rows including the already
selected token.

| DFlash2 environment variable | Default | Effect |
| --- | --- | --- |
| `G9_DFLASH2` | Unset (disabled) | Drafter GGUF path. An empty value also disables DFlash2. |
| `G9_DFLASH2_DEPTH` | `5` | Maximum proposed tokens, from `1` to `5`. Read only when a drafter path is set. |

The width-5 MI50 profile also used these target-side settings. The
two six-row kernels dispatch only on eligible six-row batches. Widths
1 through 4 never reach that batch size during DFlash2 verification.

| Target-side environment variable | Default | Effect |
| --- | --- | --- |
| `G9_HC_BF16_FUSE` | Off | Enables eligible BF16 HyperConnections fusion and is required by the six-row BF16 setting. |
| `G9_HC_BF16_FUSE_NT6` | Off | Set to `1` with `G9_HC_BF16_FUSE=1` to enable six-row BF16 weight sharing. |
| `G9_Q8_0_MV_NT6` | Off | Set to `1` to enable six-row V4 Q8_0 weight sharing. |

For diagnostics, `G9_HC_BF16_FUSE_LOG=1` adds BF16 dispatch logging,
and `g9-gen --check-n` runs the verification probe described below.
`GGML_HIP` is the build option for the required ggml backend.

Minimal server or CLI launch at the default width:

```sh
G9_DFLASH2="$draft" \
  build/bin/g9-server "$target" --ctx 131072 --kv f16 --no-think

G9_DFLASH2="$draft" \
  build/bin/g9-gen "$target" --chat --no-think --temp 0 -p "$prompt" -n 256
```

For the measured width-5 profile, add the target-side settings to the
existing target configuration:

```sh
G9_DFLASH2="$draft" G9_DFLASH2_DEPTH=5 \
  G9_HC_BF16_FUSE=1 G9_HC_BF16_FUSE_NT6=1 G9_Q8_0_MV_NT6=1 \
  build/bin/g9-server "$target" --ctx 131072 --kv f16 --no-think
```

In Docker, pass each selected variable with `-e` before the image and
mount the draft GGUF. Keep existing target settings such as `G9_PLE` for split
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

## Six-token BF16 HyperConnections fusion

Set `G9_HC_BF16_FUSE_NT6=1` before startup to use the fused BF16
HyperConnections mixer for six-row verification. This flag defaults
to off and requires `G9_HC_BF16_FUSE=1`. For Docker, pass both settings
with `-e` before the image name. Use `G9_DFLASH2_DEPTH=5` to request
the six-row batch. Short final batches use the existing paths.

The fused down and up projections each share weight loads across all
six token rows. The reduction order, FP32 accumulators, and Q8_1 output
quantization follow the existing BF16 mixer. The regular layout and
wave-count guards also apply to this path.

### MI50 six-token BF16 fusion A/B

With the same Soya MXFP4 and Q8_0 drafter, DFlash2 width 5, and a
131,072-token context with F16 KV, the server ran the six English
prompts above. The four model sessions ran in off/on/on/off order,
each with two warm-up requests followed by all six measured prompts.
Existing MXFP4 and BF16 flags stayed on. Each measurement generated
256 tokens and reused zero prompt tokens.

| Prompt | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Math | 111.58 | 123.59 |
| Code generation | 112.20 | 124.23 |
| List | 77.27 | 86.23 |
| Prose | 72.88 | 80.99 |
| Code editing | 164.65 | 182.63 |
| Reference retrieval | 130.64 | 142.85 |
| Six-prompt arithmetic mean | 111.54 | 123.42 |

Mean throughput improved by 10.7%. Output text, draft counts,
accepted counts, and the number of cycles matched in all four sessions.

The six-row numerical probe used the same 128 prompt token IDs in
both arms. Across 170 verification rows including partial commits,
all 248,320 logits per row matched one-token decode byte for byte with
the flag off and on. The on arm logged the six-token kernel launch.

A separate marker-only profile measured target verification at
28.42 ms/cycle off and 24.41 ms/cycle on for code editing.
For prose it measured 27.15 ms/cycle off and 25.08 ms/cycle on.

## Six-token Q8_0 matvec weight sharing

Set `G9_Q8_0_MV_NT6=1` before startup to share V4 Q8_0 matrix weights
across the six verification rows used at DFlash2 width 5. The flag
defaults to off. For Docker, pass `-e G9_Q8_0_MV_NT6=1` before the
image name. It is independent of the BF16 HyperConnections flags.

The fused launch keeps the existing Q8_1 inputs, the split-K
partition and the FP32 accumulation order for each row. Short
verification batches, ROW layout and the generic, single-column or
legacy matvec overrides use their current paths.

With the six-token BF16 HyperConnections fusion enabled in both arms,
the numerical check used the same 128 input token IDs. Across 170
comparison rows including partial commits, all 248,320 logits per row
matched one-token decode byte for byte with the flag off and on. The
on arm logged the six-token Q8_0 dispatch.

### MI50 six-token Q8_0 matvec A/B

The server used the same six English prompts, Soya MXFP4 and Q8_0
drafter, DFlash2 width 5, 128K configured context and F16 KV. Both
arms enabled the six-token BF16 HyperConnections fusion. The four
sessions ran off/on/on/off, with two warm-up requests per session.
Each timed request generated 256 tokens and reused zero prompt tokens.

| Prompt | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Math | 123.26 | 137.09 |
| Code generation | 123.95 | 138.40 |
| List | 86.39 | 96.54 |
| Prose | 80.57 | 90.07 |
| Code editing | 182.76 | 204.78 |
| Reference retrieval | 143.10 | 161.47 |
| Six-prompt arithmetic mean | 123.34 | 138.06 |

Mean throughput improved by 11.9%. Generated text, verification cycle
counts, and the drafted and accepted token counts matched across sessions.

## MI50 width comparison after six-token optimizations

The retest used revision `7f66a4a`, the same MI50 and server binary
for all three modes, Soya Qwen4-35B-A3B MXFP4 with split PLE, one
slot, a 131,072-token context with F16 KV, and temperature zero.
Both six-token flags were enabled in every session. The server logs
confirmed that both kernels dispatched at DFlash2 width 5.

The same six English prompts were measured twice per mode. Sessions
ran in the order MTP 2, DFlash2 3, DFlash2 5, DFlash2 5, DFlash2 3,
MTP 2. Each session ran two 128-token warm-up requests. Each measured
request generated 256 tokens and reused zero prompt tokens. All three
modes returned the same text as ordinary decode on every prompt.

| Prompt | MTP width 2 (tok/s) | DFlash2 width 3 (tok/s) | DFlash2 width 5 (tok/s) |
| --- | ---: | ---: | ---: |
| Math | 137.19 | 134.90 | **138.02** |
| Code generation | 134.59 | **141.56** | 138.77 |
| List | **128.14** | 103.33 | 96.36 |
| Prose | **116.39** | 102.62 | 90.48 |
| Code editing | 156.09 | 173.90 | **203.59** |
| Reference retrieval | 142.87 | 149.55 | **157.00** |
| Six-prompt arithmetic mean | 135.88 | 134.31 | **137.37** |
| Total tokens divided by total decode time | **134.77** | 129.47 | 127.22 |

DFlash2 width 5 led the arithmetic mean, which gives each prompt
equal weight. MTP width 2 completed the 3,072 timed output tokens
fastest at **22.79 s**, followed by DFlash2 width 3 at **23.73 s**
and width 5 at **24.15 s**. These times cover generation after
prefill. Width 5's code-editing gain lifted its arithmetic mean,
while its slower list and prose runs increased the total decode time.
