# Qwen4 DFlash2

## Startup settings

The minimum configuration sets `G9_DFLASH2` to the RadixArk Qwen4-35B-A3B DFlash2
Q8_0 GGUF path. Width 5 verifies up to six rows including the already
selected token.

| DFlash2 environment variable | Default | Effect |
| --- | --- | --- |
| `G9_DFLASH2` | Unset (disabled) | Drafter GGUF path. An empty value also disables DFlash2. |
| `G9_DFLASH2_DEPTH` | `5` | Maximum proposed tokens, from `1` to `5`. Read only when a drafter path is set. |
| `G9_DFLASH2_P_MIN` | `0` | Startup cutoff for the DFlash2 selector's top-candidate probability, from `0` to `1`. Requires `G9_DFLASH2`. At `0`, all requested candidates go to target verification. |
| `G9_DFLASH2_KV_REUSE` | Off | Set to `1` at server startup with `G9_DFLASH2` to reuse a live text prefix. Applies at all supported widths. |
| `G9_DFLASH2_Q8_HEAD` | Off | Set to `1` to try the gfx906 drafter `output.weight` path. Leave unset for normal use. The MI50 A/B found no clear end-to-end gain and the packed weights need about 515 MiB of additional VRAM. |

The following settings control target-side verification kernels. Width
3 normally verifies four rows and width 5 verifies six rows. Shorter
batches can occur at the generation limit.

| Target-side environment variable | Default | Effect |
| --- | --- | --- |
| `G9_HC_BF16_FUSE` | Off | Enables eligible BF16 HyperConnections fusion and is required by the six-row BF16 setting. |
| `G9_HC_BF16_FUSE_NT6` | Off | Set to `1` with `G9_HC_BF16_FUSE=1` to enable six-row BF16 weight sharing. |
| `G9_Q8_0_MV_NT6` | Off | Set to `1` to enable six-row V4 Q8_0 weight sharing. |
| `G9_HC_Q8_UP_SHARE` | Off | Set to `1` at startup to share the Q8_0 HyperConnections up weights across pairs of tokens in four- and six-row DFlash2 verification. Requires the existing Q8_0 fused mixer (`G9_HC_FUSE`, on by default). |

For diagnostics, `G9_HC_BF16_FUSE_LOG=1` adds BF16 dispatch logging,
and `g9-gen --check-n` runs the verification probe described below.
`GGML_HIP` is the build option for the required ggml backend.

The shared Docker path for the drafter is
`/models/shared/Qwen4-35B-A3B/dflash2/Qwen4-35B-A3B-Dflash2-Q8_0.gguf`.
For a native launch, use the matching host path under the model directory.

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
DFlash2 computes the cutoff over the selector's candidates for the
current predecessor, using the same greedy calculation as llama.cpp.
It stops adding candidates at the first value below the cutoff. The
target always verifies the anchor row, even with zero candidates.
The drafter still generates the full requested block and the server's
accepted/proposed log counts only the candidates sent to the target.
DFlash2 text requests prefill from the start by default. With
`G9_DFLASH2_KV_REUSE=1`, Ruby keeps the target KV and recurrent state and
the drafter's sliding-window KV after a completed request. When the next
text prompt strictly extends the committed token sequence, Ruby prefills
its suffix. A different token prefix, an intervening plain request, a
cancelled or failed request, or a server restart requires a full prefill.
The server log's `reused` count and the API's `timings.cache_n` show how
many prompt tokens were reused.

On MI50 with Enpitsu-JA UD-Q4_K_XL, DFlash2 width 3, 128K F16 KV
and the FP16 projector loaded, a text follow-up reused 4,970 of
4,998 tokens. Ruby's reported prefill went from 3.52 s to 0.09 s.
A follow-up with 3,344 new tokens reused 5,001 and went from 6.02 s
to 2.63 s. Editing the earlier prompt reused zero tokens. All four
streamed replies matched across the two settings.
In a separate tool round trip, the tool result request reused 219 of
242 tokens and the assistant returned the confirmation phrase supplied
by the tool. The same server also identified a red image.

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

## MI50 startup profiles

Use the split PLE file and the same Q8_0 DFlash2 drafter in both
profiles. The lists below assume the HIP build, one slot, both LoRAs
disabled, F16 KV, and a 131,072-token context. Export these variables
before starting Ruby. With Docker, pass each variable using `-e`.

```sh
# Both model profiles
export G9_PLE="$ple" G9_DFLASH2="$draft" G9_DFLASH2_DEPTH=5
export G9_PCHUNK=2048 G9_HC_BF16_FUSE=1 G9_HC_BF16_FUSE_NT3=1
export G9_HC_BF16_FUSE_NT6=1 G9_Q8_0_MV_NT6=1
```

For Soya MXFP4, enable the measured MoE paths.

```sh
export G9_MMQ_MXFP4=1 G9_MXFP4_GATE_UP=1 G9_MXFP4_DOWN=1
export G9_MXFP4_ROUTER_FUSE=1 G9_MXFP4_GATE_UP_SHARE=1
```

For dealignai Q4_K_M, the measured startup settings include the
six-row ROW and DeltaNet paths and both scalar-load switches.

```sh
export G9_QWEN4_K_MOE_FUSE=1 G9_QWEN4_K_MOE_FFN=1
export G9_QWEN4_ROW_NT6=1 G9_QWEN4_SSM_OUT_NT6=1
export G9_QWEN4_K_GATE_UP_SLOAD=1 G9_QWEN4_K_DOWN_SLOAD=1
export G9_DFLASH2_Q6_HEAD=1
```

The Q6_K draft head switch adds about 409 MiB of VRAM. Omit it if
the memory matters more than the measured 0.7% decode gain. Leave
`G9_DFLASH2_Q8_HEAD` unset. Leave `G9_MOE_LOOP` unset for MXFP4
MMQ prefill.

```sh
build/bin/g9-server "$target" --host 127.0.0.1 --port 18081 \
  --alias Qwen4-35B-A3B --ctx 131072 --kv f16 --no-think
```

For Vision, add `--mmproj "$projector"` and use the existing
[FP16 Vision startup settings](qwen4-vision.md#mi50-server-with-mxfp4-mmq).
OpenCode uses the base URL `http://127.0.0.1:18081/v1` and the
model ID `Qwen4-35B-A3B`. Text requests at `temperature: 0` use
DFlash2. Image requests use ordinary decode.

## Qwen4 native tools over SSE

With an XML Qwen4 template, Ruby keeps the generated tool delimiters
for the existing llama.cpp chat parser. OpenAI clients receive the
name and call ID in the first `delta.tool_calls` entry, then append
the `function.arguments` fragments at the same index. A completed
call ends with `finish_reason: "tool_calls"`. Send the assistant call
back in the history followed by a `role: "tool"` message whose
`tool_call_id` matches it.

```sh
python3 tools/test-qwen4-tool-sse.py
```

On MI50 with Soya MXFP4, DFlash2 width 5, temperature zero, and the
FP16 projector loaded, the smoke test completed with `auto` and
`required`. One call emitted index 0 and seven argument fragments
that reconstructed `{"label":"blue circle","count":2}`. The next
request passed the same call ID in the tool reply. The streamed
answer returned the confirmation code generated after the first
request and ended with `stop`.

OpenCode CLI v2.4.2 also completed one call through the configured
ComfyUI MCP. Its `execute` tool called `comfyui.server_info`, and
the follow-up answer reported the running server URL returned by
the tool. This check queried server status.

Ruby keeps the existing tool choice behavior. It does not constrain
sampling with the template's tool grammar. Whether the model calls a
tool or calls it again after a result still depends on the prompt and
tool definitions.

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

## Draft Q8_0 output projection on gfx906

Set `G9_DFLASH2_Q8_HEAD=1` before starting Ruby to use the dedicated
HIP output projection for the DFlash2 drafter. It defaults to off.
For Docker, pass `-e G9_DFLASH2_Q8_HEAD=1` before the image name.
The path uses the Q8_0 `output.weight` tensor of shape 2048 by 248320
and handles batches of two to six draft rows on gfx906.

At load time Ruby creates an aligned copy with separate quant and
scale arrays. This uses about 515 MiB of additional device memory.
The original GGML tensor supplies unsupported dispatches and the
fallback if the packed copy cannot be allocated. The specialized
path uses the reference Q8_1 quantizer and keeps the GCN MMVQ lane
mapping, accumulation, and reduction order.

### MI50 draft output projection A/B

The same Soya MXFP4 target, Q8_0 drafter, 128K F16 KV, and six English
prompts were used with both six-token target optimizations enabled.
There were 256 generated tokens per request and two warm-ups per
session. Width 3 ran three sessions per arm after a slow code-editing
sample in the first off session prompted a repeat. Width 5 ran two
sessions per arm. Prompt reuse was zero and generated text, verification
cycle counts, and draft acceptance matched.

| DFlash2 width | Off six-prompt session mean, median (tok/s) | On six-prompt session mean, median (tok/s) |
| --- | ---: | ---: |
| 3 | 134.62 | 135.27 |
| 5 | 137.58 | 137.60 |

The width-3 session means with the flag off were 130.77, 134.62 and
137.10 tok/s. With it on they were 135.58, 135.01 and 135.27 tok/s.
The end-to-end difference was within run-to-run variation.

A separate code-editing ROCm trace with HIP graphs disabled attributed
GPU time to the output projection. The median fell from 0.924 to
0.862 ms at width 3 and rose from 1.194 to 1.216 ms at width 5. The
six-row kernel showed no measured speedup in this trace.

The numerical probe compared all 248,320 FP32 logits per row for both
the draft projection and target verification. All 126 rows at width 3
and 149 rows at width 5 matched bit for bit with the flag off and on.
The selector stored the same candidates and transition scores in
different index orders. Reordering the candidate and predecessor axes
by token ID gave bit-identical selector data.

## Draft Q6_K output projection on gfx906

Set `G9_DFLASH2_Q6_HEAD=1` before startup, or pass
`-e G9_DFLASH2_Q6_HEAD=1` before the Docker image name. It defaults
to off, requires the DFlash2 drafter, and only affects the six-row
gfx906 dispatch for a Q6_K `output.weight` with shape 2048 by 248320.
Unsupported batches and devices use their usual GGML dispatch.
The path uses the Q6_K head supplied by the target GGUF when the
drafter omits its own head.

The load hook makes an aligned copy of the native Q6_K weight blocks.
The copy adds 409.22 MiB of device allocation. Allocation failure
falls back to ordinary MMVQ. Each wave uses the reference MMVQ
lane mapping, quantizer, block dot, and reduction order.

The MI50 A/B used the dealignai Q4_K_M target, split PLE, Q8_0
drafter, DFlash2 width 5, both LoRAs disabled, and 128K configured
context with F16 KV. The target-side gate/up and down scalar loads
were enabled in both arms. The same three short Japanese prompts
were measured in off/on/on/off order with two warm-up requests
per session and zero reused prompt tokens.

| Japanese prompt | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Short story | 50.87 | 51.23 |
| Instructions | 55.90 | 56.23 |
| Python | 97.87 | 98.61 |
| Total tokens divided by total decode time | 57.44 | 57.82 |

Generated text, verification cycles, and accepted tokens matched.
A separate probe used the same prompts with up to 64 generated
tokens each. All 248,320 FP32 logits per row matched bit for bit
across 574 draft rows and 574 target rows, including 93 six-row
batches. Selector data matched after ordering candidates and
predecessors by token ID.

A separate GPU trace with HIP graph replay disabled confirmed the
six-row head dispatch. Over 397 launches per arm including warm-ups,
the mean output projection time decreased from 1.752 to 1.482 ms
(15.4%). This kernel-only timing excludes the activation quantizer.

## Q8_0 HyperConnections up weight sharing

Set `G9_HC_Q8_UP_SHARE=1` at server startup or pass
`-e G9_HC_Q8_UP_SHARE=1` before the Docker image. It defaults to off.
The path uses the existing Q8_0 fused mixer and applies to four- and
six-row DFlash2 verification batches. Each block loads one copy of
the up weights for two rows. The per-row Q8_1 quantization, split-K
sum, dot product and mix keep their original arithmetic order.
Other batch sizes use the existing mixer.

The MI50 A/B used Enpitsu-JA UD-Q4_K_XL, two warm-ups per launch and
the same three short Japanese prompts in off/on/on/off order for each
width. Both LoRAs were disabled. The server used 128K context, F16 KV
and the FP16 projector. All timed requests had zero reused prompt
tokens. Throughput is total generated tokens divided by total decode
time.

| DFlash2 width | Off (tok/s) | On (tok/s) | Gain | Draft acceptance |
| --- | ---: | ---: | ---: | ---: |
| 3 | 89.10 | 90.04 | 1.05% | 23.76% |
| 5 | 67.80 | 69.63 | 2.71% | 14.76% |

At each width the text, verification cycles and accepted tokens
matched across settings. A separate fixed-input probe compared all
248,320 FP32 logits per row in both the target and drafter. All rows
matched bit for bit, including 361 rows per model at width 3 and
500 rows per model at width 5. The probes included 87 four-row and
79 six-row batches at widths 3 and 5, respectively. Width 3 had the
higher aggregate decode rate on these prompts.

## DFlash2 selector confidence cutoff on MI50

Set `G9_DFLASH2_P_MIN=0.3` or `0.4` before launch, or pass the
corresponding `-e G9_DFLASH2_P_MIN=...` before the Docker image. The
cutoff still defaults to `0`.

The comparison used Enpitsu-JA UD-Q4_K_XL, DFlash2 width 3, 128K FP16
KV, both LoRAs off and the Q8_0 HyperConnections optimization on.
Each setting ran the same three short Japanese prompts twice after
two warm-ups. Each setting generated 1,200 tokens in total with
greedy sampling and zero prompt tokens reused.

| Cutoff | Decode (tok/s) | Target rows | Accepted candidates |
| --- | ---: | ---: | ---: |
| 0 | 90.92 | 2,796 | 498 / 2,096 |
| 0.3 | 97.09 | 2,396 | 488 / 1,686 |
| 0.4 | 102.59 | 2,016 | 472 / 1,290 |

The generated text and finish reason matched at all three settings.
A separate 64-token probe compared the target's 248,320 logits at
each of 189 committed continuation positions with matching token
histories. Both enabled settings matched the corresponding cutoff-0
rows bit for bit. The cutoff-0.3 probe included nine anchor-only
cycles and the cutoff-0.4 probe included twenty.
