# Qwen4 MXFP4 down decode

## Flags

Set `G9_MXFP4_DOWN=1` before starting Ruby or pass
`-e G9_MXFP4_DOWN=1` to `docker run` before the image name. Set the
variable to `0` or leave it unset to use the original down kernel.
`G9_MXFP4_DOWN_LOG=1` logs the first specialized launch.

The down kernel uses the same aligned v4 loads and register decoding as
[gate/up](qwen4-mxfp4-gate-up.md). It reads each routed slot's Q8_1
SwiGLU output and preserves the original two scaled partial dots per FP4
block and split-K reduction order. The original kernel handles weight
rows with a partial v4 superblock and forced generic execution.

## Numerical comparison

```sh
G9_MXFP4_DOWN=1 G9_MXFP4_DOWN_LOG=1 \
  build/bin/g9-mvtest MODEL-trunk.gguf --mxfp4-down
```

The test compares the specialized and generic kernels for 1, 2 and 3
tokens (8, 16 and 24 expert slots), with identical weights and Q8_1
activations for each pair. All three cases matched bit for bit on MI50.
The gate/up regression test also passed bit for bit at all three widths.

## MI50 A/B

Measured on 2026-12-06 on one Instinct MI50 32 GiB (gfx906) with the
[same Qwen4 MXFP4 trunk and PLE GGUFs](qwen4-mxfp4-mmq.md).
Both builds used a 131,072-token context, F16 KV, and `G9_PCHUNK=2048`,
with MXFP4 prefill MMQ and specialized gate/up enabled.

### Six English prompts

Down was the only flag varied. Router fusion was disabled for both sides
of the comparison. Each condition ran two rounds of six prompts at
temperature 0, with thinking disabled, seed 12345, and 256 output tokens.

| MTP depth | Down off | Down on | Decode change |
|---|---:|---:|---:|
| 0 | 78.28 tok/s | 83.22 tok/s | +6.3% |
| 2 | 107.61 tok/s | 112.35 tok/s | +4.4% |

Rates are arithmetic means over 12 responses per condition. All 12
response pairs matched at each depth, including generated token counts
and MTP draft acceptance when enabled.

### 32K with cold PLE and router fusion

The enabled runs also used router fusion from fork commit `9dbc901`
with `G9_MXFP4_ROUTER_FUSE=1`. The reference uses the prior
[gate/up enabled runs](qwen4-mxfp4-gate-up.md#32k-with-cold-ple),
which predate both the down and router changes. Launch settings were
matched for model, image, context, prefill chunk, prompt, and sampling.
Each condition used 32,769 prompt tokens including BOS and generated
128 tokens. PLE page residency was zero at the start of every run.

| MTP depth | Previous decode | Down + router decode | Decode change |
|---|---:|---:|---:|
| 0 | 73.3 tok/s | 80.7 tok/s | +10.1% |
| 2 | 108.7 tok/s | 117.5 tok/s | +8.1% |

The generated text matched the reference byte for byte at both depths.
MTP depth 2 retained 80.6% acceptance. The combined runs logged both
new dispatches. These measurements report the combined effect.
