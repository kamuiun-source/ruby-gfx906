# Qwen4 BF16 HyperConnections fusion

## Flags

Set `G9_HC_BF16_FUSE=1` to use the fused mixer for eligible Qwen4 BF16
HyperConnections in decode and short MTP batches. For Docker, pass
`-e G9_HC_BF16_FUSE=1` before the image name. Set it to `0` or leave it
unset to use the existing path. Set `G9_HC_BF16_FUSE_LOG=1` to log the
first fused launch. The existing `G9_HC_FUSE=0` and `G9_HC_SLOW` gates
also bypass this path.

The fused path uses the original residual update and RMS normalization.
It shares the BF16 down weights across up to four tokens, then folds
the down reduction, SiLU, inject update, BF16 up projection, stream
mixing, and Q8_1 output into one kernel. The intermediate activations
remain FP32. The path preserves the reference BF16 wave partition and
reduction order and falls back when matvec tuning selects other wave
counts. It requires the Qwen4 2048-embedding, four-stream, rank-256
layout with both projections in BF16 v4. When both HC optimizations are
enabled, eligible calls use fusion. The
[three-column BF16 matvec](qwen4-bf16-hc-nt3.md) can still handle eligible
matvec calls on the fallback path.

## Three-token weight sharing in the fused mixer

Set `G9_HC_BF16_FUSE_NT3=1` together with `G9_HC_BF16_FUSE=1` to
share the BF16 up-projection weight loads across all three tokens in
eligible MTP verification batches. For Docker, pass both with `-e`.
The existing fused down projection already shares its weights across
tokens. Leave `G9_HC_BF16_FUSE_NT3` unset or set it to `0` to compare
against the original fused mixer. Other token counts use the original
fused mixer. With `G9_HC_BF16_FUSE_LOG=1`, the first three-token launch
logs `Qwen4 HC: launched fused BF16 mixer with 3-token up weight sharing`.

An MI50 kernel-level comparison with synthetic BF16 weights and FP32
inputs matched all 6,144 FP32 mix values and all 192 Q8_1 blocks
bit for bit, with and without inject. All 12 FP32 inject values also
matched bit for bit. A HIP-event measurement rotating through eight
weight matrices measured a mean of 26.85 µs for the original fused
up/mix kernel and 17.18 µs with three-token sharing. This measurement
covers the up/mix kernel only.

### End-to-end MI50 A/B for three-token sharing

Measured on 2026-12-06 on one Instinct MI50 32 GiB (gfx906) using the
same `f3589e8` binary and short prompt in both conditions. The run used
the [Qwen4 MXFP4 trunk and PLE GGUFs](qwen4-mxfp4-mmq.md), 512 input
tokens, 128 output tokens, a 131,072-token context, F16 KV, MTP depth 2,
temperature 0, and seed 12345. BF16 HC fusion, MXFP4 prefill MMQ,
gate/up, down, and router fusion were enabled throughout. After a
warm-up run, `G9_HC_BF16_FUSE_NT3` was toggled off/on/on/off with
warm PLE pages.

| Three-token sharing | Decode throughput by run | Mean decode throughput | Mean MTP verify body per cycle |
|---|---:|---:|---:|
| Off | 150.1, 144.1 tok/s | 147.1 tok/s | 14.97 ms |
| On | 157.2, 157.2 tok/s | 157.2 tok/s | 13.78 ms |

Three-token sharing improved mean decode throughput by 6.9%.
Generated text matched byte for byte across all four runs. Each run
used 47 MTP cycles with 87.2% draft acceptance. The three-token launch
marker appeared in both enabled runs.

## MI50 A/B

Measured on 2026-12-06 on one Instinct MI50 32 GiB (gfx906) with the
[Qwen4 MXFP4 trunk and PLE GGUFs](qwen4-mxfp4-mmq.md). Both conditions
used the same binary from `b7ee2af`, with 512 input tokens, 128 output
tokens, a 131,072-token context, F16 KV, MTP depth 2, temperature 0, and
seed 12345. MXFP4 prefill MMQ, gate/up, down, and router fusion were
enabled throughout. After warm-up, each condition ran twice in
off/on/on/off order with warm PLE pages.

| Condition | Mean decode throughput | MTP verify body per cycle | MTP draft acceptance |
|---|---:|---:|---:|
| BF16 HC fusion off | 130.55 tok/s | 17.21 ms | 87.2% |
| BF16 HC fusion on | 152.55 tok/s | 14.32 ms | 87.2% |
| Three-column BF16 matvec, earlier measurement | 146.20 tok/s | 15.00 ms | 87.2% |

Fusion improved mean decode throughput by 16.9% in the same-binary A/B.
The earlier three-column measurement used the same workload with that
optimization enabled on its own. Generated text matched byte for byte
in all fusion A/B runs and matched the three-column output. Both enabled
runs logged a fused launch.
