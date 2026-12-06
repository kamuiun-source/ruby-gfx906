# Qwen4 HC three-column BF16 matvec

## Flags

Set `G9_BF16_HC_NT3=1` before starting Ruby. In Docker, pass
`-e G9_BF16_HC_NT3=1` before the image name. Set it to `0` or leave it
unset to use the existing two-column plus one-column dispatch.
Set `G9_BF16_HC_NT3_LOG=1` to log the first three-column launch.

This dispatch covers the v4 BF16 HyperConnections down projections
(8192 inputs and 256 or 260 outputs) and the up projection (256 inputs
and 8192 outputs) when a call has three tokens. The existing BF16 kernel
template shares its weight loads across the three columns and preserves
the split-K reduction order within each column.

## Numerical comparison

```sh
G9_BF16_HC_NT3=1 G9_BF16_HC_NT3_LOG=1 \
  build/bin/g9-mvtest MODEL-trunk.gguf --bf16-hc-nt3
```

The test compares the three-column dispatch with the two-plus-one-column
dispatch for HC down with and without inject rows, and HC up. Both paths
use the same weights and strided FP32 input. All three projections matched
bit for bit on MI50.

## MI50 A/B

Measured on 2026-12-06 with one MI50 32 GiB, the
[Qwen4 MXFP4 trunk and PLE GGUFs](qwen4-mxfp4-mmq.md), and warm PLE pages.
Each run used the same binary, 512 input tokens, 128 generated tokens,
131,072-token context, F16 KV, MTP depth 2, temperature 0, and seed 12345.
MXFP4 prefill MMQ, gate/up, down, and router fusion were enabled in both
conditions. There were two runs per condition in off/on/on/off order.

| | 2+1 columns | 3 columns |
|---|---:|---:|
| Mean decode throughput | 130.6 tok/s | 146.2 tok/s |
| MTP verify body per cycle | 17.20 ms | 15.00 ms |
| MTP draft acceptance | 87.2% | 87.2% |

The three-column path improved mean decode throughput by 11.9%. Generated
text matched byte for byte across all four runs. The dispatch marker
appeared in both enabled runs.
