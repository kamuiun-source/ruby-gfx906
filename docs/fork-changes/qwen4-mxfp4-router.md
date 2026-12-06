# Qwen4 MXFP4 router fusion

## Flags

Set `G9_MXFP4_ROUTER_FUSE=1` before starting Ruby. In Docker, pass
`-e G9_MXFP4_ROUTER_FUSE=1` before the image name. Set the variable to
`0` or leave it unset to use the original router and selection kernels.
Set `G9_MXFP4_ROUTER_FUSE_LOG=1` to log the first fused launch as
`MXFP4 MoE: launched fused router/selection`.

The fused kernel runs FP32 router scoring and expert selection in a
single dispatch for eligible Qwen4 MXFP4 decode and short MTP batches.
Each token's last workgroup selects the top experts and computes their
normalized weights. The last workgroup also computes the shared expert's
gate when present. Wider prefill batches use the normal router path.

## MI50 validation

The combined 32K cold-PLE run enabled router fusion with specialized
MXFP4 gate/up and down. Both MTP depths produced byte-identical text
against the earlier gate/up-only reference. At depth 2, acceptance
remained 80.6% and decode rose from 108.7 to 117.5 tok/s. This was an
end-to-end comparison of down and router fusion together.
[Full settings and results](qwen4-mxfp4-down.md#32k-with-cold-ple-and-router-fusion)
