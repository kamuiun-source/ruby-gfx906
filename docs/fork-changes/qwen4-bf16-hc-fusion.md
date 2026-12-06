# Qwen4 BF16 HyperConnections fusion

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
layout with both projections in BF16 v4.

The implementation has had a static review. Bitwise identity and MI50
performance are pending a build and runtime comparison.
