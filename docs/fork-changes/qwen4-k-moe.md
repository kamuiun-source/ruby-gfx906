# Qwen4 Q4_K_M MoE decode

## Startup flag

Set `G9_QWEN4_K_MOE_FUSE=1` before starting Ruby. For Docker, pass
`-e G9_QWEN4_K_MOE_FUSE=1` before the image name. Omit the flag or set
it to `0` for the baseline. The flag defaults to off and is evaluated
at startup. `G9_MOE_FUSE=0` also disables this dispatch.

The eligible short batches on Qwen4's 2,048-wide, 256-expert,
top-8 layout include Q4_K gate/up with Q4_K or Q6_K down and
Q8_0 gate/up/down for an external MTP layer. The kernel reuses the
FP32 MXFP4 router implementation to score and select experts and
calculate the shared expert gate. For multi-token verification it
also writes the repeated Q8_1 activation rows in the same dispatch.
The grouped matvecs keep their existing weight layouts and arithmetic.
Full prefill chunks continue to use the existing prefill path.

## MI50 validation

The A/B uses one incremental ROCm build on a 32 GB MI50, dealignai
Qwen4-35B-A3B Q4_K_M with split PLE, HanaLLM and LPFchan LoRAs,
external Q8_0 MTP at depth 2, and FP16 Vision on HIP. The server
uses a 131,072-token context and a 2,048-token prefill chunk.

| Decode workload | Off (tok/s) | On (tok/s) |
| --- | ---: | ---: |
| Japanese story | 61.4 | 63.1 |
| English essay | 81.6 | 83.6 |
| Python code | 95.7 | 97.9 |
| Mean of all six runs | 79.6 | 81.5 |

Each text workload ran twice with greedy decoding and 128 generated
tokens. The mean improved by 2.5%. Generated text matched byte for byte
for all six text runs. The 1920 × 1080 image test produced the same
answer, `青い円です。`, and its 2,081-token prompt took 2.179 s off and
2.175 s on. The image prompt time here is the server's language-model
prefill time. The separate HIP Vision encode took 1.976 s off and
1.999 s on.

One 6,181-token prefill measured 7.496 s off and 7.204 s on
(824.6 and 858.0 tok/s). This is a single-run measurement.
Full prefill uses the same kernels on both sides.

The numerical probe fixed the input at 569 prefill tokens and
three continuation tokens. Across one prefill row, three direct
decode rows, one external MTP draft row, and three verification rows,
all 248,320 logits per row matched bit for bit. The ROCm kernel
trace recorded 121 single-token fused router launches and 40
three-token launches that also prepared the grouped expert inputs.
A prototype that also
fused gate/up and down was dropped after its decode/verify logits
showed up to 6.9% relative L2 error.
