# Qwen4 image input

Start Ruby with the Qwen4 model and its matching BF16 vision projector:

```sh
G9_PLE=/path/to/MODEL-ple.gguf build/bin/g9-server /path/to/MODEL-trunk.gguf \
  --ctx 131072 --kv f16 --mtp 2 --no-think \
  --mmproj /path/to/mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-BF16.gguf
```

The example uses the Japanese-tuned MXFP4 model with a split PLE file.
With Ruby's Docker entrypoint, `MMPROJ` can supply the same projector
path inside the container. The server accepts PNG or JPEG attachments
as base64 data URLs in OpenAI-compatible `image_url` content parts. See
the [client examples](../clients.md) for the request format.

OpenCode can send an image attachment through the custom OpenAI-compatible
provider. The selected model needs `image` in its input capabilities.
OpenCode v2 accepts `"capabilities": {"input": ["text", "image"]}` in
the model's entry in `opencode.json` when an explicit override is needed.

The encoder runs on the CPU. The Qwen4 image prefill uses the model's
PLE image token for each embedding row and applies the encoder's
M-RoPE grid in both attention and the QSA indexer. MTP also consumes
the image rows before generating text. Repeated images can reuse the
encoder output and matching prompt prefixes while Ruby is running.

## MI50 verification

On one MI50 32 GiB, tested the Qwen4 MXFP4 trunk and split PLE at a
131,072-token context with F16 KV and greedy sampling. MTP widths 0
and 2 gave the same responses in all of these cases:

| Input | Response |
|---|---|
| Red triangle | `red triangle` |
| Blue circle | `blue circle` |
| Red triangle and blue circle in one turn | `Red triangle, blue circle` |
| Follow-up to the red triangle image | `The symbol is a red triangle.` |
| Alternate follow-up from the same image turn | `red triangle` |
| Blue circle after a long text prefix (2,947 prompt tokens) | `blue circle` |

The alternate follow-up restored 305 cached tokens at both widths,
including the image. The long-prefix case put the image beyond the
2,051-token threshold for QSA block selection. These were functional
checks with synthetic images.

OpenCode 2.4.2's session API attached a PNG to a prompt using the
`ruby/Qwen4-35B-A3B` provider and returned a reply identifying a
blue circle. Ruby recorded one image in the request and used MTP
width 2 for generation. The response also included a tool-call block
as plain text.
