# Persistent staged image analysis prefix

The server supports two independent Qwen4 image-analysis snapshots in the one-slot
device-KV configuration with an explicit `G9_PLE` file and MTP disabled.
DFlash2 can serve ordinary text requests between analyses.
`G9_IMAGE_CACHE_DIR` is a startup setting. Leaving it unset disables the
feature. The deployment below sets it to `/ruby-cache` in Docker.

## Deployment

The sibling local-llm checkout owns the OpenCode plugin, the Python source
of the staged instructions, and the environment-specific mount configuration.
From the Ruby checkout, build g9-server and obtain the Docker arguments
before starting the Enpitsu-JA command in [the Vision guide](qwen4-vision.md).

```bash
cli=../local-llm/opencode-preview/ruby_kv.py
args=$(python3 "$cli" --docker-args) || exit 1
mapfile -t cache_args <<< "$args"
```

Insert `"${cache_args[@]}"` before the image name in the Docker command.
Keep the model and binary mounts read-only. The CLI verifies the writable
NVMe mount, creates the dedicated data directory and binds the registered
skill directory read-only under `/ruby-profiles/image-analysis`.
For chat only, the OpenCode attachment plugin must be loaded in the CLI process.
Use the same OpenCode provider, working directory and enabled tools for
preparation and analysis.

```bash
python3 "$cli" --skill image-analysis
python3 "$cli" --list
python3 "$cli" --update
```

The CLI uses a synthetic white PNG and calls the same staged_prompt builder.
The plugin adds X-Ruby-Cache-Prepare only for the reserved preparation hint.
Ruby encodes the placeholder through the ordinary Vision API, stops model
prefill at the fixed boundary and returns an acknowledgement with zero
generated tokens. The next real request can also build the file on demand.
Update submits a current OpenCode request per registered definition so that
even tool and system prompt changes participate. A valid hit reads the file
and skips both the prefix computation and the rewrite. List checks file
integrity and source timestamps offline. Only an actual rendered request
can confirm token compatibility.

## Registration and restoration

For direct folder analysis use `--update --profile composition-pose-batch`.
The direct client sends X-Ruby-Cache-Profile set to composition-pose-batch
and uses kv-cache-batch.json in the same mount. It requires no OpenCode.
Each profile keeps one generation in its own directory under image-analysis.
Omitting the header selects chat. The remainder describes the chat profile.

The chat definition is local-llm/comfyui-local/image-analysis/kv-cache.json.

```json
{
  "skill": "image-analysis",
  "stage": "main",
  "profile": "composition-pose",
  "source": "analyze_folder.staged_prompt",
  "starts_with": "[image-analysis:composition+pose]\n",
  "boundary": "\nHints:\n",
  "revision": 1
}
```

The registered builder reads the skill's SKILL.md. The definition names
the source and boundary. Ruby accepts the image-analysis/main headers and
optionally X-Ruby-Cache-Profile set to composition-pose. Unknown profiles,
non-staged prompts, prior conversation turns and multiple images bypass
the dedicated path. The server checks the rendered token prefix against
the actual multimodal input and stops before Hints or the first attachment.
A token spanning the boundary stays in the suffix.

The file path is `$G9_IMAGE_CACHE_DIR/image-analysis/composition-pose/<sha256>.kv`.
The key includes the definition, exact fixed token IDs, state sizes, runtime
G9 settings, context, KV format and file identities of the executable, model,
PLE and configured adapters. The file identities use path, inode, size and
nanosecond modification and change times. Replacing a model or rebuilding
the executable can invalidate a snapshot. Restart Ruby after changing weights.

Normal checkpoints assume earlier attention rows survive. This snapshot
also restores K/V and QSA raw and pooled keys, GDN, convolution state and
the canonical PLE convolution buffer. Token history and pool positions are
reconstructed from the text prefix. The next operation processes the current
hints and image. Ordinary requests keep the original server cache policy.
No additional slot is allocated.

The data file contains the state and a SHA-256 digest bound to its key.
Buffered I/O uses the Linux page cache with a 4 MiB transfer buffer.
The payload limit is 768 MiB. A short read or invalid digest causes a
reset and cold prefill. A new file is flushed and renamed before retiring
the previous generation. Use a dedicated directory per server. On storage
failure live requests can still run. To recover, restore the mount, check
the directory owner and run --update. Restarting the same container
preserves the bind mounts and automatically reuses a matching file.

## MI50 validation, 2026-12-15

Base 13a21a6 plus this patch, MI50 32 GiB, Enpitsu-JA UD-Q4_K_XL,
external PLE, 131072 F16 KV, FP16 Vision on HIP, DFlash2 depth 3,
p_min 0.4, one slot, temperature zero. Vision uses plain decode.
The API test used the staged builder, a synthetic system prefix, one
dummy tool, 512-square solid images and a 36-token generation limit.
Times are server prompt_ms and exclude Vision encoding.

| Request | Input | cache_n | prompt_ms |
| --- | ---: | ---: | ---: |
| First red, including write | 17650 | 0 | 19956 |
| Blue after pose, translation and ordinary text | 17650 | 17372 | 1713 |
| Red again | 17650 | 17372 | 1679 |
| Red after Docker restart and framing | 17650 | 17372 | 1950 |
| Unregistered profile after point | 17650 | 0 | 17014 |
| Red after unregistered profile | 17650 | 17372 | 1964 |
| Modified instruction | 17653 | 0 | 14818 |
| Same modified instruction | 17653 | 17375 | 1935 |
| Damaged digest, automatic rebuild | 17653 | 0 | 16434 |

The red output matched across initial creation, reuse and restart.
The revised output matched both replays including repair. The full
unsplit prefill with an unknown profile generated a different title.
The explicit split changes prefill batch boundaries, so equality with
unsplit inference is not guaranteed. In a separate color and code test
the same 212-token prefix gave red AX52, blue BY73 and green CK22 with
the respective hints. No real library assets or saved analyses were used.

The 17,372-token file was 480,804,416 bytes including its digest. Process
anonymous RSS grew 19.6 MiB during first creation, 19.9 MiB during the
first post-restart restore and 10.2 MiB during a warm restore. Whole-device
VRAM grew 250.5, 4.3 and 0.01 MiB respectively. These are before/after
samples including ordinary inference allocations. The full uncached request
after restart also grew VRAM by 246 MiB. File pages are reclaimable and
excluded from anonymous RSS.

With the installed OpenCode CLI the actual fixed prefix was 13,938
tokens (399,486,016 bytes on disk). Preparation took 38.80 s, a repeat
--update took 1.86 s without changing file mtime, changing revision
took 34.12 s with a new key, and --update after restart took 2.67 s
with the same file. These times include CLI startup and validation.
A staged synthetic stick figure used 13,938 of 14,246 input tokens
from the snapshot and completed 401 generated tokens without tools.
A separate circle test hit the same prefix, then attempted a file
tool call for a nonexistent path. The follow-up was cancelled.
Tool-call follow-ups with conversation history bypass this profile.
