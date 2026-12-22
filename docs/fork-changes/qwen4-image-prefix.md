# OpenCode 共通指示と画像分析用のディスクKV

## MI50・MTP最大幅4・2スロット（2026-12-22）

[起動手順](enpitsu-ja-mtp.md)のスクリプトが隣接する local-llm/opencode-preview/ruby_kv.py の --docker-args を使用する。共有NVMeの `/run/media/t-saka/ボリューム/AI/share/kv_cache/ruby` を /ruby-cache にマウントし、起動時に G9_IMAGE_CACHE_DIR=/ruby-cache を渡す。未設定ではディスク保存なし。モデル領域は読み取り専用。1枚のGPU上のQwen4、明示的なG9_PLE、デバイスKVを対象とする。上流の --dflash、GPU分割、ホストKVは対象外。

- OpenCode の attachments/ruby-skill.js がローカルの Ruby プロバイダーの通常の主リクエストだけに `X-Ruby-Cache-Profile: system-tools` を付ける。画像なしで、先頭のsystem/developerとツール定義を残し、最初のユーザー発言以降を異なるダミー入力に差し替えて2回レンダリングする。両者と実入力のトークンが共通の先頭部分だけを対象にする。1024トークン未満は対象外。初回は保存コストがかかる。クライアントがsystemに含めた内容は保存対象になり得るため、保存領域を信頼できるローカル利用に限る。
- 会話IDは使わない。本文や回答をスレッド単位で退避しない。スロットで同じ長さ以上を再利用できる場合はそれを優先する。通常のAPIリクエストには自動適用しない。画像分析は下記の専用ヘッダーと固定部分の境界を維持する。
- chat/system-tools、image-analysis/composition-pose、image-analysis/composition-pose-batch の各ディレクトリで、モデル・PLE・MTPファイルの識別情報、MTP幅、チャットテンプレート本体、実際の固定トークン列、定義、KV形式、コンテキスト、実行ファイル、G9設定などをハッシュ化してファイルを選ぶ。旧版は再利用しない。各ディレクトリ16ファイルまで、新規作成できなければ通常のプリフィルに戻る。既存ファイルは自動削除しない。1ファイル最大768 MiB。CLIの --list は整合性を確認する。実際の互換性はリクエスト時に判定する。
- 読込担当に貸し出したスロットも含め、対象スロットの本体とMTP層のKV・索引、GDN、畳み込み、PLE、保留中の隠れ状態を扱う。準備専用リクエストは出力行を生成しない。並列読込でこの場合にも先頭トークンを選ぼうとしてGPUエラーになる問題を修正し、0生成での完了を再確認した。

### OpenCode CLI 新規セッションの実測

Enpitsu-JA UD-Q4_K_XL、Visionロード、F16 KV 24576 × 2。毎回 `/opt/OpenCode/resources/opencode-cli run -m ruby/Qwen4-35B-A3B --format json` に異なる単語だけを答える指示を渡した。下表は主リクエストのサーバーログの read 時間。別途発生した短い補助リクエストや待ち、生成時間は含まない。

| 作業フォルダ・条件 | 入力 | 再利用 | プリフィル秒 | 回答 |
|---|---:|---:|---:|---|
| local-llm 初回 | 14706 | 0 | 10.97 | CAT |
| local-llm 別スレッド | 14707 | 14687 | 1.32 | DOG |
| Ruby再起動後 | 14707 | 14687 | 1.59 | BIRD |
| ruby-gfx906 初回 | 13503 | 0 | 10.74 | FISH |
| local-llm に戻る | 14706 | 14687 | 1.31 | TREE |

5件すべて指定語だけを回答し、MTP周期を確認。ファイルは2個、合計約832 MiB。異なる作業フォルダ間で一部だけ共通のテンプレートを部分復元する機能はない。別モデルへの実際の切り替えは未測定。

画像分析の合成試験は別の一時ディレクトリで実施。448角の赤から青へ画像を替え、17266トークン中17036再利用、prompt_ms は14683から1800へ短縮。通常テキストと画像の同時送信時もそれぞれ1534と17036を復元した。短い画像試験では固定指示A→B→Aで再利用736→0→736を確認。記録は隣接する benchmark-archive/rocm/2026-12-22/ruby-9761cca/mtp1207/ の disk-real-first.log、prefix-restart.log、disk-test-full.log、verifydisk.log、testprefix.py、opentest。

## 旧画像分析用の設定と検証（2026-12-15）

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
