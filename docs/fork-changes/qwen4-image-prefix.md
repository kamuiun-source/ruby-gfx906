# OpenCode 共通指示と画像分析用のディスクKV

現行の通常チャットと子エージェントは[OpenCode共通KV](opencode-prefix.md)を使用する。以下の system-tools は旧方式の検証記録。

## MI50・MTP最大幅4・2スロット（2026-12-22）

[起動手順](enpitsu-ja-mtp.md)のスクリプトがRuby内の scripts/ruby_kv.py の --docker-args を使用する。共有NVMeの `/run/media/t-saka/ボリューム/AI/share/kv_cache/ruby` を /ruby-cache にマウントし、起動時に G9_IMAGE_CACHE_DIR=/ruby-cache を渡す。未設定ではディスク保存なし。モデル領域は読み取り専用。1枚のGPU上のQwen4、明示的なG9_PLE、デバイスKVを対象とする。上流の --dflash、GPU分割、ホストKVは対象外。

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

## Ruby KV管理CLI（2026-12-23）

[起動スクリプト](../../scripts/start-enpitsu-ja.sh)は [Rubyの管理CLI](../../scripts/ruby_kv.py) の `--docker-args` を使用する。Python 3.9以上の標準ライブラリのみを使う。OpenCode、Studio、local-llm、Pillowは不要。Pythonや保存先が使えない場合は警告を出し、ディスクKVを付けずに通常推論を起動する。外部プロファイルなしでも動作する。モデル、PLE、Vision、Docker、GPU、実行バイナリの要件は[通常起動手順](enpitsu-ja-mtp.md)を参照。

ホスト側の環境変数はCLI呼び出し時に読む。起動スクリプトからも使う場合はシェルまたは scripts/local.env で export する。コンテナ内にこれらのホスト設定は渡さない。

|変数|既定値と用途|
|---|---|
|RUBY_KV_MOUNT|/run/media/t-saka/ボリューム。保存先を含む実マウントポイント|
|RUBY_KV_ROOT|上記の AI/share/kv_cache/ruby。マウント直下より深い専用の絶対パスを指定|
|RUBY_KV_PROFILES|Rubyの profiles/。外部指定時はこのディレクトリを置き換える。定義を使わない場合は空ディレクトリを指定|

モデルは読み取り専用。保存先だけを /ruby-cache に書込可能で渡し、起動時に G9_IMAGE_CACHE_DIR=/ruby-cache を指定する。定義は専用の image-analysis/ ディレクトリを /ruby-profiles/image-analysis に読み取り専用で渡す。他のファイルや秘密情報を同居させない。定義のない場合も明示的な system-tools ヘッダーによるチャット用保存は利用できる。ヘッダーがない通常会話は対象外。

### 登録と版管理

原本は local-llm の comfyui-local/image-analysis/kv-cache.json と kv-cache-batch.json（revision 1）。[配布版](../../profiles/image-analysis/)はこの2ファイルのみをバイト単位で複製する。プロンプト本体を含まない。source は既存サーバーが照合する識別子で、Pythonを読み込む指示ではない。

- kv-cache.json の SHA-256 は `b49c9d5ec5584e731fb6bc0f48aebdf160693cc434a2d5039c4c1613e5b69e05`
- kv-cache-batch.json は `c478983aa815d3afa7868e4e153dad4bfcd69f3a3d7faf5e88b415071325476b`

原本だけを編集し、配布更新時に次を実行する。SOURCE_DIR は受領した原本2件のあるディレクトリ。再生成後に差分と出力ハッシュを確認する。実行中のサーバーにマウントした定義は運用切替まで変更しない。

```bash
cli=scripts/ruby_kv.py
python3 "$cli" --sync-from "$SOURCE_DIR"
git diff -- profiles/
```

配布版を変更せず別の登録先を使う場合は次のように指定する。登録先は専用の絶対パス。--register はローカル管理操作で、同一内容なら再書込せず変更時は一時ファイルを置き換える。

```bash
export RUBY_KV_PROFILES="$HOME/.config/ruby/profiles"
python3 scripts/ruby_kv.py --register "$SOURCE_DIR/kv-cache.json"
python3 scripts/ruby_kv.py --register "$SOURCE_DIR/kv-cache-batch.json"
python3 scripts/ruby_kv.py --docker-args
python3 scripts/ruby_kv.py --list
python3 scripts/ruby_kv.py --verify --profile composition-pose-batch
```

--list は全世代のパスと整合性を表示する。--verify は選択した登録ファイルの欠落・破損でも非ゼロを返す。valid はファイルの検査に合格、check-update は定義ファイルの時刻が新しい場合の注意。コピーによる時刻変化だけでも出る。どちらも現在のモデルとの互換性は保証しない。モデル・テンプレート・固定入力との厳密な一致はサーバーが判定する。

### Studio・OpenCodeからの利用

呼び出し元が実運用と同じ system、tools、テンプレート設定、固定文、添付順を持つ新規1ターンの OpenAI chat/completions 本文を準備する。最後の user.content は text と image_url を各1件。準備にはダミーのヒントと小さな無地の data:image/png;base64,... を使う。実素材や履歴を準備用ファイルに残さない。Rubyは固定文を組み立てず、クライアントを起動しない。

|HTTPヘッダー|値|
|---|---|
|X-Ruby-Skill|image-analysis|
|X-Ruby-Stage|main|
|X-Ruby-Cache-Profile|OpenCodeは composition-pose（省略可）、Studioの直接送信は composition-pose-batch|
|X-Ruby-Cache-Prepare|事前準備時だけ 1。通常分析では省略|

OpenCodeプラグインは従来どおり実際のリクエストにヘッダーを付けられる。Studioは既存のAPIへ直接送るか、以下のCLIに準備済み本文を渡す。既定の送信先は http://127.0.0.1:18081/v1/chat/completions 。別ポートは --endpoint でループバックの同一パスを指定。CLIは stream=false を設定し、リダイレクトとプロキシを使わない。

```bash
python3 scripts/ruby_kv.py --skill image-analysis --profile composition-pose-batch --input - < batch-request.json
python3 scripts/ruby_kv.py --update --profile composition-pose --input chat-request.json
# 全登録分は {"composition-pose": BODY1, "composition-pose-batch": BODY2} のJSON
python3 scripts/ruby_kv.py --update --input requests-by-profile.json
```

準備成功時の choices[0].message.content は `Prepared image-analysis prefix`。CLIは確認後にプロファイルと prompt_n / cache_n を表示する。出力本文は生成しないが、画像エンコードと固定部分のプリフィルは発生し得る。--update は全対象の入力を事前確認してから順に問い合わせ、一致時はサーバーが復元し、欠落・不一致・破損時だけ作成する。通常の初回分析も自動作成できる。既存プロトコルの登録可能な画像IDは上記2種類。一般リクエストで未登録IDなら通常推論、準備専用ならエラーになる。外部からキャッシュのパスは指定できない。

### 移行と検証

起動スクリプトはRuby側の配布定義をマウントする。クライアントは先に --list、--verify、--docker-args をRuby CLIへ変更する。従来の引数なしの --update は、準備済み本文の受け渡しまたは既存ヘッダーによる直接送信に変更する。旧入口の廃止は呼び出し元の切替確認後にlocal-llm側で行う。

`python3 -B tests/ruby_kv.py -v` は兄弟リポジトリのない一時配置で、起動引数（Docker代替）、定義なし、マウント不備、再配布、登録、スナップショット破損、両プロファイルのHTTP送信直前の内容を検査。5件合格。[保存形式テスト](../../tests/prefix_disk_fixture.cpp)では本物の prefix_disk::File とホストメモリを使い、保存・読込、異なるキー、切断ファイル、再作成、KV形式とMTP幅の変更を確認。出力ファイルはPython検査にも合格した。実サービスは GET /health と GET /v1/models のみ確認。実生成、実キャッシュへの書込、実コンテナの再起動や実モデルでの復元は実施していない。

旧マウントとの照合では、両定義が稼働中のマウント元とバイト一致し、保存ルート、コンテナ内パス、G9_IMAGE_CACHE_DIR も同一だった。プロファイルのホスト側配置は互換性キーに含まれない。管理CLI単独の移行時点ではバイナリを変更していない。その後のOpenCode共通KV対応版では新規に保存した。旧ファイルの有効性は、作成時のモデルや実行バイナリなども一致する場合に限られる。

保存形式の再検証はRubyのルートで次のように実施できる。テスト専用の空ディレクトリを使い、GPUとネットワークを渡さない。

```bash
source scripts/local.env
out=$(mktemp -d)
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/src:ro" -v "$out:/output" -w /src "$G9_IMAGE" sh -ec '
  export PATH=/opt/rocm/llvm/bin:$PATH
  clang -Ithird_party/llama.cpp/vendor/hash -c third_party/llama.cpp/vendor/hash/sha256/sha256.c -o /tmp/sha.o
  clang++ -std=c++17 -Ithird_party/llama.cpp/vendor tests/prefix_disk_fixture.cpp /tmp/sha.o -o /tmp/check
  /tmp/check /output/test'
python3 -B - "$out/test" <<'PYTHON'
from pathlib import Path
import sys
from scripts.ruby_kv import verify_snapshot
assert verify_snapshot(next(Path(sys.argv[1]).glob("*.kv"))) == "valid"
PYTHON
```

## Disk compatibility

Ruby accepts the image-analysis/main headers and
optionally X-Ruby-Cache-Profile set to composition-pose. Unknown profiles,
non-staged prompts, prior conversation turns and multiple images bypass
the dedicated path. The server checks the rendered token prefix against
the actual multimodal input and stops before Hints or the first attachment.
A token spanning the boundary stays in the suffix.

The file path is `$G9_IMAGE_CACHE_DIR/image-analysis/composition-pose/<sha256>.kv`.
The key includes the definition, exact fixed token IDs, state sizes, runtime
G9 settings except operational_setting exclusions, MTP presence, KV format
and file identities of the executable, MTP head, model,
PLE and configured adapters. The file identities use path, inode, size and
nanosecond modification and change times. Replacing a model or rebuilding
the executable can invalidate a snapshot. The v3 key ignores context capacity
and positive MTP depth. The prefix must fit and its state layout must match.
Restart Ruby after changing weights.

Normal checkpoints assume earlier attention rows survive. This snapshot
also restores K/V and QSA raw and pooled keys, GDN, convolution state and
the canonical PLE convolution buffer. Token history and pool positions are
reconstructed from the text prefix. The next operation processes the current
hints and image. Ordinary requests keep the original server cache policy.
No additional slot is allocated.

The data file contains the state and a SHA-256 digest bound to its key.
Buffered I/O uses the Linux page cache with a 4 MiB transfer buffer.
The payload limit is 768 MiB. A short read or invalid digest causes a
reset and cold prefill. A new file is flushed and renamed at the same key. Up to 16 keys per profile are retained.
A full directory rejects new keys without deleting existing snapshots. Use a dedicated directory per server. On storage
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
