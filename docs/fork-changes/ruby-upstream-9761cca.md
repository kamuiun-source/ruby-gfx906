# Ruby 上流取り込み 2026-12-22

統合元は `codex/mxfp4-moe-mmq` の `85823b0`、上流は `origin/main` の `9761cca`。共通祖先 `fc57c05` から上流567コミット分。対象はQwen4系の統合ブランチ。Museの別ブランチは変更していない。

## どの経路を使うか

| 項目 | 取り込み後の処理 |
| --- | --- |
| スロット | 上流のスケジューラ、スロット別KV、チェックポイント、`GET /slots` を使用。既定は1。Qwen4の同時デコードは最大8列。スロットを増やすと状態とKVの必要量が増える。 |
| 通常会話の退避 | 上流の `--chat-resume MB` を必要時に指定。既定0。ホストRAMを使う。画像分析用の固定プレフィックスとは独立。 |
| Vision、PLE、外部MTP | 上流の画像・動画処理、VRAM見積もり、PLEチェックポイント、MTPファイル選択を使用。外部MTP指定時は本体内のMTPを二重に数えない。 |
| 思考とツール | 上流のテンプレート由来の `preserved_tokens` と共通パーサを使用。独自の区切り復元と `G9_QWEN4_TRACE_THINK` は廃止。 |
| 行列積 | 上流の `G9_MV_NC6` （起動時、既定1）がV4 Q8_0の5・6列を一括処理。独自の `G9_Q8_0_MV_NT6` は廃止。旧設定の0にも効果はない。 |
| フォーク専用 | MXFP4、K量子化MoE、HC、LoRA、画像分析の固定プレフィックス、MTP不要のDFlash2を維持。取り込み時のディスク保存は1スロット、非分割、MTPなしに限定。後続の[ディスクKV対応](qwen4-image-prefix.md)でMTPと2スロットに拡張。実行ファイル変更で既存のスナップショットは失効する。 |

## DFlash2の選択

上流の `--dflash` （環境変数は `G9_DFLASH`）とフォークの `G9_DFLASH2` は同時に指定できない。いずれも起動時に選択し、既定は無効。以下はコンテナ内の例。`target` と `G9_PLE` は従来のEnpitsu-JA設定を使う。スロット用のVRAMは起動時に確認すること。

```sh
shared=/models/shared/Qwen4-35B-A3B
draft="$shared/dflash2/Qwen4-35B-A3B-Dflash2-Q8_0.gguf"
mtp="$shared/mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf"
vision="$shared/vision/mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-F16-from-BF16.gguf"

# 上流の複数スロットとネイティブDFlash2を試す例
env -u G9_DFLASH2 build/bin/g9-server "$target" --slots 2 --ctx 8192 --kv f16 \
    --mtp-file "$mtp" --mtp 2 --dflash "$draft"

# 既存の1スロット構成
env -u G9_DFLASH G9_DFLASH2="$draft" G9_DFLASH2_DEPTH=3 G9_DFLASH2_P_MIN=0.4 \
    G9_DFLASH2_KV_REUSE=1 build/bin/g9-server "$target" --ctx 131072 --kv f16 --mmproj "$vision"
```

上流サーバーではMTPを有効にし、単独で生成するときにDFlash2を選べる。既定はMTPと自動切り替え。`G9_DFLASH_SWITCH=0` で切り替えを止め、`G9_DFLASH_W=1..7` で幅を指定できる。複数の生成が同時進行するときはスケジューラが処理を選ぶ。詳細は [上流の環境変数](../env.md)。

フォークの `G9_DFLASH2` は1スロット、標準カードで使用し、MTP、通常会話の退避とは併用しない。幅と確率しきい値を指定できる。画像入力、文法制約、logprobs、思考予算の制御が必要なリクエストは上流の通常生成に渡す。[従来の計測条件](qwen4-dflash2.md)と[温度あり生成](qwen4-sampled-dflash2.md)を参照。旧版の速度やビット一致は今回のビルドの測定値ではない。

## 確認方法

```sh
bash scripts/build.sh g9-server g9-gen g9-mvtest g9-stream-test g9-api-test g9-ckpt-image-test g9-q4tools-test g9-q4bool-test
build/bin/g9-stream-test
build/bin/g9-api-test
# GPUを使わず、同じビルドイメージ内で実行
for t in g9-ckpt-image-test g9-checkpoint-test; do
    /opt/rocm/llvm/bin/clang++ -std=c++17 -Itests/ckpt-image/hip_shim -Isrc/core \
        src/core/ckpt.cpp tools/$t.cpp -o /tmp/$t && /tmp/$t
done
build/bin/g9-q4tools-test enpitsu.jinja "$target"
build/bin/g9-q4bool-test "$target"
```

`enpitsu.jinja` はEnpitsu-JA UD-Q4_K_XLの第1シャードから抽出した `tokenizer.chat_template`。共有Q8_0ドラフターのヘッダーは上流の形状条件と一致した。5層、隠れ幅2048、ブロック8、参照層20/24/28/32/36、窓2048、selector rank 256、top-k 16、重みはQ8_0とF32。これはファイルの静的確認で、GPU上の推論には別途動作確認が必要。

## 確認結果

共通の `build/` で上記のビルドに成功。ストリームとAPI変換（96項目）、Enpitsu-JA実語彙でのQwen4ツール解析・思考分離（通常と逐次解析が一致）、真偽値引数（正常4件、異常2件）が通過した。CPUのHIP代替実装で画像の取り違え防止、チェックポイント復元、システム指示の保存と会話アーカイブの回帰テストも通過した。`G9_DFLASH2` と `--slots 2` の組み合わせが起動時に拒否されることを確認した。

## MI50実機確認 2026-12-22

Enpitsu-JA UD-Q4_K_XL、F16 KV、FP16 Vision、PLE分離。検証用の一時コンテナで実施。
前回の画像案3案の入力（73トークン、温度0.4、seed 12345、思考オン、上限2048）を使用。通常とSSEはテストスクリプトの順で測定。構成・再利用量が異なるため速度の単純な優劣は判定していない。

| 経路 | 通常 tok/s | SSE tok/s | 再利用 | 結果 |
| --- | ---: | ---: | ---: | --- |
| 従来の幅3、p_min 0.4、128K × 1 | 134.4 | 134.2 | 0 | 935トークン、stop |
| 上流の幅3、外部MTP幅2、8192 × 2 | 121.0 | 120.9 | 72 | 935トークン、stop |

両経路の思考（1524文字）と本文（441文字）が一致。思考オフ、32トークン打ち切り、auto/requiredツール呼び出しと結果受領、通常・ストリーム比較が通過した。従来版の生成完了時にスロット終了処理が抜ける問題を修正してから実施。上流側は G9_DFLASH_SWITCH=0、G9_DFLASH_W=3、G9_DFLASH_LOOKUP=0。固定時の集計がMTP扱いになる問題を測定後に修正し、単独96トークンで43 DFlash2周期を確認した。

- 従来版の会話継続は1050中1029再利用、新規21、66.6 ms。上流版は別々の2会話で各1050中1028再利用、新規22、69.3 / 71.6 ms。どちらも指定した記号を正答。
- 上流版の別テストでは2件各384トークン、温度0で同時生成を /slots で確認。サーバー報告は88.1 / 88.4 tok/s。並行中にはMTPも使われる。続きの記号は両方正答。再利用は433/455と49/453で、再トークン化を含む一致条件次第で差が出る。
- 赤一色336×336の自由回答は両方「真面目な色」と誤答。512×512の赤・青・緑を英語3択で両経路とも全問正答。上流版は日本語3択も全問正答。
- 128K × 2、画像分析専用ディスクKVの保存復元は今回の実機検証外。実測とスクリプトは隣接する benchmark-archive/rocm/2026-12-22/ruby-9761cca/ に保存。最終検証用の起動設定は final.sh。
