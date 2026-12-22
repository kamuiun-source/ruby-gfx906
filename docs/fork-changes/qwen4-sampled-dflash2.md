# Enpitsu-JA の思考境界と温度あり DFlash2

上流取り込み後はテンプレートの区切りを使うため `G9_QWEN4_TRACE_THINK` は廃止。以下は[取り込み前](ruby-upstream-9761cca.md)の記録。

2026-12-22、Ruby b3ed436 上の作業ツリー。共通 build/ で `bash scripts/build.sh g9-server`。従来の Enpitsu-JA 起動設定、Vision と外部 PLE を使用。新規ビルドオプションなし。

## 起動と切り替え

既存のサーバー起動環境に以下を指定する。Docker の場合はコンテナ内に渡す。DFlash2 は従来どおり Qwen4、1スロット、MTP なし、テキスト入力に限定。画像を実際に添付した場合は従来の画像経路。

```sh
export G9_DFLASH2=/models/shared/Qwen4-35B-A3B/dflash2/Qwen4-35B-A3B-Dflash2-Q8_0.gguf
export G9_DFLASH2_DEPTH=3 G9_DFLASH2_P_MIN=0.4 G9_DFLASH2_KV_REUSE=1
export G9_DFLASH2_SAMPLED=1
```

- 起動時の G9_DFLASH2_SAMPLED は既定で有効。0 なら温度が正のときだけ plain に戻る。温度 0 は従来の greedy 経路を維持。
- 起動時の G9_QWEN4_TRACE_THINK は既定で未設定。設定時（0も含む）はツールなしの思考制御トークンの ID、従来のバイト数、復元した区切りだけを標準エラーに出す。
- 通常の enable_thinking=true を使用。low 等の段階指定には変更なし。

通常応答の emit が特殊トークンを消していた。実測は `id=248069 plain_bytes=0 parser_piece=</think>`。Qwen4 の思考境界だけを復元する。ツール使用時の XML と EOG 処理は既存どおり。

温度ありでは先頭から plain と同じ Sampler を使う。各検証行で本体の分布から1回引き、候補と一致したときだけ次の行に進む。不一致時は本体が引いたトークンをそのまま出し、後続の行で乱数を消費しない。全候補一致時は末尾行から追加の1個を引く。採用数と起点1個をコミットする。top_k が1〜64なら GPU で対象行の上位候補をまとめて取得し、それ以外や G9_NO_TOPK 指定時は各行の全語彙を使用する。検証幅による浮動小数点差があるため、任意の入力で通常生成とのビット一致は保証しない。

## MI50

Enpitsu-JA UD-Q4_K_XL、128K F16 KV、PCHUNK 2048、FP16 Vision ロード。温度0.4、top_k 20、top_p 0.95、min_p 0、seed 12345、思考オン。過去の plain は local-llm/runs/enpitsu-dflash3-temp04-20261222。入力は benchmark-archive/rocm/2026-12-12/ruby-enpitsu-ja-sampled-mtp の requests.json と complete-ideas-request.json。比較元は別ビルド。今回の実行記録は benchmark-archive/rocm/2026-12-22/ruby-sampled に保存。

|条件|生成数|合計生成数÷合計生成秒|平均HTTP秒|採用数/実候補数|
|---|---:|---:|---:|---:|
|10問2周 過去 plain|5120|114.39|2.610|—|
|10問2周 sampled|5120|143.87|2.128|3034/4624 (65.61%)|
|画像案 過去 plain|926|113.57|8.274|—|
|画像案 sampled|926|114.63|8.188|439/926 (47.41%)|

10問2周は全件256上限で length、再利用0。合計2078検証周期、VRAMピーク29.28 GiB。思考と本文を連結すると過去と20/20一致。ja-code は末尾のコードフェンスが正しく本文に移った。画像案は2048上限、stop、思考1453字・本文492字（3案）。修正後の同じバイナリで sampled をオフにした対照も同じ回答で122.8 tok/s。画像案単体の加速は確認できない。温度0の code_edit は146/254採用で過去と出力一致。

`python3 tools/test-qwen4-sampled.py --base-url http://127.0.0.1:18083/v1` で通常と SSE を照合。思考途中32上限は length、本文なし。思考オフは本文400字のみ。auto と required で分割引数、ID、ツール結果の確認値を使った続きの応答を確認。温度0の既存 test-qwen4-tool-sse.py も通過。別途 top_k 0/20/80 で各64トークン、同じ seed で再現し、別 seed で変化。OpenCode 本体の設定は変更していない。
