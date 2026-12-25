# Enpitsu-JA の既定起動と MI50 の投機デコード比較

2026-12-23。MI50 32 GB では更新版の外部MTP最大幅4を単独で使用し、4スロットを確保する。各32,768トークン、Q8_0 KV、Vision付き。[4並列の高速化](qwen4-four-writers.md)を有効にし、検証上限は16行。下記の12月22日の比較は当時の2スロットでの結果。

## 起動

このホストではリポジトリのルートから実行する。[起動スクリプト](../../scripts/start-enpitsu-ja.sh)がEnpitsu-JA専用の既定値を持つ。汎用の g9-server の既定値は変更していない。

```bash
# 初回とソース更新後のみ
bash scripts/build.sh g9-server
# 停止中に起動
bash scripts/start-enpitsu-ja.sh
docker logs --tail 20 ruby-merge-test
curl -fsS http://127.0.0.1:18083/health
curl -fsS http://127.0.0.1:18083/slots
```

- 共通の build/ と scripts/local.env の G9_IMAGE を使う。共有NVMeの AI/share/llm_models を読み取り専用でマウントする。停止は `docker stop ruby-merge-test`。既存コンテナを起動スクリプトから停止・削除しない。
- API は OpenCode 用 `http://127.0.0.1:18081/v1` と検証用 `http://127.0.0.1:18083/v1`、モデルIDは `Qwen4-35B-A3B-Enpitsu-JA`。UD-Q4_K_XL、分離PLE、FP16 Vision、LoRAなし。起動時に `--slots 4 --ctx 32768 --kv q8_0` を指定する。各スロットで入力・生成合わせて32768トークン。通常のスロット別KV再利用を使用する。
- 起動時に `--mtp 4` と `--mtp-file /models/shared/Qwen4-35B-A3B/mtp/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf` を指定。ヘッド既定の gap 4、ドラフト語彙65536を使用する。G9_SPEC_ADAPT=0、G9_LOOKUP=0。gapによる打ち切りは有効なので毎回4候補とは限らない。DFlash2は両実装ともロードしない。
- 常用起動は[HCモード7・思考High](qwen4-hc-match-slow.md)が既定。温度、思考の指定はリクエスト側で行う。下表の温度0.4と思考オンは計測条件。[OpenCode共通KV](opencode-prefix.md)と[画像分析のディスクKV](qwen4-image-prefix.md)を使用する。以下の短文比較は変更前の8192 × 2、ディスクKVなし。

## 2026-12-23 以降の2並列

[実測コストによる配分](qwen4-radiance-review.md)を有効にするため、一括検証が要求するQ8_0 KVに変更した。KV形式は全スロット共通で単独時もQ8_0。F16用ディスクキャッシュは別キーになる。以下の過去比較は変更前の記録。

起動時に `G9_MTP_BUDGET_COST=0 bash scripts/start-enpitsu-ja.sh` を指定すると、Q8_0と一括検証を維持して配分調整だけを無効化できる。既定ではEnpitsu-JAの同時検証が2件のときに適用。単独では通常のMTP幅4を使う。3・4件の同時検証では従来の行配分を使う。計測時と同じく G9_MTP_BUDGET_OVERLAP=1 を指定し、別の入力読込が可能な場合に一括検証との重ね合わせを許可する。

## 1件ずつの比較

Ruby 3df474a に終了処理と計測ログの修正、集計用カウンターを加えたバイナリ。Visionをロードし、入力はテキストのみ。温度0.4、思考オン、seed 12345、top_k 20、top_p 0.95、min_p 0。ウォームアップ後、10問を2周。生成速度は合計5120トークン÷合計生成秒。受理率は採用数÷実際に検証した候補数。全件で入力再利用0。

| 方式 | 全体 tok/s | 日本語 tok/s | 採用数 / 候補数 | 受理率 | 平均HTTP秒 |
|---|---:|---:|---:|---:|---:|
| **MTP最大幅4** | **184.17** | **162.37** | 2852 / 3998 | 71.34% | 1.536 |
| 上流DFlash2幅5 | 140.56 | 113.92 | 3214 / 9490 | 33.87% | 1.971 |
| 上流DFlash2幅7 | 122.32 | 97.31 | 3294 / 12698 | 25.94% | 2.243 |
| 幅5とMTPの自動選択 | 175.36 | 152.76 | 2910 / 4694 | 61.99% | 1.609 |
| 上流DFlash2自動幅 | 170.38 | 145.58 | 3115 / 5063 | 61.52% | 1.652 |
| 自動幅とMTPの自動選択 | 179.28 | 156.20 | 2967 / 4379 | 67.76% | 1.577 |

上流版は --dflash と外部MTPをロード。G9_DFLASH_LOOKUP=0。G9_DFLASH_SWITCH=0 ではDFlash2のみ使用し、1ではMTPとの切り替えを許可。幅は G9_DFLASH_W=5 または7で固定、未指定時は確信度と実測時間から1〜7を選ぶ。独自版の G9_DFLASH2_P_MIN は上流版に適用されない。

幅5との併用では2206周期中1951周期、自動幅との併用では2144周期中1510周期がMTP。数学と資料参照ではDFlash2自動幅が最速。日本語4問はすべてMTP単独が最速。全方式で各20件の生成メッセージがMTP単独と一致したが、全件256トークンで上限に達したため完答品質は評価していない。

## MTPヘッドと並列時の比較

| MTP | 1件ずつの生成 tok/s | 2件並列の合計 tok/s（HTTP） | 2件並列の受理率 |
|---|---:|---:|---:|
| 旧版 幅2 | 159.16 | 179.58 | 66.34% |
| 1207 最大幅2 | 170.16 | 191.83 | 68.83% |
| 1207 最大幅4 | 184.20 | 193.58 | 68.90% |

旧版は ggml-org d41263c、更新版は Goldd1/Qwen4-35B-A3B-MTP-GGUF 57bdb40。並列値にはプリフィルと待ち時間を含む。幅4の単独再測定は184.17 tok/s。並列での幅2との差は周回差より小さい。DFlash2との自動選択は今回1件ずつのみ比較した。

## 独自経路の扱いと出典

[独自DFlash2](qwen4-sampled-dflash2.md) は幅3、p_min 0.4で143.87 tok/s、日本語131.44 tok/s、受理率65.61%。同じ設問・生成上限だが旧ビルド、128K × 1。スロット数だけの影響は切り分けていない。外部MTPなしでの投機と[画像分析専用のディスクKV](qwen4-image-prefix.md)を使う構成を残す。[上流統合時の制約](ruby-upstream-9761cca.md)も参照。

ホスト上の記録は隣接する benchmark-archive/rocm/2026-12-22/ 配下。ruby-9761cca/mtp1207/ の README.md、WIDTH4.md、SINGLE4.md、DFLASH-SWITCH.md、requests.json、all-dflash.py と各条件の .jsonl、独自版は ruby-sampled/RESULTS.md と各設問のJSONを参照。
