# 確率補正の共通処理

買い目計算と順位付けに使う既定の方式は `none` です。
1レース・開催日一括・過去レース予想は共通の補正関数を通り、以下を保存します。

- `raw_top3_probability`: sigmoid後のモデル生出力
- `top3_probability`: 選択方式の補正後確率（買い目計算と順位付けはこちらを使用）
- `calibration_method` / `calibration_id`: 方式と定義の内容ID

馬ごとの表示用に、同じ生出力から重み付け補正を計算し、`calibration_class_weight_probability` と
適用状態・定義IDを保存します。定義がない場合は、補正値を欠損として保存します。
買い目計算用に指定された補正が使えない場合や、定義の破損・ID不一致がある場合は予想処理を停止します。

## 馬ごとの表示

日次の予想ページとアプリは、保存済みの重み付け補正値を馬ごとの3着内確率として表示します。重み付け補正値がない過去の予想は、保存済みの予測値を表示します。通常の日次予想の買い目は、既定の補正なしの確率から算出します。

11月の並行検証は終了しました。補正方式別の買い目生成・精算と検証欄は廃止しました。既存の日次成果物とローカルの `data/analysis/november_2026/` に実績を保存しています。

## 方式

| 方式 | 入力条件 | 計算 |
|---|---|---|
| `none` | 旧モデルでも利用可 | 生確率をそのまま利用 |
| `class_weight` | 学習時に保存した`pos_weight`、または同モデル専用の補正JSON | `sigmoid(logit(p) - log(pos_weight))` |
| `sigmoid` | 同モデル専用の学習済み補正JSON | `sigmoid(slope * logit(p) + intercept)` |

新規学習は`metrics.json`へ正例重みを保存し、`calibration.json`へ補正なしと重み補正の両定義を保存します。
sigmoidはモデル更新ごとに学習外予測から作成する必要があります。別モデルの定義は流用しません。
新しい`test_predictions.parquet`には生確率・開催日・モデルIDも保存します。
旧モデルに正例重みの記録がない場合、現在のDBから推測して自動補完することはありません。

## 補正器の作成

まず別の出力先へ作成・評価します。予想実行中に補正器を学習しません。

```powershell
.venv\Scripts\python.exe -m src.40_ai_modeling.calibration_service --model-dir models/top3/MODEL_ID --method class_weight --output data/analysis/calibration/class_weight.json
```

sigmoidには、モデルの学習・検証期間より後、評価期間より前の予測を渡します。
CSVまたはParquetの必須列は`race_id, horse_id, race_date, model_run_id, raw_top3_probability, actual_top3`です。
`actual_top3`は0/1、入力は同じモデルの学習外予測だけとします。元のモデルテスト期間を
校正へ転用した場合、その期間を独立した最終評価データとしては再利用しません。

```powershell
.venv\Scripts\python.exe -m src.40_ai_modeling.calibration_service --model-dir models/top3/MODEL_ID --method sigmoid --predictions data/analysis/calibration_input.parquet --evaluation-start 2026-09-01 --output data/analysis/calibration/sigmoid.json
```

出力先が存在する場合は停止します。出力JSONには期間・件数・入力の指紋・作成日時と、
**校正学習データ上の指標**を記録します。この指標は独立した評価の成績ではありません。

複数定義を格納するJSON形式2を利用できます。`--include-existing`を指定すれば、
既存ファイル内の他方式を保持して新しい出力へ統合します。旧単一定義のJSON形式1も利用可能です。
利用を決めた補正定義を対象モデルの`calibration.json`へ配置します。
`none`を指定している限り、sigmoidのJSONがあっても補正は有効になりません。
モデルID・タスク・目的変数・内容IDが合わないファイルは、無補正へ戻さず拒否します。

## 予想での明示指定

Pythonの`predict_race`・`predict_race_date`・`predict_historical_race`は
キーワード引数`calibration_method="class_weight"`または`"sigmoid"`で切り替えます。
`src.public_api`経由でも同じ指定を利用できます。

CLIの1レース・日別・日次ワークフローも`--calibration-method`を受け取ります。

```powershell
.venv\Scripts\python.exe -m src.10_workflows.race_prediction --bundle prediction_bundle --race-date 2026-10-18 --race-id 202605040611 --output data/calibration_trial --calibration-method class_weight
```

上記の日付・IDは書式例です。実行時は対象レースと新しい出力先を指定します。
Actionsの定期ワークフローは変更しておらず、既定の`none`を維持します。

## バンドルと互換性

`calibration.json`があるモデルは形式2のバンドルとして収録し、SHA-256を検証します。
既存の形式1も読み込めます。旧形式は補正定義を含まず、既定の`none`で利用します。
新規学習モデルで必須と記録された補正ファイルが欠落している場合は、生成・読込を停止します。
既存の追跡済みバンドルや公開済み予想は、この実装だけでは再生成・変更しません。

既存モデル`model_20260829_214945_ef2111`には、今回、過去の検証に使った39,817頭の
学習外予測からsigmoidを作成し、3方式の定義を追加しています。重みは保存済み学習期間の
元データから復元し、学習行数と保存予測の全正解を照合した来歴を記録しています。
`scripts/prepare_calibration_comparison.py`が準備処理です。実行用バンドルは形式2へ再生成済みで、
公開方式は引き続き`none`です。過去の公開HTMLは再生成していません。

NaN・無限大・範囲外の生確率、不正係数、二重適用、校正期間と予想対象日の重複を拒否します。
補正は確率の過大評価に対処する機能です。券種近似や選定後の誤差・回収率の改善は別に検証します。

## 購入対象・表示・精算の共通化

`src/00_common/purchase_plan.py`が購入対象の確定と検証を担当します。
予想時に、条件通過候補からおすすめスコア・期待回収率の順で各レース上位3点を選び、
既定では1点100円の購入対象を`recommended_bets.csv`へ保存します。
同順位では候補表の順序を維持するため、従来HTMLで表示していた選定と一致します。
`purchase_plan_version`・`purchase_rank`・`stake_yen`を付けて、選定済みであることを明示します。
金額は正の100円単位に限定し、重複買い目・順位の重複・未対応の版番号は拒否します。

通常予想は、この共通の選定処理を使います。モデルAPI経由でも
公開方式の購入対象を予想ファイルと同じフォルダに保存します。
HTMLとアプリは保存済みの対象・金額を使い、スコアが変わっても並べ直して選定し直しません。
アプリ再表示時も現在のDBオッズで買い目を再計算しません。

日次公開ファイルの役割は次のとおりです。

| ファイル | 内容 |
|---|---|
| `{開催日}_candidates.csv` | 閾値を通過した候補一覧。回収率の購入対象には使わない |
| `{開催日}_bets.csv` | 予想時に確定した購入対象・購入額。HTMLと翌日の精算で共用 |
| `{開催日}_bets_results.csv` | 上記と同じ買い目の精算結果。`payout_per_100`は公式単価、`payout_yen`は購入額に応じた実払戻額 |

新形式の成果物で購入対象ファイルが欠けている場合は、公開を停止します。
精算では`公式100円当たり払戻金 × stake_yen / 100`を使い、返還も実際の購入額を戻します。
回収率は`実払戻合計 / 購入額合計 × 100`です。通常予想とHTMLは
同じ精算関数・集計関数を使用します。返還を的中件数へ含めず、未確認があれば
確定回収率を出しません。見送りは0%と区別して「対象なし」と表示します。

従来の公開`_bets.csv`は候補全体だったため、旧形式だけ共通の上位3点ルールで読み込みます。
前日照合開始時に解決した購入対象もファイル化してハッシュを保存し、公開前に変更を検出します。
アプリで古い予想に購入記録も候補ファイルもない場合は、その旨を表示して照合を保留します。
