# FinSage × Databricks Genie — 再現手順書（日本語）

米国上場30社の SEC 開示書類（10-K・10-Q）を対象に、証券会社のリサーチアナリストが「数字と根拠を一次資料まで遡って確認する」作業を支援するデモです。質問への回答は Genie（Agent モード）が生成し、すべての数値はメトリックビュー、すべての定性的な記述は 10-K/10-Q の該当段落、さらに SEC EDGAR の原本まで辿れます。アナリストは回答に「確認済み」「要フォロー」の判定を付け、その判定は Lakebase に保存されます。

この手順書は、**別の担当者が同じデモを再構築し、日本語でデモできること**を目的としています。

- データの説明: [docs/データ説明.md](docs/データ説明.md)
- 概要シート用の素材: [docs/概要シート素材.md](docs/概要シート素材.md)

---

## 目次

1. [構成の全体像](#1-構成の全体像)
2. [前提条件](#2-前提条件)
3. [リポジトリの主なファイル](#3-リポジトリの主なファイル)
4. [データ取り込みの概要](#4-データ取り込みの概要)
5. [再現手順](#5-再現手順)
6. [デモの進め方](#6-デモの進め方)
7. [精度の検証方法](#7-精度の検証方法)
8. [既知の制約](#8-既知の制約)
9. [トラブルシューティング](#9-トラブルシューティング)
10. [本書のコマンドの検証状況](#10-本書のコマンドの検証状況)

---

## 1. 構成の全体像

```
SEC EDGAR（10-K / 10-Q 本文、XBRL CompanyFacts API。公開データ）
   │  ノートブック 01〜05（Lakeflow ジョブ finsage-genie-refresh の full_refresh=true でも実行可）
   ▼
Unity Catalog  main.finsage_bronze → main.finsage_silver → main.finsage_gold
   │  databricks/sql/genie/01〜11（setup_genie_layer.py で一括・冪等に適用）
   ▼
Genie が参照する「信頼できるアセット」
   ├─ メトリックビュー  company_metrics_mv / company_metrics_quarterly_mv（指標定義を一元化）
   ├─ テーブル関数      search_filings（10-K/10-Q の段落検索。段落 ID と SEC リンクを返す）
   ├─ ビュー / 表        filing_registry（書類台帳・EDGAR リンク）、company_directory（30社）
   └─ 行フィルタ        research_restricted_filter（コンプライアンスの制限銘柄リスト）
   ▼
Genie スペース「FinSage」（Agent モード、日本語の指示・サンプル質問・ベンチマーク20問）
   ▼
Databricks Apps「finsage」（FastAPI）
   ├─ Genie の推論ステップ・SQL・結果・根拠段落・EDGAR 原本リンクを表示
   └─ 判定（確認済み / 要フォロー）を Lakebase Autoscaling（Postgres）に保存
```

| 製品 | このデモでの役割 |
|---|---|
| Genie（Agent モード） | 質問を分解し、メトリックビューと search_filings を呼び分けて、引用付きで回答する中核 |
| Metric Views | 売上高・利益率・前年比などの指標を一度だけ定義し、どの粒度でも同じ計算になることを保証 |
| Unity Catalog 関数・行フィルタ | search_filings を Genie のツールとして公開。制限銘柄を行フィルタで全経路（Genie・アプリ・SQL）から一括で隠す |
| Lakeflow Jobs | finsage-genie-refresh：取り込み〜Genie 層の更新〜整合性チェック〜Vector Search 同期を1つの DAG で実行 |
| Lakebase（Autoscaling） | アナリストの判定と監査履歴（analyst.reviews / analyst.review_events）を保存 |
| Databricks Apps | アナリスト向け画面。アプリのサービスプリンシパルの権限で Genie を呼び出す |

---

## 2. 前提条件

### 2.1 ワークスペースで有効になっている必要がある機能

| 機能 | 用途 |
|---|---|
| Unity Catalog | すべてのテーブル・ビュー・関数・権限 |
| サーバーレス SQL ウェアハウス | Genie、SQL ファイル、アプリのクエリ |
| Genie（**Agent モード**を含む） | アプリは `POST /api/2.0/genie/agents/{space_id}/responses` を使用 |
| Metric Views（YAML v1.1） | `CREATE VIEW ... WITH METRICS LANGUAGE YAML` |
| Foundation Model API（`databricks-bge-large-en`） | `ai_query` による段落・質問の埋め込み |
| Vector Search（エンドポイント作成権限） | `filing_chunks_index`（旧エージェント用）、`filing_chunks_hybrid_index`（`search_filings_vs` 用） |
| Lakebase Autoscaling | 判定の保存（プロジェクト `finsage-reviews`）。Lakebase Provisioned は 2026-03-12 以降新規作成不可 |
| Databricks Apps | アプリ `finsage` |
| サーバーレスジョブ | finsage-genie-refresh のノートブックタスク |

### 2.2 ツール

- Databricks CLI **v0.291.0 以上**（本書は v0.291.0 で検証）。`databricks --version`
- Python 3.9 以上と、ローカルスクリプト用の依存パッケージ：

```bash
python3 -m venv .venv
.venv/bin/pip install -r databricks/setup/requirements.txt
```

- CLI の認証プロファイル（本書では `DEFAULT`。別ワークスペースでは任意の名前に読み替えてください）：

```bash
databricks auth login --host https://<workspace-host> --profile DEFAULT
databricks current-user me --profile DEFAULT
```

> 同じホストに複数のプロファイルがある環境では、すべてのコマンドで `--profile` を明示してください。

### 2.3 必要な権限（作業者）

- カタログ `main`（または任意のカタログ）で `USE CATALOG` と `CREATE SCHEMA`。スキーマ `finsage_bronze` / `finsage_silver` / `finsage_gold` の所有者であること（テーブル・ビュー・関数の作成と GRANT のため）
- SQL ウェアハウスの `CAN_USE`、Genie スペースの作成、Databricks Apps の作成、Lakebase プロジェクトの作成、Vector Search エンドポイント・インデックスの作成、ジョブの作成
- アプリのサービスプリンシパルにカタログの `USE CATALOG` が必要です。コンテスト環境では `account users` から継承していますが、そうでない環境ではカタログ所有者が `GRANT USE CATALOG ON CATALOG main TO \`<アプリの service_principal_client_id>\`` を実行してください

---

## 3. リポジトリの主なファイル

| パス | 内容 |
|---|---|
| `databricks.yml` | Databricks Asset Bundle（ターゲット `dev` = コンテスト環境、`repro` = 別ワークスペース） |
| `databricks/resources/finsage_genie_refresh.job.yml` | Lakeflow ジョブ finsage-genie-refresh |
| `databricks/resources/finsage_app.yml` | アプリ finsage（`repro` のみ）と Lakebase プロジェクト |
| `databricks/notebooks/01〜05_*.py` | SEC 取り込み〜メダリオン構築 |
| `databricks/notebooks/sync_vector_index.py` | Vector Search インデックスの同期（ジョブのタスク） |
| `databricks/sql/genie/01〜11_*.sql` | Genie 層（冪等。テーブルは MERGE、DROP / overwrite はしない） |
| `databricks/sql/checks/genie_refresh_checks.sql` | 整合性チェック（件数・埋め込み・権限・メトリックビュー） |
| `databricks/setup/setup_genie_layer.py` | Genie 層の一括セットアップ（順序・権限の再付与込み） |
| `databricks/setup/grant_app_sp.py` | アプリのサービスプリンシパルへの権限付与のみ |
| `databricks/setup/attach_app_resources.py` | アプリに sql-warehouse / genie-space / postgres リソースを付与 |
| `databricks/setup/smoke_app.py` | デプロイ済みアプリのウォームアップと疎通確認 |
| `databricks/genie/build_space.py` | Genie スペース定義（→ `finsage_space.json` を生成） |
| `databricks/genie/benchmarks.py` / `run_benchmarks.py` / `eval_genie.py` | ベンチマーク20問、Genie ベンチマーク実行、60問の精度評価 |
| `databricks/lakebase/provision.py` / `001_reviews.sql` / `app_resources.json` | Lakebase のプロビジョニング、スキーマ、アプリリソースの例 |
| `app/` | アプリ本体（`server.py`、`genie_backend.py`、`review_backend.py`、`static/`、`app.yaml`） |

---

## 4. データ取り込みの概要

- **データソース**: SEC EDGAR の公開データのみ（10-K・10-Q の本文と XBRL CompanyFacts API）。顧客データは一切使用していません。詳細は [docs/データ説明.md](docs/データ説明.md)。
- **ノートブック（Git フォルダ上で順に実行）**

| ノートブック | 処理 | 出力 |
|---|---|---|
| `01_schema_setup.py` | スキーマ・ボリューム作成、30社の 10-K/10-Q を SEC EDGAR からダウンロード | `/Volumes/main/finsage_bronze/raw_filings/` |
| `02_bronze_autoloader.py` | Auto Loader で取り込み、CompanyFacts JSON を保存 | `finsage_bronze.filings`、`finsage_bronze.xbrl_companyfacts_raw` |
| `03_silver_decoder.py` | XBRL のフラット化、sec-parser による章（Business / Risk Factors / MD&A 等）抽出 | `finsage_silver.financial_statements`、`finsage_silver.filing_sections` |
| `04_gold_metrics.py` / `04b_gold_quarterly_metrics.py` | 年次・四半期の財務指標 | `finsage_gold.company_metrics`、`company_metrics_quarterly` |
| `05_vector_chunker.py` | 512トークンで段落分割、旧 Vector Search インデックスの同期 | `finsage_gold.filing_section_chunks` |

- **SEC の利用規約**: SEC は User-Agent に連絡先の明記を求めています。別の方が取り込む場合は、`01_schema_setup.py` と `02_bronze_autoloader.py` の `USER_AGENT` をご自身の組織名・メールアドレスに変更してください。
- **計算資源**: `03_silver_decoder.py` は冒頭で `%pip install sec-parser "numpy<2"` を実行します。サーバーレスでは JPM の大きな書類でメモリ不足（`UDF_PYSPARK_ERROR.OOM`）になった実績があるため、全件の初回構築はメモリに余裕のあるクラシッククラスター（DBR 14.3 以上）を推奨します。
- **定期更新**: ジョブ `finsage-genie-refresh`（毎日 7:00 JST、初期状態は一時停止）。パラメータは3つで、既定はすべてオフです。

| パラメータ | 既定 | 動作 |
|---|---|---|
| （既定実行） | — | Genie 層のデータ（01 企業一覧、03 埋め込み、06 ハイブリッド検索表）を MERGE で差分更新 → 整合性チェック → Vector Search 同期。DDL を実行しないため権限・コメントは変わらず、アプリは止まりません（実測 約80〜100秒、変更行0） |
| `full_refresh=true` | false | 先に SEC 取り込みとノートブック 01〜05 を実行 |
| `deploy_definitions=true` | false | ビュー定義（02、05）を再作成し、コメント（09）、アプリ権限（08）、行フィルタ（10）を再適用。再作成から 08 までの数十秒間、アプリはメトリックビューを読めません。定義を変えたときだけ使用 |
| `ticker_filter` | 空 | SEC ダウンロード・章抽出・段落分割の対象銘柄を限定（XBRL フラット化と gold は常に全銘柄） |

---

## 5. 再現手順

### 5.0 どちらのケースか

- **A. コンテスト環境（`https://dbc-f33010ed-00fc.cloud.databricks.com`）で設定を再適用する** → 5.1〜5.3 のうち必要な手順だけ。すべて冪等で、既存リソースを更新するだけです。
- **B. 別のワークスペースにゼロから構築する** → 5.4 の順番どおりに実施します。

コンテスト環境の ID（`dev` ターゲットの既定値）:

| 項目 | 値 |
|---|---|
| SQL ウェアハウス | `c222bab9769cec3a`（Serverless Starter Warehouse） |
| Genie スペース | `01f1f2b80a001450a27e83fded02f5cc`（FinSage） |
| アプリ | `finsage` → https://finsage-3785316167003753.aws.databricksapps.com |
| アプリのサービスプリンシパル | `c69b7aee-697a-4418-82ed-11ed9f012d92` |
| ジョブ | `finsage-genie-refresh`（job id `147002942803192`） |
| Lakebase | プロジェクト `finsage-reviews` / ブランチ `production` / DB `finsage` |
| アプリのソース | Git フォルダ `/Workspace/Users/digvijay@arsaga.jp/FinSage/app` |

### 5.1 バンドルのデプロイ（ジョブ・Lakebase プロジェクト）

CLI v0.291 の Terraform エンジンはプロバイダの署名検証で失敗する（`openpgp: key expired`）ため、**direct エンジン**を使います。

```bash
export DATABRICKS_BUNDLE_ENGINE=direct
databricks bundle validate --profile DEFAULT
databricks bundle plan     --profile DEFAULT   # 期待値: 0 to add, 0 to delete
databricks bundle deploy   --profile DEFAULT
databricks bundle run finsage_genie_refresh --profile DEFAULT   # 既定実行（データ差分更新＋チェック＋同期）
```

- `dev` ターゲットでは、既存のジョブ `147002942803192` と Lakebase プロジェクト `finsage-reviews` を `databricks bundle deployment bind` でこのバンドルに紐付け済みです。`deploy` は既存リソースをその場で更新し、重複は作りません。**必ず `plan` で `to add` と `to delete` が 0 であることを確認してから `deploy` してください。**
- **アプリ `finsage` は `dev` ではバンドル管理していません。** アプリは Lakebase の `postgres` リソースを持っていますが、CLI v0.291 のバンドルスキーマにはこの型がありません。アプリを bind した状態で `plan` を実行すると、`resources` の更新で `postgres` が削除される差分が出ることを確認しています。このため `dev` のアプリは CLI / Apps API で管理し、コードは Git フォルダからデプロイします（5.3）。

### 5.2 Genie 層のセットアップ（SQL・Vector Search・Genie スペース・Lakebase・権限）

```bash
.venv/bin/python databricks/setup/setup_genie_layer.py --profile DEFAULT --warehouse-id c222bab9769cec3a
```

実行順序と、その順序である理由:

| 順 | ステップ | 内容 |
|---|---|---|
| 1 | `sql` | 01 企業一覧（MERGE）→ 03 埋め込み（新規・変更段落のみ `ai_query`）→ **02 書類台帳ビュー → 04 search_filings → 05 メトリックビュー → 08 アプリ権限** → 09 日英コメント → 10 制限銘柄の行フィルタ → 06 ハイブリッド検索表 |
| 2 | `vector_search` | エンドポイント `finsage_vs_endpoint`、インデックス2つ（無ければ作成） |
| 3 | `sql_vs` | 07 search_filings_vs（ハイブリッドインデックスが必要）、11 評価結果テーブル |
| 4 | `genie_space` | `build_space.py` で `finsage_space.json` を再生成し、スペースが無ければ作成。あれば内容を比較し、差分があるときだけ更新 |
| 5 | `lakebase` | `databricks/lakebase/provision.py`（プロジェクト、DB、アプリ用ロール、スキーマ、権限） |
| 6 | `app_resources` | アプリに sql-warehouse / genie-space / postgres を付与（差分があるときだけ） |
| 7 | `grants` | 08 と 10 の GRANT 文だけを再実行 |
| 8 | `verify` | 整合性チェック6項目、件数、アプリのサービスプリンシパルの権限 |

> **重要: `CREATE OR REPLACE VIEW / FUNCTION` は明示的な GRANT とコメントを消します。** そのため 02・04・05 の直後に 08（アプリ権限）を、02 の後に 09（コメント）を必ず実行します。10 は関数を再作成した直後にアプリへ EXECUTE を再付与します。スクリプトはこの順序で実行するため、稼働中のアプリが権限を失うのは数秒です。SQL ファイルを個別に実行した場合は、最後に `grant_app_sp.py` を実行してください。

- アプリのサービスプリンシパルは `--app finsage` から自動で取得します（`--app-sp <client id>` で明示も可）。行フィルタの対象外になるデータ所有者は既定で実行者本人です（`--data-owner` で変更可）。
- 一部だけ実行する例: `--only grants verify`、`--skip lakebase`
- 08 と 10 は名前付きパラメータ `:app_sp`、`:data_owner` を使います。SQL エディタで開くとパラメータ入力欄が表示されます。ジョブからはタスクのパラメータとして渡されます。

権限だけを付け直す場合:

```bash
.venv/bin/python databricks/setup/grant_app_sp.py --profile DEFAULT --warehouse-id c222bab9769cec3a
```

アプリのリソースだけを付け直す場合（`postgres` は CLI では付けられないため Apps API を使用）:

```bash
.venv/bin/python databricks/setup/attach_app_resources.py --profile DEFAULT \
  --warehouse-id c222bab9769cec3a --space-id 01f1f2b80a001450a27e83fded02f5cc
```

Genie スペースを手動で作成・更新する場合の REST API（スクリプトはこれを SDK 経由で呼んでいます）:

- 作成: `POST /api/2.0/genie/spaces`（本文: `warehouse_id`、`title`、`serialized_space` = `finsage_space.json` の中身を文字列化したもの）
- 更新: `PATCH /api/2.0/genie/spaces/{space_id}`（本文: `serialized_space`、`warehouse_id`）

### 5.3 アプリのデプロイ（コンテスト環境）

アプリのソースは **ワークスペースの Git フォルダ**（GitHub `gulaag/FinSage` の `dev` ブランチと同期）です。Git フォルダ内のファイルをワークスペースのインポート API で上書きしないでください。

1. GitHub に変更を push し、ワークスペースの Git フォルダで Pull します。
2. デプロイ:

```bash
databricks apps deploy finsage \
  --source-code-path /Workspace/Users/digvijay@arsaga.jp/FinSage/app --profile DEFAULT
```

3. ウォームアップと疎通確認（`/api/info` と、日本語の質問2問をブラウザと同じ経路で実行）:

```bash
.venv/bin/python databricks/setup/smoke_app.py --profile DEFAULT
```

`ALL PASS` と表示されれば準備完了です。デモの直前にも実行して、ウェアハウス・Genie・Lakebase を起こしておきます。

### 5.4 別のワークスペースにゼロから構築する

`<p>` はそのワークスペースの CLI プロファイル、`<wh>` はサーバーレス SQL ウェアハウスの ID です。

1. **Git フォルダを作成**（ワークスペース UI の「Git フォルダを作成」でも可）

   ```bash
   databricks repos create https://github.com/gulaag/FinSage gitHub \
     --path /Workspace/Users/<you>/FinSage --profile <p>
   ```

   その後 UI でブランチを `dev` に切り替えます。

2. **メダリオン層の構築**: Git フォルダで `databricks/notebooks/` の `01 → 02 → 03 → 04 → 04b → 05` を順に実行します（4章の注意点を参照。`USER_AGENT` の変更を忘れずに）。カタログ名は `main` 前提です（SQL ファイルは `main.finsage_*` を直接参照しています）。

3. **Genie 層のセットアップ（1回目）**: まだアプリが無いため、権限とアプリリソースのステップは自動的にスキップされます。

   ```bash
   .venv/bin/python databricks/setup/setup_genie_layer.py --profile <p> --warehouse-id <wh> --skip lakebase
   ```

   出力の `space <id> created` から Genie スペースの ID を控えます。

4. **バンドルのデプロイ（`repro` ターゲット）**: ジョブ、Lakebase プロジェクト、アプリ（sql-warehouse と genie-space のリソース付き）を作成します。ジョブの 08/10 タスクには、作成されたアプリのサービスプリンシパルが自動で渡されます。

   ```bash
   export DATABRICKS_BUNDLE_ENGINE=direct
   databricks bundle plan   -t repro --profile <p> --var warehouse_id=<wh> --var genie_space_id=<space id> --var data_owner=<you@example.com>
   databricks bundle deploy -t repro --profile <p> --var warehouse_id=<wh> --var genie_space_id=<space id> --var data_owner=<you@example.com>
   ```

   > `repro` をコンテスト環境にデプロイしないでください（ジョブが二重に作成されます）。

5. **Genie 層のセットアップ（2回目）**: Lakebase の DB・ロール・スキーマ・権限、アプリへの `postgres` リソース付与、UC 権限、検証を行います。

   ```bash
   .venv/bin/python databricks/setup/setup_genie_layer.py --profile <p> --warehouse-id <wh> \
     --only lakebase app_resources grants verify
   ```

6. **行フィルタの対象外ユーザー**: 制限銘柄デモで「コンプライアンス担当」として全件を見るユーザーは、`--data-owner`（既定は実行者）と、アカウントグループ `finsage-compliance` のメンバーです。テーブルを書き込むユーザー（ジョブの実行ユーザー）は必ず対象外にしてください（6.3 参照）。

7. **アプリのコードをデプロイ**: バンドルがアップロードしたコードからデプロイします（Git フォルダからデプロイする場合は 5.3 の `apps deploy` を使用）。

   ```bash
   databricks bundle run finsage -t repro --profile <p>
   .venv/bin/python databricks/setup/smoke_app.py --profile <p>
   ```

8. **ジョブの動作確認**: `databricks bundle run finsage_genie_refresh -t repro --profile <p> --var ...`（既定実行）が成功し、チェックがすべて `ok` になることを確認します。

---

## 6. デモの進め方

アプリを開き（コンテスト環境: https://finsage-3785316167003753.aws.databricksapps.com ）、画面の例ボタンまたは入力欄から質問します。所要時間は1問あたり10〜30秒程度です。

### 6.1 日本語のデモ質問（5問）

| # | 質問 | 見せどころ |
|---|---|---|
| 1 | Appleの2024年度の売上高は？ | メトリックビューから1行。「3,910.3億ドル（$391.0B）」の形式、`[AAPL \| FY2024 \| metrics]` の引用、提出書類（Filed in）チップから EDGAR 原本へ |
| 2 | MicrosoftとAlphabetの2023年度の営業利益率を比較して | 比率の定義（営業利益 ÷ 売上高）を明示し、同じ指標定義で2社を比較 |
| 3 | NVIDIAの2024年度10-Kに書かれているサプライチェーンリスクは？ | search_filings が Risk Factors の段落を返す。回答中の英文引用をクリック → 書類ビューアで該当段落と引用文がハイライトされ、EDGAR リンクで原本へ |
| 4 | Teslaの2023年度の粗利益率が下がった理由は？ | Genie が「数値（メトリックビュー）」と「理由（10-K の MD&A）」の2ステップを自動で組み合わせる |
| 5 | 2024年度に売上高に対する研究開発費の比率が高いテクノロジー企業は？ | セクター横断のランキング。比率はメトリックビュー内で SUM(分子)/SUM(分母) として定義済み |

範囲外の質問（例: 「IBMの2023年度の売上高は？」）では、対象外であることを説明して数値を作りません。

### 6.2 アクション: 判定を Lakebase に保存

1. 回答の下にある **「確認済み」**（引用元の開示資料と照合し、正しいことを確認）または **「要フォロー」**（追加の確認や調査が必要）を押します。
2. 任意でメモを入力し「メモを保存」。保存先は Lakebase の `analyst.reviews`、すべての保存履歴は `analyst.review_events` に残ります。
3. 左メニューの **「レビュー一覧」** で、判定・銘柄・年度・根拠（段落・原本リンク）を一覧できます。要フォロー件数がバッジに表示されます。

### 6.3 アクセス制御: コンプライアンスの制限銘柄リスト（Unity Catalog 行フィルタ）

証券会社では、案件のアドバイザリー中などに特定銘柄のリサーチを制限します。FinSage では制限銘柄リスト（`main.finsage_gold.research_restricted_list`）に1行追加するだけで、Genie・アプリ・SQL のすべての経路からその銘柄の財務指標と段落検索結果が消えます。アプリのコードは一切変更しません。

1. アプリで「スターバックスの2024年度の売上高は？」と質問 → 引用付きで回答されます。
2. コンプライアンス担当（行フィルタの対象外ユーザー）が SQL エディタで実行:

   ```sql
   INSERT INTO main.finsage_gold.research_restricted_list
   VALUES ('SBUX', '案件アドバイザリー中', current_date(), NULL, current_user(), current_timestamp());
   ```

3. アプリで同じ質問 → Genie は SBUX の数値を見つけられず、値を作らずに回答を控えます。ステップを開くと結果が0行であることが分かります。
4. 同じクエリをコンプライアンス担当が SQL エディタで実行すると、数値は表示されます（同じテーブル、同じ SQL で、見える範囲だけが違う）。
5. 元に戻す:

   ```sql
   DELETE FROM main.finsage_gold.research_restricted_list WHERE ticker = 'SBUX';
   ```

   アプリは再び回答します。

補足: 書類台帳（提出日・EDGAR リンク）は公開情報のため制限していません。リストの変更者はテーブル履歴（`DESCRIBE HISTORY`）に残ります。

---

## 7. 精度の検証方法

精度は2種類の仕組みで、誰でも再実行できる形で記録しています。

### 7.1 Genie ベンチマーク（スペース内蔵、20問）

- 定義: `databricks/genie/benchmarks.py`（英語16問＋日本語4問。正解はロック済みの評価セット `src/evaluation/ground_truth_v2.json` 由来）。`build_space.py` がスペース定義に含めます。
- 正解 SQL 自体の検証（20問すべてを SQL ウェアハウスで実行し、正解値と照合）:

  ```bash
  .venv/bin/python -W ignore databricks/genie/benchmarks.py --validate
  ```

- ベンチマークの実行（Genie の eval-runs API、Beta。Chat モードの回答を正解 SQL の結果と比較）:

  ```bash
  .venv/bin/python -W ignore databricks/genie/run_benchmarks.py                 # 新しい実行を開始して結果を表示
  .venv/bin/python -W ignore databricks/genie/run_benchmarks.py --run-id 01f1f2d40fcc1571a26e6c403aa3dfca   # 既存の実行を表示
  ```

- 結果: **19/20 GOOD**（実行 `01f1f2d40fcc1571a26e6c403aa3dfca`）。残る1問（Mastercard の売上成長率）は値は正しいものの、Genie が1行ではなく2年分の行を返すため BAD 判定です。Agent モードのベンチマーク（LLM 判定）はスペースの「ベンチマーク」タブから実行します。

### 7.2 アプリと同じ経路での精度評価（60問）

- `databricks/genie/eval_genie.py` が、アプリと同じ `genie_backend.stream_answer` で Agent モードに質問し、回答を採点して `main.finsage_gold.genie_eval_results` に1問1行で MERGE します（DDL: `databricks/sql/genie/11_genie_eval_results.sql`）。
- 質問: 年次指標・四半期指標・比較・比率・提出日・定性（10-K/10-Q 本文）・範囲外の拒否、および各カテゴリの日本語版6問。
- 採点: 正解値の許容誤差、比率の一致、拒否理由の妥当性、使用したアセット（ルーティング）、失敗ステップの有無、引用タグ、段落の系譜（chunk_id → SEC 書類）、引用文が返された段落に逐語的に含まれるか、定性回答の LLM 判定。

```bash
.venv/bin/python -W ignore databricks/genie/eval_genie.py                 # 60問を実行して保存（数分〜十数分）
.venv/bin/python -W ignore databricks/genie/eval_genie.py --compare genie-eval-run2 genie-eval-run3   # 実行間の安定性
```

```sql
SELECT run_id, min(run_ts) AS run_ts, count(*) AS questions,
       count_if(answer_correct) AS correct, count_if(overall_pass) AS overall_pass
FROM main.finsage_gold.genie_eval_results
GROUP BY run_id ORDER BY run_ts;
```

- 結果: 最新の genie-eval-run5 で **60問中57問正解**（既知のデータ不備3問を除くと 57問中57問）。run2〜run5 の4回はいずれも 56〜57問正解です。同一設定の run2 と run3 の正誤の一致は 60/60、日本語の金額表記（億ドル）を SQL で生成するよう修正した前後の run4 と run5 では 59/60 でした。

---

## 8. 既知の制約

| 項目 | 内容 |
|---|---|
| Genie から `vector_search()` が使えない | Genie が実行するクエリから Vector Search を呼ぶと `REMOTE_FUNCTION_HTTP_FAILED_ERROR 403 PERMISSION_DENIED` になります（直接実行では成功、SELECT 権限を付けても同じ）。そのため Genie 用の `search_filings` は、保存済みの埋め込みで指定範囲内の段落を正確に順位付けする方式です。Vector Search 版は `search_filings_vs`（Genie 以外から利用）として残しています |
| 負債系の指標 | `total_debt` / `debt_to_equity` は銘柄によって欠損・不正確（銀行・自動車会社など）。デモでは使わず、Genie の指示でも注意書きを付けるよう指定しています |
| AMZN の四半期純利益 | FY2024 の全四半期で `net_income` が NULL |
| 売上高の XBRL コンセプト選択 | GM（全年度で -8〜-11%）、MA（FY2020〜2021 で +54〜58%、そのため FY2022 の前年比が -25.5%）、PFE（FY2023 で -13%）は、`Revenues` より `RevenueFromContractWithCustomer` が優先される上流の不具合で SEC の値とずれます |
| MCD の 10-K 本文 | MCD の 10-K 7件は章抽出ができておらず、10-K の段落検索の対象外です（10-Q と財務指標は利用可） |
| Unity Gateway | 未使用です。`ai_query` はシステム提供のモデルサービスしか使えず、Genie を MCP サービスとして登録するにはコネクション作成権限が必要なため、意味のある役割を持たせられませんでした |
| 制限銘柄リスト | 対象外ユーザー以外が書き込むと、MERGE が見えない行を重複挿入します（書き込みは必ず対象外ユーザーで）。このワークスペースでは `account users` がカタログに MODIFY を持つため、誰でもリストを編集できます（履歴は残ります）。書類ビューアの段落取得（`filing_section_chunks`）は行フィルタの対象外です |
| Lakebase の UC 連携 | Lakebase をカタログとして登録するにはメタストアの CREATE CATALOG が必要で、Lakebase CDF はワークスペース管理者のプレビュー設定が必要なため、未実施です |
| ベンチマーク API | eval-runs API は Beta で Chat モードのみ。Agent モードは UI から実行します |
| Genie の一時エラー | まれに「An internal error occurred」が返ります（60問中2問、再質問で成功）。評価ハーネスは自動で再試行します |
| メダリオンの全件再構築 | `full_refresh=true` は、未処理の XBRL スナップショットと新しい提出書類（FY2026）を取り込むため、回答やベンチマークの値が変わる可能性があります。実行後はベンチマークと評価を再実行してください |

---

## 9. トラブルシューティング

| 症状 | 原因と対処 |
|---|---|
| アプリのステップが `TABLE_OR_VIEW_NOT_FOUND` / `PERMISSION_DENIED`（自分で SQL を実行すると成功する） | `CREATE OR REPLACE VIEW / FUNCTION`（02・04・05・10）でアプリの GRANT が消えています。`grant_app_sp.py` を実行してください。`genie_refresh_checks.sql` の `genie_object_grants` チェックでも検出できます |
| 日本語の列コメントが消えた | 02 を実行した後に 09 を実行していません。`setup_genie_layer.py --only sql` で順序どおり再適用されます |
| `databricks apps update` / `apps create` が `postgres` リソースを受け付けない | CLI v0.291 はこのリソース型を知りません。`attach_app_resources.py`（Apps API の `POST /api/2.0/apps/{name}/update`、`update_mask=resources`）を使用してください |
| `bundle deploy` が `openpgp: key expired` で失敗 | Terraform エンジンの問題です。`export DATABRICKS_BUNDLE_ENGINE=direct` を設定してください |
| `Required engine "direct" does not match present state files` | 同じバンドル名・ターゲットに Terraform 形式の古い状態があります。`databricks bundle deployment migrate` で移行するか、別の `root_path` を使ってください |
| `bundle deploy` でジョブやアプリが二重にできそう | 既存リソースを先に `databricks bundle deployment bind <key> <id>` で紐付け、`bundle plan` で `to add` が 0 であることを確認してから `deploy` します |
| 最初の質問が遅い・タイムアウトする | SQL ウェアハウスの自動停止からの起動と Genie の初回呼び出しに時間がかかります。デモ前に `smoke_app.py` でウォームアップしてください |
| 最初の判定保存に数秒かかる | Lakebase は5分間アイドルでゼロまでスケールします。最初の接続で起動を待ち、切断された接続は1回だけ自動で再接続します |
| Genie が「見つからない」と答える | 対象外の銘柄・年度か、制限銘柄リストに載っている可能性があります。`SELECT * FROM main.finsage_gold.research_restricted_list` を確認してください |
| 「An internal error occurred」 | Genie 側の一時エラーです。もう一度質問してください |

---

## 10. 本書のコマンドの検証状況

2026-12-08 にコンテスト環境で確認しました。

| 手順 | 状態 |
|---|---|
| 2.2 `databricks --version`、`databricks current-user me`、`pip install -r databricks/setup/requirements.txt` | 実行済み |
| 5.1 `bundle validate` / `plan` / `deploy`（dev）、`bundle run finsage_genie_refresh` | 実行済み。既存ジョブを bind して deploy（追加0・削除0）、既定実行は成功（97秒）、件数・チェックサムは実行前と同一 |
| 5.1 `bundle deployment bind`（ジョブ `147002942803192`、Lakebase `projects/finsage-reviews`） | 実行済み（1回限りの作業。再実行不要） |
| 5.2 `setup_genie_layer.py`（全ステップ） | 実行済み。件数不変（企業30、書類821、段落・埋め込み・検索表 各46,645、メトリックビュー 180/573）、Genie スペースは差分なしで未更新、アプリのリソースは差分なし、権限・チェックすべて ok |
| 5.2 `grant_app_sp.py`、`attach_app_resources.py`、`--only verify` | 実行済み（差分なし） |
| 5.3 `smoke_app.py` | 実行済み（ALL PASS） |
| 5.3 `databricks apps deploy` | 未実行（稼働中アプリの再デプロイになるため。同じコマンドで現在のデプロイが作成済み） |
| 5.4 `repos create`、`bundle deploy -t repro`、`bundle run finsage -t repro`、Genie スペースの新規作成、Lakebase プロジェクトの新規作成 | 新しいリソースを作るため未実行。`bundle validate -t repro` と `bundle plan -t repro`（作成予定: アプリ・ジョブ・Lakebase プロジェクト、ジョブはアプリのサービスプリンシパルを参照）で構成を確認済み。スペース作成・プロジェクト作成のコードは既存リソースに対しては「存在確認→スキップ」の経路を実行済み |
| 6.3 制限銘柄の INSERT / DELETE | 稼働中のデモに影響するため本書の作成時には未実行。同じ手順で、アプリ（サービスプリンシパル）は SBUX の数値を返さず、データ所有者は $36.18B を得ること、DELETE 後に回答が戻ることを確認済み |
| 7.1 `benchmarks.py --validate`、`run_benchmarks.py --run-id ...` | 実行済み（読み取りのみ）。新しいベンチマーク実行の開始は未実行 |
| 7.2 `eval_genie.py --compare`、集計 SQL | 実行済み（読み取りのみ）。60問のフル実行は未実行（評価テーブルに既存の実行結果あり） |
