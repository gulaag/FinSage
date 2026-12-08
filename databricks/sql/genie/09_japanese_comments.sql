-- Bilingual (English / Japanese) Unity Catalog descriptions for the tables and views the Genie
-- space reads. Genie uses these descriptions to interpret questions, so Japanese analysts can ask
-- in Japanese (company names in katakana, Japanese financial terms) and get the same SQL.
-- Idempotent. Run after 01 and 02: CREATE OR REPLACE VIEW in 02 resets the view's comments.
-- The metric views (05) and search_filings (04) carry their bilingual text in their own DDL.

COMMENT ON TABLE main.finsage_gold.company_directory IS
'Covered issuers (30 US-listed companies). One row per ticker with display name, sector and SEC CIK. Japanese company names map to tickers as listed on company_name. / 対象企業（米国上場30社）の一覧。ティッカーごとに企業名・セクター・SEC CIKを保持。日本語の社名とティッカーの対応はcompany_name列の説明を参照。';

COMMENT ON COLUMN main.finsage_gold.company_directory.ticker IS
'Stock ticker, the join key for every other FinSage table. / ティッカーシンボル。他のすべてのテーブルとの結合キー。';

COMMENT ON COLUMN main.finsage_gold.company_directory.company_name IS
'Company display name in English. Japanese names: AAPL=アップル, ABBV=アッヴィ, AMZN=アマゾン, BAC=バンク・オブ・アメリカ, CRM=セールスフォース, DDOG=データドッグ, F=フォード, GM=ゼネラル・モーターズ, GOOGL=アルファベット/グーグル, GS=ゴールドマン・サックス, JNJ=ジョンソン・エンド・ジョンソン, JPM=JPモルガン・チェース, KO=コカ・コーラ, LCID=ルーシッド, MA=マスターカード, MCD=マクドナルド, MRK=メルク, MSFT=マイクロソフト, NET=クラウドフレア, NKE=ナイキ, NVDA=エヌビディア, PFE=ファイザー, PLTR=パランティア, RIVN=リビアン, SBUX=スターバックス, SNOW=スノーフレイク, TSLA=テスラ, UNH=ユナイテッドヘルス, V=ビザ, WMT=ウォルマート. / 企業名（英語表記）。日本語の社名は上記の対応表でティッカーに変換する。';

COMMENT ON COLUMN main.finsage_gold.company_directory.sector IS
'Sector (values in English): Technology, Financials, Healthcare, Automotive, Consumer Discretionary, Consumer Staples, Communication Services. / セクター（値は英語）: Technology=テクノロジー, Financials=金融, Healthcare=ヘルスケア, Automotive=自動車, Consumer Discretionary=一般消費財, Consumer Staples=生活必需品, Communication Services=コミュニケーション・サービス。';

COMMENT ON COLUMN main.finsage_gold.company_directory.cik IS
'SEC Central Index Key, zero-padded to 10 digits. / SECの企業識別番号（CIK、10桁ゼロ埋め）。';

COMMENT ON COLUMN main.finsage_gold.company_directory.updated_at IS
'When this row was last written. / この行の最終更新日時。';

COMMENT ON TABLE main.finsage_gold.filing_registry IS
'Registry of ingested SEC 10-K/10-Q filings with the fiscal period they cover (from XBRL) and a link to the filing index on SEC EDGAR. / 取り込み済みのSEC提出書類（10-K年次報告書・10-Q四半期報告書）の一覧。対象会計期間（XBRL基準）とSEC EDGARの書類ページへのリンクを保持。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.filing_id IS
'FinSage filing identifier (TICKER-FORM-YEAR-ACCESSION). The year in it is the calendar year filed, not the fiscal year. / FinSage内部の書類ID。含まれる年は提出年であり会計年度ではない。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.ticker IS
'Stock ticker. / ティッカーシンボル。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.company_name IS
'Company display name in English. / 企業名（英語表記）。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.sector IS
'Sector (values in English). / セクター（値は英語）。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.cik IS
'SEC Central Index Key. / SECの企業識別番号（CIK）。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.filing_type IS
'10-K (annual report) or 10-Q (quarterly report). / 書類種別: 10-K（年次報告書）または10-Q（四半期報告書）。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.fiscal_year IS
'Fiscal year the filing covers (XBRL, same convention as the metric views). / 書類が対象とする会計年度（XBRL基準、指標ビューと同じ定義）。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.fiscal_quarter IS
'Fiscal quarter 1-3 for a 10-Q, NULL for a 10-K. / 10-Qの会計四半期（1〜3）。10-KはNULL。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.filing_date IS
'Date the filing was submitted to the SEC. / SECへの提出日。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.period_end_date IS
'Last day of the fiscal period the filing covers. / 対象会計期間の末日。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.accession_number IS
'SEC accession number, the unique id of the filing on EDGAR. / SECの受付番号（EDGAR上の書類固有ID）。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.filing_year IS
'Calendar year the filing was submitted (legacy label, not the fiscal year). / 提出された暦年（旧ラベル。会計年度ではない）。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.fiscal_period_from_xbrl IS
'True when fiscal_year and fiscal_quarter come from the filing XBRL facts. / fiscal_yearとfiscal_quarterが書類のXBRLから取得された場合にtrue。';

COMMENT ON COLUMN main.finsage_gold.filing_registry.sec_url IS
'Link to the filing index page on SEC EDGAR. / SEC EDGARの書類インデックスページへのリンク。';
