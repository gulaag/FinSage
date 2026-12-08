-- Research restricted list (制限銘柄リスト) enforced with Unity Catalog row filters.
-- A securities firm's compliance desk bars research analysts from issuers on its restricted
-- list (for example while the firm advises on a transaction). Rows of a restricted ticker are
-- filtered out of the metric base tables (and therefore the metric views) and out of the filing
-- embeddings that search_filings ranks, for every principal except compliance and the pipeline
-- owner. Genie, the Databricks App, SQL and notebooks all enforce the same rule. The policy is
-- data: compliance adds or removes a ticker with INSERT / DELETE and it applies to the next query.
--
-- Exempt principals: members of the account group finsage-compliance, and the data owner, which
-- also runs the finsage-genie-refresh job. Every writer of a filtered table MUST be exempt:
-- MERGE only sees the rows its principal may read, so a filtered writer would insert duplicates
-- of restricted rows.
-- Filing metadata (filing_registry, company_directory) stays visible: dates and EDGAR links of
-- public filings are not restricted information.
--
-- Parameters: :data_owner = the user that owns and writes the FinSage tables (job run_as),
-- :app_sp = the app's service_principal_client_id. Neither a function body nor a GRANT principal
-- accepts a parameter marker, hence EXECUTE IMMEDIATE.
-- Idempotent.

CREATE TABLE IF NOT EXISTS main.finsage_gold.research_restricted_list (
  ticker            STRING    NOT NULL COMMENT 'Restricted stock ticker, e.g. SBUX.',
  reason            STRING             COMMENT 'Why the issuer is restricted (internal compliance note).',
  restricted_from   DATE      NOT NULL COMMENT 'First day the restriction applies.',
  restricted_until  DATE               COMMENT 'Last day the restriction applies. NULL = until removed.',
  added_by          STRING             COMMENT 'Principal who added the entry.',
  added_at          TIMESTAMP          COMMENT 'When the entry was added.'
)
COMMENT 'Compliance restricted list. Research analysts cannot see FinSage metrics or filing passages for tickers listed here while the restriction is active (enforced by the row filter main.finsage_gold.research_restricted_filter). / コンプライアンス部門の制限銘柄リスト。有効期間中、リサーチアナリストは該当銘柄の財務指標と開示書類の段落を参照できない（行フィルタで強制）。';

EXECUTE IMMEDIATE
'CREATE OR REPLACE FUNCTION main.finsage_gold.research_restricted_filter(row_ticker STRING)
RETURNS BOOLEAN
COMMENT "Row filter: TRUE when the current principal may see rows of row_ticker. Compliance (account group finsage-compliance) and the data owner see everything, everyone else loses tickers that are on main.finsage_gold.research_restricted_list today."
RETURN
  is_account_group_member("finsage-compliance")
  OR current_user() = "' || :data_owner || '"
  OR NOT EXISTS (
    SELECT 1
    FROM main.finsage_gold.research_restricted_list r
    WHERE r.ticker = row_ticker
      AND r.restricted_from <= current_date()
      AND (r.restricted_until IS NULL OR r.restricted_until >= current_date())
  )';

-- Re-creating the function dropped its grant: until this runs, the app cannot read filtered tables.
EXECUTE IMMEDIATE 'GRANT EXECUTE ON FUNCTION main.finsage_gold.research_restricted_filter TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.research_restricted_list TO `' || :app_sp || '`';

ALTER TABLE main.finsage_gold.company_metrics
  SET ROW FILTER main.finsage_gold.research_restricted_filter ON (ticker);

ALTER TABLE main.finsage_gold.company_metrics_quarterly
  SET ROW FILTER main.finsage_gold.research_restricted_filter ON (ticker);

ALTER TABLE main.finsage_gold.filing_chunk_embeddings
  SET ROW FILTER main.finsage_gold.research_restricted_filter ON (ticker);
