-- Least-privilege access for the finsage Databricks App service principal.
-- The app calls Genie with its own identity, so Genie's queries run with these privileges.
--
-- Parameter :app_sp = the app's service_principal_client_id (databricks apps get finsage).
-- Run with databricks/setup/grant_app_sp.py (or setup_genie_layer.py), from the finsage-genie-refresh
-- job (sql_task parameter), or in the SQL editor (fill in the app_sp parameter box).
-- GRANT does not accept a parameter marker as the principal, hence EXECUTE IMMEDIATE.
-- CREATE OR REPLACE VIEW / FUNCTION drops explicit grants: re-run after 02, 04 and 05.

-- USE CATALOG on main is inherited from `account users` in this workspace; in a workspace where it
-- is not, a catalog owner must run: GRANT USE CATALOG ON CATALOG main TO `<app service principal>`
EXECUTE IMMEDIATE 'GRANT USE SCHEMA ON SCHEMA main.finsage_gold TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT USE SCHEMA ON SCHEMA main.finsage_silver TO `' || :app_sp || '`';

EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.company_metrics_mv TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.company_metrics_quarterly_mv TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.company_metrics TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.company_metrics_quarterly TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.company_directory TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.filing_registry TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.filing_section_chunks TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_gold.filing_chunk_embeddings TO `' || :app_sp || '`';
EXECUTE IMMEDIATE 'GRANT SELECT ON TABLE main.finsage_silver.filing_sections TO `' || :app_sp || '`';

EXECUTE IMMEDIATE 'GRANT EXECUTE ON FUNCTION main.finsage_gold.search_filings TO `' || :app_sp || '`';
