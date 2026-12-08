-- Post-refresh invariants for the Genie layer, run as the last SQL step of finsage-genie-refresh.
-- Each statement returns 'ok' or fails the task through raise_error, so a refresh that leaves the
-- layer inconsistent stops the job before the Vector Search sync publishes it.

-- 30 covered issuers, each with a CIK.
SELECT IF(n = 30 AND no_cik = 0, 'ok',
          raise_error(format_string('company_directory: %d rows, %d without CIK (expected 30, 0)', n, no_cik))) AS company_directory
FROM (SELECT count(*) AS n, count_if(cik IS NULL OR cik = '') AS no_cik FROM main.finsage_gold.company_directory);

-- Every chunked filing resolves in filing_registry with its fiscal period taken from XBRL.
SELECT IF(unregistered = 0 AND no_xbrl = 0, 'ok',
          raise_error(format_string('filing_registry: %d chunked filings unregistered, %d without XBRL period', unregistered, no_xbrl))) AS filing_registry
FROM (
  SELECT count_if(r.filing_id IS NULL) AS unregistered,
         count_if(r.filing_id IS NOT NULL AND NOT r.fiscal_period_from_xbrl) AS no_xbrl
  FROM (SELECT DISTINCT filing_id FROM main.finsage_gold.filing_section_chunks) c
  LEFT JOIN main.finsage_gold.filing_registry r ON r.filing_id = c.filing_id
);

-- Every chunk has a current embedding (search_filings ranks only embedded chunks).
SELECT IF(missing = 0 AND stale = 0, 'ok',
          raise_error(format_string('filing_chunk_embeddings: %d chunks missing, %d stale', missing, stale))) AS filing_chunk_embeddings
FROM (
  SELECT count_if(e.chunk_id IS NULL) AS missing,
         count_if(e.chunk_id IS NOT NULL AND e.content_hash IS DISTINCT FROM c.content_hash) AS stale
  FROM main.finsage_gold.filing_section_chunks c
  LEFT JOIN main.finsage_gold.filing_chunk_embeddings e ON e.chunk_id = c.chunk_id
);

-- The hybrid index source mirrors the chunk table exactly: no missing, stale or orphaned chunks.
SELECT IF(missing = 0 AND stale = 0 AND orphaned = 0, 'ok',
          raise_error(format_string('filing_chunks_search: %d missing, %d stale, %d orphaned', missing, stale, orphaned))) AS filing_chunks_search
FROM (
  SELECT count_if(s.chunk_id IS NULL) AS missing,
         count_if(c.chunk_id IS NOT NULL AND s.chunk_id IS NOT NULL AND s.content_hash IS DISTINCT FROM c.content_hash) AS stale,
         count_if(c.chunk_id IS NULL) AS orphaned
  FROM main.finsage_gold.filing_section_chunks c
  FULL OUTER JOIN main.finsage_gold.filing_chunks_search s ON s.chunk_id = c.chunk_id
);

-- Recreating a view or function drops its explicit grants: the objects Genie reads must still carry
-- them after the rebuild (08_app_grants.sql re-applies them).
SELECT IF(ungranted_views = 0 AND ungranted_functions = 0, 'ok',
          raise_error(format_string('%d view(s) and %d function(s) lost their explicit grants (re-run 08_app_grants.sql)',
                                    ungranted_views, ungranted_functions))) AS genie_object_grants
FROM (
  SELECT
    (SELECT 3 - count(DISTINCT table_name)
     FROM main.information_schema.table_privileges
     WHERE table_catalog = 'main' AND table_schema = 'finsage_gold'
       AND table_name IN ('company_metrics_mv', 'company_metrics_quarterly_mv', 'filing_registry')
       AND privilege_type = 'SELECT' AND inherited_from = 'NONE') AS ungranted_views,
    (SELECT 1 - count(DISTINCT routine_name)
     FROM main.information_schema.routine_privileges
     WHERE routine_catalog = 'main' AND routine_schema = 'finsage_gold'
       AND routine_name = 'search_filings'
       AND privilege_type = 'EXECUTE' AND inherited_from = 'NONE') AS ungranted_functions
);

-- The metric views return one row per base-table row (no fan-out from their joins).
SELECT IF(mv_rows = base_rows AND qmv_rows = qbase_rows, 'ok',
          raise_error(format_string('metric views: annual %d vs base %d, quarterly %d vs base %d', mv_rows, base_rows, qmv_rows, qbase_rows))) AS metric_views
FROM (
  SELECT
    (SELECT count(*) FROM (SELECT ticker, fiscal_year, MEASURE(revenue) FROM main.finsage_gold.company_metrics_mv GROUP BY ALL)) AS mv_rows,
    (SELECT count(*) FROM main.finsage_gold.company_metrics) AS base_rows,
    (SELECT count(*) FROM (SELECT ticker, fiscal_year, fiscal_quarter, MEASURE(revenue) FROM main.finsage_gold.company_metrics_quarterly_mv GROUP BY ALL)) AS qmv_rows,
    (SELECT count(*) FROM main.finsage_gold.company_metrics_quarterly) AS qbase_rows
);
