-- Source table for the hybrid Vector Search index (filing_chunks_hybrid_index).
-- vector_search() in SQL cannot pre-filter, so each chunk's embedded text starts with a header
-- naming its company, ticker, fiscal period, form and section. A hybrid (keyword + semantic)
-- query that carries the same tokens ranks the requested filing into the candidate set, and the
-- caller applies exact filters on the structured columns afterwards.
-- fiscal_year / fiscal_quarter follow XBRL (filing_registry), not the filing-year label.

CREATE TABLE IF NOT EXISTS main.finsage_gold.filing_chunks_search (
  chunk_id        STRING NOT NULL,
  filing_id       STRING NOT NULL,
  ticker          STRING NOT NULL,
  fiscal_year     INT,
  fiscal_quarter  INT,
  filing_type     STRING,
  section_name    STRING,
  chunk_index     INT,
  content_hash    STRING,
  search_text     STRING NOT NULL,
  updated_at      TIMESTAMP
)
CLUSTER BY (ticker)
COMMENT 'Filing chunks with a metadata header prepended (search_text), keyed on chunk_id. Source of the hybrid Vector Search index.'
TBLPROPERTIES (delta.enableChangeDataFeed = true);

MERGE INTO main.finsage_gold.filing_chunks_search AS t
USING (
  SELECT
    c.chunk_id,
    c.filing_id,
    r.ticker,
    r.fiscal_year,
    r.fiscal_quarter,
    r.filing_type,
    c.section_name,
    c.chunk_index,
    c.content_hash,
    concat(
      r.company_name, ' (', r.ticker, ') | FY', CAST(r.fiscal_year AS STRING),
      CASE WHEN r.fiscal_quarter IS NOT NULL THEN concat(' Q', CAST(r.fiscal_quarter AS STRING)) ELSE '' END,
      ' | ', r.filing_type, CASE WHEN r.filing_type = '10-K' THEN ' annual report' ELSE ' quarterly report' END,
      ' | ', c.section_name, '\n', c.chunk_text
    ) AS search_text,
    current_timestamp() AS updated_at
  FROM main.finsage_gold.filing_section_chunks c
  JOIN main.finsage_gold.filing_registry r ON r.filing_id = c.filing_id
) AS s
ON t.chunk_id = s.chunk_id
WHEN MATCHED AND (t.content_hash IS DISTINCT FROM s.content_hash
                  OR t.fiscal_year IS DISTINCT FROM s.fiscal_year
                  OR t.fiscal_quarter IS DISTINCT FROM s.fiscal_quarter)
  THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *
WHEN NOT MATCHED BY SOURCE THEN DELETE;
