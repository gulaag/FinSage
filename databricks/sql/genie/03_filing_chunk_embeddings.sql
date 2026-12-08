-- Chunk embeddings materialized with the same model as the Vector Search index
-- (databricks-bge-large-en, 1024-d, unit-normalized).
-- The SQL vector_search() function cannot pre-filter, so a question scoped to one company and
-- fiscal year depends on the right filing surviving a global top-100 cut. Storing the vectors
-- lets search_filings rank exactly within the requested scope (a few hundred chunks) instead.
-- Incremental: only new chunks or chunks whose content_hash changed are re-embedded.

CREATE TABLE IF NOT EXISTS main.finsage_gold.filing_chunk_embeddings (
  chunk_id         STRING NOT NULL,
  filing_id        STRING NOT NULL,
  ticker           STRING NOT NULL,
  content_hash     STRING,
  embedding        ARRAY<FLOAT> NOT NULL,
  embedding_model  STRING NOT NULL,
  embedded_at      TIMESTAMP NOT NULL
)
CLUSTER BY (ticker)
COMMENT 'databricks-bge-large-en embeddings of filing_section_chunks.chunk_text (1024-d, unit norm), keyed on chunk_id.';

MERGE INTO main.finsage_gold.filing_chunk_embeddings AS t
USING (
  SELECT
    c.chunk_id,
    c.filing_id,
    c.ticker,
    c.content_hash,
    CAST(ai_query('databricks-bge-large-en', c.chunk_text) AS ARRAY<FLOAT>) AS embedding,
    'databricks-bge-large-en' AS embedding_model,
    current_timestamp() AS embedded_at
  FROM main.finsage_gold.filing_section_chunks c
  LEFT JOIN main.finsage_gold.filing_chunk_embeddings e ON e.chunk_id = c.chunk_id
  WHERE e.chunk_id IS NULL OR e.content_hash IS DISTINCT FROM c.content_hash
) AS s
ON t.chunk_id = s.chunk_id
WHEN MATCHED THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *;

-- The MERGE source holds only new/changed chunks, so removals need their own statement.
DELETE FROM main.finsage_gold.filing_chunk_embeddings AS e
WHERE NOT EXISTS (
  SELECT 1 FROM main.finsage_gold.filing_section_chunks c WHERE c.chunk_id = e.chunk_id
);
