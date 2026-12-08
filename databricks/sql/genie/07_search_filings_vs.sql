-- Trusted asset for Genie: semantic search over 10-K / 10-Q narrative sections, returning the
-- exact source paragraph and its lineage (filing, fiscal period, section, SEC EDGAR link).
--
-- Retrieval:
--   1. Vector Search (filing_chunks_hybrid_index, HYBRID keyword + semantic, top 100). The
--      SQL vector_search() function has no pre-filter, so the query carries the scope tokens
--      (company, ticker, FY, quarter, form, section) that also open every indexed chunk's
--      header; exact filters are then applied on the index's structured columns.
--   2. Exact fallback, only when step 1 returns fewer than k in-scope rows: cosine similarity
--      over filing_chunk_embeddings (same model) inside the requested scope.
--   retrieval_engine on every row says which path produced it.
-- Ranking adjustments: generic openers ("you should carefully consider...", "there have been no
-- material changes...") and flattened financial tables (letter ratio < 0.6) are down-weighted,
-- not removed; near-identical paragraphs are collapsed to the best, most recent occurrence.
-- Validation (40 scoped questions, blind LLM relevance grading 0-2): mean relevance@5 0.760 vs
-- 0.715 for exact-only ranking; Vector Search produced 94% of returned rows.

CREATE OR REPLACE FUNCTION main.finsage_gold.search_filings_vs(
  question       STRING COMMENT 'What to look for, in English, e.g. "supply chain concentration risk" or "reasons gross margin declined".',
  ticker         STRING DEFAULT NULL COMMENT 'Stock ticker, e.g. NVDA. NULL searches all 30 companies.',
  fiscal_year    INT    DEFAULT NULL COMMENT 'Fiscal year covered by the filing (same convention as company_metrics), e.g. 2024. NULL = all years.',
  filing_type    STRING DEFAULT NULL COMMENT '10-K (annual report) or 10-Q (quarterly report). NULL = both.',
  fiscal_quarter INT    DEFAULT NULL COMMENT '1, 2 or 3 for a 10-Q. NULL = any.',
  section_name   STRING DEFAULT NULL COMMENT 'Business, Risk Factors, MD&A, or Risk Factors Updates (10-Q). NULL = all sections.',
  k              INT    DEFAULT 5    COMMENT 'Number of paragraphs to return (1-20).'
)
RETURNS TABLE (
  rank             INT,
  ticker           STRING,
  company_name     STRING,
  fiscal_year      INT,
  fiscal_quarter   INT,
  filing_type      STRING,
  section_name     STRING,
  period_end_date  DATE,
  filing_date      DATE,
  paragraph        STRING,
  relevance        DOUBLE,
  chunk_id         STRING,
  filing_id        STRING,
  chunk_index      INT,
  sec_url          STRING,
  retrieval_engine STRING
)
COMMENT 'Finds the exact paragraphs in SEC 10-K/10-Q filings (Business, Risk Factors, MD&A, Risk Factors Updates) that answer a qualitative question: risks, strategy, reasons for a change, management commentary. Use it for any "why", "what risks", "how does the company describe" question and quote the returned paragraph with its ticker, fiscal year, filing type and section. Not for numbers: use the metric views for financial figures.'
RETURN
  WITH vs AS (
    SELECT v.chunk_id, v.search_score
    FROM vector_search(
      index => 'main.finsage_gold.filing_chunks_hybrid_index',
      query_text => concat_ws(' ',
        CASE upper(trim(search_filings_vs.ticker))
          WHEN 'AAPL' THEN 'Apple'
          WHEN 'ABBV' THEN 'AbbVie'
          WHEN 'AMZN' THEN 'Amazon'
          WHEN 'BAC' THEN 'Bank of America'
          WHEN 'CRM' THEN 'Salesforce'
          WHEN 'DDOG' THEN 'Datadog'
          WHEN 'F' THEN 'Ford Motor'
          WHEN 'GM' THEN 'General Motors'
          WHEN 'GOOGL' THEN 'Alphabet Google'
          WHEN 'GS' THEN 'Goldman Sachs'
          WHEN 'JNJ' THEN 'Johnson & Johnson'
          WHEN 'JPM' THEN 'JPMorgan Chase'
          WHEN 'KO' THEN 'Coca-Cola'
          WHEN 'LCID' THEN 'Lucid'
          WHEN 'MA' THEN 'Mastercard'
          WHEN 'MCD' THEN 'McDonald''s'
          WHEN 'MRK' THEN 'Merck'
          WHEN 'MSFT' THEN 'Microsoft'
          WHEN 'NET' THEN 'Cloudflare'
          WHEN 'NKE' THEN 'NIKE'
          WHEN 'NVDA' THEN 'NVIDIA'
          WHEN 'PFE' THEN 'Pfizer'
          WHEN 'PLTR' THEN 'Palantir'
          WHEN 'RIVN' THEN 'Rivian'
          WHEN 'SBUX' THEN 'Starbucks'
          WHEN 'SNOW' THEN 'Snowflake'
          WHEN 'TSLA' THEN 'Tesla'
          WHEN 'UNH' THEN 'UnitedHealth'
          WHEN 'V' THEN 'Visa'
          WHEN 'WMT' THEN 'Walmart'
        END,
        upper(trim(search_filings_vs.ticker)),
        'FY' || CAST(search_filings_vs.fiscal_year AS STRING),
        'Q' || CAST(search_filings_vs.fiscal_quarter AS STRING),
        upper(trim(search_filings_vs.filing_type)),
        search_filings_vs.section_name,
        search_filings_vs.question),
      query_type => 'HYBRID',
      num_results => 100) v
    WHERE (search_filings_vs.ticker IS NULL         OR v.ticker = upper(trim(search_filings_vs.ticker)))
      AND (search_filings_vs.fiscal_year IS NULL    OR CAST(v.fiscal_year AS INT) = search_filings_vs.fiscal_year)
      AND (search_filings_vs.filing_type IS NULL    OR v.filing_type = upper(trim(search_filings_vs.filing_type)))
      AND (search_filings_vs.fiscal_quarter IS NULL OR CAST(v.fiscal_quarter AS INT) = search_filings_vs.fiscal_quarter)
      AND (search_filings_vs.section_name IS NULL   OR lower(v.section_name) = lower(trim(search_filings_vs.section_name)))
  ),
  need AS (
    SELECT least(greatest(coalesce(search_filings_vs.k, 5), 1), 20) AS k_eff, (SELECT count(*) FROM vs) AS vs_n
  ),
  q AS (
    SELECT CAST(ai_query('databricks-bge-large-en', search_filings_vs.question) AS ARRAY<FLOAT>) AS v
    FROM need WHERE vs_n < k_eff
  ),
  exact AS (
    SELECT e.chunk_id,
           aggregate(zip_with(e.embedding, q.v, (a, b) -> a * b), 0D, (acc, x) -> acc + x) AS score
    FROM main.finsage_gold.filing_chunks_search s
    JOIN main.finsage_gold.filing_chunk_embeddings e ON e.chunk_id = s.chunk_id
    CROSS JOIN q
    WHERE (search_filings_vs.ticker IS NULL         OR s.ticker = upper(trim(search_filings_vs.ticker)))
      AND (search_filings_vs.ticker IS NULL         OR e.ticker = upper(trim(search_filings_vs.ticker)))
      AND (search_filings_vs.fiscal_year IS NULL    OR s.fiscal_year = search_filings_vs.fiscal_year)
      AND (search_filings_vs.filing_type IS NULL    OR s.filing_type = upper(trim(search_filings_vs.filing_type)))
      AND (search_filings_vs.fiscal_quarter IS NULL OR s.fiscal_quarter = search_filings_vs.fiscal_quarter)
      AND (search_filings_vs.section_name IS NULL   OR lower(s.section_name) = lower(trim(search_filings_vs.section_name)))
  ),
  cand AS (
    SELECT chunk_id, search_score AS score, 'vector_search' AS engine, 0 AS engine_rank FROM vs
    UNION ALL
    SELECT x.chunk_id, x.score, 'exact_fallback', 1 FROM exact x LEFT ANTI JOIN vs ON vs.chunk_id = x.chunk_id
  ),
  scored AS (
    SELECT cand.*, c.chunk_text, c.chunk_index, c.section_name AS sec, c.filing_id,
      r.ticker AS tk, r.company_name, r.fiscal_year AS fy, r.fiscal_quarter AS fq, r.filing_type AS ft,
      r.period_end_date, r.filing_date, r.sec_url,
      lower(regexp_replace(left(c.chunk_text, 400), '[^A-Za-z]+', ' ')) AS head_norm,
      length(regexp_replace(c.chunk_text, '[^A-Za-z]', '')) / greatest(length(c.chunk_text), 1) AS letter_ratio
    FROM cand
    JOIN main.finsage_gold.filing_section_chunks c ON c.chunk_id = cand.chunk_id
    JOIN main.finsage_gold.filing_registry r ON r.filing_id = c.filing_id
  ),
  adjusted AS (
    SELECT *,
      score
        * CASE WHEN head_norm RLIKE '^ ?(the following discussion and analysis|our operations and financial results are subject to various risks|you should carefully consider|the following risk factors should be considered|there have been no material changes|other than the risk factors|forward looking statements|this discussion should be read|should be read in conjunction|should be read together|item a risk factors)'
               THEN 0.88 ELSE 1.0 END
        * (1.0 - 0.4 * greatest(0D, 0.6D - letter_ratio)) AS adj_score,
      left(regexp_replace(head_norm, ' ', ''), 160) AS dedup_key
    FROM scored
  ),
  deduped AS (
    SELECT *, row_number() OVER (PARTITION BY dedup_key ORDER BY engine_rank, adj_score DESC, fy DESC, filing_date DESC) AS dup_rank
    FROM adjusted
  ),
  ranked AS (
    SELECT *, row_number() OVER (ORDER BY engine_rank, adj_score DESC, fy DESC, chunk_id) AS rnk
    FROM deduped WHERE dup_rank = 1
  )
  SELECT CAST(rnk AS INT), tk, company_name, fy, fq, ft, sec, period_end_date, filing_date, chunk_text,
         round(score, 4), chunk_id, filing_id, chunk_index, sec_url, engine
  FROM ranked, need
  WHERE rnk <= need.k_eff
  ORDER BY rnk;
