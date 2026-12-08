-- Trusted asset for Genie: semantic search over 10-K / 10-Q narrative sections, returning the
-- exact source paragraph and its lineage (filing, fiscal period, section, SEC EDGAR link).
-- Ranking: cosine similarity between the question and chunk embeddings (databricks-bge-large-en,
-- the same model as the Vector Search indexes), computed exactly inside the requested scope.
-- Generic openers ("you should carefully consider...", "there have been no material changes...")
-- are down-ranked, not removed, because they often continue into substantive text. Flattened
-- financial tables (letter ratio below 0.6, ~5% of chunks) are down-ranked in proportion.
-- Near-identical paragraphs (e.g. the same risk factor repeated across filings) are collapsed
-- to the most relevant, most recent occurrence.
--
-- Why not vector_search() here: queries Genie runs on a user's behalf cannot call the Vector
-- Search service in this workspace (REMOTE_FUNCTION_HTTP_FAILED_ERROR 403 PERMISSION_DENIED on
-- the index, for every index, even with a direct SELECT grant), while the same SQL succeeds when
-- run directly. search_filings_vs (07_search_filings_vs.sql) is the Vector Search variant for
-- callers outside Genie.

CREATE OR REPLACE FUNCTION main.finsage_gold.search_filings(
  question       STRING COMMENT 'What to look for, in English, e.g. "supply chain concentration risk" or "reasons gross margin declined". / 検索内容（英語）。日本語の質問は英語に翻訳して渡す。',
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
COMMENT 'Finds the exact paragraphs in SEC 10-K/10-Q filings (Business, Risk Factors, MD&A, Risk Factors Updates) that answer a qualitative question: risks, strategy, reasons for a change, management commentary. Use it for any "why", "what risks", "how does the company describe" question and quote the returned paragraph with its ticker, fiscal year, filing type and section. Not for numbers: use the metric views for financial figures. The question argument must be an English search phrase, also for questions asked in Japanese. / SEC提出書類（10-K・10-Q）の事業概要・リスク要因・MD&A（経営者による財政状態・経営成績の検討と分析）から、定性的な質問（リスク、戦略、変動要因、経営陣のコメント）に答える原文の段落を検索する。「なぜ」「どんなリスク」「どう説明しているか」といった質問に使い、返された段落をティッカー・会計年度・書類種別・セクション付きで引用する。数値には使わず、財務数値は指標ビューから取得する。日本語の質問でもquestion引数は英語の検索フレーズにすること。'
RETURN
  WITH q AS (
    SELECT CAST(ai_query('databricks-bge-large-en', search_filings.question) AS ARRAY<FLOAT>) AS v
  ),
  scoped AS (
    SELECT
      c.chunk_id, c.filing_id, c.chunk_index, c.section_name, c.chunk_text,
      r.ticker, r.company_name, r.fiscal_year, r.fiscal_quarter, r.filing_type,
      r.period_end_date, r.filing_date, r.sec_url,
      aggregate(zip_with(e.embedding, q.v, (a, b) -> a * b), 0D, (acc, x) -> acc + x) AS relevance,
      lower(regexp_replace(left(c.chunk_text, 400), '[^A-Za-z]+', ' ')) AS head_norm,
      length(regexp_replace(c.chunk_text, '[^A-Za-z]', '')) / greatest(length(c.chunk_text), 1) AS letter_ratio
    FROM main.finsage_gold.filing_section_chunks c
    JOIN main.finsage_gold.filing_chunk_embeddings e ON e.chunk_id = c.chunk_id
    JOIN main.finsage_gold.filing_registry r ON r.filing_id = c.filing_id
    CROSS JOIN q
    WHERE (search_filings.ticker IS NULL         OR c.ticker = upper(trim(search_filings.ticker)))
      AND (search_filings.ticker IS NULL         OR e.ticker = upper(trim(search_filings.ticker)))
      AND (search_filings.fiscal_year IS NULL    OR r.fiscal_year = search_filings.fiscal_year)
      AND (search_filings.filing_type IS NULL    OR r.filing_type = upper(trim(search_filings.filing_type)))
      AND (search_filings.fiscal_quarter IS NULL OR r.fiscal_quarter = search_filings.fiscal_quarter)
      AND (search_filings.section_name IS NULL   OR lower(c.section_name) = lower(trim(search_filings.section_name)))
  ),
  adjusted AS (
    SELECT *,
      relevance - CASE WHEN head_norm RLIKE '^ ?(the following discussion and analysis|our operations and financial results are subject to various risks|you should carefully consider|the following risk factors should be considered|there have been no material changes|other than the risk factors|forward looking statements|this discussion should be read|should be read in conjunction|should be read together|item a risk factors)'
                       THEN 0.08 ELSE 0 END
                - 0.25 * greatest(0D, 0.6D - letter_ratio) AS adj_relevance,
      left(regexp_replace(head_norm, ' ', ''), 160) AS dedup_key
    FROM scoped
  ),
  deduped AS (
    SELECT *, row_number() OVER (PARTITION BY dedup_key ORDER BY adj_relevance DESC, fiscal_year DESC, filing_date DESC) AS dup_rank
    FROM adjusted
  ),
  ranked AS (
    SELECT *, row_number() OVER (ORDER BY adj_relevance DESC, fiscal_year DESC, chunk_id) AS rnk
    FROM deduped
    WHERE dup_rank = 1
  )
  SELECT
    CAST(rnk AS INT), ticker, company_name, fiscal_year, fiscal_quarter, filing_type, section_name,
    period_end_date, filing_date, chunk_text, round(relevance, 4), chunk_id, filing_id, chunk_index, sec_url,
    'exact'
  FROM ranked
  WHERE rnk <= least(greatest(coalesce(search_filings.k, 5), 1), 20)
  ORDER BY rnk;
