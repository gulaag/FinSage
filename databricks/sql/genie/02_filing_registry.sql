-- One row per ingested SEC filing, keyed on filing_id.
-- fiscal_year / fiscal_quarter come from the XBRL facts attached to the accession (the same
-- convention as company_metrics). The bronze filing_id embeds the calendar year the filing was
-- submitted, which differs from the fiscal year covered for most calendar-year 10-K filers
-- (e.g. a 10-K filed Feb 2023 covers FY2022); that label is kept as filing_year.

CREATE OR REPLACE VIEW main.finsage_gold.filing_registry
COMMENT 'Registry of ingested SEC 10-K/10-Q filings with the fiscal period they cover (from XBRL) and a link to the filing index on SEC EDGAR.'
AS
WITH xbrl AS (
  SELECT
    accession,
    max(fiscal_year)                                    AS fiscal_year,
    max(fiscal_period)                                  AS fiscal_period,
    max(to_date(filing_date))                           AS filing_date,
    max(to_date(period_end))                            AS period_end_date
  FROM main.finsage_silver.financial_statements
  GROUP BY accession
)
SELECT
  b.filing_id,
  b.ticker,
  d.company_name,
  d.sector,
  d.cik,
  b.filing_type,
  coalesce(x.fiscal_year, b.fiscal_year)                AS fiscal_year,
  CASE WHEN b.filing_type = '10-Q' AND x.fiscal_period IN ('Q1', 'Q2', 'Q3')
       THEN CAST(substr(x.fiscal_period, 2, 1) AS INT) END AS fiscal_quarter,
  x.filing_date,
  x.period_end_date,
  b.accession_number,
  b.fiscal_year                                         AS filing_year,
  x.accession IS NOT NULL                               AS fiscal_period_from_xbrl,
  concat('https://www.sec.gov/Archives/edgar/data/', CAST(CAST(d.cik AS BIGINT) AS STRING), '/',
         replace(b.accession_number, '-', ''), '/', b.accession_number, '-index.htm') AS sec_url
FROM main.finsage_bronze.filings b
JOIN main.finsage_gold.company_directory d ON d.ticker = b.ticker
LEFT JOIN xbrl x ON x.accession = b.accession_number;
