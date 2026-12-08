-- Reference dimension for the 30 covered issuers: clean display name, sector, SEC CIK.
-- CIK is sourced from the SEC CompanyFacts payloads in bronze; names/sectors are public facts.

CREATE TABLE IF NOT EXISTS main.finsage_gold.company_directory (
  ticker        STRING NOT NULL,
  company_name  STRING NOT NULL,
  sector        STRING NOT NULL,
  cik           STRING NOT NULL,
  updated_at    TIMESTAMP
)
COMMENT 'Covered issuers (30 US-listed companies). One row per ticker with display name, sector and SEC CIK.';

MERGE INTO main.finsage_gold.company_directory AS t
USING (
  SELECT s.ticker, s.company_name, s.sector, c.cik, current_timestamp() AS updated_at
  FROM VALUES
    ('AAPL',  'Apple Inc.',                   'Technology'),
    ('ABBV',  'AbbVie Inc.',                  'Healthcare'),
    ('AMZN',  'Amazon.com, Inc.',             'Consumer Discretionary'),
    ('BAC',   'Bank of America Corporation',  'Financials'),
    ('CRM',   'Salesforce, Inc.',             'Technology'),
    ('DDOG',  'Datadog, Inc.',                'Technology'),
    ('F',     'Ford Motor Company',           'Automotive'),
    ('GM',    'General Motors Company',       'Automotive'),
    ('GOOGL', 'Alphabet Inc.',                'Communication Services'),
    ('GS',    'The Goldman Sachs Group, Inc.','Financials'),
    ('JNJ',   'Johnson & Johnson',            'Healthcare'),
    ('JPM',   'JPMorgan Chase & Co.',         'Financials'),
    ('KO',    'The Coca-Cola Company',        'Consumer Staples'),
    ('LCID',  'Lucid Group, Inc.',            'Automotive'),
    ('MA',    'Mastercard Incorporated',      'Financials'),
    ('MCD',   'McDonald''s Corporation',      'Consumer Discretionary'),
    ('MRK',   'Merck & Co., Inc.',            'Healthcare'),
    ('MSFT',  'Microsoft Corporation',        'Technology'),
    ('NET',   'Cloudflare, Inc.',             'Technology'),
    ('NKE',   'NIKE, Inc.',                   'Consumer Discretionary'),
    ('NVDA',  'NVIDIA Corporation',           'Technology'),
    ('PFE',   'Pfizer Inc.',                  'Healthcare'),
    ('PLTR',  'Palantir Technologies Inc.',   'Technology'),
    ('RIVN',  'Rivian Automotive, Inc.',      'Automotive'),
    ('SBUX',  'Starbucks Corporation',        'Consumer Discretionary'),
    ('SNOW',  'Snowflake Inc.',               'Technology'),
    ('TSLA',  'Tesla, Inc.',                  'Automotive'),
    ('UNH',   'UnitedHealth Group Incorporated','Healthcare'),
    ('V',     'Visa Inc.',                    'Financials'),
    ('WMT',   'Walmart Inc.',                 'Consumer Staples')
  AS s(ticker, company_name, sector)
  JOIN (SELECT ticker, max(cik) AS cik FROM main.finsage_bronze.xbrl_companyfacts_raw GROUP BY ticker) c
    ON c.ticker = s.ticker
) AS s
ON t.ticker = s.ticker
WHEN MATCHED THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *;
