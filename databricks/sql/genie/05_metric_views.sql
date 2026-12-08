-- KPI layer for Genie. Every ratio is defined once here as SUM(numerator) / SUM(denominator),
-- so it stays correct at any grain (company-year, sector, multi-year). Percentages are on a
-- 0-100 scale. YoY growth compares against the same company's prior fiscal year (annual) or
-- the same fiscal quarter one year earlier (quarterly), joined in the source query.

CREATE OR REPLACE VIEW main.finsage_gold.company_metrics_mv
WITH METRICS
LANGUAGE YAML
COMMENT 'Annual financial KPIs (10-K, XBRL) for 30 US-listed companies, FY2020 onward. Use for any annual financial figure or ratio.'
AS $$
version: 1.1
comment: "Annual financial KPIs from 10-K XBRL facts. One source row per company and fiscal year."
source: |
  SELECT m.*, d.sector, d.company_name AS display_name,
         p.revenue AS prior_year_revenue, p.net_income AS prior_year_net_income
  FROM main.finsage_gold.company_metrics m
  JOIN main.finsage_gold.company_directory d ON d.ticker = m.ticker
  LEFT JOIN main.finsage_gold.company_metrics p
    ON p.ticker = m.ticker AND p.fiscal_year = m.fiscal_year - 1
dimensions:
  - name: ticker
    expr: ticker
    comment: "Stock ticker, e.g. AAPL, MSFT, NVDA."
  - name: company_name
    expr: display_name
    comment: "Company display name."
  - name: sector
    expr: sector
    comment: "Sector: Technology, Financials, Healthcare, Automotive, Consumer Discretionary, Consumer Staples, Communication Services."
  - name: fiscal_year
    expr: CAST(fiscal_year AS INT)
    comment: "Fiscal year as reported in the 10-K (companies with non-calendar fiscal years, e.g. AAPL, MSFT, NVDA, WMT, use their own fiscal calendar)."
measures:
  - name: revenue
    expr: SUM(revenue)
    comment: "Total revenue, USD."
  - name: net_income
    expr: SUM(net_income)
    comment: "Net income attributable to the company, USD."
  - name: gross_profit
    expr: SUM(gross_profit)
    comment: "Gross profit, USD. NULL for banks and others that do not report it."
  - name: operating_income
    expr: SUM(operating_income)
    comment: "Operating income, USD."
  - name: operating_cash_flow
    expr: SUM(operating_cash_flow)
    comment: "Net cash provided by operating activities, USD."
  - name: total_assets
    expr: SUM(total_assets)
    comment: "Total assets at fiscal year end, USD."
  - name: total_liabilities
    expr: SUM(total_liabilities)
    comment: "Total liabilities at fiscal year end, USD."
  - name: total_equity
    expr: SUM(total_equity)
    comment: "Total stockholders' equity at fiscal year end, USD."
  - name: total_debt
    expr: SUM(total_debt)
    comment: "Total debt at fiscal year end, USD. Incomplete coverage: missing or partial for several companies (notably banks and automakers)."
  - name: rd_expense
    expr: SUM(rd_expense)
    comment: "Research and development expense, USD."
  - name: gross_margin_pct
    expr: SUM(gross_profit) / NULLIF(SUM(revenue), 0) * 100
    comment: "Gross margin % = gross profit / revenue x 100."
  - name: operating_margin_pct
    expr: SUM(operating_income) / NULLIF(SUM(revenue), 0) * 100
    comment: "Operating margin % = operating income / revenue x 100."
  - name: net_margin_pct
    expr: SUM(net_income) / NULLIF(SUM(revenue), 0) * 100
    comment: "Net margin % = net income / revenue x 100."
  - name: rd_intensity_pct
    expr: SUM(rd_expense) / NULLIF(SUM(revenue), 0) * 100
    comment: "R&D intensity % = R&D expense / revenue x 100."
  - name: debt_to_equity
    expr: SUM(total_debt) / NULLIF(SUM(total_equity), 0)
    comment: "Debt-to-equity ratio = total debt / total equity (a ratio, not a percent). Negative when equity is negative. Inherits the incomplete coverage of total_debt."
  - name: revenue_yoy_growth_pct
    expr: (SUM(revenue) - SUM(prior_year_revenue)) / NULLIF(SUM(prior_year_revenue), 0) * 100
    comment: "Revenue growth % vs the prior fiscal year = (revenue - prior-year revenue) / prior-year revenue x 100."
  - name: net_income_yoy_growth_pct
    expr: (SUM(net_income) - SUM(prior_year_net_income)) / NULLIF(ABS(SUM(prior_year_net_income)), 0) * 100
    comment: "Net income growth % vs the prior fiscal year, relative to the absolute prior-year value."
$$;

CREATE OR REPLACE VIEW main.finsage_gold.company_metrics_quarterly_mv
WITH METRICS
LANGUAGE YAML
COMMENT 'Quarterly financial KPIs (10-Q, XBRL) for fiscal Q1-Q3 of 30 US-listed companies. Q4 is not reported separately (derive as annual minus Q1-Q3).'
AS $$
version: 1.1
comment: "Quarterly financial KPIs from 10-Q XBRL facts (fiscal Q1, Q2, Q3 as discrete three-month values)."
source: |
  SELECT m.*, d.sector, d.company_name AS display_name,
         p.revenue AS prior_year_revenue
  FROM main.finsage_gold.company_metrics_quarterly m
  JOIN main.finsage_gold.company_directory d ON d.ticker = m.ticker
  LEFT JOIN main.finsage_gold.company_metrics_quarterly p
    ON p.ticker = m.ticker AND p.fiscal_quarter = m.fiscal_quarter AND p.fiscal_year = m.fiscal_year - 1
dimensions:
  - name: ticker
    expr: ticker
    comment: "Stock ticker, e.g. AAPL, MSFT, NVDA."
  - name: company_name
    expr: display_name
    comment: "Company display name."
  - name: sector
    expr: sector
    comment: "Sector of the company."
  - name: fiscal_year
    expr: CAST(fiscal_year AS INT)
    comment: "Fiscal year the quarter belongs to (company fiscal calendar)."
  - name: fiscal_quarter
    expr: CAST(fiscal_quarter AS INT)
    comment: "Fiscal quarter: 1, 2 or 3."
  - name: period_end_date
    expr: period_end_date
    comment: "Calendar date the fiscal quarter ended."
measures:
  - name: revenue
    expr: SUM(revenue)
    comment: "Quarterly revenue (three months), USD."
  - name: net_income
    expr: SUM(net_income)
    comment: "Quarterly net income (three months), USD."
  - name: gross_profit
    expr: SUM(gross_profit)
    comment: "Quarterly gross profit, USD."
  - name: operating_income
    expr: SUM(operating_income)
    comment: "Quarterly operating income, USD."
  - name: operating_cash_flow
    expr: SUM(operating_cash_flow)
    comment: "Operating cash flow, USD."
  - name: total_assets
    expr: SUM(total_assets)
    comment: "Total assets at quarter end, USD."
  - name: total_liabilities
    expr: SUM(total_liabilities)
    comment: "Total liabilities at quarter end, USD."
  - name: total_equity
    expr: SUM(total_equity)
    comment: "Total stockholders' equity at quarter end, USD."
  - name: total_debt
    expr: SUM(total_debt)
    comment: "Total debt at quarter end, USD."
  - name: rd_expense
    expr: SUM(rd_expense)
    comment: "Quarterly R&D expense, USD."
  - name: gross_margin_pct
    expr: SUM(gross_profit) / NULLIF(SUM(revenue), 0) * 100
    comment: "Gross margin % = gross profit / revenue x 100."
  - name: operating_margin_pct
    expr: SUM(operating_income) / NULLIF(SUM(revenue), 0) * 100
    comment: "Operating margin % = operating income / revenue x 100."
  - name: net_margin_pct
    expr: SUM(net_income) / NULLIF(SUM(revenue), 0) * 100
    comment: "Net margin % = net income / revenue x 100."
  - name: debt_to_equity
    expr: SUM(total_debt) / NULLIF(SUM(total_equity), 0)
    comment: "Debt-to-equity ratio = total debt / total equity."
  - name: revenue_yoy_growth_pct
    expr: (SUM(revenue) - SUM(prior_year_revenue)) / NULLIF(SUM(prior_year_revenue), 0) * 100
    comment: "Revenue growth % vs the same fiscal quarter one year earlier."
$$;
