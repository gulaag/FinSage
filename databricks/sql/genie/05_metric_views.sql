-- KPI layer for Genie. Every ratio is defined once here as SUM(numerator) / SUM(denominator),
-- so it stays correct at any grain (company-year, sector, multi-year). Percentages are on a
-- 0-100 scale. YoY growth compares against the same company's prior fiscal year (annual) or
-- the same fiscal quarter one year earlier (quarterly), joined in the source query.
-- Comments are bilingual (English / Japanese) and synonyms carry the Japanese financial terms
-- analysts use, so Genie maps questions in either language to the same measures.

CREATE OR REPLACE VIEW main.finsage_gold.company_metrics_mv
WITH METRICS
LANGUAGE YAML
COMMENT 'Annual financial KPIs (10-K, XBRL) for 30 US-listed companies, FY2020 onward. Use for any annual financial figure or ratio. / 米国上場30社の年次財務指標（10-K、XBRL）。FY2020以降。年度ベースの財務数値・比率はすべてここから取得する。'
AS $$
version: 1.1
comment: "Annual financial KPIs (10-K, XBRL) for 30 US-listed companies, FY2020 onward. Use for any annual financial figure or ratio. / 米国上場30社の年次財務指標（10-K、XBRL）。FY2020以降。年度ベースの財務数値・比率はすべてここから取得する。"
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
    display_name: "Ticker"
    synonyms: ["ティッカー", "銘柄コード", "symbol"]
    comment: "Stock ticker, e.g. AAPL, MSFT, NVDA. / ティッカーシンボル（例: AAPL, MSFT, NVDA）。"
  - name: company_name
    expr: display_name
    display_name: "Company"
    synonyms: ["企業名", "会社名", "社名", "company"]
    comment: "Company display name (English, e.g. Apple Inc.). / 企業名（英語表記。例: Apple Inc.）。"
  - name: sector
    expr: sector
    display_name: "Sector"
    synonyms: ["セクター", "業種", "業界", "industry"]
    comment: "Sector: Technology, Financials, Healthcare, Automotive, Consumer Discretionary, Consumer Staples, Communication Services. / セクター（値は英語）: Technology=テクノロジー, Financials=金融, Healthcare=ヘルスケア, Automotive=自動車, Consumer Discretionary=一般消費財, Consumer Staples=生活必需品, Communication Services=コミュニケーション・サービス。"
  - name: fiscal_year
    expr: CAST(fiscal_year AS INT)
    display_name: "Fiscal year"
    synonyms: ["会計年度", "年度", "決算年度", "FY"]
    comment: "Fiscal year as reported in the 10-K (companies with non-calendar fiscal years, e.g. AAPL, MSFT, NVDA, WMT, use their own fiscal calendar). / 10-Kに記載された会計年度（各社の決算期に従う。例: Appleは9月期、NVIDIAは1月期）。「2024年度」はfiscal_year = 2024。"
measures:
  - name: revenue
    expr: SUM(revenue)
    display_name: "Revenue"
    synonyms: ["売上高", "売上", "売上収益", "営業収益", "sales"]
    comment: "Total revenue, USD. / 売上高（米ドル）。"
  - name: net_income
    expr: SUM(net_income)
    display_name: "Net income"
    synonyms: ["純利益", "当期純利益", "最終利益", "profit", "earnings"]
    comment: "Net income attributable to the company, USD. / 当期純利益（親会社株主帰属、米ドル）。"
  - name: gross_profit
    expr: SUM(gross_profit)
    display_name: "Gross profit"
    synonyms: ["売上総利益", "粗利益", "粗利"]
    comment: "Gross profit, USD. NULL for banks and others that do not report it. / 売上総利益（粗利益、米ドル）。銀行など開示しない企業はNULL。"
  - name: operating_income
    expr: SUM(operating_income)
    display_name: "Operating income"
    synonyms: ["営業利益", "operating profit"]
    comment: "Operating income, USD. / 営業利益（米ドル）。"
  - name: operating_cash_flow
    expr: SUM(operating_cash_flow)
    display_name: "Operating cash flow"
    synonyms: ["営業キャッシュフロー", "営業CF", "営業活動によるキャッシュフロー", "OCF"]
    comment: "Net cash provided by operating activities, USD. / 営業活動によるキャッシュフロー（米ドル）。"
  - name: total_assets
    expr: SUM(total_assets)
    display_name: "Total assets"
    synonyms: ["総資産", "資産合計"]
    comment: "Total assets at fiscal year end, USD. / 総資産（期末、米ドル）。"
  - name: total_liabilities
    expr: SUM(total_liabilities)
    display_name: "Total liabilities"
    synonyms: ["総負債", "負債合計"]
    comment: "Total liabilities at fiscal year end, USD. / 総負債（期末、米ドル）。"
  - name: total_equity
    expr: SUM(total_equity)
    display_name: "Total equity"
    synonyms: ["株主資本", "自己資本", "純資産", "shareholders equity"]
    comment: "Total stockholders' equity at fiscal year end, USD. / 株主資本合計（期末、米ドル）。"
  - name: total_debt
    expr: SUM(total_debt)
    display_name: "Total debt"
    synonyms: ["有利子負債", "借入金", "debt"]
    comment: "Total debt at fiscal year end, USD. Incomplete coverage: missing or partial for several companies (notably banks and automakers). / 有利子負債（期末、米ドル）。銀行・自動車メーカーなど複数社で欠損または不完全。"
  - name: rd_expense
    expr: SUM(rd_expense)
    display_name: "R&D expense"
    synonyms: ["研究開発費", "R&D費", "R&D"]
    comment: "Research and development expense, USD. / 研究開発費（米ドル）。"
  - name: gross_margin_pct
    expr: SUM(gross_profit) / NULLIF(SUM(revenue), 0) * 100
    display_name: "Gross margin %"
    synonyms: ["粗利益率", "売上総利益率", "粗利率", "gross margin"]
    comment: "Gross margin % = gross profit / revenue x 100. / 粗利益率（%）= 売上総利益 ÷ 売上高 × 100。"
  - name: operating_margin_pct
    expr: SUM(operating_income) / NULLIF(SUM(revenue), 0) * 100
    display_name: "Operating margin %"
    synonyms: ["営業利益率", "売上高営業利益率", "operating margin"]
    comment: "Operating margin % = operating income / revenue x 100. / 営業利益率（%）= 営業利益 ÷ 売上高 × 100。"
  - name: net_margin_pct
    expr: SUM(net_income) / NULLIF(SUM(revenue), 0) * 100
    display_name: "Net margin %"
    synonyms: ["純利益率", "売上高純利益率", "net margin"]
    comment: "Net margin % = net income / revenue x 100. / 純利益率（%）= 純利益 ÷ 売上高 × 100。"
  - name: rd_intensity_pct
    expr: SUM(rd_expense) / NULLIF(SUM(revenue), 0) * 100
    display_name: "R&D intensity %"
    synonyms: ["売上高研究開発費比率", "研究開発費比率", "R&D比率", "R&D intensity"]
    comment: "R&D intensity % = R&D expense / revenue x 100. / 売上高研究開発費比率（%）= 研究開発費 ÷ 売上高 × 100。"
  - name: debt_to_equity
    expr: SUM(total_debt) / NULLIF(SUM(total_equity), 0)
    display_name: "Debt to equity"
    synonyms: ["D/Eレシオ", "負債資本倍率", "debt-to-equity"]
    comment: "Debt-to-equity ratio = total debt / total equity (a ratio, not a percent). Negative when equity is negative. Inherits the incomplete coverage of total_debt. / D/Eレシオ（倍）= 有利子負債 ÷ 株主資本。債務超過ならマイナス。total_debtと同じく欠損あり。"
  - name: revenue_yoy_growth_pct
    expr: (SUM(revenue) - SUM(prior_year_revenue)) / NULLIF(SUM(prior_year_revenue), 0) * 100
    display_name: "Revenue YoY growth %"
    synonyms: ["前年比成長率", "売上高成長率", "増収率", "売上高前年比", "YoY growth"]
    comment: "Revenue growth % vs the prior fiscal year = (revenue - prior-year revenue) / prior-year revenue x 100. / 売上高の前年比成長率（%）=（当年度売上高 − 前年度売上高）÷ 前年度売上高 × 100。"
  - name: net_income_yoy_growth_pct
    expr: (SUM(net_income) - SUM(prior_year_net_income)) / NULLIF(ABS(SUM(prior_year_net_income)), 0) * 100
    display_name: "Net income YoY growth %"
    synonyms: ["純利益成長率", "増益率", "純利益前年比"]
    comment: "Net income growth % vs the prior fiscal year, relative to the absolute prior-year value. / 純利益の前年比成長率（%）。前年度純利益の絶対値に対する変化率。"
$$;

CREATE OR REPLACE VIEW main.finsage_gold.company_metrics_quarterly_mv
WITH METRICS
LANGUAGE YAML
COMMENT 'Quarterly financial KPIs (10-Q, XBRL) for fiscal Q1-Q3 of 30 US-listed companies. Q4 is not reported separately (derive as annual minus Q1-Q3). / 米国上場30社の四半期財務指標（10-Q、XBRL、第1〜第3四半期）。第4四半期は単独で保持しない（年次 − 第1〜第3四半期合計で算出）。'
AS $$
version: 1.1
comment: "Quarterly financial KPIs (10-Q, XBRL) for fiscal Q1-Q3 of 30 US-listed companies. Q4 is not reported separately (derive as annual minus Q1-Q3). / 米国上場30社の四半期財務指標（10-Q、XBRL、第1〜第3四半期）。第4四半期は単独で保持しない（年次 − 第1〜第3四半期合計で算出）。"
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
    display_name: "Ticker"
    synonyms: ["ティッカー", "銘柄コード", "symbol"]
    comment: "Stock ticker, e.g. AAPL, MSFT, NVDA. / ティッカーシンボル（例: AAPL, MSFT, NVDA）。"
  - name: company_name
    expr: display_name
    display_name: "Company"
    synonyms: ["企業名", "会社名", "社名", "company"]
    comment: "Company display name (English, e.g. Apple Inc.). / 企業名（英語表記。例: Apple Inc.）。"
  - name: sector
    expr: sector
    display_name: "Sector"
    synonyms: ["セクター", "業種", "業界", "industry"]
    comment: "Sector of the company (values in English, e.g. Technology). / セクター（値は英語。例: Technology=テクノロジー）。"
  - name: fiscal_year
    expr: CAST(fiscal_year AS INT)
    display_name: "Fiscal year"
    synonyms: ["会計年度", "年度", "決算年度", "FY"]
    comment: "Fiscal year the quarter belongs to (company fiscal calendar). / 四半期が属する会計年度（各社の決算期に従う）。"
  - name: fiscal_quarter
    expr: CAST(fiscal_quarter AS INT)
    display_name: "Fiscal quarter"
    synonyms: ["四半期", "第何四半期", "クォーター", "Q"]
    comment: "Fiscal quarter: 1, 2 or 3. / 会計四半期: 1, 2, 3（第1〜第3四半期）。"
  - name: period_end_date
    expr: period_end_date
    display_name: "Period end date"
    synonyms: ["四半期末日", "期末日", "決算日"]
    comment: "Calendar date the fiscal quarter ended. / 四半期の末日（暦日）。"
measures:
  - name: revenue
    expr: SUM(revenue)
    display_name: "Revenue"
    synonyms: ["売上高", "売上", "売上収益", "営業収益", "sales"]
    comment: "Quarterly revenue (three months), USD. / 四半期売上高（3か月、米ドル）。"
  - name: net_income
    expr: SUM(net_income)
    display_name: "Net income"
    synonyms: ["純利益", "当期純利益", "最終利益", "profit", "earnings"]
    comment: "Quarterly net income (three months), USD. / 四半期純利益（3か月、米ドル）。"
  - name: gross_profit
    expr: SUM(gross_profit)
    display_name: "Gross profit"
    synonyms: ["売上総利益", "粗利益", "粗利"]
    comment: "Quarterly gross profit, USD. / 四半期売上総利益（米ドル）。"
  - name: operating_income
    expr: SUM(operating_income)
    display_name: "Operating income"
    synonyms: ["営業利益", "operating profit"]
    comment: "Quarterly operating income, USD. / 四半期営業利益（米ドル）。"
  - name: operating_cash_flow
    expr: SUM(operating_cash_flow)
    display_name: "Operating cash flow"
    synonyms: ["営業キャッシュフロー", "営業CF", "OCF"]
    comment: "Operating cash flow, USD. / 営業キャッシュフロー（米ドル）。"
  - name: total_assets
    expr: SUM(total_assets)
    display_name: "Total assets"
    synonyms: ["総資産", "資産合計"]
    comment: "Total assets at quarter end, USD. / 総資産（四半期末、米ドル）。"
  - name: total_liabilities
    expr: SUM(total_liabilities)
    display_name: "Total liabilities"
    synonyms: ["総負債", "負債合計"]
    comment: "Total liabilities at quarter end, USD. / 総負債（四半期末、米ドル）。"
  - name: total_equity
    expr: SUM(total_equity)
    display_name: "Total equity"
    synonyms: ["株主資本", "自己資本", "純資産", "shareholders equity"]
    comment: "Total stockholders' equity at quarter end, USD. / 株主資本合計（四半期末、米ドル）。"
  - name: total_debt
    expr: SUM(total_debt)
    display_name: "Total debt"
    synonyms: ["有利子負債", "借入金", "debt"]
    comment: "Total debt at quarter end, USD. / 有利子負債（四半期末、米ドル）。"
  - name: rd_expense
    expr: SUM(rd_expense)
    display_name: "R&D expense"
    synonyms: ["研究開発費", "R&D費", "R&D"]
    comment: "Quarterly R&D expense, USD. / 四半期研究開発費（米ドル）。"
  - name: gross_margin_pct
    expr: SUM(gross_profit) / NULLIF(SUM(revenue), 0) * 100
    display_name: "Gross margin %"
    synonyms: ["粗利益率", "売上総利益率", "粗利率", "gross margin"]
    comment: "Gross margin % = gross profit / revenue x 100. / 粗利益率（%）= 売上総利益 ÷ 売上高 × 100。"
  - name: operating_margin_pct
    expr: SUM(operating_income) / NULLIF(SUM(revenue), 0) * 100
    display_name: "Operating margin %"
    synonyms: ["営業利益率", "売上高営業利益率", "operating margin"]
    comment: "Operating margin % = operating income / revenue x 100. / 営業利益率（%）= 営業利益 ÷ 売上高 × 100。"
  - name: net_margin_pct
    expr: SUM(net_income) / NULLIF(SUM(revenue), 0) * 100
    display_name: "Net margin %"
    synonyms: ["純利益率", "売上高純利益率", "net margin"]
    comment: "Net margin % = net income / revenue x 100. / 純利益率（%）= 純利益 ÷ 売上高 × 100。"
  - name: debt_to_equity
    expr: SUM(total_debt) / NULLIF(SUM(total_equity), 0)
    display_name: "Debt to equity"
    synonyms: ["D/Eレシオ", "負債資本倍率", "debt-to-equity"]
    comment: "Debt-to-equity ratio = total debt / total equity. / D/Eレシオ（倍）= 有利子負債 ÷ 株主資本。"
  - name: revenue_yoy_growth_pct
    expr: (SUM(revenue) - SUM(prior_year_revenue)) / NULLIF(SUM(prior_year_revenue), 0) * 100
    display_name: "Revenue YoY growth %"
    synonyms: ["前年同期比", "前年比成長率", "売上高成長率", "増収率", "YoY growth"]
    comment: "Revenue growth % vs the same fiscal quarter one year earlier. / 売上高の前年同期比成長率（%）。前年の同じ会計四半期と比較。"
$$;
