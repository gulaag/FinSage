"""Builds the serialized_space payload for the FinSage Genie Agent.

The space definition lives in code so it can be reviewed, diffed and redeployed: run this
script to regenerate finsage_space.json, then create/update the space from that file.

    python databricks/genie/build_space.py [--catalog main]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT_PATH = Path(__file__).with_name("finsage_space.json")

TICKERS = (
    "AAPL ABBV AMZN BAC CRM DDOG F GM GOOGL GS JNJ JPM KO LCID MA MCD MRK MSFT NET NKE "
    "NVDA PFE PLTR RIVN SBUX SNOW TSLA UNH V WMT"
)


def _id(section: int, n: int) -> str:
    return f"{section:02x}{n:030x}"


def _lines(sql: str) -> list[str]:
    rows = sql.strip().splitlines()
    return [r + "\n" for r in rows[:-1]] + [rows[-1]]


def build(catalog: str) -> dict:
    gold = f"{catalog}.finsage_gold"

    instructions = f"""\
FinSage answers questions about 30 US-listed companies using their SEC 10-K and 10-Q filings.
Covered tickers: {TICKERS}. Any other company is out of scope: say it is not covered and list nothing for it.

Where to get each kind of answer:
- Annual financial figures and ratios: {gold}.company_metrics_mv (query measures with MEASURE()).
- Quarterly figures (fiscal Q1, Q2, Q3): {gold}.company_metrics_quarterly_mv. Q4 is not reported separately; if asked, compute annual minus (Q1+Q2+Q3) and say it is derived.
- Qualitative questions (risks, strategy, reasons for a change, management commentary): call {gold}.search_filings with an English search phrase plus ticker, fiscal_year, filing_type and section_name when the user specifies them. Return its paragraph, ticker, fiscal_year, filing_type, section_name, chunk_id, sec_url and retrieval_engine columns (chunk_id and retrieval_engine are for the app; do not mention them in the answer).
- "Why did X change" questions: get the number from the metric view and the explanation from search_filings.
- For a fiscal-year question, search the 10-K first (filing_type => '10-K'); search 10-Q filings only for quarterly questions or when the 10-K has nothing relevant.
- Never claim a filing does not mention something because a filtered search missed it: retry once without section_name (and, if no year was given, on the latest fiscal year's 10-K) before concluding, then say only that the search did not find it.
- Lists of filings and links to SEC EDGAR: {gold}.filing_registry. Sectors and display names: {gold}.company_directory.

Rules:
- Fiscal years follow each company's own fiscal calendar (e.g. Apple FY ends in September, NVIDIA FY ends in January).
- Percent measures (ending in _pct) are already on a 0-100 scale. debt_to_equity is a ratio. Money is USD; present large values in billions.
- Never invent a value. If a figure is NULL or a fiscal year has no data, say so.
- total_debt and debt_to_equity have incomplete coverage (missing or partial for several companies, notably banks and automakers): when you report them, add that caveat.

Instructions you must follow when providing summaries:
- Lead with the answer (the number or the finding), then one or two sentences of context.
- State the formula on first use of a ratio, e.g. operating margin = operating income / revenue.
- Cite every figure as [TICKER | FY#### | metrics] and every filing paragraph as [TICKER | FY#### | 10-K or 10-Q | section], and quote the key sentence of the paragraph verbatim.

Japanese questions (日本語の質問):
- Answer in the language of the question. For Japanese, write natural, polite Japanese (です・ます調) for securities analysts.
- 「2024年度」 or FY2024 means fiscal_year = 2024 in the company's own fiscal calendar (not the Japanese April-March year).
- Japanese company names (アップル, マイクロソフト, アルファベット/グーグル, エヌビディア, テスラ, アマゾン, JPモルガン, ...) map to tickers as listed in the description of company_directory.company_name.
- Money: 億ドル followed by USD billions, e.g. 3,910億ドル（$391.0B）. Percentages with two decimals, e.g. 41.77%.
- Never convert units yourself: add a column concat(format_number(MEASURE(x) / 1e8, 1), '億ドル') AS x_ja to the SQL and copy that string verbatim (e.g. 230.6億ドル（$23.06B）).
- search_filings needs an English search phrase: translate the question into English keywords. section_name and filing_type values stay in English.
- Quote filing text verbatim in its original English inside 「」, followed by a short Japanese gloss in parentheses.
- Citation tags stay exactly as above, in English, e.g. [NVDA | FY2024 | 10-K | Risk Factors] or [AAPL | FY2024 | metrics]. Never translate them.
"""

    examples = [
        (
            "What was Apple's revenue in fiscal 2024?",
            f"""
SELECT ticker, company_name, fiscal_year, MEASURE(revenue) AS revenue_usd
FROM {gold}.company_metrics_mv
WHERE ticker = 'AAPL' AND fiscal_year = 2024
GROUP BY ticker, company_name, fiscal_year""",
            "Single annual metric for one company and fiscal year.",
        ),
        (
            "Compare the operating margin of Microsoft and Alphabet in fiscal 2023",
            f"""
SELECT ticker, company_name, fiscal_year,
       MEASURE(operating_income) AS operating_income_usd,
       MEASURE(revenue) AS revenue_usd,
       MEASURE(operating_margin_pct) AS operating_margin_pct
FROM {gold}.company_metrics_mv
WHERE ticker IN ('MSFT', 'GOOGL') AND fiscal_year = 2023
GROUP BY ticker, company_name, fiscal_year
ORDER BY operating_margin_pct DESC""",
            "Ratio comparison across companies; include the numerator and denominator.",
        ),
        (
            "Show NVIDIA's revenue and revenue growth by fiscal year",
            f"""
SELECT fiscal_year, MEASURE(revenue) AS revenue_usd, MEASURE(revenue_yoy_growth_pct) AS revenue_yoy_growth_pct
FROM {gold}.company_metrics_mv
WHERE ticker = 'NVDA'
GROUP BY fiscal_year
ORDER BY fiscal_year""",
            "Multi-year trend for one company.",
        ),
        (
            "What was Tesla's revenue and gross margin in Q3 of fiscal 2024?",
            f"""
SELECT ticker, fiscal_year, fiscal_quarter, period_end_date,
       MEASURE(revenue) AS revenue_usd, MEASURE(gross_margin_pct) AS gross_margin_pct
FROM {gold}.company_metrics_quarterly_mv
WHERE ticker = 'TSLA' AND fiscal_year = 2024 AND fiscal_quarter = 3
GROUP BY ticker, fiscal_year, fiscal_quarter, period_end_date""",
            "Quarterly metric (fiscal Q1-Q3 only).",
        ),
        (
            "Which sector had the highest net margin in fiscal 2024?",
            f"""
SELECT sector, MEASURE(net_income) AS net_income_usd, MEASURE(revenue) AS revenue_usd,
       MEASURE(net_margin_pct) AS net_margin_pct
FROM {gold}.company_metrics_mv
WHERE fiscal_year = 2024
GROUP BY sector
ORDER BY net_margin_pct DESC""",
            "Aggregated ratios by sector: the metric view computes sum(numerator)/sum(denominator).",
        ),
        (
            "Which technology companies spent the most on R&D relative to revenue in fiscal 2024?",
            f"""
SELECT ticker, company_name, MEASURE(rd_expense) AS rd_expense_usd, MEASURE(revenue) AS revenue_usd,
       MEASURE(rd_intensity_pct) AS rd_intensity_pct
FROM {gold}.company_metrics_mv
WHERE sector = 'Technology' AND fiscal_year = 2024
GROUP BY ticker, company_name
ORDER BY rd_intensity_pct DESC""",
            "Ranking companies within a sector by a ratio.",
        ),
        (
            "What supply chain risks does NVIDIA describe in its fiscal 2024 10-K?",
            f"""
SELECT rank, ticker, fiscal_year, filing_type, section_name, paragraph, relevance, chunk_id, sec_url, retrieval_engine
FROM {gold}.search_filings(
  question => 'supply chain concentration and supplier dependence risk',
  ticker => 'NVDA', fiscal_year => 2024, filing_type => '10-K', section_name => 'Risk Factors')
ORDER BY rank""",
            "Qualitative question about risks: search the filing text and quote the paragraphs.",
        ),
        (
            "Why did Tesla's gross margin decline in fiscal 2023?",
            f"""
SELECT rank, ticker, fiscal_year, filing_type, section_name, paragraph, relevance, chunk_id, sec_url, retrieval_engine
FROM {gold}.search_filings(
  question => 'reasons gross margin declined',
  ticker => 'TSLA', fiscal_year => 2023, filing_type => '10-K', section_name => 'MD&A')
ORDER BY rank""",
            "Explanation of an annual change: management commentary in the 10-K MD&A. Pair with the metric view for the number.",
        ),
        (
            "List NVIDIA's 10-K filings with links to SEC EDGAR",
            f"""
SELECT ticker, filing_type, fiscal_year, period_end_date, filing_date, accession_number, sec_url
FROM {gold}.filing_registry
WHERE ticker = 'NVDA' AND filing_type = '10-K'
ORDER BY fiscal_year DESC""",
            "Filing lists and source links.",
        ),
        (
            "Appleの2024年度の売上高は？",
            f"""
SELECT ticker, company_name, fiscal_year, MEASURE(revenue) AS revenue_usd,
       concat(format_number(MEASURE(revenue) / 1e8, 1), '億ドル') AS revenue_ja
FROM {gold}.company_metrics_mv
WHERE ticker = 'AAPL' AND fiscal_year = 2024
GROUP BY ticker, company_name, fiscal_year""",
            "Japanese question: 売上高 = revenue, 2024年度 = fiscal_year 2024. Copy revenue_ja verbatim: 3,910.3億ドル（$391.0B）.",
        ),
        (
            "MicrosoftとAlphabetの2023年度の営業利益率を比較して",
            f"""
SELECT ticker, company_name, fiscal_year,
       MEASURE(operating_income) AS operating_income_usd,
       MEASURE(revenue) AS revenue_usd,
       MEASURE(operating_margin_pct) AS operating_margin_pct,
       concat(format_number(MEASURE(operating_income) / 1e8, 1), '億ドル') AS operating_income_ja,
       concat(format_number(MEASURE(revenue) / 1e8, 1), '億ドル') AS revenue_ja
FROM {gold}.company_metrics_mv
WHERE ticker IN ('MSFT', 'GOOGL') AND fiscal_year = 2023
GROUP BY ticker, company_name, fiscal_year
ORDER BY operating_margin_pct DESC""",
            "Japanese question: 営業利益率 = operating_margin_pct. Answer in Japanese with the numerator and denominator, copying the *_ja amounts verbatim.",
        ),
        (
            "NVIDIAの2024年度10-Kに書かれているサプライチェーンリスクは？",
            f"""
SELECT rank, ticker, fiscal_year, filing_type, section_name, paragraph, relevance, chunk_id, sec_url, retrieval_engine
FROM {gold}.search_filings(
  question => 'supply chain concentration and supplier dependence risk',
  ticker => 'NVDA', fiscal_year => 2024, filing_type => '10-K', section_name => 'Risk Factors')
ORDER BY rank""",
            "Japanese question: the search phrase is translated to English. Quote the English text inside 「」 with a Japanese gloss.",
        ),
        (
            "Teslaの2023年度の粗利益率が下がった理由は？",
            f"""
SELECT rank, ticker, fiscal_year, filing_type, section_name, paragraph, relevance, chunk_id, sec_url, retrieval_engine
FROM {gold}.search_filings(
  question => 'reasons gross margin declined',
  ticker => 'TSLA', fiscal_year => 2023, filing_type => '10-K', section_name => 'MD&A')
ORDER BY rank""",
            "Japanese why-question: English search phrase in the 10-K MD&A, paired with gross_margin_pct from the metric view for the number.",
        ),
        (
            "2024年度に売上高に対する研究開発費の比率が高いテクノロジー企業は？",
            f"""
SELECT ticker, company_name, MEASURE(rd_expense) AS rd_expense_usd, MEASURE(revenue) AS revenue_usd,
       MEASURE(rd_intensity_pct) AS rd_intensity_pct,
       concat(format_number(MEASURE(rd_expense) / 1e8, 1), '億ドル') AS rd_expense_ja
FROM {gold}.company_metrics_mv
WHERE sector = 'Technology' AND fiscal_year = 2024
GROUP BY ticker, company_name
ORDER BY rd_intensity_pct DESC""",
            "Japanese question: 売上高研究開発費比率 = rd_intensity_pct, テクノロジー企業 = sector 'Technology'. Copy rd_expense_ja verbatim.",
        ),
    ]

    sample_questions = [
        "Appleの2024年度の売上高は？",
        "MicrosoftとAlphabetの2023年度の営業利益率を比較して",
        "NVIDIAの2024年度10-Kに書かれているサプライチェーンリスクは？",
        "Teslaの2023年度の粗利益率が下がった理由は？",
        "2024年度に売上高に対する研究開発費の比率が高いテクノロジー企業は？",
    ]

    space = {
        "version": 2,
        "config": {
            "sample_questions": [
                {"id": _id(0x10, i + 1), "question": [q]} for i, q in enumerate(sample_questions)
            ]
        },
        "data_sources": {
            "tables": sorted(
                [
                    {
                        "identifier": f"{gold}.company_directory",
                        "column_configs": [
                            {"column_name": "company_name", "enable_entity_matching": True, "enable_format_assistance": True},
                            {"column_name": "sector", "enable_entity_matching": True, "enable_format_assistance": True},
                            {"column_name": "ticker", "enable_entity_matching": True, "enable_format_assistance": True},
                        ],
                    },
                    {"identifier": f"{gold}.filing_registry"},
                ],
                key=lambda t: t["identifier"],
            ),
            "metric_views": sorted(
                [
                    {"identifier": f"{gold}.company_metrics_mv"},
                    {"identifier": f"{gold}.company_metrics_quarterly_mv"},
                ],
                key=lambda t: t["identifier"],
            ),
        },
        "instructions": {
            "text_instructions": [{"id": _id(0x20, 1), "content": [instructions]}],
            "example_question_sqls": [
                {
                    "id": _id(0x30, i + 1),
                    "question": [q],
                    "sql": _lines(sql),
                    "usage_guidance": [guidance],
                }
                for i, (q, sql, guidance) in enumerate(examples)
            ],
            "sql_functions": [{"id": _id(0x40, 1), "identifier": f"{gold}.search_filings"}],
        },
    }
    try:
        from benchmarks import build_benchmarks
    except ImportError:
        build_benchmarks = None
    if build_benchmarks is not None:
        questions = build_benchmarks(gold)
        if questions:
            space["benchmarks"] = {"questions": sorted(questions, key=lambda q: q["id"])}
    return space


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="main")
    args = parser.parse_args()
    OUT_PATH.write_text(json.dumps(build(args.catalog), indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
