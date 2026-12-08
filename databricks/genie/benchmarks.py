"""Benchmark questions for the FinSage Genie space.

Every benchmark is sourced from the locked evaluation set (src/evaluation/ground_truth_v2.json, values
verified against SEC EDGAR) and its gold SQL is checked against that expected value before it ships:

    python databricks/genie/benchmarks.py --validate      # runs every gold SQL on the warehouse

build_space.py imports build_benchmarks() and writes the questions into the space's `benchmarks` block.

Ground-truth questions deliberately left out (the data disagrees with SEC, so they are data-quality
findings rather than benchmarks):
  A021  JNJ FY2022 total equity: gold 74.0bn (StockholdersEquity) vs SEC 76.8bn (incl. noncontrolling interest)
  B002  AMZN FY2024 Q1 net income: NULL in company_metrics_quarterly
  C005  GM FY2024 revenue growth: gold revenue uses RevenueFromContractWithCustomer (171.6bn, automotive only)
        instead of total Revenues (187.4bn incl. GM Financial), so growth is 8.85% vs SEC 9.08%. The same
        concept choice also misstates GM revenue in every year, MA FY2020-2021 and PFE FY2023.
  C002/C003/C004/C007/C011/C012/C014  debt-to-equity: total_debt coverage is unreliable
  E002/E005/E008/E010  shares outstanding: not modelled in any Genie data source
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

GROUND_TRUTH = Path(__file__).resolve().parents[2] / "src" / "evaluation" / "ground_truth_v2.json"


def _id(n: int) -> str:
    return f"{0x50:02x}{n:030x}"


def _lines(sql: str) -> list[str]:
    rows = sql.strip().splitlines()
    return [r + "\n" for r in rows[:-1]] + [rows[-1]]


def _annual(gold: str, ticker: str, fy: int, measure: str) -> str:
    return f"""
SELECT ticker, company_name, fiscal_year, MEASURE({measure}) AS {measure}
FROM {gold}.company_metrics_mv
WHERE ticker = '{ticker}' AND fiscal_year = {fy}
GROUP BY ticker, company_name, fiscal_year"""


def _quarterly(gold: str, ticker: str, fy: int, fq: int, measure: str) -> str:
    return f"""
SELECT ticker, company_name, fiscal_year, fiscal_quarter, MEASURE({measure}) AS {measure}
FROM {gold}.company_metrics_quarterly_mv
WHERE ticker = '{ticker}' AND fiscal_year = {fy} AND fiscal_quarter = {fq}
GROUP BY ticker, company_name, fiscal_year, fiscal_quarter"""


def _compare(gold: str, tickers: tuple[str, str], fy: int, measure: str) -> str:
    # "Which had higher" is answered by the winning row; chat-mode scoring requires an exact row set.
    return f"""
SELECT ticker, company_name, fiscal_year, MEASURE({measure}) AS {measure}
FROM {gold}.company_metrics_mv
WHERE ticker IN ('{tickers[0]}', '{tickers[1]}') AND fiscal_year = {fy}
GROUP BY ticker, company_name, fiscal_year
ORDER BY {measure} DESC
LIMIT 1"""


# (ground-truth question_id, question text, sql builder). The value checked against ground truth is the
# measure in the first result row.
def _specs(gold: str) -> list[tuple[str, str, str]]:
    return [
        ("A002", "What was Mastercard Incorporated's operating income in fiscal year 2021?",
         _annual(gold, "MA", 2021, "operating_income")),
        ("A006", "What was Alphabet Inc.'s net income in fiscal year 2025?",
         _annual(gold, "GOOGL", 2025, "net_income")),
        ("A008", "What was JPMorgan Chase & Co.'s revenue in fiscal year 2024?",
         _annual(gold, "JPM", 2024, "revenue")),
        ("A013", "What was Microsoft Corporation's gross profit in fiscal year 2024?",
         _annual(gold, "MSFT", 2024, "gross_profit")),
        ("A019", "What was Starbucks Corporation's total equity in fiscal year 2024?",
         _annual(gold, "SBUX", 2024, "total_equity")),
        ("A025", "What was NVIDIA Corporation's operating cash flow in fiscal year 2023?",
         _annual(gold, "NVDA", 2023, "operating_cash_flow")),
        ("B004", "What was NIKE Inc.'s revenue in Q2 of fiscal year 2025?",
         _quarterly(gold, "NKE", 2025, 2, "revenue")),
        ("B007", "What was Apple Inc.'s revenue in Q1 of fiscal year 2023?",
         _quarterly(gold, "AAPL", 2023, 1, "revenue")),
        ("B017", "What was Palantir Technologies Inc.'s net income in Q3 of fiscal year 2025?",
         _quarterly(gold, "PLTR", 2025, 3, "net_income")),
        ("B024", "What was Lucid Group Inc.'s operating income in Q1 of fiscal year 2024?",
         _quarterly(gold, "LCID", 2024, 1, "operating_income")),
        ("C001", "What was Mastercard Incorporated's revenue growth from FY2022 to FY2023?",
         _annual(gold, "MA", 2023, "revenue_yoy_growth_pct")),
        ("C010", "What was Apple Inc.'s gross margin in fiscal year 2022?",
         _annual(gold, "AAPL", 2022, "gross_margin_pct")),
        ("C013", "What was Microsoft Corporation's revenue growth from FY2022 to FY2023?",
         _annual(gold, "MSFT", 2023, "revenue_yoy_growth_pct")),
        ("D002", "Which had higher total assets in fiscal year 2025: BAC or JPM?",
         _compare(gold, ("BAC", "JPM"), 2025, "total_assets")),
        ("D007", "Which had higher operating cash flow in fiscal year 2023: GOOGL or MSFT?",
         _compare(gold, ("GOOGL", "MSFT"), 2023, "operating_cash_flow")),
        ("D012", "Which had higher total assets in fiscal year 2022: GOOGL or MSFT?",
         _compare(gold, ("GOOGL", "MSFT"), 2022, "total_assets")),
        ("A025", "NVIDIAの2023会計年度の営業キャッシュフローはいくらでしたか？",
         _annual(gold, "NVDA", 2023, "operating_cash_flow")),
        ("B007", "Appleの2023会計年度第1四半期の売上高を教えてください。",
         _quarterly(gold, "AAPL", 2023, 1, "revenue")),
        ("C010", "Appleの2022会計年度の売上総利益率は何%でしたか？",
         _annual(gold, "AAPL", 2022, "gross_margin_pct")),
        ("D007", "2023会計年度の営業キャッシュフローは、AlphabetとMicrosoftのどちらが多かったですか？",
         _compare(gold, ("GOOGL", "MSFT"), 2023, "operating_cash_flow")),
    ]


def build_benchmarks(gold: str) -> list[dict]:
    return [
        {"id": _id(i + 1), "question": [q], "answer": [{"format": "SQL", "content": _lines(sql)}]}
        for i, (_, q, sql) in enumerate(_specs(gold))
    ]


def _expected_value(answer: str) -> float:
    m = re.match(r"\s*\$?(-?)\$?([\d,]+(?:\.\d+)?)", answer)
    return float(m.group(1) + m.group(2).replace(",", ""))


def validate(gold: str, warehouse_id: str, profile: str) -> bool:
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.sql import StatementState

    w = WorkspaceClient(profile=profile)
    truth = {q["question_id"]: q for q in json.loads(GROUND_TRUTH.read_text())}
    ok_all = True
    for i, (qid, question, sql) in enumerate(_specs(gold)):
        r = w.statement_execution.execute_statement(statement=sql, warehouse_id=warehouse_id, wait_timeout="50s")
        while r.status.state in (StatementState.PENDING, StatementState.RUNNING):
            time.sleep(1)
            r = w.statement_execution.get_statement(r.statement_id)
        if r.status.state != StatementState.SUCCEEDED:
            print(f"FAIL {_id(i + 1)} {qid}: {r.status.error.message if r.status.error else r.status.state}")
            ok_all = False
            continue
        rows = r.result.data_array or []
        got = float(rows[0][-1]) if rows and rows[0][-1] is not None else None
        exp = _expected_value(truth[qid]["expected_answer"])
        rel = abs(got - exp) / max(abs(exp), 1e-9) if got is not None else None
        ok = rel is not None and rel <= 0.01
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} {_id(i + 1)} {qid} expected={exp:,.4f} got={got} "
              f"rel_err={'n/a' if rel is None else f'{rel:.4%}'} rows={len(rows)} | {question}")
    return ok_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="main")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--warehouse-id", default="c222bab9769cec3a")
    parser.add_argument("--profile", default="DEFAULT")
    args = parser.parse_args()
    gold = f"{args.catalog}.finsage_gold"
    if args.validate:
        sys.exit(0 if validate(gold, args.warehouse_id, args.profile) else 1)
    print(json.dumps(build_benchmarks(gold), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
