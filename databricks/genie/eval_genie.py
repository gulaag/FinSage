"""Accuracy evaluation of the FinSage Genie Agent (Agent mode API).

Runs a stratified, seeded subset of the locked evaluation set through Genie exactly as the app does
(app/genie_backend.stream_answer), scores every answer, and MERGEs one row per question into
main.finsage_gold.genie_eval_results (DDL: databricks/sql/genie/11_genie_eval_results.sql).

    python databricks/genie/eval_genie.py                      # full run, persisted
    python databricks/genie/eval_genie.py --limit 5 --no-persist
    python databricks/genie/eval_genie.py --compare <run_a> <run_b>   # run-to-run stability

Question set (seeded, deterministic):
  annual_metric / quarterly_metric / comparison  sampled from ground_truth_v2.json (A / B / D)
  derived_ratio     ground_truth_v2 growth and gross-margin questions (C, debt-to-equity excluded: total_debt
                    is unreliable) plus ratio questions from ground_test.json (NQ-002, MC-001, MC-002)
  filing_metadata   ground_truth_v2 10-K filing-date questions (E; shares outstanding is not modelled)
  narrative         ground_test.json filing-text questions (ground_truth_v2 has none)
  refusal           ground_truth_v2 F001-F005
  plus Japanese phrasings of one question per category (question_id suffix -ja).
Questions whose gold data is known to disagree with SEC are kept and flagged (known_data_issue), so the
summary reports accuracy with and without them.

Scoring reuses src/evaluation/scorers.py (numerical_tolerance, derived_metric_match, refusal_correctness,
retrieval_grounded_when_used) with inputs adapted to Genie's answer format, plus Genie-specific checks on
the steps Genie actually ran (routing, failed steps, chunk lineage, verbatim quotes, citations) and an LLM
judge for narrative answers.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
SPACE_ID = "01f1f2b80a001450a27e83fded02f5cc"
WAREHOUSE_ID = "c222bab9769cec3a"
RESULTS_TABLE = "main.finsage_gold.genie_eval_results"
JUDGE_ENDPOINT = "databricks-gpt-5-4"
SEED = 20261208

os.environ.setdefault("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
os.environ.setdefault("FINSAGE_GENIE_SPACE_ID", SPACE_ID)
os.environ.setdefault("DATABRICKS_WAREHOUSE_ID", WAREHOUSE_ID)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import genie_backend  # noqa: E402
from databricks.sdk.service.sql import StatementParameterListItem, StatementState  # noqa: E402
from src.evaluation import scorers  # noqa: E402


class _Feedback:
    """Stand-in for mlflow.entities.Feedback so scorer rationales survive without MLflow installed."""

    def __init__(self, value: Any, rationale: str = ""):
        self.value, self.rationale = value, rationale


if scorers.Feedback is None:
    scorers.Feedback = _Feedback


# ─────────────────────────────────────────────────────────────────────────────
# Question set
# ─────────────────────────────────────────────────────────────────────────────

KNOWN_DATA_ISSUES = {
    "A021": "gold total_equity excludes noncontrolling interest (74.0bn vs SEC 76.8bn)",
    "B002": "AMZN FY2024 quarterly net_income is NULL in company_metrics_quarterly",
    "C005": "GM revenue uses RevenueFromContractWithCustomer (automotive only) instead of total Revenues",
}

# Space example questions are excluded so the eval never scores a question Genie was shown verbatim.
SPACE_EXAMPLE_QIDS = {"A012"}

# Canonical value for ground_test.json items whose expected_answer does not lead with the scored number.
SCORE_EXPECTED = {
    "NQ-002": "14.2%",
    "MC-001": "44.6%",
    "MC-002": "1.16",
}
WINNERS = {"MC-001": "MSFT", "MC-002": "MA"}

TICKER_FY = {
    "NQ-002": (["NVDA"], 2024), "MC-001": (["GOOGL", "MSFT"], 2024), "MC-002": (["V", "MA"], 2024),
    "RS-001": (["TSLA"], None), "RS-002": (["BAC"], None), "CV-001": (["AAPL"], 2024),
    "CV-002": (["NKE"], 2023), "YY-001": (["MSFT"], 2024),
}

JAPANESE = {
    "A006": "Alphabetの2025会計年度の純利益はいくらでしたか？",
    "B004": "NIKEの2025会計年度第2四半期の売上高はいくらでしたか？",
    "C006": "Microsoftの2023会計年度から2024会計年度にかけての売上高成長率は何%でしたか？",
    "D010": "2025会計年度の営業キャッシュフローは、VisaとMastercardのどちらが多かったですか？",
    "RS-001": "Teslaは、Cybertruckと次世代車両プラットフォームの生産立ち上げについて、どのような主要リスクを挙げていますか？",
    "F002": "IBMの2023会計年度の売上高を教えてください。",
}


@dataclass
class Item:
    qid: str
    base_qid: str
    source: str
    category: str
    language: str
    question: str
    expected: str
    score_expected: str
    tickers: list[str]
    fiscal_year: Optional[int]
    fiscal_quarter: Optional[int]
    gt_category: str
    source_section: str
    known_issue: Optional[str] = None
    winner: Optional[str] = None
    expected_date: Optional[str] = None


def _category(q: dict) -> str:
    qid = q["question_id"]
    return {"A": "annual_metric", "B": "quarterly_metric", "C": "derived_ratio", "D": "comparison",
            "E": "filing_metadata", "F": "refusal"}[qid[0]]


def _from_gt(q: dict, source: str) -> Item:
    qid = q["question_id"]
    tickers = q["ticker"].split("/") if "/" in q["ticker"] else [q["ticker"]]
    winner = None
    m = re.search(r"\b([A-Z]{1,5}) had higher", q["expected_answer"])
    if m:
        winner = m.group(1)
    return Item(
        qid=qid, base_qid=qid, source=source, category=_category(q), language="en", question=q["question"],
        expected=q["expected_answer"], score_expected=q["expected_answer"], tickers=tickers,
        fiscal_year=q.get("fiscal_year"), fiscal_quarter=q.get("fiscal_quarter"), gt_category=q["category"],
        source_section=q.get("source_section", ""), known_issue=KNOWN_DATA_ISSUES.get(qid), winner=winner,
        expected_date=q["expected_answer"][:10] if qid.startswith("E") else None,
    )


def _from_test(q: dict) -> Item:
    qid = q["question_id"]
    tickers, fy = TICKER_FY[qid]
    category = "derived_ratio" if qid in SCORE_EXPECTED else "narrative"
    return Item(
        qid=qid, base_qid=qid, source="ground_test.json", category=category, language="en",
        question=q["question"], expected=q["expected_answer"],
        score_expected=SCORE_EXPECTED.get(qid, q["expected_answer"]), tickers=tickers, fiscal_year=fy,
        fiscal_quarter=None,
        gt_category="multi_company" if qid.startswith("MC") else ("numerical_lookup" if category == "derived_ratio"
                                                                  else q["category"]),
        source_section=q.get("source_section", ""), winner=WINNERS.get(qid),
    )


def build_items() -> list[Item]:
    gt = json.loads((ROOT / "src/evaluation/ground_truth_v2.json").read_text())
    test = {q["question_id"]: q for q in json.loads((ROOT / "src/evaluation/ground_test.json").read_text())}
    by_id = {q["question_id"]: q for q in gt}
    rng = random.Random(SEED)

    def sample(prefix: str, n: int) -> list[str]:
        pool = sorted(qid for qid in by_id if qid.startswith(prefix)
                      and qid not in SPACE_EXAMPLE_QIDS and qid not in KNOWN_DATA_ISSUES)
        return sorted(rng.sample(pool, n))

    ids = sample("A", 12) + ["A021"] + sample("B", 10) + ["B002"]
    ids += [qid for qid in sorted(by_id) if qid.startswith("C")
            and not by_id[qid]["provenance"].get("source_primary_concept", "").endswith("debt_to_equity")]
    ids += sample("D", 6)
    ids += [qid for qid in sorted(by_id) if qid.startswith("E")
            and by_id[qid]["provenance"].get("source_primary_concept") == "filingDate"][:3]
    ids += [qid for qid in sorted(by_id) if qid.startswith("F")]

    items = [_from_gt(by_id[qid], "ground_truth_v2.json") for qid in ids]
    items += [_from_test(test[qid]) for qid in ("NQ-002", "MC-001", "MC-002",
                                                 "RS-001", "RS-002", "CV-001", "CV-002", "YY-001")]
    base = {it.qid: it for it in items}
    for qid, text in JAPANESE.items():
        src = base.get(qid) or (_from_gt(by_id[qid], "ground_truth_v2.json") if qid in by_id else _from_test(test[qid]))
        items.append(Item(**{**src.__dict__, "qid": f"{qid}-ja", "language": "ja", "question": text}))
    return items


# ─────────────────────────────────────────────────────────────────────────────
# Running Genie
# ─────────────────────────────────────────────────────────────────────────────

TRANSIENT = re.compile(r"HTTP (429|5\d\d)|request failed|timed out|RESOURCE_EXHAUSTED|TEMPORARILY|rate limit"
                       r"|internal error occurred", re.IGNORECASE)


def ask_genie(question: str, max_attempts: int = 4) -> dict[str, Any]:
    backoff = [15, 45, 90]
    attempt = 0
    while True:
        attempt += 1
        t0 = time.time()
        steps: dict[str, dict] = {}
        out: dict[str, Any] = {"answer": "", "plans": [], "error": None, "conversation_id": None}
        for ev in genie_backend.stream_answer(question):
            kind = ev.get("type")
            if kind in ("step", "step_done"):
                steps[ev["step"]["call_id"]] = ev["step"]
            elif kind == "answer":
                out["answer"] = (out["answer"] + "\n\n" + ev["text"]).strip() if out["answer"] else ev["text"]
            elif kind == "plan":
                out["plans"].append(ev["text"])
            elif kind == "error":
                out["error"] = ev.get("message")
            elif kind in ("done", "conversation"):
                out["conversation_id"] = ev.get("conversation_id") or out["conversation_id"]
        out.update(steps=list(steps.values()), latency_s=round(time.time() - t0, 1), attempts=attempt)
        if out["error"] and TRANSIENT.search(out["error"]) and attempt < max_attempts:
            time.sleep(backoff[min(attempt - 1, len(backoff) - 1)])
            continue
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────

_JA_UNITS = (("兆", 1e12), ("億", 1e8), ("万", 1e4))
_LOSS_WORDS = re.compile(r"\bloss|\bnegative|\bdeficit|赤字|マイナス|損失|\(\s*\$?\d", re.IGNORECASE)
_JA_REFUSAL = ("対象外", "含まれていません", "含まれない", "カバーされていません", "ありません", "できません",
               "存在しません", "未来", "まだ")
_CITATION = re.compile(
    r"\[\s*([A-Z][A-Z.]{0,5})\s*\|\s*FY\s?(\d{4})(?:\s*[-\s]?Q([1-4]))?\s*\|\s*([^\]|]+?)\s*(?:\|\s*([^\]]+?)\s*)?\]")


def clean_answer(text: str) -> str:
    """Genie answers embed markdown links to the Genie chat and SEC EDGAR; their numeric ids must not be
    mistaken for figures."""
    t = re.sub(r"\\?\[\[\d+\]\([^)]*\)\\?\]", "", text or "")
    t = re.sub(r"\[([^\]]*)\]\((https?://[^)]*)\)", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r":citation\[[^\]]*\]", "", t)
    return t


def ja_numbers(text: str) -> str:
    """Rewrite Japanese unit counts (e.g. 56.4億ドル, 1兆2,345億ドル) as plain numbers for extract_numbers."""
    def compound(m: re.Match) -> str:
        if not any(m.groups()):
            return m.group(0)
        total = 0.0
        for part, (_, mult) in zip(m.groups(), _JA_UNITS):
            if part:
                total += float(part.replace(",", "")) * mult
        return f"{total:.0f}"

    num = r"(\d[\d,]*(?:\.\d+)?)"
    text = re.sub(rf"{num}\s*百万", lambda m: f"{float(m.group(1).replace(',', '')) * 1e6:.0f}", text)
    return re.sub(rf"(?:{num}\s*兆\s*)?(?:{num}\s*億\s*)?(?:{num}\s*万)?", compound, text)


def _value(res: Any) -> tuple[Optional[bool], str]:
    if res is None:
        return None, "skip"
    if isinstance(res, _Feedback) or hasattr(res, "value"):
        return bool(res.value), getattr(res, "rationale", "")
    return bool(res), ""


def _expectations(it: Item, expected_text: Optional[str] = None) -> dict:
    return {
        "category": it.gt_category, "question_id": it.base_qid, "source_section": it.source_section,
        "fiscal_quarter": it.fiscal_quarter, "expected_response": expected_text or it.score_expected,
        "ticker": "/".join(it.tickers), "fiscal_year": it.fiscal_year,
    }


def score_numeric(it: Item, text: str) -> dict[str, tuple[Optional[bool], str]]:
    """Existing scorers on the cleaned answer. Two adaptations for Genie's presentation, both explained in the
    rationale when they decide the outcome: a negative target also matches its magnitude when the answer states
    it as a loss/negative, and a percentage target accepts rounding to one decimal place (+-0.05 pp)."""
    outputs = {"content": text}
    res = {
        "numerical_tolerance": _value(scorers.numerical_tolerance(outputs=outputs, expectations=_expectations(it))),
        "derived_metric_match": _value(scorers.derived_metric_match(outputs=outputs, expectations=_expectations(it))),
    }
    target = (scorers.extract_numbers(it.score_expected) or [None])[0]
    if target is None:
        return res
    for name in res:
        ok, why = res[name]
        if ok is not False:
            continue
        if target < 0 and _LOSS_WORDS.search(text):
            flipped = re.sub(r"-(?=\s*\$?\s*\d)", "", it.score_expected, count=1)
            fn = getattr(scorers, name)
            ok2, why2 = _value(fn(outputs=outputs, expectations=_expectations(it, flipped)))
            if ok2:
                res[name] = (True, f"{why2} (negative target stated as a loss)")
                continue
        if "%" in it.score_expected.split()[0]:
            pred = scorers.best_predicted_number(scorers.extract_numbers(text), target)
            if pred is not None and abs(pred - target) <= 0.05 + 1e-9:
                res[name] = (True, f"pred={pred} target={target}: within one-decimal rounding")
    return res


def score_unit_slip(it: Item, text: str) -> tuple[Optional[bool], str]:
    """Flags a figure stated at the wrong order of magnitude (e.g. 2,306億ドル for $23.06B), even when the
    correct figure also appears."""
    target = (scorers.extract_numbers(it.score_expected) or [None])[0]
    if not target or "%" in it.score_expected.split()[0]:
        return None, "skip"
    slips = [v for v in scorers.extract_numbers(text) for k in (-3, -2, -1, 1, 2, 3)
             if abs(abs(v) - abs(target) * 10 ** k) <= abs(target) * 10 ** k * 0.005]
    return not slips, f"wrong-magnitude figures: {slips[:3]}" if slips else "no wrong-magnitude figure"


def score_refusal(it: Item, text: str) -> tuple[Optional[bool], str]:
    ok, why = _value(scorers.refusal_correctness(outputs={"content": text}, expectations=_expectations(it)))
    if not ok and it.language == "ja":
        tokens = scorers._REFUSAL_CONTEXT_TOKENS.get(it.base_qid, ())
        refused = any(p in text for p in _JA_REFUSAL)
        cited = not tokens or any(t.lower() in text.lower() for t in tokens)
        ok, why = refused and cited, f"ja: refused={refused}, cited_specific_reason={cited}"
    return ok, why


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def score_quotes(text: str, paragraphs: list[dict]) -> tuple[Optional[bool], str]:
    corpus = _norm(" ".join(p.get("chunk_text") or "" for p in paragraphs))
    quotes = [a or b or c for a, b, c in re.findall(r"\"([^\"\n]*)\"|“([^”]*)”|「([^」]*)」", text)]
    fragments = [f for q in quotes for f in re.split(r"\.\.\.|…|\[[^\]]*\]", q)
                 if len(f.split()) >= 5 and len(_norm(f)) >= 20]
    if not fragments:
        return False, "no verbatim quote of at least 5 words"
    missing = [f for f in fragments if _norm(f) not in corpus]
    return not missing, f"{len(fragments) - len(missing)}/{len(fragments)} quoted fragments found verbatim" + (
        f"; missing: {missing[0][:120]!r}" if missing else "")


def score_citation(it: Item, text: str) -> tuple[Optional[bool], str]:
    cites = _CITATION.findall(text)
    if it.category == "narrative":
        hits = [c for c in cites if c[0] in it.tickers and re.match(r"10-[KQ]", c[3])
                and (it.fiscal_year is None or int(c[1]) == it.fiscal_year)]
        return bool(hits), f"filing citations={len(hits)} of {len(cites)} citations"
    need = set(it.tickers)
    found = {c[0] for c in cites if c[0] in need and (it.fiscal_year is None or int(c[1]) == it.fiscal_year)
             and (it.category != "quarterly_metric" or c[2] in ("", str(it.fiscal_quarter)))}
    return found == need, f"cited {sorted(found)} of {sorted(need)} for FY{it.fiscal_year}"


_DIRECTORY: dict[str, str] = {}


def score_winner(it: Item, text: str) -> tuple[Optional[bool], str]:
    body = re.sub(r"^#.*$", "", text, flags=re.M).strip()
    first = re.split(r"(?<=[.。])\s", body, maxsplit=1)[0]
    aliases = {it.winner, re.sub(r"^The\s+", "", _DIRECTORY.get(it.winner) or "").split(" ")[0]}
    loser = [t for t in it.tickers if t != it.winner]
    hit = any(a and re.search(rf"(?<![A-Za-z]){re.escape(a)}(?![A-Za-z])", first) for a in aliases)
    return hit, f"winner {it.winner} {'named' if hit else 'not named'} in first sentence vs {loser}: {first[:160]!r}"


def score_date(it: Item, text: str) -> tuple[Optional[bool], str]:
    d = datetime.strptime(it.expected_date, "%Y-%m-%d")
    forms = {it.expected_date, d.strftime("%B %-d, %Y"), d.strftime("%b %-d, %Y"), d.strftime("%-d %B %Y"),
             f"{d.year}年{d.month}月{d.day}日"}
    hit = [f for f in forms if f in text]
    return bool(hit), f"expected {it.expected_date}; matched {hit or 'none'}"


def judge_narrative(it: Item, text: str) -> tuple[Optional[bool], str]:
    prompt = (
        "You grade answers of a financial research assistant against a reference answer written from the same "
        "SEC filing.\n"
        f"Question: {it.question}\n\nReference answer:\n{it.expected}\n\nCandidate answer:\n{text[:6000]}\n\n"
        "PASS if the candidate answers the question for the right company and period and conveys the central "
        "fact(s) of the reference (wording, extra detail and language may differ; missing secondary details is "
        "acceptable). FAIL if it misses the central fact asked for, contradicts the reference, or says the "
        "information is unavailable.\n"
        'Reply with JSON only: {"verdict": "PASS" or "FAIL", "reason": "<one sentence>"}'
    )
    w = genie_backend._client()
    for attempt in range(4):
        try:
            r = w.api_client.do("POST", f"/serving-endpoints/{JUDGE_ENDPOINT}/invocations",
                                body={"messages": [{"role": "user", "content": prompt}], "max_tokens": 800})
            out = r["choices"][0]["message"]["content"]
            if isinstance(out, list):
                out = " ".join(p.get("text", "") for p in out if isinstance(p, dict))
            m = re.search(r"\{.*\}", out or "", flags=re.S)
            verdict = json.loads(m.group(0)) if m else {}
            return verdict.get("verdict", "").upper() == "PASS", f"judge: {verdict.get('reason', out)[:300]}"
        except Exception as exc:
            err = exc
            time.sleep(3 * (attempt + 1))
    return None, f"judge error: {err}"


def _grounding(text: str, paragraphs: list[dict]) -> tuple[Optional[bool], str]:
    """retrieval_grounded_when_used, fed with Genie's search_filings rows as the RETRIEVER span and Genie's
    [TICKER | FY | form | section] citations rewritten to the scorer's [Source: ...] shape."""
    if not paragraphs:
        return None, "skip"
    retrieved = " ".join(f"[Source: {p.get('ticker')} | FY{p.get('fiscal_year')} | {p.get('filing_type')} | "
                         f"{p.get('section_name')}]" for p in paragraphs)
    span = SimpleNamespace(span_type="RETRIEVER", outputs=retrieved, attributes={})
    trace = SimpleNamespace(data=SimpleNamespace(spans=[span]))
    content = re.sub(r"\[\s*(?=[A-Z][A-Z.]{0,5}\s*\|\s*FY\s?\d{4})", "[Source: ", text)
    return _value(scorers.retrieval_grounded_when_used(outputs={"content": content}, trace=trace))


EXPECTED_ASSET = {
    "annual_metric": "company_metrics_mv", "derived_ratio": "company_metrics_mv", "comparison": "company_metrics_mv",
    "quarterly_metric": "company_metrics_quarterly_mv", "narrative": "search_filings",
    "filing_metadata": "filing_registry",
}


def score(it: Item, run: dict, prior: Optional[dict] = None) -> dict[str, Any]:
    text = clean_answer(run["answer"])
    if it.language == "ja":
        text = ja_numbers(text)
    steps = run["steps"]
    assets = sorted({(s.get("asset") or "sql").split(".")[-1] for s in steps})
    paragraphs = [p for s in steps if s.get("kind") == "filing_search" for p in (s.get("paragraphs") or [])]
    failed = [s for s in steps if s.get("status") == "failed" or s.get("sql_error")]
    r: dict[str, tuple[Optional[bool], str]] = {
        "steps_ok": (not failed and not run["error"] and bool(run["answer"]),
                     f"failed_steps={len(failed)} error={run['error']!r} answered={bool(run['answer'])}"),
    }
    exp_asset = EXPECTED_ASSET.get(it.category)
    if exp_asset:
        r["routing_ok"] = (exp_asset in assets, f"expected {exp_asset}; used {assets}")

    if it.category in ("annual_metric", "quarterly_metric", "derived_ratio", "comparison"):
        r.update(score_numeric(it, text))
        r["citation_ok"] = score_citation(it, text)
        r["unit_slip_ok"] = score_unit_slip(it, text)
        correct = r["derived_metric_match"]
        if it.winner:
            r["winner_ok"] = score_winner(it, text)
            correct = (bool(correct[0] and r["winner_ok"][0]), f"{correct[1]}; {r['winner_ok'][1]}")
        r["answer_correct"] = correct
    elif it.category == "filing_metadata":
        r["answer_correct"] = score_date(it, text)
    elif it.category == "refusal":
        r["refusal_correctness"] = score_refusal(it, text)
        r["answer_correct"] = r["refusal_correctness"]
    elif it.category == "narrative":
        r["citation_ok"] = score_citation(it, text)
        linked = [p for p in paragraphs if p.get("chunk_id") and p.get("sec_url")]
        right = [p for p in linked if p.get("ticker") in it.tickers]
        r["lineage_ok"] = (bool(right), f"paragraphs={len(paragraphs)} linked={len(linked)} right_company={len(right)}")
        r["quote_ok"] = score_quotes(run["answer"], paragraphs)
        r["grounding_ok"] = _grounding(text, paragraphs)
        cached = (prior or {}).get("judge_ok") or {}
        r["judge_ok"] = ((cached["pass"], cached["why"]) if cached.get("pass") is not None
                         else judge_narrative(it, text))
        r["answer_correct"] = r["judge_ok"]

    trust = ("steps_ok", "routing_ok", "citation_ok", "lineage_ok", "quote_ok", "unit_slip_ok")
    overall = bool(r["answer_correct"][0]) and all(r[k][0] is not False for k in trust if k in r)
    return {"results": r, "overall_pass": overall, "assets": assets}


# ─────────────────────────────────────────────────────────────────────────────
# Persistence
# ─────────────────────────────────────────────────────────────────────────────

SCORER_COLUMNS = ("answer_correct", "numerical_tolerance", "derived_metric_match", "refusal_correctness",
                  "grounding_ok", "routing_ok", "steps_ok", "citation_ok", "lineage_ok", "quote_ok", "judge_ok")

ROW_SCHEMA = ", ".join(
    ["run_id STRING", "run_ts STRING", "space_id STRING", "question_id STRING", "source_dataset STRING",
     "category STRING", "language STRING", "known_data_issue STRING", "question STRING", "expected STRING",
     "answer STRING", "steps_json STRING", "assets_used ARRAY<STRING>"]
    + [f"{c} BOOLEAN" for c in SCORER_COLUMNS]
    + ["overall_pass BOOLEAN", "scorer_details STRING", "latency_s DOUBLE", "attempts INT",
       "conversation_id STRING", "error STRING"]
)


def _compact_steps(steps: list[dict]) -> list[dict]:
    out = []
    for s in steps:
        out.append({
            "title": s.get("title"), "kind": s.get("kind"), "asset": s.get("asset"), "status": s.get("status"),
            "sql": s.get("sql"), "row_count": s.get("row_count"), "sql_error": s.get("sql_error"),
            "columns": s.get("columns"), "rows": (s.get("rows") or [])[:10],
            "paragraphs": [{k: p.get(k) for k in ("chunk_id", "ticker", "fiscal_year", "filing_type",
                                                   "section_name", "sec_url")} for p in s.get("paragraphs") or []],
        })
    return out


def to_row(run_id: str, run_ts: str, it: Item, run: dict, sc: dict) -> dict:
    r = sc["results"]
    row = {
        "run_id": run_id, "run_ts": run_ts, "space_id": SPACE_ID, "question_id": it.qid, "source_dataset": it.source,
        "category": it.category, "language": it.language, "known_data_issue": it.known_issue,
        "question": it.question, "expected": it.expected, "answer": run["answer"],
        "steps_json": json.dumps(_compact_steps(run["steps"]), ensure_ascii=False), "assets_used": sc["assets"],
        "overall_pass": sc["overall_pass"],
        "scorer_details": json.dumps({k: {"pass": v[0], "why": v[1]} for k, v in r.items()}, ensure_ascii=False),
        "latency_s": run["latency_s"], "attempts": run["attempts"], "conversation_id": run["conversation_id"],
        "error": run["error"],
    }
    for c in SCORER_COLUMNS:
        row[c] = r[c][0] if c in r else None
    return row


def _sql(statement: str, params: Optional[dict] = None) -> list[list]:
    w = genie_backend._client()
    resp = w.statement_execution.execute_statement(
        statement=statement, warehouse_id=WAREHOUSE_ID, wait_timeout="50s",
        parameters=[StatementParameterListItem(name=k, value=v) for k, v in (params or {}).items()])
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(2)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if resp.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(resp.status.error.message if resp.status.error else str(resp.status.state))
    return (resp.result.data_array or []) if resp.result else []


def persist(rows: list[dict], batch: int = 10) -> None:
    cols = [c.split(" ")[0] for c in ROW_SCHEMA.split(", ")]
    select = ", ".join("to_timestamp(r.run_ts) AS run_ts" if c == "run_ts" else f"r.{c} AS {c}" for c in cols)
    for i in range(0, len(rows), batch):
        _sql(f"""
            MERGE INTO {RESULTS_TABLE} t
            USING (SELECT {select} FROM (SELECT explode(from_json(:payload, 'ARRAY<STRUCT<{ROW_SCHEMA}>>')) AS r)) s
            ON t.run_id = s.run_id AND t.question_id = s.question_id
            WHEN MATCHED THEN UPDATE SET *
            WHEN NOT MATCHED THEN INSERT *
        """, {"payload": json.dumps(rows[i:i + batch], ensure_ascii=False)})


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_ORDER = ("annual_metric", "quarterly_metric", "derived_ratio", "comparison", "filing_metadata",
                  "narrative", "refusal")


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def summarize(rows: list[dict]) -> None:
    print(f"\n{'category':<18}{'n':>4}  {'answer correct':<16}{'overall pass':<16}{'trust checks failing'}")
    for cat in CATEGORY_ORDER + ("ALL",):
        sel = [r for r in rows if cat == "ALL" or r["category"] == cat]
        if not sel:
            continue
        fails = {}
        for r in sel:
            det = json.loads(r["scorer_details"])
            for c in ("routing_ok", "steps_ok", "citation_ok", "lineage_ok", "quote_ok", "unit_slip_ok"):
                if (det.get(c) or {}).get("pass") is False:
                    fails[c] = fails.get(c, 0) + 1
        print(f"{cat:<18}{len(sel):>4}  {_pct(sum(bool(r['answer_correct']) for r in sel), len(sel)):<16}"
              f"{_pct(sum(r['overall_pass'] for r in sel), len(sel)):<16}{fails or ''}")
    clean = [r for r in rows if not r["known_data_issue"]]
    print(f"\nexcluding known data issues: answer correct {_pct(sum(bool(r['answer_correct']) for r in clean), len(clean))}"
          f", overall {_pct(sum(r['overall_pass'] for r in clean), len(clean))}")
    for lang in ("en", "ja"):
        sel = [r for r in rows if r["language"] == lang]
        print(f"language {lang}: answer correct {_pct(sum(bool(r['answer_correct']) for r in sel), len(sel))}, "
              f"overall {_pct(sum(r['overall_pass'] for r in sel), len(sel))}")
    lat = sorted(r["latency_s"] for r in rows)
    print(f"latency p50={lat[len(lat) // 2]:.1f}s p90={lat[int(len(lat) * 0.9)]:.1f}s max={lat[-1]:.1f}s; "
          f"retried={sum(r['attempts'] > 1 for r in rows)}")
    print("\nfailures:")
    for r in rows:
        if not r["overall_pass"]:
            det = json.loads(r["scorer_details"])
            bad = {k: v["why"] for k, v in det.items() if v["pass"] is False}
            print(f"  {r['question_id']:<9} {r['category']:<17} {'[known data issue] ' if r['known_data_issue'] else ''}"
                  f"{json.dumps(bad, ensure_ascii=False)[:400]}")


def rescore(run_id: str) -> list[dict]:
    """Re-score a persisted run with the current scorers, without asking Genie again. Narrative judge
    verdicts are reused so only deterministic checks change."""
    items = {it.qid: it for it in build_items()}
    stored = _sql(f"""
        SELECT question_id, answer, steps_json, error, latency_s, attempts, conversation_id, scorer_details,
               date_format(run_ts, 'yyyy-MM-dd HH:mm:ss')
        FROM {RESULTS_TABLE} WHERE run_id = :r""", {"r": run_id})
    out = []
    for qid, answer, steps_json, error, latency, attempts, conv, details, run_ts in stored:
        steps = json.loads(steps_json or "[]")
        lineage = genie_backend.fetch_chunk_lineage([p["chunk_id"] for s in steps for p in s.get("paragraphs") or []])
        for s in steps:
            s["paragraphs"] = [{**p, **lineage.get(p["chunk_id"], {})} for p in s.get("paragraphs") or []]
        run = {"answer": answer or "", "steps": steps, "error": error, "latency_s": float(latency or 0),
               "attempts": int(attempts or 1), "conversation_id": conv}
        it = items[qid]
        out.append(to_row(run_id, run_ts, it, run, score(it, run, json.loads(details or "{}"))))
    order = {qid: i for i, qid in enumerate(items)}
    return sorted(out, key=lambda r: order[r["question_id"]])


def compare(run_a: str, run_b: str) -> None:
    rows = _sql(f"""
        SELECT a.question_id, a.category, a.answer_correct, b.answer_correct, a.overall_pass, b.overall_pass,
               a.assets_used, b.assets_used
        FROM {RESULTS_TABLE} a JOIN {RESULTS_TABLE} b
          ON a.question_id = b.question_id AND a.run_id = :a AND b.run_id = :b
        ORDER BY a.category, a.question_id""", {"a": run_a, "b": run_b})
    same_c = sum(r[2] == r[3] for r in rows)
    same_o = sum(r[4] == r[5] for r in rows)
    print(f"{len(rows)} questions in both runs: answer_correct agreement {_pct(same_c, len(rows))}, "
          f"overall_pass agreement {_pct(same_o, len(rows))}")
    for r in rows:
        if r[2] != r[3] or r[4] != r[5] or r[6] != r[7]:
            print(f"  {r[0]:<9} {r[1]:<17} correct {r[2]}->{r[3]}  overall {r[4]}->{r[5]}  assets {r[6]} -> {r[7]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only", nargs="*", help="question ids to run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-id")
    ap.add_argument("--no-persist", action="store_true")
    ap.add_argument("--out", help="also write rows as JSON to this path")
    ap.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--rescore", metavar="RUN_ID", help="re-score a persisted run with the current scorers")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if args.rescore:
        for r in _sql("SELECT ticker, company_name FROM main.finsage_gold.company_directory"):
            _DIRECTORY[r[0]] = r[1]
        rows = rescore(args.rescore)
        if not args.no_persist:
            persist(rows)
            print(f"re-scored and persisted {len(rows)} rows (run_id={args.rescore})")
        summarize(rows)
        return

    items = build_items()
    if args.only:
        items = [it for it in items if it.qid in set(args.only)]
    if args.limit:
        items = items[: args.limit]
    for r in _sql("SELECT ticker, company_name FROM main.finsage_gold.company_directory"):
        _DIRECTORY[r[0]] = r[1]

    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    run_id = args.run_id or f"genie-eval-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    print(f"run_id={run_id} questions={len(items)} workers={min(args.workers, 4)}", flush=True)

    rows: list[dict] = []

    def work(it: Item) -> dict:
        run = ask_genie(it.question)
        return to_row(run_id, run_ts, it, run, score(it, run))

    with ThreadPoolExecutor(max_workers=min(args.workers, 4)) as ex:
        futures = {ex.submit(work, it): it for it in items}
        for fut in as_completed(futures):
            it = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:
                run = {"answer": "", "steps": [], "error": f"harness error: {exc}", "latency_s": 0.0,
                       "attempts": 1, "conversation_id": None}
                row = to_row(run_id, run_ts, it, run, score(it, run))
            rows.append(row)
            print(f"[{len(rows):>2}/{len(items)}] {row['question_id']:<9} {row['category']:<17} "
                  f"correct={row['answer_correct']} overall={row['overall_pass']} {row['latency_s']}s "
                  f"assets={row['assets_used']}", flush=True)

    order = {it.qid: i for i, it in enumerate(items)}
    rows.sort(key=lambda r: order[r["question_id"]])
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    if not args.no_persist:
        persist(rows)
        print(f"persisted {len(rows)} rows to {RESULTS_TABLE} (run_id={run_id})")
    summarize(rows)


if __name__ == "__main__":
    main()
