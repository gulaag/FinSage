"""Genie Agent mode integration for the FinSage app.

stream_answer() sends a question to the FinSage Genie Agent through the Agent mode API
(POST /api/2.0/genie/agents/{id}/responses, server-sent events) and yields normalized events
the frontend renders live:

  plan        Genie's one-line plan for the question
  step        an SQL step Genie decided to run (title, SQL, which governed asset it hits)
  step_done   that step's full result rows (fetched by statement_id) plus lineage:
                filing-search rows  -> chunk, filing, fiscal period, section, SEC EDGAR link
                metric-view rows    -> metric view, base table, filing for that fiscal period
  answer      Genie's final written answer (markdown with citations)
  done        terminal event with conversation_id and elapsed time
  error       terminal failure

Lineage is resolved from FinSage's own tables by chunk_id / (ticker, fiscal_year), never
parsed from model text, so every citation in the UI points at a real row.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Iterator, Optional

import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem, StatementState

log = logging.getLogger("finsage-app.genie")

GENIE_SPACE_ID = os.getenv("FINSAGE_GENIE_SPACE_ID", "")
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
CATALOG = os.getenv("FINSAGE_CATALOG", "main")
GOLD = f"{CATALOG}.finsage_gold"
SILVER = f"{CATALOG}.finsage_silver"

MAX_RESULT_ROWS = 200
STREAM_TIMEOUT_S = 600

METRIC_VIEW_LINEAGE = {
    "company_metrics_quarterly_mv": {
        "label": "Quarterly KPIs (metric view)",
        "base_table": f"{GOLD}.company_metrics_quarterly",
        "origin": "SEC XBRL company facts, 10-Q filings",
        "filing_type": "10-Q",
    },
    "company_metrics_mv": {
        "label": "Annual KPIs (metric view)",
        "base_table": f"{GOLD}.company_metrics",
        "origin": "SEC XBRL company facts, 10-K filings",
        "filing_type": "10-K",
    },
}

_ws: Optional[WorkspaceClient] = None


def _client() -> WorkspaceClient:
    global _ws
    if _ws is None:
        _ws = WorkspaceClient()
    return _ws


# ─────────────────────────────────────────────────────────────────────────────
# SQL helpers (Statement Execution API; no driver dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _rows_from_statement(resp: Any) -> tuple[list[str], list[list[Any]]]:
    cols = [c.name for c in (resp.manifest.schema.columns or [])] if resp.manifest and resp.manifest.schema else []
    rows = (resp.result.data_array or []) if resp.result else []
    return cols, rows[:MAX_RESULT_ROWS]


def _run_sql(statement: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    if not WAREHOUSE_ID:
        raise RuntimeError("DATABRICKS_WAREHOUSE_ID is not set")
    w = _client()
    resp = w.statement_execution.execute_statement(
        statement=statement,
        warehouse_id=WAREHOUSE_ID,
        parameters=[
            StatementParameterListItem(name=k, value=None if v is None else str(v),
                                       type="INT" if isinstance(v, int) else "STRING")
            for k, v in params.items()
        ],
        wait_timeout="30s",
    )
    deadline = time.time() + 60
    while resp.status and resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        if time.time() > deadline:
            raise TimeoutError("SQL statement timed out")
        time.sleep(1)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if not resp.status or resp.status.state != StatementState.SUCCEEDED:
        msg = resp.status.error.message if resp.status and resp.status.error else "unknown error"
        raise RuntimeError(f"SQL failed: {msg}")
    cols, rows = _rows_from_statement(resp)
    return [dict(zip(cols, r)) for r in rows]


def fetch_statement_rows(statement_id: str) -> tuple[list[str], list[list[Any]], Optional[str]]:
    """Rows of a statement Genie ran, or the error it failed with."""
    resp = _client().statement_execution.get_statement(statement_id)
    state = resp.status.state if resp.status else None
    if state != StatementState.SUCCEEDED:
        err = resp.status.error.message if resp.status and resp.status.error else f"statement {state}"
        return [], [], err
    cols, rows = _rows_from_statement(resp)
    return cols, rows, None


def _as_int(v: Any) -> Optional[int]:
    try:
        return int(float(v)) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def fetch_chunk_lineage(chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
    ids = [c for c in dict.fromkeys(chunk_ids) if c and re.fullmatch(r"[0-9a-f]{64}", c)]
    if not ids:
        return {}
    placeholders = ", ".join(f":c{i}" for i in range(len(ids)))
    rows = _run_sql(
        f"""
        SELECT c.chunk_id, c.filing_id, c.chunk_index, c.section_name, c.chunk_text,
               r.ticker, r.company_name, r.fiscal_year, r.fiscal_quarter, r.filing_type,
               CAST(r.period_end_date AS STRING) AS period_end_date,
               CAST(r.filing_date AS STRING) AS filing_date,
               r.accession_number, r.sec_url
        FROM {GOLD}.filing_section_chunks c
        JOIN {GOLD}.filing_registry r ON r.filing_id = c.filing_id
        WHERE c.chunk_id IN ({placeholders})
        """,
        {f"c{i}": v for i, v in enumerate(ids)},
    )
    out = {}
    for r in rows:
        r["fiscal_year"] = _as_int(r.get("fiscal_year"))
        r["fiscal_quarter"] = _as_int(r.get("fiscal_quarter"))
        r["chunk_index"] = _as_int(r.get("chunk_index"))
        out[r["chunk_id"]] = r
    return out


def fetch_period_filings(pairs: list[tuple[str, int, Optional[int]]], filing_type: str) -> list[dict[str, Any]]:
    """Filing on record for each (ticker, fiscal_year[, fiscal_quarter]) a metric row came from."""
    pairs = [p for p in dict.fromkeys(pairs) if p[0] and p[1]]
    if not pairs:
        return []
    clauses, params = [], {"ft": filing_type}
    for i, (tk, fy, fq) in enumerate(pairs[:40]):
        cond = f"(r.ticker = :t{i} AND r.fiscal_year = :y{i}"
        params[f"t{i}"], params[f"y{i}"] = tk, fy
        if fq is not None:
            cond += f" AND r.fiscal_quarter = :q{i}"
            params[f"q{i}"] = fq
        clauses.append(cond + ")")
    rows = _run_sql(
        f"""
        SELECT ticker, fiscal_year, fiscal_quarter, filing_type, filing_id, accession_number,
               CAST(period_end_date AS STRING) AS period_end_date,
               CAST(filing_date AS STRING) AS filing_date, sec_url
        FROM (
          SELECT r.*, row_number() OVER (PARTITION BY r.ticker, r.fiscal_year, r.fiscal_quarter
                                         ORDER BY r.filing_date DESC) AS rn
          FROM {GOLD}.filing_registry r
          WHERE r.filing_type = :ft AND ({' OR '.join(clauses)})
        ) WHERE rn = 1
        ORDER BY ticker, fiscal_year, fiscal_quarter
        """,
        params,
    )
    for r in rows:
        r["fiscal_year"] = _as_int(r.get("fiscal_year"))
        r["fiscal_quarter"] = _as_int(r.get("fiscal_quarter"))
    return rows


def fetch_chunk_context(chunk_id: str) -> Optional[dict[str, Any]]:
    """Paragraph + the full section it sits in, for the in-app filing viewer."""
    if not re.fullmatch(r"[0-9a-f]{64}", chunk_id or ""):
        return None
    rows = _run_sql(
        f"""
        SELECT c.chunk_id, c.chunk_text, c.chunk_index, c.section_name, c.filing_id,
               r.ticker, r.company_name, r.fiscal_year, r.fiscal_quarter, r.filing_type,
               CAST(r.period_end_date AS STRING) AS period_end_date,
               CAST(r.filing_date AS STRING) AS filing_date, r.accession_number, r.sec_url,
               s.section_text
        FROM {GOLD}.filing_section_chunks c
        JOIN {GOLD}.filing_registry r ON r.filing_id = c.filing_id
        LEFT JOIN {SILVER}.filing_sections s
          ON s.filing_id = c.filing_id AND s.section_name = c.section_name AND s.extractor_used IS NOT NULL
        WHERE c.chunk_id = :cid
        LIMIT 1
        """,
        {"cid": chunk_id},
    )
    if not rows:
        return None
    r = rows[0]
    r["fiscal_year"] = _as_int(r.get("fiscal_year"))
    r["fiscal_quarter"] = _as_int(r.get("fiscal_quarter"))
    r["chunk_index"] = _as_int(r.get("chunk_index"))
    return r


# ─────────────────────────────────────────────────────────────────────────────
# Step classification + enrichment
# ─────────────────────────────────────────────────────────────────────────────

def classify_sql(sql: str) -> dict[str, Any]:
    lo = (sql or "").lower().replace("`", "")
    if re.search(r"\bsearch_filings\s*\(", lo):
        return {"kind": "filing_search", "asset": f"{GOLD}.search_filings", "asset_type": "UC function"}
    for mv in METRIC_VIEW_LINEAGE:
        if re.search(rf"\b{mv}\b", lo):
            return {"kind": "metric_view", "asset": f"{GOLD}.{mv}", "asset_type": "Metric view",
                    "lineage": METRIC_VIEW_LINEAGE[mv]}
    if "filing_registry" in lo:
        return {"kind": "registry", "asset": f"{GOLD}.filing_registry", "asset_type": "View"}
    if "company_directory" in lo:
        return {"kind": "directory", "asset": f"{GOLD}.company_directory", "asset_type": "Table"}
    return {"kind": "sql", "asset": None, "asset_type": "SQL"}


def _tickers_in_sql(sql: str) -> list[str]:
    """Tickers a query filters on, for metric rows that don't select the ticker column."""
    s = (sql or "").replace("`", "")
    found: list[str] = []
    for m in re.finditer(r"\bticker\s*(?:=\s*'([A-Za-z.]{1,6})'|IN\s*\(([^)]*)\))", s, flags=re.IGNORECASE):
        if m.group(1):
            found.append(m.group(1).upper())
        else:
            found.extend(t.upper() for t in re.findall(r"'([A-Za-z.]{1,6})'", m.group(2)))
    return list(dict.fromkeys(found))


def _years_in_sql(sql: str) -> list[int]:
    """Fiscal years a query pins with `fiscal_year = N` / `IN (...)`, for rows that don't select it."""
    s = (sql or "").replace("`", "")
    found: list[int] = []
    for m in re.finditer(r"\bfiscal_year\s*(?:=\s*(\d{4})\b|IN\s*\(([^)]*)\))", s, flags=re.IGNORECASE):
        if m.group(1):
            found.append(int(m.group(1)))
        else:
            found.extend(int(y) for y in re.findall(r"\b(\d{4})\b", m.group(2)))
    return list(dict.fromkeys(found))


def _enrich_step(step: dict[str, Any], statement_id: Optional[str]) -> dict[str, Any]:
    cols, rows, sql_error = fetch_statement_rows(statement_id) if statement_id else ([], [], None)
    out: dict[str, Any] = {"columns": cols, "rows": rows, "row_count": len(rows)}
    if sql_error:
        log.error("Genie statement %s failed: %s", statement_id, sql_error)
        out["sql_error"] = sql_error
        return out
    records = [dict(zip(cols, r)) for r in rows]

    if step["kind"] == "filing_search":
        lineage = fetch_chunk_lineage([r.get("chunk_id") for r in records if r.get("chunk_id")])
        paragraphs = []
        for r in records:
            lin = lineage.get(r.get("chunk_id"))
            if not lin:
                continue
            paragraphs.append({
                **lin,
                "rank": _as_int(r.get("rank")),
                "relevance": float(r["relevance"]) if r.get("relevance") not in (None, "") else None,
                "retrieval_engine": r.get("retrieval_engine"),
                "call_id": step["call_id"],
            })
        out["paragraphs"] = paragraphs
        out["unlinked_rows"] = len(records) - len(paragraphs)

    elif step["kind"] == "metric_view":
        lin = step.get("lineage") or {}
        is_q = lin.get("filing_type") == "10-Q"
        sql_tickers = _tickers_in_sql(step.get("sql", ""))
        default_tk = sql_tickers[0] if len(sql_tickers) == 1 else ""
        sql_years = _years_in_sql(step.get("sql", ""))
        default_fy = sql_years[0] if len(sql_years) == 1 else None
        pairs = []
        for r in records:
            tk = (r.get("ticker") or default_tk).upper()
            fy = _as_int(r.get("fiscal_year")) if r.get("fiscal_year") not in (None, "") else default_fy
            fq = _as_int(r.get("fiscal_quarter")) if is_q else None
            if tk and fy:
                pairs.append((tk, fy, fq))
        out["source_filings"] = fetch_period_filings(pairs, lin.get("filing_type", "10-K")) if pairs else []

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Agent mode stream
# ─────────────────────────────────────────────────────────────────────────────

def _sse_lines(resp: requests.Response) -> Iterator[tuple[Optional[str], dict]]:
    ev_type = None
    for raw in resp.iter_lines(decode_unicode=True):
        if raw is None:
            continue
        if raw.startswith("event:"):
            ev_type = raw[6:].strip()
        elif raw.startswith("data:"):
            payload = raw[5:].strip()
            if payload:
                try:
                    yield ev_type, json.loads(payload)
                except json.JSONDecodeError:
                    log.warning("Unparseable SSE payload: %s", payload[:200])
        elif raw == "":
            ev_type = None


def stream_answer(question: str, conversation_id: Optional[str] = None) -> Iterator[dict[str, Any]]:
    if not GENIE_SPACE_ID:
        yield {"type": "error", "message": "FINSAGE_GENIE_SPACE_ID is not configured."}
        return
    w = _client()
    headers = w.config.authenticate()
    headers.update({"Accept": "text/event-stream", "Content-Type": "application/json"})
    body: dict[str, Any] = {
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": question}]}],
    }
    if conversation_id:
        body["conversation_id"] = conversation_id

    t0 = time.time()
    steps: dict[str, dict[str, Any]] = {}
    seen_plan: set[str] = set()
    answered = False
    try:
        with requests.post(f"{w.config.host}/api/2.0/genie/agents/{GENIE_SPACE_ID}/responses",
                           headers=headers, json=body, stream=True, timeout=STREAM_TIMEOUT_S) as resp:
            resp.encoding = "utf-8"
            if resp.status_code != 200:
                yield {"type": "error", "message": f"Genie returned HTTP {resp.status_code}: {resp.text[:300]}"}
                return
            for ev_type, data in _sse_lines(resp):
                ev = ev_type or data.get("type")
                if ev == "response.created":
                    conv = (data.get("response") or {}).get("conversation_id")
                    if conv:
                        conversation_id = conv
                        yield {"type": "conversation", "conversation_id": conv}
                    continue
                if ev in ("response.completed", "response.incomplete", "response.failed"):
                    final = data.get("response") or {}
                    conversation_id = final.get("conversation_id") or conversation_id
                    if ev == "response.failed":
                        err = (final.get("error") or {}).get("message") or "Genie could not answer this question."
                        yield {"type": "error", "message": err, "conversation_id": conversation_id}
                        return
                    if not answered:
                        for it in final.get("output") or []:
                            if it.get("type") == "message":
                                text = "\n\n".join(c.get("text", "") for c in it.get("content") or [] if isinstance(c, dict))
                                if text:
                                    answered = True
                                    yield {"type": "answer", "text": text}
                    if ev == "response.incomplete" and not answered:
                        yield {"type": "answer", "text": "Genie needs more input to continue this question."}
                    break
                if not ev or not ev.startswith("response.output_item"):
                    continue
                item = data.get("item") or {}
                itype = item.get("type")
                done = ev.endswith(".done")

                if itype == "reasoning" and done:
                    text = " ".join(c.get("text", "") for c in (item.get("content") or []) + (item.get("summary") or [])
                                    if isinstance(c, dict)).strip()
                    if text and item.get("id") not in seen_plan:
                        seen_plan.add(item.get("id"))
                        yield {"type": "plan", "text": text}

                elif itype == "function_call" and done:
                    call_id = item.get("call_id") or item.get("id")
                    if call_id in steps:
                        continue
                    try:
                        args = json.loads(item.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    sql = args.get("sql") or args.get("query") or ""
                    step = {"call_id": call_id, "name": item.get("name"), "title": args.get("title") or "SQL step",
                            "sql": sql, **classify_sql(sql), "status": "running", "t": round(time.time() - t0, 1)}
                    steps[call_id] = step
                    yield {"type": "step", "step": step}

                elif itype == "function_call_output" and done:
                    call_id = item.get("call_id") or (item.get("id") or "").removesuffix("_output")
                    step = steps.get(call_id)
                    if not step:
                        continue
                    statement_id = (item.get("metadata") or {}).get("statement_id")
                    status = item.get("status") or "completed"
                    try:
                        enriched = _enrich_step(step, statement_id)
                    except Exception as exc:
                        log.exception("Step enrichment failed for %s", call_id)
                        enriched = {"columns": [], "rows": [], "row_count": 0, "enrich_error": str(exc)[:300]}
                    if enriched.get("sql_error"):
                        status = "failed"
                    step.update(status="done" if status == "completed" else status, statement_id=statement_id,
                                preview=item.get("output") if not enriched.get("rows") else None,
                                t_done=round(time.time() - t0, 1), **enriched)
                    yield {"type": "step_done", "step": step}

                elif itype == "message" and done:
                    text = "\n\n".join(c.get("text", "") for c in item.get("content") or [] if isinstance(c, dict))
                    if text:
                        answered = True
                        yield {"type": "answer", "text": text}
    except requests.RequestException as exc:
        log.exception("Genie stream failed")
        yield {"type": "error", "message": f"Genie request failed: {exc}", "conversation_id": conversation_id}
        return

    yield {"type": "done", "conversation_id": conversation_id, "elapsed_s": round(time.time() - t0, 1),
           "space_id": GENIE_SPACE_ID}


def space_info() -> dict[str, Any]:
    if not GENIE_SPACE_ID:
        return {"space_id": None}
    try:
        sp = _client().api_client.do("GET", f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}")
        return {"space_id": GENIE_SPACE_ID, "title": sp.get("title"), "warehouse_id": sp.get("warehouse_id")}
    except Exception as exc:
        return {"space_id": GENIE_SPACE_ID, "error": str(exc)[:200]}
