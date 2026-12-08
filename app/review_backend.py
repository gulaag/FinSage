"""Analyst review workflow backed by Lakebase (Databricks managed Postgres).

An analyst marks a Genie answer 確認済み (verified) or 要フォロー (needs follow-up), with an optional
note. The verdict, the question, and the exact evidence the answer cited (paragraph chunk ids,
filing ids, SEC EDGAR URLs, tickers, fiscal years) are upserted into analyst.reviews; every save
is also appended to analyst.review_events as an audit trail. Schema: databricks/lakebase/001_reviews.sql.

Connection
  Databricks App: the `postgres` app resource injects PGHOST / PGPORT / PGDATABASE / PGUSER /
  PGSSLMODE, and app.yaml maps LAKEBASE_ENDPOINT (valueFrom: postgres) to the compute endpoint
  path. The app's service principal mints a Lakebase OAuth token for that endpoint.
  Local dev: same code path as the signed-in user (DATABRICKS_CONFIG_PROFILE); host and user are
  resolved from the endpoint and the current user.
  Tokens live ~1h and are checked only at login, so the pool mints (or reuses a cached, not yet
  expiring) token whenever it opens a new physical connection.

Endpoints (mounted by server.py)
  POST /api/reviews           upsert a verdict (natural key: Genie conversation + question hash)
  GET  /api/reviews           list, newest first; optional status / conversation_id filters
  GET  /api/reviews/summary   counts by status, follow-up tickers, Lakebase location
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from typing import Any, List, Literal, Optional

import psycopg
from databricks.sdk import WorkspaceClient
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field, field_validator

log = logging.getLogger("finsage-app.reviews")

DEFAULT_ENDPOINT = "projects/finsage-reviews/branches/production/endpoints/primary"
ENDPOINT = os.getenv("LAKEBASE_ENDPOINT") or DEFAULT_ENDPOINT
DATABASE = os.getenv("PGDATABASE") or os.getenv("LAKEBASE_DATABASE", "finsage")
TOKEN_REFRESH_MARGIN_S = 300
ANSWER_EXCERPT_CHARS = 1200

STATUSES = ("確認済み", "要フォロー")

router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
# Connection pool with OAuth token rotation
# ─────────────────────────────────────────────────────────────────────────────

class _Lakebase:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ws: Optional[WorkspaceClient] = None
        self._pool: Optional[ConnectionPool] = None
        self._token: Optional[str] = None
        self._token_exp = 0.0
        self.host: Optional[str] = None
        self.user: Optional[str] = None

    def _client(self) -> WorkspaceClient:
        if self._ws is None:
            self._ws = WorkspaceClient()
        return self._ws

    def token(self) -> str:
        with self._lock:
            if self._token is None or time.time() >= self._token_exp - TOKEN_REFRESH_MARGIN_S:
                cred = self._client().postgres.generate_database_credential(endpoint=ENDPOINT)
                exp = getattr(cred.expire_time, "seconds", None)
                self._token = cred.token
                self._token_exp = float(exp) if exp else time.time() + 3600
                log.info("Minted Lakebase OAuth token (expires in %ds)", int(self._token_exp - time.time()))
            return self._token

    def pool(self) -> ConnectionPool:
        if self._pool is not None:
            return self._pool
        with self._lock:
            if self._pool is None:
                w = self._client()
                self.host = os.getenv("PGHOST") or w.postgres.get_endpoint(ENDPOINT).status.hosts.host
                self.user = os.getenv("PGUSER") or w.current_user.me().user_name
                lakebase = self

                class _OAuthConnection(psycopg.Connection):
                    @classmethod
                    def connect(cls, conninfo: str = "", **kwargs: Any):  # type: ignore[override]
                        kwargs["password"] = lakebase.token()
                        return super().connect(conninfo, **kwargs)

                self._pool = ConnectionPool(
                    conninfo=psycopg.conninfo.make_conninfo(
                        host=self.host, port=os.getenv("PGPORT", "5432"), dbname=DATABASE,
                        user=self.user, sslmode=os.getenv("PGSSLMODE", "require"),
                        application_name=os.getenv("PGAPPNAME", "finsage"), connect_timeout=20,
                    ),
                    connection_class=_OAuthConnection,
                    kwargs={"row_factory": dict_row},
                    min_size=0,
                    max_size=4,
                    max_idle=240,
                    check=ConnectionPool.check_connection,
                    open=True,
                    name="lakebase-reviews",
                )
                log.info("Lakebase pool ready: %s db=%s user=%s", self.host, DATABASE, self.user)
        return self._pool

    def location(self) -> dict:
        project, _, rest = ENDPOINT.removeprefix("projects/").partition("/branches/")
        branch = rest.split("/endpoints/")[0]
        return {"engine": "Lakebase Postgres", "project": project, "branch": branch,
                "database": DATABASE, "table": "analyst.reviews"}


LB = _Lakebase()


def _run(fn):
    """One retry for connections the server closed (compute scaled to zero, idle timeout)."""
    for attempt in (1, 2):
        try:
            with LB.pool().connection() as conn:
                return fn(conn)
        except psycopg.OperationalError:
            if attempt == 2:
                raise
            log.warning("Lakebase connection dropped; retrying once", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

def normalize_question(q: str) -> str:
    return " ".join(q.split())


def question_hash(q: str) -> str:
    return hashlib.sha256(normalize_question(q).encode("utf-8")).hexdigest()


def _dedupe(xs: list) -> list:
    return list(dict.fromkeys(xs))


class ReviewIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    answer_excerpt: str = Field("", max_length=20000)
    status: Literal["確認済み", "要フォロー"]
    note: str = Field("", max_length=2000)
    tickers: List[str] = Field(default_factory=list, max_length=50)
    fiscal_years: List[int] = Field(default_factory=list, max_length=50)
    cited_chunk_ids: List[str] = Field(default_factory=list, max_length=200)
    cited_filing_ids: List[str] = Field(default_factory=list, max_length=200)
    sec_urls: List[str] = Field(default_factory=list, max_length=200)
    genie_conversation_id: str = Field(..., min_length=1, max_length=128)
    genie_space_id: str = Field("", max_length=64)

    @field_validator("tickers")
    @classmethod
    def _tickers(cls, v: List[str]) -> List[str]:
        out = [t.strip().upper() for t in v if t and t.strip()]
        bad = [t for t in out if len(t) > 10 or not t.replace(".", "").isalnum()]
        if bad:
            raise ValueError(f"invalid tickers: {bad[:3]}")
        return _dedupe(out)

    @field_validator("fiscal_years")
    @classmethod
    def _years(cls, v: List[int]) -> List[int]:
        if any(y < 1990 or y > 2100 for y in v):
            raise ValueError("fiscal_years must be between 1990 and 2100")
        return sorted(set(v))

    @field_validator("cited_chunk_ids")
    @classmethod
    def _chunks(cls, v: List[str]) -> List[str]:
        out = [c.strip().lower() for c in v if c and c.strip()]
        if any(len(c) != 64 or any(ch not in "0123456789abcdef" for ch in c) for c in out):
            raise ValueError("cited_chunk_ids must be 64-char hex chunk ids")
        return _dedupe(out)

    @field_validator("cited_filing_ids")
    @classmethod
    def _filings(cls, v: List[str]) -> List[str]:
        out = [f.strip() for f in v if f and f.strip()]
        if any(len(f) > 128 for f in out):
            raise ValueError("filing ids are at most 128 chars")
        return _dedupe(out)

    @field_validator("sec_urls")
    @classmethod
    def _urls(cls, v: List[str]) -> List[str]:
        out = [u.strip() for u in v if u and u.strip()]
        if any(not u.startswith("https://www.sec.gov/") or len(u) > 512 for u in out):
            raise ValueError("sec_urls must be https://www.sec.gov/ links")
        return _dedupe(out)


def _reviewer(request: Request) -> str:
    h = request.headers
    return (h.get("x-forwarded-email") or h.get("x-forwarded-preferred-username") or "analyst")[:256]


def _jsonable(row: dict) -> dict:
    out = dict(row)
    out["id"] = str(out["id"])
    for k in ("created_at", "updated_at"):
        if out.get(k) is not None:
            out[k] = out[k].isoformat()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

_UPSERT = """
INSERT INTO analyst.reviews AS r (
    reviewer, question, question_hash, answer_excerpt, status, note, tickers, fiscal_years,
    cited_chunk_ids, cited_filing_ids, sec_urls, genie_conversation_id, genie_space_id)
VALUES (%(reviewer)s, %(question)s, %(question_hash)s, %(answer_excerpt)s, %(status)s, %(note)s,
        %(tickers)s, %(fiscal_years)s, %(cited_chunk_ids)s, %(cited_filing_ids)s, %(sec_urls)s,
        %(genie_conversation_id)s, %(genie_space_id)s)
ON CONFLICT ON CONSTRAINT reviews_answer_key DO UPDATE SET
    reviewer = EXCLUDED.reviewer,
    question = EXCLUDED.question,
    answer_excerpt = EXCLUDED.answer_excerpt,
    status = EXCLUDED.status,
    note = EXCLUDED.note,
    tickers = EXCLUDED.tickers,
    fiscal_years = EXCLUDED.fiscal_years,
    cited_chunk_ids = EXCLUDED.cited_chunk_ids,
    cited_filing_ids = EXCLUDED.cited_filing_ids,
    sec_urls = EXCLUDED.sec_urls,
    genie_space_id = EXCLUDED.genie_space_id,
    updated_at = now(),
    revision = r.revision + 1
RETURNING r.*, (xmax = 0) AS inserted
"""

_COLUMNS = """id, created_at, updated_at, reviewer, question, answer_excerpt, status, note, tickers,
    fiscal_years, cited_chunk_ids, cited_filing_ids, sec_urls, genie_conversation_id, genie_space_id, revision"""


def _error(exc: Exception, what: str) -> JSONResponse:
    log.exception("%s failed", what)
    return JSONResponse({"error": f"{what} failed: {type(exc).__name__}: {str(exc)[:300]}"}, status_code=503)


@router.post("/api/reviews")
def api_reviews_upsert(review: ReviewIn, request: Request) -> JSONResponse:
    params = review.model_dump()
    params["question"] = normalize_question(review.question)
    params["question_hash"] = question_hash(review.question)
    params["answer_excerpt"] = review.answer_excerpt.strip()[:ANSWER_EXCERPT_CHARS]
    params["note"] = review.note.strip()
    params["genie_space_id"] = review.genie_space_id or os.getenv("FINSAGE_GENIE_SPACE_ID", "")
    params["reviewer"] = _reviewer(request)

    def tx(conn: psycopg.Connection) -> dict:
        with conn.transaction():
            row = conn.execute(_UPSERT, params).fetchone()
            conn.execute(
                "INSERT INTO analyst.review_events (review_id, reviewer, status, note) VALUES (%s, %s, %s, %s)",
                (row["id"], row["reviewer"], row["status"], row["note"]),
            )
        return row

    try:
        row = _run(tx)
    except Exception as exc:
        return _error(exc, "Saving the review to Lakebase")
    row.pop("question_hash", None)
    return JSONResponse({"review": _jsonable(row), "lakebase": LB.location()})


@router.get("/api/reviews")
def api_reviews_list(
    status: Optional[Literal["確認済み", "要フォロー"]] = Query(None),
    conversation_id: Optional[str] = Query(None, max_length=128),
    limit: int = Query(100, ge=1, le=500),
) -> JSONResponse:
    where, args = [], []
    if status:
        where.append("status = %s")
        args.append(status)
    if conversation_id:
        where.append("genie_conversation_id = %s")
        args.append(conversation_id)
    q = (f"SELECT {_COLUMNS} FROM analyst.reviews"
         + (f" WHERE {' AND '.join(where)}" if where else "")
         + " ORDER BY updated_at DESC LIMIT %s")
    args.append(limit)
    t0 = time.time()
    try:
        rows = _run(lambda conn: conn.execute(q, args).fetchall())
    except Exception as exc:
        return _error(exc, "Reading reviews from Lakebase")
    return JSONResponse({"reviews": [_jsonable(r) for r in rows], "lakebase": LB.location(),
                         "query_ms": int((time.time() - t0) * 1000)})


@router.get("/api/reviews/summary")
def api_reviews_summary() -> JSONResponse:
    def q(conn: psycopg.Connection) -> dict:
        counts = {r["status"]: r["n"] for r in conn.execute(
            "SELECT status, count(*) AS n FROM analyst.reviews GROUP BY status").fetchall()}
        follow = conn.execute(
            "SELECT t AS ticker, count(*) AS n FROM analyst.reviews, unnest(tickers) AS t "
            "WHERE status = '要フォロー' GROUP BY t ORDER BY n DESC, t LIMIT 10").fetchall()
        events = conn.execute("SELECT count(*) AS n FROM analyst.review_events").fetchone()["n"]
        return {"counts": {s: counts.get(s, 0) for s in STATUSES}, "follow_up_tickers": follow,
                "events": events}

    try:
        out = _run(q)
    except Exception as exc:
        return _error(exc, "Reading the review summary from Lakebase")
    return JSONResponse({**out, "lakebase": LB.location()})
