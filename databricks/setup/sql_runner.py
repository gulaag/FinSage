"""Runs the repository's SQL files statement by statement on a SQL warehouse (Statement Execution API).

Statements are split on top-level ';' (quotes, backticks, $$ blocks and -- comments are respected).
Named parameter markers (:app_sp, :data_owner) are bound from `params`; a statement that needs a
parameter whose value is None is skipped and reported, so a layer can be set up before the app exists.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Iterator, Optional

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem, StatementState

REPO = Path(__file__).resolve().parents[2]
SQL_DIR = REPO / "databricks" / "sql"
_TERMINAL = {StatementState.SUCCEEDED, StatementState.FAILED, StatementState.CANCELED, StatementState.CLOSED}
_PARAM = re.compile(r"(?<![:\w]):([A-Za-z_]\w*)")


def split_statements(sql: str) -> list[str]:
    out, buf, i, n = [], [], 0, len(sql)
    while i < n:
        c = sql[i]
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            j = n if j < 0 else j
            buf.append(sql[i:j])
            i = j
        elif sql.startswith("$$", i):
            j = sql.find("$$", i + 2)
            j = n if j < 0 else j + 2
            buf.append(sql[i:j])
            i = j
        elif c in "'\"`":
            j = i + 1
            while j < n and sql[j] != c:
                j += 2 if sql[j] == "\\" else 1
            buf.append(sql[i:j + 1])
            i = j + 1
        elif c == ";":
            out.append("".join(buf))
            buf, i = [], i + 1
        else:
            buf.append(c)
            i += 1
    out.append("".join(buf))
    return [s.strip() for s in out if _code(s)]


def _code(stmt: str) -> str:
    return "\n".join(l for l in stmt.splitlines() if not l.strip().startswith("--")).strip()


def _markers(stmt: str) -> set[str]:
    stripped = re.sub(r"\$\$.*?\$\$", "", stmt, flags=re.S)
    stripped = re.sub(r"'(?:[^'\\]|\\.)*'", "''", stripped)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    return set(_PARAM.findall(stripped))


def _label(stmt: str) -> str:
    return " ".join(_code(stmt).split())[:110]


class SqlRunner:
    def __init__(self, w: WorkspaceClient, warehouse_id: str):
        self.w, self.warehouse_id = w, warehouse_id

    def query(self, statement: str, params: Optional[dict] = None) -> list[list]:
        bound = [StatementParameterListItem(name=k, value=v) for k, v in (params or {}).items()]
        r = self.w.statement_execution.execute_statement(
            statement=statement, warehouse_id=self.warehouse_id, parameters=bound or None, wait_timeout="50s")
        while r.status.state not in _TERMINAL:
            time.sleep(3)
            r = self.w.statement_execution.get_statement(r.statement_id)
        if r.status.state != StatementState.SUCCEEDED:
            msg = r.status.error.message if r.status.error else r.status.state.value
            raise RuntimeError(f"{_label(statement)}\n  -> {msg}")
        rows = list(r.result.data_array or []) if r.result else []
        chunk = r.result.next_chunk_index if r.result else None
        while chunk is not None:
            part = self.w.statement_execution.get_statement_result_chunk_n(r.statement_id, chunk)
            rows += part.data_array or []
            chunk = part.next_chunk_index
        return rows

    def statements(self, rel_path: str) -> Iterator[str]:
        yield from split_statements((SQL_DIR / rel_path).read_text(encoding="utf-8"))

    def run_file(self, rel_path: str, params: Optional[dict] = None, only_with: Optional[str] = None) -> None:
        """Runs every statement of a file; with only_with, only statements using that parameter."""
        params = params or {}
        t0, ran, skipped = time.time(), 0, 0
        for stmt in self.statements(rel_path):
            needed = _markers(stmt)
            if only_with and only_with not in needed:
                continue
            missing = sorted(p for p in needed if params.get(p) is None)
            if missing:
                print(f"    skip ({', '.join(missing)} not set): {_label(stmt)}")
                skipped += 1
                continue
            self.query(stmt, {k: params[k] for k in needed})
            ran += 1
        print(f"  {rel_path}: {ran} statement(s) in {time.time() - t0:.0f}s" + (f", {skipped} skipped" if skipped else ""))
