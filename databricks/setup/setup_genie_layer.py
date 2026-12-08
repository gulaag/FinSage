"""One ordered, idempotent setup of the FinSage Genie layer on an existing medallion (bronze/silver/gold).

    .venv/bin/python databricks/setup/setup_genie_layer.py --profile DEFAULT --warehouse-id <id>
    .venv/bin/python databricks/setup/setup_genie_layer.py --profile DEFAULT --warehouse-id <id> --only grants verify

Steps (run in this order; every step checks or MERGEs, so a re-run changes nothing):
  sql          01 company directory, 03 chunk embeddings, then the view/function DDL 02, 04, 05 and
               08 (app grants) directly after it: CREATE OR REPLACE VIEW / FUNCTION drops explicit
               grants and comments, so the live app loses access only between 02 and 08 (seconds).
               Then 09 (comments reset by 02), 10 (restricted-list row filter), 06 (hybrid search table).
  vector_search  endpoint finsage_vs_endpoint, indexes filing_chunks_index (legacy agent) and
               filing_chunks_hybrid_index (search_filings_vs); created only when missing.
  sql_vs       07 search_filings_vs (needs the hybrid index), 11 genie_eval_results.
  genie_space  regenerates databricks/genie/finsage_space.json with build_space.py, then creates the
               space or updates it only when its content differs from the live space.
  lakebase     databricks/lakebase/provision.py (project, database, app role, schema, grants).
  app_resources  attaches sql-warehouse, genie-space and postgres to the app (Apps API, update_mask).
  grants       08 + the GRANT statements of 10 for the app service principal (no DDL).
  verify       databricks/sql/checks/genie_refresh_checks.sql, row counts, app principal grants.

The app service principal defaults to the one of --app (databricks apps get finsage). Before the app
exists, steps that need it are skipped; re-run with --only grants lakebase app_resources verify after
the app is created.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Optional

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceDoesNotExist
from databricks.sdk.service import vectorsearch as vs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sql_runner import REPO, SqlRunner  # noqa: E402

GOLD = "main.finsage_gold"
VS_ENDPOINT = "finsage_vs_endpoint"
EMBEDDING_MODEL = "databricks-bge-large-en"
VS_INDEXES = {
    f"{GOLD}.filing_chunks_index": (f"{GOLD}.filing_section_chunks", "chunk_text"),
    f"{GOLD}.filing_chunks_hybrid_index": (f"{GOLD}.filing_chunks_search", "search_text"),
}
SQL_STEP = [
    "genie/01_company_directory.sql",
    "genie/03_filing_chunk_embeddings.sql",
    "genie/02_filing_registry.sql",
    "genie/04_search_filings.sql",
    "genie/05_metric_views.sql",
    "genie/08_app_grants.sql",
    "genie/09_japanese_comments.sql",
    "genie/10_access_control.sql",
    "genie/06_filing_chunks_search.sql",
]
SQL_VS_STEP = ["genie/07_search_filings_vs.sql", "genie/11_genie_eval_results.sql"]
STEPS = ["sql", "vector_search", "sql_vs", "genie_space", "lakebase", "app_resources", "grants", "verify"]
GRANT_OBJECTS = [
    ("TABLE", f"{GOLD}.company_metrics_mv"),
    ("TABLE", f"{GOLD}.company_metrics_quarterly_mv"),
    ("TABLE", f"{GOLD}.filing_registry"),
    ("FUNCTION", f"{GOLD}.search_filings"),
    ("FUNCTION", f"{GOLD}.research_restricted_filter"),
]


def resolve_app_sp(w: WorkspaceClient, app: str, explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    try:
        return w.apps.get(app).service_principal_client_id
    except (NotFound, ResourceDoesNotExist):
        return None


def ensure_vector_search(w: WorkspaceClient) -> None:
    try:
        ep = w.vector_search_endpoints.get_endpoint(VS_ENDPOINT)
        print(f"  endpoint {VS_ENDPOINT} exists ({ep.endpoint_status.state.value if ep.endpoint_status else '?'})")
    except (NotFound, ResourceDoesNotExist):
        print(f"  endpoint {VS_ENDPOINT} creating (several minutes)")
        w.vector_search_endpoints.create_endpoint(name=VS_ENDPOINT, endpoint_type=vs.EndpointType.STANDARD).result()
    for index, (source, column) in VS_INDEXES.items():
        try:
            st = w.vector_search_indexes.get_index(index).status
            print(f"  index {index} exists (ready={st.ready}, rows={st.indexed_row_count})")
        except (NotFound, ResourceDoesNotExist):
            w.vector_search_indexes.create_index(
                name=index, endpoint_name=VS_ENDPOINT, primary_key="chunk_id",
                index_type=vs.VectorIndexType.DELTA_SYNC,
                delta_sync_index_spec=vs.DeltaSyncVectorIndexSpecRequest(
                    source_table=source, pipeline_type=vs.PipelineType.TRIGGERED,
                    embedding_source_columns=[vs.EmbeddingSourceColumn(
                        name=column, embedding_model_endpoint_name=EMBEDDING_MODEL)]))
            print(f"  index {index} created from {source}.{column}; initial sync runs in the background")


def _joined(v) -> str:
    return "".join(v) if isinstance(v, list) else (v or "")


def canonical_space(space: dict) -> dict:
    """Content of a serialized space independent of the server's normalization (line splitting,
    metric views listed under tables, array order)."""
    ds = space.get("data_sources", {})
    ins = space.get("instructions", {})
    tables = {}
    for t in (ds.get("tables") or []) + (ds.get("metric_views") or []):
        cols = sorted(json.dumps(c, sort_keys=True) for c in t.get("column_configs") or [])
        tables[t["identifier"]] = cols
    return {
        "tables": tables,
        "text": sorted(_joined(t.get("content")) for t in ins.get("text_instructions") or []),
        "examples": {e["id"]: (_joined(e.get("question")), _joined(e.get("sql")), _joined(e.get("usage_guidance")))
                     for e in ins.get("example_question_sqls") or []},
        "functions": sorted(f["identifier"] for f in ins.get("sql_functions") or []),
        "samples": {q["id"]: _joined(q.get("question")) for q in space.get("config", {}).get("sample_questions") or []},
        "benchmarks": {b["id"]: (_joined(b.get("question")),
                                 [(a.get("format"), _joined(a.get("content"))) for a in b.get("answer") or []])
                       for b in (space.get("benchmarks") or {}).get("questions") or []},
    }


def find_space(w: WorkspaceClient, title: str) -> Optional[str]:
    matches, token = [], None
    while True:
        page = w.genie.list_spaces(page_size=100, page_token=token)
        matches += [s.space_id for s in page.spaces or [] if s.title == title]
        token = page.next_page_token
        if not token:
            break
    if len(matches) > 1:
        raise SystemExit(f"{len(matches)} Genie spaces are titled {title!r}; pass --space-id")
    return matches[0] if matches else None


def ensure_genie_space(w: WorkspaceClient, warehouse_id: str, space_id: Optional[str], title: str) -> str:
    genie_dir = REPO / "databricks" / "genie"
    subprocess.run([sys.executable, "-W", "ignore", str(genie_dir / "build_space.py")], check=True)
    space_json = (genie_dir / "finsage_space.json").read_text(encoding="utf-8")
    desired = json.loads(space_json)

    space_id = space_id or find_space(w, title)
    if space_id is None:
        created = w.genie.create_space(warehouse_id=warehouse_id, serialized_space=space_json, title=title,
                                       description="FinSage: SEC 10-K/10-Q fact checking for 30 US companies (public data).")
        print(f"  space {created.space_id} created ({title})")
        return created.space_id

    live = w.api_client.do("GET", f"/api/2.0/genie/spaces/{space_id}", query={"include_serialized_space": "true"})
    if canonical_space(json.loads(live["serialized_space"])) == canonical_space(desired) \
            and live.get("warehouse_id") == warehouse_id:
        print(f"  space {space_id} unchanged")
    else:
        w.genie.update_space(space_id, serialized_space=space_json, warehouse_id=warehouse_id)
        print(f"  space {space_id} updated from finsage_space.json")
    return space_id


def run_lakebase(profile: str, app_sp: Optional[str]) -> None:
    cmd = [sys.executable, "-W", "ignore", str(REPO / "databricks" / "lakebase" / "provision.py")]
    if app_sp:
        cmd += ["--app-sp", app_sp]
    subprocess.run(cmd, check=True, env={**os.environ, "DATABRICKS_CONFIG_PROFILE": profile})


def verify(sql: SqlRunner, app_sp: Optional[str]) -> None:
    for stmt in sql.statements("checks/genie_refresh_checks.sql"):
        rows = sql.query(stmt)
        about = stmt.split("SELECT", 1)[0].strip().split("\n\n")[-1]
        about = " ".join(l.strip("- ") for l in about.splitlines())
        print(f"  check {rows[0][0] if rows else '?'}: {about[:100]}")
    counts = sql.query(f"""
        SELECT 'company_directory', count(*) FROM {GOLD}.company_directory
        UNION ALL SELECT 'filing_registry', count(*) FROM {GOLD}.filing_registry
        UNION ALL SELECT 'filing_section_chunks', count(*) FROM {GOLD}.filing_section_chunks
        UNION ALL SELECT 'filing_chunk_embeddings', count(*) FROM {GOLD}.filing_chunk_embeddings
        UNION ALL SELECT 'filing_chunks_search', count(*) FROM {GOLD}.filing_chunks_search
        UNION ALL SELECT 'company_metrics_mv', count(*) FROM (SELECT ticker, fiscal_year, MEASURE(revenue) FROM {GOLD}.company_metrics_mv GROUP BY ALL)
        UNION ALL SELECT 'company_metrics_quarterly_mv', count(*) FROM (SELECT ticker, fiscal_year, fiscal_quarter, MEASURE(revenue) FROM {GOLD}.company_metrics_quarterly_mv GROUP BY ALL)
        UNION ALL SELECT 'research_restricted_list', count(*) FROM {GOLD}.research_restricted_list""")
    print("  rows " + ", ".join(f"{name}={n}" for name, n in counts))
    if app_sp:
        for kind, obj in GRANT_OBJECTS:
            privs = sorted({r[1] for r in sql.query(f"SHOW GRANTS ON {kind} {obj}") if r[0] == app_sp})
            print(f"  grants {app_sp} on {obj}: {', '.join(privs) or 'NONE'}")
            if not privs:
                raise SystemExit(f"app service principal has no grant on {obj}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="DEFAULT")
    ap.add_argument("--warehouse-id", required=True)
    ap.add_argument("--app", default="finsage", help="Databricks App whose service principal gets the grants")
    ap.add_argument("--app-sp", help="app service_principal_client_id (default: looked up from --app)")
    ap.add_argument("--data-owner", help="user exempt from the restricted-list row filter (default: you)")
    ap.add_argument("--space-id", help="Genie space to update (default: the space titled --space-title)")
    ap.add_argument("--space-title", default="FinSage")
    ap.add_argument("--lakebase-project", default="finsage-reviews")
    ap.add_argument("--only", nargs="+", choices=STEPS, help="run only these steps (in the standard order)")
    ap.add_argument("--skip", nargs="+", choices=STEPS, default=[])
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    w = WorkspaceClient(profile=args.profile)
    sql = SqlRunner(w, args.warehouse_id)
    app_sp = resolve_app_sp(w, args.app, args.app_sp)
    params = {"app_sp": app_sp, "data_owner": args.data_owner or w.current_user.me().user_name}
    steps = [s for s in STEPS if (not args.only or s in args.only) and s not in args.skip]
    print(f"workspace {w.config.host} | warehouse {args.warehouse_id} | app {args.app} sp={app_sp or 'not found'}"
          f" | data_owner={params['data_owner']}\nsteps: {' '.join(steps)}")

    space_id = args.space_id
    for step in steps:
        t0 = time.time()
        print(f"[{step}]")
        if step == "sql":
            for f in SQL_STEP:
                sql.run_file(f, params)
        elif step == "vector_search":
            ensure_vector_search(w)
        elif step == "sql_vs":
            for f in SQL_VS_STEP:
                sql.run_file(f, params)
        elif step == "genie_space":
            space_id = ensure_genie_space(w, args.warehouse_id, space_id, args.space_title)
        elif step == "lakebase":
            run_lakebase(args.profile, app_sp)
        elif step == "app_resources":
            if not app_sp:
                print(f"  skip: app {args.app} not found (create it with the bundle first)")
                continue
            from attach_app_resources import attach
            space_id = space_id or find_space(w, args.space_title)
            if space_id is None:
                raise SystemExit("Genie space not found: pass --space-id or run the genie_space step")
            attach(w, args.app, args.warehouse_id, space_id, args.lakebase_project)
        elif step == "grants":
            if not app_sp:
                print(f"  skip: app {args.app} not found")
                continue
            sql.run_file("genie/08_app_grants.sql", params)
            sql.run_file("genie/10_access_control.sql", params, only_with="app_sp")
        elif step == "verify":
            verify(sql, app_sp)
        print(f"  done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
