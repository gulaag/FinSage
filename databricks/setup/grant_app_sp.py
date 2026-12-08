"""Grants the FinSage app's service principal its Unity Catalog privileges (no DDL, idempotent).

Applies databricks/sql/genie/08_app_grants.sql and the GRANT statements of 10_access_control.sql with
:app_sp bound to the given principal. Run it after anything that re-creates the views or functions
(02, 04, 05, 10), or after creating the app in a new workspace.

    .venv/bin/python databricks/setup/grant_app_sp.py --profile DEFAULT --warehouse-id <id> [--app-sp <client id>]
"""

from __future__ import annotations

import argparse

from databricks.sdk import WorkspaceClient

from setup_genie_layer import resolve_app_sp, verify
from sql_runner import SqlRunner


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="DEFAULT")
    ap.add_argument("--warehouse-id", required=True)
    ap.add_argument("--app", default="finsage")
    ap.add_argument("--app-sp", help="service_principal_client_id (default: looked up from --app)")
    args = ap.parse_args()

    w = WorkspaceClient(profile=args.profile)
    app_sp = resolve_app_sp(w, args.app, args.app_sp)
    if not app_sp:
        raise SystemExit(f"app {args.app} not found; pass --app-sp")
    sql = SqlRunner(w, args.warehouse_id)
    print(f"granting to {app_sp}")
    sql.run_file("genie/08_app_grants.sql", {"app_sp": app_sp})
    sql.run_file("genie/10_access_control.sql", {"app_sp": app_sp}, only_with="app_sp")
    verify(sql, app_sp)


if __name__ == "__main__":
    main()
