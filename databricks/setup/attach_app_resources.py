"""Attaches the FinSage app's resources: sql-warehouse, genie-space and postgres (Lakebase Autoscaling).

The Databricks CLI (v0.291) and its bundle schema do not know the `postgres` app resource type, so it
goes through the Apps API directly (POST /api/2.0/apps/{name}/update, update_mask=resources). The
call is made only when the app's resources differ from the desired set; other resources the app
already has are kept. Payload shape: databricks/lakebase/app_resources.json.

    .venv/bin/python databricks/setup/attach_app_resources.py --profile DEFAULT \
        --warehouse-id <id> --space-id <genie space id> [--app finsage] [--lakebase-project finsage-reviews]
"""

from __future__ import annotations

import argparse
import json

from databricks.sdk import WorkspaceClient


def desired_resources(warehouse_id: str, space_id: str, project: str, branch: str, database: str) -> list[dict]:
    branch_path = f"projects/{project}/branches/{branch}"
    return [
        {"name": "sql-warehouse", "sql_warehouse": {"id": warehouse_id, "permission": "CAN_USE"}},
        {"name": "genie-space", "genie_space": {"name": "FinSage", "space_id": space_id, "permission": "CAN_RUN"}},
        {"name": "postgres", "postgres": {"branch": branch_path, "database": f"{branch_path}/databases/{database}",
                                          "permission": "CAN_CONNECT_AND_CREATE"}},
    ]


def attach(w: WorkspaceClient, app: str, warehouse_id: str, space_id: str, project: str,
           branch: str = "production", database: str = "finsage") -> None:
    current = w.api_client.do("GET", f"/api/2.0/apps/{app}").get("resources") or []
    wanted = desired_resources(warehouse_id, space_id, project, branch, database)
    names = {r["name"] for r in wanted}
    merged = [r for r in current if r["name"] not in names] + wanted

    def key(rs: list[dict]) -> list[str]:
        return sorted(json.dumps(r, sort_keys=True) for r in rs)

    if key(merged) == key(current):
        print(f"  app {app} resources unchanged: {', '.join(r['name'] for r in current)}")
        return
    w.api_client.do("POST", f"/api/2.0/apps/{app}/update",
                    body={"update_mask": "resources", "app": {"resources": merged}})
    after = w.api_client.do("GET", f"/api/2.0/apps/{app}").get("resources") or []
    print(f"  app {app} resources updated: {', '.join(r['name'] for r in after)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="DEFAULT")
    ap.add_argument("--app", default="finsage")
    ap.add_argument("--warehouse-id", required=True)
    ap.add_argument("--space-id", required=True)
    ap.add_argument("--lakebase-project", default="finsage-reviews")
    ap.add_argument("--branch", default="production")
    ap.add_argument("--database", default="finsage")
    args = ap.parse_args()
    attach(WorkspaceClient(profile=args.profile), args.app, args.warehouse_id, args.space_id,
           args.lakebase_project, args.branch, args.database)


if __name__ == "__main__":
    main()
