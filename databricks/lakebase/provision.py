"""Provision the Lakebase (Autoscaling Postgres) backing the FinSage analyst review workflow.

Idempotent. Every step checks before it creates:
  1. project   projects/finsage-reviews  (pg17, 0.5-1 CU, scale to zero after 5 min idle)
  2. database  finsage on the default `production` branch, owned by the caller's Postgres role
  3. role      OAuth Postgres role for the Databricks App service principal (optional)
  4. schema    databricks/lakebase/001_reviews.sql applied as the caller
  5. grants    least privilege for the app role: read/insert/update reviews, read/insert events

Usage:
  DATABRICKS_CONFIG_PROFILE=DEFAULT python databricks/lakebase/provision.py \
      --app-sp c69b7aee-697a-4418-82ed-11ed9f012d92
"""

from __future__ import annotations

import argparse
from pathlib import Path

import psycopg
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service import postgres as pg
from psycopg import sql

HERE = Path(__file__).resolve().parent


def ensure_project(w: WorkspaceClient, project_id: str) -> str:
    name = f"projects/{project_id}"
    try:
        w.postgres.get_project(name)
        print(f"project   {name} exists")
    except NotFound:
        w.postgres.create_project(
            project=pg.Project(spec=pg.ProjectSpec(
                display_name="FinSage analyst reviews",
                pg_version=17,
                default_endpoint_settings=pg.ProjectDefaultEndpointSettings(
                    autoscaling_limit_min_cu=0.5,
                    autoscaling_limit_max_cu=1.0,
                    suspend_timeout_duration="300s",
                ),
            )),
            project_id=project_id,
        ).wait()
        print(f"project   {name} created")
    return name


def find_role(w: WorkspaceClient, branch: str, postgres_role: str) -> pg.Role | None:
    for r in w.postgres.list_roles(branch):
        if r.status and r.status.postgres_role == postgres_role:
            return r
    return None


def ensure_database(w: WorkspaceClient, branch: str, db: str, owner_role: str) -> None:
    for d in w.postgres.list_databases(branch):
        if d.status and d.status.postgres_database == db:
            print(f"database  {db} exists")
            return
    w.postgres.create_database(
        parent=branch,
        database=pg.Database(spec=pg.DatabaseDatabaseSpec(postgres_database=db, role=owner_role)),
        database_id=db,
    ).wait()
    print(f"database  {db} created")


def ensure_sp_role(w: WorkspaceClient, branch: str, client_id: str) -> None:
    if find_role(w, branch, client_id):
        print(f"role      {client_id} exists")
        return
    w.postgres.create_role(
        parent=branch,
        role=pg.Role(spec=pg.RoleRoleSpec(
            postgres_role=client_id,
            identity_type=pg.RoleIdentityType.SERVICE_PRINCIPAL,
            auth_method=pg.RoleAuthMethod.LAKEBASE_OAUTH_V1,
        )),
    ).wait()
    print(f"role      {client_id} created")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="finsage-reviews")
    ap.add_argument("--branch", default="production")
    ap.add_argument("--endpoint", default="primary")
    ap.add_argument("--database", default="finsage")
    ap.add_argument("--app-sp", default=None, help="Databricks App service principal client id")
    args = ap.parse_args()

    w = WorkspaceClient()
    me = w.current_user.me().user_name
    project = ensure_project(w, args.project)
    branch = f"{project}/branches/{args.branch}"
    endpoint = f"{branch}/endpoints/{args.endpoint}"

    owner = find_role(w, branch, me)
    if owner is None:
        raise SystemExit(f"No Postgres role for {me} on {branch}; the project owner's role is created automatically.")
    ensure_database(w, branch, args.database, owner.name)
    if args.app_sp:
        ensure_sp_role(w, branch, args.app_sp)

    host = w.postgres.get_endpoint(endpoint).status.hosts.host
    token = w.postgres.generate_database_credential(endpoint=endpoint).token
    with psycopg.connect(host=host, port=5432, dbname=args.database, user=me, password=token,
                         sslmode="require", connect_timeout=30, autocommit=True) as conn:
        conn.execute((HERE / "001_reviews.sql").read_text(encoding="utf-8"))
        print("schema    001_reviews.sql applied")
        if args.app_sp:
            role = sql.Identifier(args.app_sp)
            for stmt in (
                sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(args.database), role),
                sql.SQL("GRANT USAGE ON SCHEMA analyst TO {}").format(role),
                sql.SQL("GRANT SELECT, INSERT, UPDATE ON analyst.reviews TO {}").format(role),
                sql.SQL("GRANT SELECT, INSERT ON analyst.review_events TO {}").format(role),
            ):
                conn.execute(stmt)
            print(f"grants    applied to {args.app_sp}")
        n = conn.execute("SELECT count(*) FROM analyst.reviews").fetchone()[0]
    print(f"ready     host={host} db={args.database} reviews={n}")


if __name__ == "__main__":
    main()
