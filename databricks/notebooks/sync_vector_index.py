# Databricks notebook source
# ==============================================================================
# FinSage | Vector Search index sync (job task)
# Triggers one sync of a TRIGGERED Delta Sync index, blocks until the index's sync
# pipeline update finishes, then checks that the index holds every source row.
# Uses the REST-backed databricks-sdk client, not databricks-vectorsearch (whose
# idx.sync() can block forever).
# ==============================================================================

# COMMAND ----------

dbutils.widgets.text("index_name", "main.finsage_gold.filing_chunks_hybrid_index", "Vector Search index")
dbutils.widgets.text("timeout_minutes", "60", "Timeout (minutes)")

INDEX_NAME = dbutils.widgets.get("index_name")
TIMEOUT_S = int(dbutils.widgets.get("timeout_minutes")) * 60
POLL_S = 15

# COMMAND ----------

import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.pipelines import UpdateInfoState

w = WorkspaceClient()
index = w.vector_search_indexes.get_index(INDEX_NAME)
spec = index.delta_sync_index_spec
if spec is None or spec.pipeline_id is None:
    raise ValueError(f"{INDEX_NAME} is not a Delta Sync index")
PIPELINE_ID, SOURCE_TABLE = spec.pipeline_id, spec.source_table
print(f"[INDEX] {INDEX_NAME} | source={SOURCE_TABLE} | pipeline={PIPELINE_ID} | rows={index.status.indexed_row_count}")


def latest_update():
    updates = w.pipelines.list_updates(pipeline_id=PIPELINE_ID, max_results=1).updates or []
    return updates[0] if updates else None


TERMINAL = {UpdateInfoState.COMPLETED, UpdateInfoState.FAILED, UpdateInfoState.CANCELED}
previous = latest_update()
if previous is not None and previous.state not in TERMINAL:
    print(f"[SYNC] update {previous.update_id} already {previous.state.value}; waiting for it first")
    deadline = time.time() + TIMEOUT_S
    while latest_update().state not in TERMINAL:
        if time.time() > deadline:
            raise TimeoutError(f"Pre-existing sync {previous.update_id} did not finish in time")
        time.sleep(POLL_S)
    previous = latest_update()

started = time.time()
w.vector_search_indexes.sync_index(index_name=INDEX_NAME)
print(f"[SYNC] triggered (previous update: {previous.update_id if previous else None})")

# COMMAND ----------

update = None
while True:
    if time.time() - started > TIMEOUT_S:
        raise TimeoutError(f"Sync of {INDEX_NAME} did not finish within {TIMEOUT_S // 60} min")
    candidate = latest_update()
    if candidate is not None and (previous is None or candidate.update_id != previous.update_id):
        update = candidate
        if update.state in TERMINAL:
            break
    time.sleep(POLL_S)

elapsed = round(time.time() - started)
print(f"[SYNC] update {update.update_id} -> {update.state.value} after {elapsed}s")
if update.state != UpdateInfoState.COMPLETED:
    raise RuntimeError(f"Sync pipeline update {update.update_id} ended {update.state.value}")

# COMMAND ----------

source_rows = spark.table(SOURCE_TABLE).count()
deadline = time.time() + 10 * 60
while True:
    status = w.vector_search_indexes.get_index(INDEX_NAME).status
    if status.ready and status.indexed_row_count == source_rows:
        break
    if time.time() > deadline:
        raise RuntimeError(
            f"{INDEX_NAME} holds {status.indexed_row_count} rows, source {SOURCE_TABLE} has {source_rows}"
        )
    time.sleep(POLL_S)

print(f"[OK] {INDEX_NAME}: {status.indexed_row_count} indexed rows = {source_rows} source rows")
dbutils.notebook.exit(f"update={update.update_id} state={update.state.value} indexed_rows={status.indexed_row_count}")
