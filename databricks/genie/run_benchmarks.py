"""Run the FinSage Genie space benchmarks through the Genie eval-runs API (Beta) and print the scores.

    python databricks/genie/run_benchmarks.py                 # start a run, wait, report
    python databricks/genie/run_benchmarks.py --run-id <id>   # report an existing run

The public API evaluates chat-mode responses: Genie's SQL result set is compared with each benchmark's
gold SQL (GOOD / BAD / NEEDS_REVIEW). Agent-mode benchmark runs (LLM-judged) are started from the
Benchmarks tab of the space UI.
"""

from __future__ import annotations

import argparse
import json
import time

from databricks.sdk import WorkspaceClient

SPACE_ID = "01f1f2b80a001450a27e83fded02f5cc"
TERMINAL = {"DONE", "EVALUATION_CANCELLED", "EVALUATION_TIMEOUT"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id")
    ap.add_argument("--profile", default="DEFAULT")
    ap.add_argument("--out", help="write per-question results as JSON")
    args = ap.parse_args()
    w = WorkspaceClient(profile=args.profile)
    base = f"/api/2.0/genie/spaces/{SPACE_ID}/eval-runs"

    run_id = args.run_id or w.api_client.do("POST", base, body={})["eval_run_id"]
    while True:
        run = w.api_client.do("GET", f"{base}/{run_id}")
        if run["eval_run_status"] in TERMINAL:
            break
        print(f"{run['eval_run_status']}: {run.get('num_done', 0)}/{run['num_questions']} done", flush=True)
        time.sleep(20)

    results, token = [], None
    while True:
        page = w.api_client.do("GET", f"{base}/{run_id}/results",
                               query={"page_size": 100, **({"page_token": token} if token else {})})
        results += page.get("eval_results", [])
        token = page.get("next_page_token")
        if not token:
            break

    details = []
    for r in results:
        d = w.api_client.do("GET", f"{base}/{run_id}/results/{r['result_id']}")
        sql = next((a.get("response") for a in d.get("actual_response") or [] if a.get("response_type") == "SQL"), "")
        details.append({"question": r.get("question"), "benchmark_question_id": r["benchmark_question_id"],
                        "status": d.get("eval_run_status"), "assessment": d.get("assessment"),
                        "reasons": d.get("assessment_reasons") or [], "genie_sql": sql, "raw": d})
    details.sort(key=lambda d: d["benchmark_question_id"])
    for d in details:
        print(f"{d['assessment'] or d['status']:<13} {d['benchmark_question_id']} {d['question']}"
              + (f"  reasons={d['reasons']}" if d["reasons"] else ""))
    good = sum(d["assessment"] == "GOOD" for d in details)
    print(f"\neval_run_id={run_id} status={run['eval_run_status']} GOOD {good}/{len(details)} "
          f"(num_correct={run.get('num_correct')}, needs_review={run.get('num_needs_review')})")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"run": run, "results": details}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
