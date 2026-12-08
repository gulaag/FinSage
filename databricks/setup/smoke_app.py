"""Warm-up and smoke test of the deployed FinSage app: GET /api/info, then streams questions through
POST /api/genie/ask exactly as the browser does, and fails unless every question ends with an answer
and no failed step.

    .venv/bin/python databricks/setup/smoke_app.py --profile DEFAULT [--app finsage] ["質問" ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import requests
from databricks.sdk import WorkspaceClient

DEFAULT_QUESTIONS = [
    "Appleの2024年度の売上高は？",
    "NVIDIAの2024年度10-Kに書かれているサプライチェーンリスクは？",
]


def ask(url: str, headers: dict, question: str) -> tuple[bool, str]:
    steps, answer, errors = [], "", []
    with requests.post(f"{url}/api/genie/ask", headers=headers, json={"question": question},
                       stream=True, timeout=300) as r:
        r.encoding = "utf-8"
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:200]}"
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            ev = json.loads(line[5:])
            if ev["type"] == "step_done":
                s = ev["step"]
                steps.append(f"{s.get('kind')}:{s.get('row_count')}")
                if s.get("sql_error"):
                    errors.append(s["sql_error"][:160])
            elif ev["type"] == "answer":
                answer = ev["text"]
            elif ev["type"] == "error":
                errors.append(ev["message"])
    ok = bool(answer) and not errors
    return ok, f"steps={steps} errors={errors or '-'}\n    {answer[:200].replace(chr(10), ' ')}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="DEFAULT")
    ap.add_argument("--app", default="finsage")
    ap.add_argument("questions", nargs="*")
    args = ap.parse_args()

    w = WorkspaceClient(profile=args.profile)
    url = w.apps.get(args.app).url.rstrip("/")
    headers = w.config.authenticate()
    info = requests.get(f"{url}/api/info", headers=headers, timeout=120)
    print(f"{url}/api/info -> {info.status_code} {info.text[:200]}")
    all_ok = info.status_code == 200
    for q in args.questions or DEFAULT_QUESTIONS:
        t0 = time.time()
        ok, detail = ask(url, headers, q)
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'} [{time.time() - t0:.0f}s] {q}\n    {detail}")
    print("ALL PASS" if all_ok else "SOME FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
