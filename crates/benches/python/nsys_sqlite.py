import json
import sqlite3
import sys
from pathlib import Path


def extract(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def rows(table, fields, suffix=""):
        if table not in tables:
            return []
        return list(db.execute(f"SELECT {fields} FROM {table} {suffix}"))

    labels = dict(rows("StringIds", "id, value"))
    nvtx = [
        [start, end, tid, text or labels.get(text_id, "")]
        for start, end, tid, text, text_id in rows(
            "NVTX_EVENTS", "start, end, globalTid, text, textId",
            "WHERE end > start AND globalTid IS NOT NULL",
        )
        if (text or labels.get(text_id) or "").startswith("modurl.phase.")
    ]
    calls = []
    for api in ("DRIVER", "RUNTIME"):
        calls.extend(rows(
            f"CUPTI_ACTIVITY_KIND_{api}", "start, end, globalTid, correlationId",
            "WHERE end >= start AND globalTid IS NOT NULL AND correlationId IS NOT NULL",
        ))
    gpu = []
    for kind in ("kernel", "memcpy", "memset"):
        gpu.extend([*row, kind] for row in rows(
            f"CUPTI_ACTIVITY_KIND_{kind.upper()}", "start, end, globalPid, correlationId",
            "WHERE end > start",
        ))
    diagnostics = [text for (text,) in rows("DIAGNOSTIC_EVENT", "text") if text]
    return dict(nvtx=nvtx, calls=calls, gpu=gpu, diagnostics=diagnostics)


with sqlite3.connect(f"{Path(sys.argv[1]).resolve().as_uri()}?mode=ro", uri=True) as db:
    json.dump(extract(db), sys.stdout, separators=(",", ":"))
