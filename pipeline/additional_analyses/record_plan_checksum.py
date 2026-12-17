"""Record the MD5 checksum and the time of an analysis plan before any result is computed.

python record_plan_checksum.py PLAN_FILE OUT_JSON
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

from ab_inputs import need


def main(plan, out):
    plan, out = need(plan, "plan"), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists: the checksum of a plan is recorded once")
    data = plan.read_bytes()
    rec = {"plan": plan.name, "md5": hashlib.md5(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
           "recorded_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "file_modified_at": datetime.datetime.fromtimestamp(plan.stat().st_mtime).astimezone().isoformat(timespec="seconds")}
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
