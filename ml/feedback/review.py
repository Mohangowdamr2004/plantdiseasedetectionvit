"""
review.py -- the ONLY way feedback can become "verified". Command line, run by a human reviewer (no network endpoint, no automation).

    python -m ml.feedback.review list [--status pending]
    python -m ml.feedback.review show <id>
    python -m ml.feedback.review verify <id> --reviewer "<name>" --label "<ONE OF THE 36 CLASSES>" [--note "..."]    (marks verified_incorrect)
    python -m ml.feedback.review reject <id> --reviewer "<name>" [--note "..."]
    python -m ml.feedback.review needs-info <id> --reviewer "<name>" [--note "..."]

A reviewer must look at the stored photograph (backend/instance/feedback_images/<sha256>.jpg, present only if the user consented) and decide the correct
label independently of the model and of the user's claim. `verify` refuses a label equal to the model's prediction. Every action is appended to an audit table.
Nothing here changes any model, threshold or index.
"""

import argparse
import datetime
import json
import sys

from backend.config import Config
from backend.services.feedback_service import FeedbackError, FeedbackService
from ml.common.plantvillage_data import load_class_mapping


def service():
    classes, _ = load_class_mapping()
    return FeedbackService(Config.FEEDBACK_DB, Config.FEEDBACK_IMAGES_DIR, classes)


def fmt(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "-"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--status", choices=["pending", "verified_incorrect", "rejected", "needs_info"])
    sub.add_parser("show").add_argument("id", type=int)
    for name in ("verify", "reject", "needs-info"):
        q = sub.add_parser(name)
        q.add_argument("id", type=int)
        q.add_argument("--reviewer", required=True)
        q.add_argument("--note", default="")
        if name == "verify":
            q.add_argument("--label", required=True)
    a = ap.parse_args(argv)
    svc = service()
    if a.cmd == "list":
        for r in svc.list_all(a.status):
            print(f"#{r['id']:<4} {fmt(r['created_at'])}  {r['status']:19s} predicted={r['predicted_label']:45s} claimed={r['claimed_label']:45s} image={'yes' if r['image_file'] else 'no'}")
        return 0
    if a.cmd == "show":
        r = svc.get(a.id)
        if not r:
            print("not found")
            return 1
        print(json.dumps(r, indent=2))
        print("audit log:")
        for e in svc.audit_log(a.id):
            print("  ", fmt(e["at"]), e["actor"], e["action"], e["details_json"])
        return 0
    try:
        decision = {"verify": "verified_incorrect", "reject": "rejected", "needs-info": "needs_info"}[a.cmd]
        svc.review(a.id, a.reviewer, decision, getattr(a, "label", None), a.note)
        print(f"#{a.id} -> {decision}")
        return 0
    except FeedbackError as exc:
        print("refused:", exc.message)
        return 1


if __name__ == "__main__":
    sys.exit(main())
