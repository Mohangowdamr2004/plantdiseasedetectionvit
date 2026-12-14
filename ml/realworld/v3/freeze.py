"""
freeze.py (locked-test protocol, docs/REALWORLD_LOCKED_TEST_SET.md rule 5)
--------------------------------------------------------------------------
Writes ml/realworld/locked_eval/frozen.json: the hashes of every candidate policy file (ml/reports/realworld_v3/policy_<tag>.json: view, temperatures, tau, thresholds), of the checkpoints they use,
of the partition file and of the code that decides the result. Refuses to run if the locked set has ever been opened (access.log exists) or if frozen.json already exists.
After this file exists the policies must not change: ml.realworld.v3.evaluate_v3 --stage locked verifies the hashes and evaluates each tag ONCE.

    python -m ml.realworld.v3.freeze --tags vit_v2 vit_v3 mnv2_v2 mnv2_v3 cnn_v2 cnn_v3 vit_v2v3
"""
import argparse
import json
import time

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v3.evaluate_v3 import PART, REP, ckpt_file, sha

LOCKED = PROJECT_ROOT / "ml" / "realworld" / "locked_eval"
CODE = ["ml/realworld/v3/evaluate_v3.py", "ml/realworld/sets.py", "ml/realworld/v3/build_partitions.py", "ml/realworld/train_v3.py", "ml/realworld/metrics.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--selection-rule", default="")
    a = ap.parse_args()
    LOCKED.mkdir(parents=True, exist_ok=True)
    if (LOCKED / "access.log").exists() or (LOCKED / "frozen.json").exists():
        raise SystemExit("REFUSED: the locked set was already opened or a freeze already exists")
    pols = {}
    for t in a.tags:
        pf = REP / f"policy_{t}.json"
        p = json.load(open(pf, encoding="utf-8"))
        pols[t] = {"policy_sha256": sha(pf), "models": p["models"], "checkpoints_sha256": {m: sha(ckpt_file(m)) for m in p["models"]}, "tau": p["tau"], "view": p["view"], "temperatures": p["temperatures"]}
    fr = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "partition_sha256": sha(PART), "policies": pols, "code_sha256": {c: sha(PROJECT_ROOT / c) for c in CODE},
          "selection_rule": a.selection_rule, "locked_test_opened_before_freeze": False}
    json.dump(fr, open(LOCKED / "frozen.json", "w", encoding="utf-8"), indent=1)
    print("frozen", list(pols), "partition", fr["partition_sha256"][:12])


if __name__ == "__main__":
    main()
