"""Validates the 12 feature files of the v4 extraction: row count == set size, logits 36 columns, finite values, feature width, no temp files left."""
import numpy as np
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v4.sets_v4 import get_set

F = PROJECT_ROOT / "ml" / "realworld" / "features"
ok = 0
for s in ("v4_unsupcrop_dev", "v4_unsupcrop_test", "v3_train"):
    n = len(get_set(s)["paths"])
    for m, w in (("vit_rw_v3", 768), ("vit_rw_v2", 768), ("mobilenetv2_rw_v3", None), ("mobilenetv2_rw_v2", None)):
        p = F / f"{s}__{m}.npz"
        d = np.load(p)
        good = len(d["logits"]) == len(d["logits_flip"]) == len(d["feat"]) == n and d["logits"].shape[1] == 36 and all(np.isfinite(d[k]).all() for k in d.files) and (w is None or d["feat"].shape[1] == w)
        ok += good
        print(("OK  " if good else "FAIL"), p.name, "rows", len(d["logits"]), "/", n, "feat", d["feat"].shape[1])
print(f"validated {ok}/12;", "temp files left:", [p.name for p in F.glob("*.tmp.npz")])
