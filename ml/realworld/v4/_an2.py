import json, numpy as np, collections, csv
from ml.realworld.v3 import evaluate_v3 as E
pol=json.load(open(E.REP/"policy_vit_v3.json")); mids=pol["models"]
man={str(E.PROJECT_ROOT/r["path"]):r for r in csv.DictReader(open(E.PROJECT_ROOT/"ml/realworld/data/manifest.csv",encoding="utf-8"))}
tot=collections.Counter(); conf_=collections.Counter(); pc=collections.defaultdict(collections.Counter)
for name in ("unsup_dev","unsup_test"):
    d=E.load(name,mids,pol["view"])
    P,conf,pred,st=E.states(d,pol["temperatures"],pol["tau"])
    for i,p in enumerate(d["paths"]):
        r=man.get(p) or man.get(p.replace("/","\\"))
        key=(r["dataset"] if r else "?", r["source_category"] if r else "?")
        tot[key]+=1
        if st[i]=="CONFIRMED":
            conf_[key]+=1; pc[key][E.CLASSES[pred[i]]]+=1
for k,v in sorted(conf_.items(), key=lambda x:-x[1])[:30]:
    print(v,"/",tot[k],k, pc[k].most_common(2))
print(sum(conf_.values()),sum(tot.values()))
