import json, collections, numpy as np
from ml.realworld.v4 import fit_gates as G
from ml.realworld.v3 import evaluate_v3 as E
gp=json.load(open(G.OUT/"gate_policy_vit_v3.json")); da,db=gp["delta_a_crop_agreement"],gp["delta_b_class_similarity"]
pol0=json.load(open(E.REP/"policy_vit_v3.json")); sc=G.Scores(pol0["models"][0]); pol,data=G.load_all("vit_v3",sc)
for nm,mask in (("unsup_test",data["unsup_test"]["cat"]=="cond"),("unsup_test",data["unsup_test"]["cat"]=="crop"),("v4_unsupcrop_test",None)):
    d=data[nm]; m=np.ones(len(d["st"]),bool) if mask is None else mask
    c=G.confirmed(d,da,db)&m
    cnt=collections.Counter(E.CLASSES[p] for p in d["pred"][c])
    print(nm,"cat" if mask is not None else "", int(c.sum()),"remaining false CONFIRMED; healthy-predicted:",sum(v for k,v in cnt.items() if k.endswith("healthy")), cnt.most_common(6))
d=data["v3_dev_test"]; c=G.confirmed(d,da,db)
hl=np.array([E.CLASSES[p].endswith("healthy") for p in d["pred"]])
for nm,sel in (("healthy-pred",hl),("disease-pred",~hl)):
    k=c&sel; print("dev_test CONFIRMED",nm,int(k.sum()),"correct",int((d["pred"]==d["y"])[k].sum()))
