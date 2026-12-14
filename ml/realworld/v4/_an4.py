import json, numpy as np
from ml.realworld.v4 import fit_gates as G
from ml.realworld.v3 import evaluate_v3 as E
pol0=json.load(open(E.REP/"policy_vit_v3.json")); sc=G.Scores(pol0["models"][0]); pol,data=G.load_all("vit_v3",sc)
rows=[]
print("retention | da db | dev_test coverage / acc-among-confirmed | v4crop_test FC | old unsup crop FC | cond FC | unrel FC")
for R in (1.0,0.95,0.90,0.85,0.80,0.70):
    best,_=G.fit(data,R); _,keep,da,db=best
    dt=data["v3_dev_test"]; c=G.confirmed(dt,da,db); ok=dt["pred"]==dt["y"]
    f=lambda n,m=None: 100*G.fc(data[n],da,db,m)
    u=data["unsup_test"]
    row=dict(retention=R,delta_a=da,delta_b=db,dev_test_coverage=100*c.mean(),dev_test_acc_among_confirmed=100*(ok&c).sum()/max(c.sum(),1),v4crop_test_fc=f("v4_unsupcrop_test"),unsup_crop_fc=f("unsup_test",u["cat"]=="crop"),cond_fc=f("unsup_test",u["cat"]=="cond"),unrel_fc=f("unrel_test"))
    rows.append(row); print(R,"|",round(da,3),round(db,3),"|",f"{row['dev_test_coverage']:.1f}% / {row['dev_test_acc_among_confirmed']:.1f}%","|",f"{row['v4crop_test_fc']:.2f}%","|",f"{row['unsup_crop_fc']:.2f}%","|",f"{row['cond_fc']:.2f}%","|",f"{row['unrel_fc']:.2f}%")
json.dump(rows,open(G.OUT/"gates_vit_v3_retention_sweep.json","w"),indent=1)
