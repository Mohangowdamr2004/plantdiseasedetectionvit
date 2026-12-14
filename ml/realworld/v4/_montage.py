import json, sys, numpy as np
from PIL import Image, ImageDraw
from ml.realworld.v3 import evaluate_v3 as E
pol=json.load(open(E.REP/"policy_vit_v3.json")); d=E.load("v3_dev_test",pol["models"],pol["view"])
P,conf,pred,st=E.states(d,pol["temperatures"],pol["tau"])
C=E.CLASSES; gls=C.index("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"); nlb=C.index("Corn_(maize)___Northern_Leaf_Blight")
ds=np.array(d["dataset"]); y=d["y"]
def pick(true,predc,src,n=8):
    idx=[i for i in range(len(y)) if y[i]==true and pred[i]==predc and (src is None or ds[i]==src)]
    idx=sorted(idx,key=lambda i:-conf[i])[:n]; return idx
sets=[("TRUE=GrayLeafSpot pred=NLB (plantwild/plantseg)",pick(gls,nlb,None)),("TRUE=NLB pred=NLB (correct, for comparison)",[i for i in range(len(y)) if y[i]==nlb and pred[i]==nlb][:8]),("TRUE=GrayLeafSpot pred=GLS (correct)",[i for i in range(len(y)) if y[i]==gls and pred[i]==gls][:8])]
W=200; rows=[]
canvas=Image.new("RGB",(W*8,(W+18)*len(sets)),"white"); dr=ImageDraw.Draw(canvas)
for r,(title,idx) in enumerate(sets):
    dr.text((2,r*(W+18)+2),f"{title}  [{len(idx)} shown]",fill="black")
    for k,i in enumerate(idx):
        im=Image.open(d["paths"][i]).convert("RGB"); im.thumbnail((W,W)); canvas.paste(im,(k*W,r*(W+18)+16)); dr.text((k*W+2,r*(W+18)+18),f"{ds[i][:9]} c={conf[i]:.2f}",fill="yellow")
out=sys.argv[1]; canvas.save(out,quality=88); print(out,canvas.size,[len(s[1]) for s in sets])
