import csv, random, sys
from PIL import Image, ImageDraw
rows=[r for r in csv.DictReader(open("ml/reports/realworld_v4/figure_audit_scores.csv",encoding="utf-8"))]
random.seed(1)
fl=[r for r in rows if float(r["p_figure"])>=0.8]; mid=[r for r in rows if 0.5<=float(r["p_figure"])<0.8]
sel=random.sample(fl,16)+random.sample(mid,8)
W=200; canvas=Image.new("RGB",(W*8,W*3),"white"); dr=ImageDraw.Draw(canvas)
for k,r in enumerate(sel):
    im=Image.open(r["path"]).convert("RGB"); im.thumbnail((W,W)); x,y=(k%8)*W,(k//8)*W; canvas.paste(im,(x,y)); dr.rectangle([x,y,x+W,y+12],fill="black"); dr.text((x+2,y),f"{'>=.8' if k<16 else '.5-.8'} {r['source'][:9]} {r['label'][:12]}",fill="yellow")
canvas.save(sys.argv[1],quality=85); print("ok")
