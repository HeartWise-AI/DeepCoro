"""Every number of each memory variant against the released code (3 exams of 12 runs)."""
import json,glob
D="/tmp/claude-0/s/636639300746/scratchpad/memt/"; r=json.load(open(D+"ex_released_0.json"))
def fl(x,p=""):
    if isinstance(x,dict):
        for k,v in x.items(): yield from fl(v,p+"/"+str(k))
    elif isinstance(x,list):
        for k,v in enumerate(x): yield from fl(v,p+"/"+str(k))
    else: yield p,x
R=dict(fl(r))
for f in sorted(glob.glob(D+"ex_*.json")): q=dict(fl(json.load(open(f)))); print(f.split("/")[-1],"values",len(R),"different",sum(R[k]!=q.get(k) for k in R),"same keys",R.keys()==q.keys())
