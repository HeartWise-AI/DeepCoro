import json,sys
D="/tmp/claude-0/s/636639300746/scratchpad/memt/out_%s.json"; a=json.load(open(D%"released"))
def walk(x,y,p=""):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: yield from walk(x[k],y[k],p+"/"+str(k))
    elif isinstance(x,list):
        assert len(x)==len(y)
        for i,j in zip(x,y): yield from walk(i,j,p)
    else: yield p,x,y
for m in sys.argv[1:]:
    b=json.load(open(D%m)); num=[];oth=0
    for p,x,y in walk(a,b):
        if isinstance(x,(int,float)) and not isinstance(x,bool) and isinstance(y,(int,float)): num.append((abs(x-y),p.split("/")[-1]))
        elif x!=y: oth+=1
    print(m,"numbers",len(num),"changed",sum(v>0 for v,_ in num),"other fields changed",oth,"largest",sorted(num,reverse=True)[:5])
