import labelbox as lb,os,json,sys,collections
c=lb.Client(api_key=open(os.path.expanduser('~/.labelbox_key')).read().strip()); tag=sys.argv[1]
os.umask(0o077); out={}
for name,pid in (("procedure","cmxho3i9607co07093ijyh1lv"),("finder","cmupncdik0diw07xm0v6m05f2")):
    p=c.get_project(pid); t=p.export(params={"batch_ids":None,"data_row_details":True,"label_details":True,"project_details":True,"performance_details":True}) if False else p.export(params={"data_row_details":True,"label_details":True,"project_details":True,"attachments":False,"metadata_fields":False})
    t.wait_till_done(); assert not t.has_errors()
    rows=[x.json for x in t.get_buffered_stream()]
    with open(f"{os.path.dirname(os.path.abspath(__file__))}/private/{name}_{tag}.ndjson","w") as f: [f.write(json.dumps(r)+"\n") for r in rows]
    N=collections.Counter(); L=collections.Counter(); S=collections.defaultdict(collections.Counter)
    for r in rows:
        q=r["projects"][pid]; d=q["project_details"]; b=d.get("batch_id"); N[b]+=1; k=len(q["labels"]); L[b]+=k>0; S[b][(d.get("workflow_status"),k)]+=1
    print("==",name,"rows",len(rows),"labels",sum(len(r["projects"][pid]["labels"]) for r in rows),"project count",p.get_label_count())
    for b in sorted(p.batches(),key=lambda b:b.name): print(b.name,b.uid,"size",b.size,"| rows",N[b.uid],"with label",L[b.uid],dict(S[b.uid]))
    print("batch ids not listed:",{k:v for k,v in N.items() if k not in {b.uid for b in p.batches()}})
