import json,os,labelbox as lb
D=os.path.dirname(os.path.abspath(__file__)); c=lb.Client(api_key=open(os.path.expanduser('~/.labelbox_key')).read().strip())
for n,pid in (("procedure","cmxho3i9607co07093ijyh1lv"),("finder","cmupncdik0diw07xm0v6m05f2")):
    G={}; R={}
    for t in ("before","after"):
        rows=[json.loads(l) for l in open(f"{D}/private/{n}_{t}.ndjson")]; R[t]={r["data_row"]["id"] for r in rows}
        G[t]={l["id"]:json.dumps(l["annotations"],sort_keys=True) for r in rows for l in r["projects"][pid]["labels"]}
    gone=sorted(R["before"]-R["after"])
    print(n,"labels before/after",len(G["before"]),len(G["after"]),"same ids and answers",G["before"]==G["after"],"| rows removed from the project",len(gone))
    ok=0
    for i in gone[:3]+gone[-3:]: ok+=c.get_data_row(i).uid==i
    print("  videos still in the dataset (6 checked):",ok); p=c.get_project(pid); print("  batch sizes now",{b.name:b.size for b in p.batches()})
