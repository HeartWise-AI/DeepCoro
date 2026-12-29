"""Descriptive: where the >10-point display changes of the lower-memory v26 come from (validation; no selection)."""
src=open("compare_231.py").read().split("out=dict(")[0]; __file__="compare_231.py"; exec(src)
pa_,pb_=pct(a),pct(b); big_=dp>10
sa,sb=(np.column_stack([p[f"{g}_sev"] for g in S17]) for p in (a,b)); fa,fb=(np.column_stack([p[f"{g}_bin"]>T[f"{g}_prob_significant"]["balanced"] for g in S17]) for p in (a,b)); oa,ob=(np.column_stack([p[f"{g}_occluded"] for g in S17]) for p in (a,b))
print("segments",dp.size,"big",int(big_.sum()),"studies",int(big_.any(1).sum()),"share",big_.mean())
print("raw sev diff in big: median %.2f max %.2f ; overall max %.2f p99.9 %.2f"%(np.median(abs(sa-sb)[big_]),abs(sa-sb)[big_].max(),abs(sa-sb).max(),np.quantile(abs(sa-sb),.999)))
print("significant flag flipped in big",int((fa!=fb)[big_].sum())); 
print("pairs (shown before -> after)",pd.Series([f"{int(round(x))}->{int(round(y))}" for x,y in zip(pa_[big_],pb_[big_])]).value_counts().head(12).to_dict())
cat=lambda x:np.digitize(x,[1,30,50,70,99.5]); print("category changes, all segments",float((cat(pa_)!=cat(pb_)).mean())); print("crossing 70:",int(((pa_>=70)!=(pb_>=70)).sum()),"crossing 50:",int(((pa_>=50)!=(pb_>=50)).sum()))
print("per segment",dict(zip(S17,big_.sum(0).tolist())))
