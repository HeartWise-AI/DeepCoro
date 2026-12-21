#!/bin/bash
# 2026-12-13 ET (Robert: add actual view; LAD/LCx cranial-caudal inversions). test50 x 3 prompt arms (plain / rules / view), score,
# pick arm with best 25-class macro Dice subject to shared-13 >= 13-class prompt - .05, then relabel ARCADE train (1,996 calls, cap $105).
cd /volume/DeepCoro/experiments/nb3_arcade_pilot; ts(){ TZ=America/Toronto date '+%F %H:%M ET'; }
for a in test50 test50_rules test50_view; do python3 run25.py $a 4 >> run25.log 2>&1 & done; wait; echo "$(ts) test50 x3 done"
for a in "" rules view; do python3 score25.py $a > /dev/null 2>&1 || echo "score $a failed"; done
BEST=$(python3 - <<'P'
import json
r={a:json.load(open(f"out25{'_'+a if a else ''}/test50_score.json")) for a in ("","rules","view")}
for a,x in r.items(): print(f"arm={a or 'plain'} n={x['n_images']} macro25={x['macro_25_on_present']} swap={x['lad_lcx_swap_rate']} shared13={x['shared13_macro_25class_prompt']} vs13cls={x['shared13_macro_13class_prompt']}", file=open('out25/arm_summary.txt','a'))
ok=[a for a,x in r.items() if x["shared13_macro_25class_prompt"]>=x["shared13_macro_13class_prompt"]-.05]
print(max(ok,key=lambda a:r[a]["macro_25_on_present"]) if ok else "NONE")
P
); cat out25/arm_summary.txt; echo "$(ts) chosen arm: [$BEST]"
[ "$BEST" = NONE ] && { echo "$(ts) GATE FAIL: no arm within .05 of 13-class prompt; not relabelling train"; exit 1; }
python3 run25.py "train${BEST:+_$BEST}" 105 >> run25.log 2>&1; grep -l "input token count exceeds" out25_${BEST}/train/*.json | xargs -r rm; echo "$(ts) retrying token-overflow failures"; python3 run25.py "train${BEST:+_$BEST}" 8 >> run25.log 2>&1; echo "$(ts) TRAIN25_DONE arm=[$BEST] $(tail -1 run25.log)"
