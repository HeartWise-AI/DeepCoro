#!/bin/bash
# 2026-12-14 ET (Robert plan: validate NB3 with the view from the classifier): test50 with PREDICTED views (CLIP, JEPA), one run each, then score.
cd /volume/DeepCoro/experiments/nb3_arcade_pilot; ts(){ TZ=America/Toronto date '+%F %H:%M ET'; }
for a in predclip predjepa; do python3 run25.py test50_$a 3 >> run25.log 2>&1 & done; wait; echo "$(ts) pred test50 calls done"
for a in predclip predjepa; do python3 score25.py $a > /dev/null 2>&1; done; python3 invdice25.py predclip predjepa > out25_view/invdice_pred.log 2>&1
for a in "" rules view predclip predjepa; do python3 -c "
import json; x=json.load(open('out25${a:+_$a}/test50_score.json')); print('${a:-plain}', 'n', x['n_images'], 'swap', x['lad_lcx_swap_rate'], 'shared13', x['shared13_macro_25class_prompt'], 'macro25', x['macro_25_on_present'])"; done; cat out25_view/invdice_pred.log; echo "$(ts) PRED50_DONE"
