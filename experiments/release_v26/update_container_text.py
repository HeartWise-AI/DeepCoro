"""Container 2.3.0 texts: report figures per model version (v19 pages stay byte for byte), logic and docs. Usage: update_container_text.py FIT.json. Runs once on the 2.2.14 sources."""
import json, sys
from pathlib import Path
J = Path("/volume/wt/pab-jepa-two-mask/inference-models/DeepCORO-JEPA"); st = json.load(open(sys.argv[1]))["stent"]; SE, PV = f"{st['sensitivity']:.2f}", f"{st['ppv']:.2f}"; fr = lambda x: x.replace(".", ",")
def edit(f, pairs):
    s = (J / f).read_text(encoding="utf-8")
    for a, b in pairs: assert s.count(a) == 1, (f, s.count(a), a[:90]); s = s.replace(a, b)
    (J / f).write_text(s, encoding="utf-8")
V26 = f'''    "v26": {{
        "pressure_auroc": "0.68",
        "readout": (" A study-level reader over all pass-1 tokens adds to the lesion probabilities and gives one "
                    "probability per finding for the whole study; one more head estimates the coronary dominance, "
                    "another the probability that each segment is 100% occluded, and a procedure head the probability "
                    "that a stent is visible in the segment. Two mask decoders share the encoder: one weights the full "
                    "views, the other places and weights the crops."),
        "not_in_report": """<div><h3>Not in this report</h3><p>The masks, crops and attention computed for this study are used internally but
not returned by this version, so they cannot be shown on the angiogram yet. The posterior LV branch had no training
target: its outputs are not meaningful and it is not shown. The schema is drawn from the dominance of a separate
angiogram classifier; the model's own dominance estimate is printed as text. When the runs read include only one
coronary side, the segments of the other side are listed as not assessed: the model always outputs every segment,
but a vessel that is not on screen cannot be read. Model v26 is the average of three trained models (v16, v17 and
v19) in one set of weights; it met its pre-registered release rule.</p></div>""",
        "performance": """<div><h3>Held-out performance (MHI test set, 2,148 studies, read once)</h3><dl>
<dt>Stenosis, macro AUROC (17 segments)</dt><dd>0.911 (v19 0.900 on the same studies)</dd>
<dt>Stenosis %, mean Pearson r (17 segments)</dt><dd>0.56 (v19 0.55)</dd>
<dt>Segment flags: sensitivity / specificity</dt><dd>0.83 / 0.84</dd>
<dt>Shown severe: sensitivity / specificity</dt><dd>0.60 / 0.96</dd>
<dt>LAD FFR/iFR (proximal / mid LAD), AUROC</dt><dd>0.68 (v19 0.67)</dd>
</dl><h3>At the thresholds in use (MHI validation set, 4,647 studies)</h3><dl>
<dt>Segment flags: PPV / NPV</dt><dd>0.27 / 0.98</dd>
<dt>100% (occluded) shown, main vessels: sensitivity / specificity</dt><dd>0.31 / 0.995</dd>
<dt>Same: PPV</dt><dd>0.50</dd>
<dt>Calcification / CTO flags: sensitivity</dt><dd>0.23 / 0.37</dd>
<dt>Same flags: PPV</dt><dd>0.30 / 0.20</dd>
<dt>Thrombus flag (above 0.25): sensitivity / PPV</dt><dd>0.26 / 0.24</dd>
<dt>Possible stent (post-PCI validation): sensitivity / PPV</dt><dd>{SE} / {PV}</dd>
</dl><p class="muted small">Distal and branch segments agree less with the report. Of the segments shown 100% (occluded)
on validation, 50% were reported 100%, 9% 90-98% and 34% below 70%. The CTO / acute tag has no separately validated
threshold and is weak. Thresholds were chosen on the same validation split and have not been validated at another
site.</p></div>""",
        "sources": """<p class="muted small">Sources: DeepCORO-JEPA model documentation (container README, model card, the DeepCORO
model and experiment pages and the v26 release dossier).</p>""",
    }},
}}


def pressure_auroc_text('''
edit("report_html.py", [
 ("v6 to v19).</p>\"\"\",\n    },\n}\n\n\ndef pressure_auroc_text(", "v6 to v19).</p>\"\"\",\n    },\n" + V26),
 ('CTO_MEASURED_THRESHOLD = {"v15": 0.2134, "v19": 0.1343}', 'CTO_MEASURED_THRESHOLD = {"v15": 0.2134, "v19": 0.1343, "v26": 0.1588}'),
 ('POSSIBLE_NOTE = (', '# Validation figures quoted next to the chance >= 70%, per model version\nCHANCE_FIGURES = {\n    "v19": {"ppv": "0.26", "all": ("0.002", "0.015"), "possible": ("0.006", "0.060")},\n    "v26": {"ppv": "0.27", "all": ("0.003", "0.011"), "possible": ("0.005", "0.075")},\n}\nPOSSIBLE_NOTE = ('),
 ('"about 0.26 on validation) on a segment', '"about @@PPV@@ on validation) on a segment'), ('"calibrated per segment on the v19 validation set', '"calibrated per segment on the @@MODEL@@ validation set'),
 ('"patient-split cross-fitted calibration error 0.002 to 0.015 by segment, 0.006 to 0.060 among the "', '"patient-split cross-fitted calibration error @@ALL@@ by segment, @@POSSIBLE@@ among the "'),
 ('def calibration_note(', '''def possible_note(model_version: str, chance_version: str) -> str:
    f = CHANCE_FIGURES[model_version]
    return (POSSIBLE_NOTE.replace("@@VERSION@@", chance_version).replace("@@PPV@@", f["ppv"]).replace("@@MODEL@@", model_version)
            .replace("@@ALL@@", " to ".join(f["all"])).replace("@@POSSIBLE@@", " to ".join(f["possible"])))


def calibration_note('''),
 ('+ (POSSIBLE_NOTE.replace("@@VERSION@@", chance_version) if chance_version else ""))', '+ (possible_note(model_version, chance_version) if chance_version else ""))'),
])
PE = f'''PERFORMANCE_V26 = """<div><h3>Held-out performance (MHI test set, 2,148 studies, read once)</h3><dl>
<dt>Stenosis, macro AUROC (17 segments)</dt><dd>0.911</dd>
<dt>Stenosis %, mean Pearson r (17 segments)</dt><dd>0.56</dd>
<dt>Significant flag: sensitivity / specificity</dt><dd>0.83 / 0.84</dd>
<dt>Shown severe: sensitivity / specificity</dt><dd>0.60 / 0.96</dd>
<dt>LAD FFR/iFR, AUROC</dt><dd>0.68</dd>
</dl><h3>At the thresholds in use (MHI validation set, 4,647 studies)</h3><dl>
<dt>Significant flag: PPV / NPV</dt><dd>0.27 / 0.98</dd>
<dt>100% (occluded), main vessels: sensitivity / specificity</dt><dd>0.31 / 0.995</dd>
<dt>100% (occluded): PPV</dt><dd>0.50</dd>
<dt>Calcification / CTO flags: sensitivity</dt><dd>0.23 / 0.37</dd>
<dt>Calcification / CTO flags: PPV</dt><dd>0.30 / 0.20</dd>
<dt>Thrombus flag: sensitivity / PPV</dt><dd>0.26 / 0.24</dd>
<dt>Possible stent (post-PCI validation): sensitivity / PPV</dt><dd>{SE} / {PV}</dd>
</dl><p class="muted small">Of the segments shown 100% (occluded) on validation, 50% were reported 100%, 9% 90–98% and 34%
below 70%. Distal and branch segments agree less with the report. Thresholds were chosen on the MHI validation split and
have not been tested at another site.</p></div>"""

PERFORMANCE_V26_FR = """<div><h3>Performance sur l'ensemble test (ICM, 2 148 examens, lu une seule fois)</h3><dl>
<dt>Sténose, AUROC macro (17 segments)</dt><dd>0,911</dd>
<dt>% de sténose, r de Pearson moyen (17 segments)</dt><dd>0,56</dd>
<dt>Signalement significatif : sensibilité / spécificité</dt><dd>0,83 / 0,84</dd>
<dt>Affiché sévère : sensibilité / spécificité</dt><dd>0,60 / 0,96</dd>
<dt>FFR/iFR de l'IVA, AUROC</dt><dd>0,68</dd>
</dl><h3>Aux seuils utilisés (validation de l'ICM, 4 647 examens)</h3><dl>
<dt>Signalement significatif : VPP / VPN</dt><dd>0,27 / 0,98</dd>
<dt>100 % (occlus), vaisseaux principaux : sensibilité / spécificité</dt><dd>0,31 / 0,995</dd>
<dt>100 % (occlus) : VPP</dt><dd>0,50</dd>
<dt>Signalements de calcification / CTO : sensibilité</dt><dd>0,23 / 0,37</dd>
<dt>Signalements de calcification / CTO : VPP</dt><dd>0,30 / 0,20</dd>
<dt>Signalement de thrombus : sensibilité / VPP</dt><dd>0,26 / 0,24</dd>
<dt>Stent possible (validation post-ICP) : sensibilité / VPP</dt><dd>{fr(SE)} / {fr(PV)}</dd>
</dl><p class="muted small">Parmi les segments affichés 100 % (occlus) en validation, 50 % étaient rapportés à 100 %,
9 % à 90–98 % et 34 % sous 70 %. Les segments distaux et les branches concordent moins avec le rapport. Les seuils ont
été fixés sur la validation de l'ICM et n'ont pas été évalués dans un autre centre.</p></div>"""

'''
RE, RF = '''<li>The principal investigator released model v19 on a post-hoc endpoint (occlusion detection); its pre-registered
release rule was not met.</li>
''', '''<li>Le chercheur principal a autorisé le modèle v19 sur un critère post hoc (détection des occlusions) ; la règle
d'autorisation préenregistrée n'était pas atteinte.</li>
'''
edit("report_compact.py", [
 ('from report_html import OPPOSITE_SIDE_WARN,', 'from report_html import CHANCE_FIGURES, OPPOSITE_SIDE_WARN,'),
 ('LIMITS = """<div>', PE + 'LIMITS = """<div>'),
 ('PER_SEGMENT = """<h3>', f'''# v19 only: its release did not meet the pre-registered rule; v26 did
RELEASE_LIMIT = """{RE}"""
RELEASE_LIMIT_FR = """{RF}"""
# Figures and limits of the model that produced the result: (performance, limits), English and French
MODEL_TEXTS = {{
    "v19": ((PERFORMANCE, LIMITS), (PERFORMANCE_FR, LIMITS_FR)),
    "v26": ((PERFORMANCE_V26, LIMITS.replace(RELEASE_LIMIT, "")),
            (PERFORMANCE_V26_FR, LIMITS_FR.replace(RELEASE_LIMIT_FR, ""))),
}}


PER_SEGMENT = """<h3>'''),
 ('{flag_worded(say(lang, PERFORMANCE + LIMITS, PERFORMANCE_FR + LIMITS_FR), rules)}', '{flag_worded(say(lang, *("".join(t) for t in MODEL_TEXTS[version])), rules)}'),
 ('"Sources: DeepCORO-JEPA container README, model card and the v19 release dossier."', 'f"Sources: DeepCORO-JEPA container README, model card and the {version} release dossier."'),
 ('"Sources : README du conteneur DeepCORO-JEPA, fiche du modèle et dossier de diffusion de la v19."', 'f"Sources : README du conteneur DeepCORO-JEPA, fiche du modèle et dossier de diffusion de la {version}."'),
 ('    if lang == "fr":\n        knots = " ; "', '    figures = CHANCE_FIGURES[version]\n    if lang == "fr":\n        knots = " ; "'),
 ("(VPP 0,26 sur la validation)", "(VPP {dec(lang, figures['ppv'])} sur la validation)"), ("sur la validation v19 (", "sur la validation {version} ("), ("de 0,002 à 0,015 selon le segment", "de {' à '.join(dec(lang, x) for x in figures['all'])} selon le segment"),
 ("(PPV 0.26 on validation)", "(PPV {figures['ppv']} on validation)"), ("calibrated per segment on the v19 validation\n", "calibrated per segment on the {version} validation\n"), ("calibration error 0.002 to 0.015 by segment", "calibration error {' to '.join(figures['all'])} by segment"),
])
edit("logic.py", [('"v19": ("0.71", "0,71")}', '"v19": ("0.71", "0,71"), "v26": ("0.68", "0,68")}')])
s = (J / "logic.py").read_text(); a = '        CustomPredictionService.models["deepcoro_jepa"] = model\n'; assert s.count(a) == 1
s = s.replace(a, '        if bool(structure.get("mask_decoder_views")) != (getattr(model, "mask_decoder_views", None) is not None):\n            raise ValueError("model_config.json and the weights disagree on the second mask decoder (mask_decoder_views)")\n' + a); (J / "logic.py").write_text(s)
print("TEXT_DONE")
