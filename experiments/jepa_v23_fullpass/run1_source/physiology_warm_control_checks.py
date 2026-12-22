"""CPU integrity checks for the isolated warm fixed-control binder."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import physiology_warm_control as control


class WarmControlChecks(unittest.TestCase):
    def test_every_endpoint_and_stenosis_output_required(self):
        columns = [f"{g}_{s}" for g in control.shared.GROUPS for s in ("sev", "bin")] + ["ffr", "ifr", "ffr_logit", "ifr_logit"]
        frame = pd.DataFrame(np.zeros((2, 40)), columns=columns)
        protocol = dict(required_outputs=columns)
        control.require_pressure(frame, protocol)
        with self.assertRaises(ValueError):
            control.require_pressure(frame.drop(columns="ifr_logit"), protocol)
        frame.loc[1, "dist_lcx_sev"] = np.nan
        with self.assertRaises(ValueError):
            control.require_pressure(frame, protocol)

    def fixture(self, root):
        training, validation = root / "training", root / "validation"
        training.mkdir(); validation.mkdir()
        control.write(training / "training_complete.json", dict(completed_epochs=3))
        control.write(training / "manifest.json", dict(training="fixture"))
        control.write(validation / "watcher_state.json", dict(status="complete"))
        rows = []
        for epoch, score in enumerate((.62, .64, .64)):
            folder = validation / f"epoch_{epoch:02d}"; folder.mkdir()
            checkpoint = training / f"epoch_{epoch:02d}.pt"; checkpoint.write_bytes(f"state{epoch}".encode())
            prediction = folder / "predictions.parquet"; prediction.write_bytes(f"predictions{epoch}".encode())
            row = dict(epoch=epoch, raw_validation_auroc=score, pressure_rows=302, patients=266,
                       checkpoint=str(checkpoint), checkpoint_sha256=control.sha(checkpoint))
            rows.append(row)
            control.write(folder / "raw_val_manifest.json", dict(state="complete", checkpoint_sha256=control.sha(checkpoint),
                          runtime=dict(n_studies=283, prediction_path=str(prediction), predictions_sha256=control.sha(prediction))))
            pd.DataFrame([dict(subset="all", n_rows=302, n_patients=266, auroc=score)]).to_csv(folder / "raw_val_metrics.csv", index=False)
        selected = validation / "raw_selected.pt"; selected.write_bytes(Path(rows[1]["checkpoint"]).read_bytes())
        manifest = dict(input_protocol_sha256=control.RAW_PROTOCOL_SHA, test_used_for_selection=False,
                        test_inference_performed=False, ensemble=False, all_epochs=rows, selected=rows[1],
                        selected_checkpoint=str(selected), selection_criterion="pooled validation AUROC, earliest tie")
        control.write(validation / "raw_selection_manifest.json", manifest)
        return training, validation, manifest

    def test_earliest_tie_and_validation_complete_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            tr, va, manifest = self.fixture(Path(directory))
            self.assertEqual(control.verified_selection(va, tr)["selected"]["epoch"], 1)
            manifest["selected"] = manifest["all_epochs"][2]
            control.write(va / "raw_selection_manifest.json", manifest)
            with self.assertRaises(ValueError):
                control.verified_selection(va, tr)

    def test_changed_validation_prediction_or_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            tr, va, manifest = self.fixture(Path(directory))
            (va / "epoch_00/predictions.parquet").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                control.verified_selection(va, tr)
        with tempfile.TemporaryDirectory() as directory:
            tr, va, manifest = self.fixture(Path(directory))
            (va / "raw_selected.pt").write_bytes(b"wrong selected body")
            with self.assertRaises(ValueError):
                control.verified_selection(va, tr)

    def test_completed_prediction_is_bound_to_literal_bag(self):
        with tempfile.TemporaryDirectory() as directory:
            case = dict(StudyInstanceUID="engineeringUID", FileNames=["/engineering/a.avi"])
            predictions = {f"{g}_{s}": .2 for g in control.shared.GROUPS for s in ("sev", "bin")}
            predictions.update(ffr=.8, ifr=.9, ffr_logit=.1, ifr_logit=.2)
            audit = dict(StudyInstanceUID="engineeringUID", video_provenance=json.dumps([dict(FileName="/engineering/a.avi")]),
                         measured_encoder_calls=2, encoder_passes=2, full_views=1)
            store = control.shared.StudyOutputs(directory, "fixedCheckpointSourceInputSignature")
            store.save(case, predictions, audit)
            frame, _ = store.complete([case]); self.assertEqual(frame.shape, (1, 40))
            with self.assertRaises(ValueError):
                store.read({**case, "FileNames":["/engineering/different.avi"]})
            value = json.loads(store.path(case).read_text()); value["predictions"]["ffr"] = .1
            store.path(case).write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                store.read(case)

    def test_source_guard_covers_worker_code(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"; source.mkdir()
            implementation = source / "worker.py"; implementation.write_text("value=1\n")
            control.write(source / "source_manifest.json", {"worker.py":control.sha(implementation)})
            protocol = dict(source=str(source), source_sha256=control.sha(source / "source_manifest.json"),
                            entrypoint_sha256=control.sha(control.__file__))
            protocol["protocol_sha256"] = control.digest(protocol)
            path = Path(directory) / "protocol.json"; control.write(path, protocol)
            control.read_protocol(path)
            implementation.write_text("value=2\n")
            with self.assertRaises(ValueError):
                control.read_protocol(path)

    def test_actual_val_bags_and_executed_source_must_match_every_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw=root/"raw";raw.mkdir();validation=root/"validation";validation.mkdir()
            cases=[dict(StudyInstanceUID=f"UID{i:03d}",FileNames=[f"/engineering/{i:03d}.avi"]) for i in range(283)]
            control.write(raw/"shared_bags.json",dict(state="frozen",studies=cases))
            pd.DataFrame(dict(uid=[c["StudyInstanceUID"] for c in cases],files=[c["FileNames"] for c in cases])).to_parquet(raw/"val_studies.parquet",index=False)
            manifest=dict(cohorts=dict(val=dict(study_rows_sha256=control.sha(raw/"val_studies.parquet"))),
                          shared_val_bags=str(raw/"shared_bags.json"),shared_val_bags_sha256=control.sha(raw/"shared_bags.json"),
                          execution_source_hashes_sha256="actualFrozenSources")
            control.write(raw/"manifest.json",manifest)
            for epoch in range(3):
                folder=validation/f"epoch_{epoch:02d}";folder.mkdir()
                actual=[{**c,"encoder_passes":2,"video_provenance":[dict(FileName=c["FileNames"][0])]} for c in cases]
                control.write(folder/"raw_val_manifest.json",dict(studies=actual,input_protocol=manifest))
                control.write(folder/"frozen_evaluation.json",dict(input_protocol_sha256=control.RAW_PROTOCOL_SHA,test_inference=False,
                              validation_rows_sha256=manifest["cohorts"]["val"]["study_rows_sha256"],execution_sources_sha256="actualFrozenSources"))
            self.assertTrue(control.validation_bag_source_review(validation,raw)["identical_inputs_and_sources_all3epochs"])
            path=validation/"epoch_02/frozen_evaluation.json";value=json.loads(path.read_text());value["execution_sources_sha256"]="otherSources";control.write(path,value)
            with self.assertRaises(ValueError):control.validation_bag_source_review(validation,raw)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WarmControlChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    control.write(Path(__file__).with_suffix(".json"), dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), passed=result.wasSuccessful()))
    raise SystemExit(0 if result.wasSuccessful() else 1)
