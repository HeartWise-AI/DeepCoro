"""CPU checks that pressure reporting cannot shrink or pre-empt the producer."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import physiology_warm_control_report as reporting
from physiology_warm_control import shared,sha,write


class ReportingChecks(unittest.TestCase):
    def fixture(self,root):
        evaluation=root/"evaluation";phase=root/"phase";evaluation.mkdir();phase.mkdir()
        write(phase/"terminal.json",dict(status="complete",exit_code=0,timed_out=False))
        cases=[dict(StudyInstanceUID=f"UID{i:04d}",FileNames=[f"/engineering/{i:04d}.avi"]) for i in range(3322)]
        bags=root/"bags.json";write(bags,dict(state="frozen",studies=cases))
        columns=[f"{g}_{s}" for g in shared.GROUPS for s in ("sev","bin")]+["ffr","ifr","ffr_logit","ifr_logit"]
        frame=pd.DataFrame(np.zeros((3322,40)),index=pd.Index([c["StudyInstanceUID"] for c in cases],name="StudyInstanceUID"),columns=columns)
        frame.to_parquet(evaluation/"test_predictions.parquet")
        pd.DataFrame(dict(StudyInstanceUID=frame.index,measured_encoder_calls=2)).to_csv(evaluation/"pass_audit.csv",index=False)
        manifest=dict(state="complete",engineering_smoke_only=False,protocol_sha256="fixedProtocol",model_source_sha256="fixedSource",
                      required_studies=3322,studies=cases,runtime=dict(predictions_sha256=sha(evaluation/"test_predictions.parquet")))
        write(evaluation/"manifest.json",manifest)
        protocol=dict(protocol_sha256="fixedProtocol",source_sha256="fixedSource",raw_bags=str(bags),raw_bags_sha256=sha(bags),required_outputs=columns)
        return evaluation,phase,protocol,manifest

    def test_exact_full_outputs_accepted_and_shrinking_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation,phase,protocol,manifest=self.fixture(Path(directory))
            frame,_,_=reporting.validated_outputs(evaluation,phase,protocol);self.assertEqual(frame.shape,(3322,40))
            frame.iloc[:-1].to_parquet(evaluation/"test_predictions.parquet")
            manifest["runtime"]["predictions_sha256"]=sha(evaluation/"test_predictions.parquet");write(evaluation/"manifest.json",manifest)
            with self.assertRaises(ValueError):reporting.validated_outputs(evaluation,phase,protocol)

    def test_failed_worker_prevents_any_parquet_access(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation,phase,protocol,manifest=self.fixture(Path(directory))
            write(phase/"terminal.json",dict(status="failed",exit_code=1,timed_out=False))
            with patch.object(reporting.pd,"read_parquet",side_effect=AssertionError("Clinical/prediction data read too early")):
                with self.assertRaises(ValueError):reporting.validated_outputs(evaluation,phase,protocol)

    def test_changed_literal_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation,phase,protocol,manifest=self.fixture(Path(directory))
            manifest["studies"][0]["FileNames"]=["/engineering/changed.avi"];write(evaluation/"manifest.json",manifest)
            with self.assertRaises(ValueError):reporting.validated_outputs(evaluation,phase,protocol)


if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ReportingChecks))
    write(Path(__file__).with_suffix(".json"),dict(tests=result.testsRun,passed=result.wasSuccessful(),failures=len(result.failures),errors=len(result.errors)))
    raise SystemExit(0 if result.wasSuccessful() else 1)
