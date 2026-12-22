"""CPU contracts for pressure-only continuous endpoint-prior postprocessing."""
from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd

from physiology_continuous_prior import paired_mae_delta,comparison_table


class PriorChecks(unittest.TestCase):
    def test_constant_paired_gain_has_exact_cluster_interval(self):
        value=np.array([.8,.7,.9,.95]);pred=value+.02;reference=value+.12
        low,high=paired_mae_delta(value,pred,reference,np.array(["p1","p1","p2","p3"]))
        self.assertAlmostEqual(low,-.1);self.assertAlmostEqual(high,-.1)

    def test_resamples_patients_as_whole_clusters(self):
        low,high=paired_mae_delta([0,0,0],[1,3,10],[0,0,0],["p1","p1","p2"],10000)
        self.assertEqual([low,high],[2.,10.])

    def test_endpoint_mean_separation_is_explicit_in_pooled_r(self):
        table=pd.DataFrame(dict(kind=["FFR","FFR","iFR","iFR"],value=[.7,.7,.95,.95],predicted_value=[.7,.7,.95,.95],patient_id_anon=["p1","p2","p3","p4"]))
        result=comparison_table(table,{"FFR":.7,"iFR":.95}).set_index("subset")
        self.assertAlmostEqual(result.loc["all","training_endpoint_mean_r"],1.)
        self.assertTrue(np.isnan(result.loc["FFR","training_endpoint_mean_r"]))
        self.assertTrue(np.isnan(result.loc["iFR","training_endpoint_mean_r"]))
        self.assertTrue(np.allclose(result.model_minus_prior_mae,0))


if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PriorChecks))
    Path(__file__).with_suffix(".json").write_text(json.dumps(dict(tests=result.testsRun,passed=result.wasSuccessful(),failures=len(result.failures),errors=len(result.errors)),indent=2)+"\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)
