import unittest
import numpy as np
import pandas as pd
from physiology_strict_continuous_prior import assign_fold_reference


class FoldPriorChecks(unittest.TestCase):
    def test_each_row_uses_its_actual_fold_training_mean(self):
        rows=pd.DataFrame(dict(patient_id_anon=["p1","p1","p2"],fold=[0,0,1],kind=["FFR","iFR","FFR"]))
        means={0:{"FFR":.8,"iFR":.9},1:{"FFR":.82,"iFR":.92}}
        np.testing.assert_array_equal(assign_fold_reference(rows,means),[.8,.9,.82])

    def test_patient_alias_cannot_cross_outer_folds(self):
        rows=pd.DataFrame(dict(patient_id_anon=["samePatient","samePatient"],fold=[0,1],kind=["FFR","FFR"]))
        with self.assertRaises(ValueError):assign_fold_reference(rows,{0:{"FFR":.8},1:{"FFR":.82}})

    def test_missing_fold_cannot_fall_back_to_global_prior(self):
        rows=pd.DataFrame(dict(patient_id_anon=["p1"],fold=[1],kind=["FFR"]))
        with self.assertRaises(ValueError):assign_fold_reference(rows,{0:{"FFR":.8}})


if __name__=="__main__":unittest.main(verbosity=2)
