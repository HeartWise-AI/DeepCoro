"""CPU contracts for a future frozen-body pressure-head candidate."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
import random

import numpy as np
import pandas as pd
import torch

import physiology_head_only as candidate
import physiology_head_only_state as recovery
import physiology_head_only_runner as bounded
from physiology_head import PhysiologyHead


class FrozenBodyChecks(unittest.TestCase):
    def payload(self):
        return dict(groups=["left_main","prox_lad"],decoder_width=8,bundle_schema="toy.v2",block_indices_zero_based=[1,2],
                    state_dict={"enc.weight":torch.arange(8,dtype=torch.float32),
                                "head.weight":torch.ones(4,2),"physiology_head.weight":torch.zeros(2,2)})

    def test_only_pressure_weights_can_change(self):
        original=self.payload();updated=copy.deepcopy(original)
        updated["state_dict"]["physiology_head.weight"].add_(2)
        self.assertEqual(candidate.body_fingerprint(original),candidate.body_fingerprint(updated))
        updated["state_dict"]["head.weight"][0,0]=3
        self.assertNotEqual(candidate.body_fingerprint(original),candidate.body_fingerprint(updated))
        updated=copy.deepcopy(original);updated["block_indices_zero_based"]=[1,3]
        self.assertNotEqual(candidate.body_fingerprint(original),candidate.body_fingerprint(updated))

    def test_primary_and_auxiliary_supervision_receive_gradients(self):
        outputs={"ffr":torch.tensor([.7,.8],requires_grad=True),"ifr":torch.tensor([.8,.9],requires_grad=True),
                 "ffr_logit":torch.tensor([.2,.3],requires_grad=True),"ifr_logit":torch.tensor([.3,.4],requires_grad=True)}
        value=torch.tensor([.75,.91]);kind=torch.tensor([True,False])
        loss=candidate.weighted_pressure_loss(outputs,value,kind,.25);loss.backward()
        for name,tensor in outputs.items():
            self.assertTrue(torch.isfinite(tensor.grad).all(),name)
            self.assertGreater(float(tensor.grad.abs().sum()),0,name)
        self.assertEqual(float(outputs["ffr"].grad[1]),0)
        self.assertEqual(float(outputs["ifr"].grad[0]),0)

    def test_unknown_geometry_uses_training_only_normalization(self):
        head=PhysiologyHead(4,geometry_dim=2,hidden_dim=8,dropout=0)
        head.set_geometry_normalization(torch.tensor([[1.,float("nan")],[3.,float("nan")]]))
        self.assertTrue(torch.equal(head.geometry_mean,torch.tensor([2.,0.])))
        before=head.geometry_mean.clone()
        result=head(torch.zeros(1,4),torch.tensor([[999.,float("nan")]]))
        self.assertTrue(all(torch.isfinite(v).all() for v in result.values()))
        self.assertTrue(torch.equal(before,head.geometry_mean))

    def test_cache_restores_original_deployment_feature_dtype(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);feature=torch.arange(12,dtype=torch.bfloat16).reshape(3,4)
            binding=dict(body={"body_fingerprint":"fixed"},plan_sha256="plan",geometry_source_sha256="geometry")
            value=dict(uid="trainUID",patient="canonicalPatient",Split="train",binding=binding,
                       features=feature.float(),feature_dtype="torch.bfloat16",geometry=torch.zeros(38))
            path=root/"one.pt";torch.save(value,path)
            manifest=dict(state="complete",schema=candidate.SCHEMA,**binding,
                          records=[dict(uid="trainUID",Split="train",file=str(path),sha256=candidate.sha256_file(path))])
            candidate.write_json(root/"manifest.json",manifest)
            rows,features,geometry,_=candidate.load_cache(root,"train")
            self.assertEqual(features.dtype,torch.bfloat16)
            self.assertTrue(torch.equal(features[0],feature))
            path.write_bytes(b"corrupt cached feature record")
            with self.assertRaises(AssertionError):
                candidate.load_cache(root,"train")

    def test_cache_requires_complete_fixed_patient_memberships(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            tr=pd.DataFrame(dict(uid=["tr1","tr2"],patient_id_anon=["p1","p2"]))
            va=pd.DataFrame(dict(uid=["va1"],patient_id_anon=["p3"]))
            protocol=dict(geometry_source_sha256="geometry",cohorts={})
            for split,frame in (("train",tr),("val",va)):
                frame.to_parquet(root/f"{split}_studies.parquet",index=False)
                protocol["cohorts"][split]=dict(rows_sha256=candidate.sha256_file(root/f"{split}_studies.parquet"))
            candidate.write_json(root/"plan.json",protocol)
            binding=dict(plan_sha256=candidate.sha256_file(root/"plan.json"),geometry_source_sha256="geometry")
            observed_tr=tr.rename(columns={"patient_id_anon":"patient"});observed_va=va.rename(columns={"patient_id_anon":"patient"})
            candidate.validate_cache_plan(observed_tr,observed_va,binding,protocol,root)
            with self.assertRaises(ValueError):
                candidate.validate_cache_plan(observed_tr.iloc[:1],observed_va,binding,protocol,root)
            with self.assertRaises(ValueError):
                candidate.validate_cache_plan(observed_tr,observed_va,{**binding,"plan_sha256":"other"},protocol,root)

    def test_exact_head_adamw_and_process_rng_recovery(self):
        torch.manual_seed(7);np.random.seed(7);random.seed(7)
        head=torch.nn.Sequential(torch.nn.Linear(4,8),torch.nn.Dropout(.3),torch.nn.Linear(8,1))
        optimizer=torch.optim.AdamW(head.parameters(),lr=.01)
        def update(model,opt):
            x=torch.ones(3,4)*(random.random()+float(np.random.random()))
            opt.zero_grad(set_to_none=True);loss=model(x).square().mean();loss.backward();opt.step()
            return float(loss.detach())
        update(head,optimizer)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"resume_state.pt";bindings=dict(body="unchanged",data="fixed",recipe="fixed")
            recovery.save(path,head,optimizer,bindings,dict(next_epoch=1),"cpu")
            expected_loss=update(head,optimizer);expected={k:v.clone() for k,v in head.state_dict().items()}
            restored=torch.nn.Sequential(torch.nn.Linear(4,8),torch.nn.Dropout(.3),torch.nn.Linear(8,1))
            opt=torch.optim.AdamW(restored.parameters(),lr=.01)
            progress=recovery.restore(path,restored,opt,bindings,"cpu");self.assertEqual(progress["next_epoch"],1)
            actual_loss=update(restored,opt);self.assertEqual(expected_loss,actual_loss)
            self.assertTrue(all(torch.equal(v,restored.state_dict()[k]) for k,v in expected.items()))
            with self.assertRaises(ValueError):recovery.restore(path,restored,opt,{**bindings,"data":"changed"},"cpu")
            for epoch in [2,3]:recovery.save(path,restored,opt,bindings,dict(next_epoch=epoch),"cpu")
            self.assertEqual(len(list(Path(directory).glob("resume_state_epoch_*.pt"))),2)
            # An uncommitted newer file cannot supersede the atomic pointer.
            (Path(directory)/"resume_state_epoch_999_orphan.pt").write_bytes(b"incomplete new attempt")
            self.assertEqual(recovery.restore(path,restored,opt,bindings,"cpu")["next_epoch"],3)
            pointer=json.loads(path.with_suffix(".pt.json").read_text());(path.parent/pointer["checkpoint"]).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):recovery.restore(path,restored,opt,bindings,"cpu")

    def test_cumulative_external_budget_requires_real_terminal_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for i,seconds in enumerate([10.,20.]):
                folder=root/f"attempt_{i:03d}";folder.mkdir();candidate.write_json(folder/"terminal.json",dict(status="complete" if i==0 else "failed",seconds=seconds))
            self.assertEqual(bounded.remaining_budget(root,100),(70.,30.))
            with self.assertRaises(TimeoutError):bounded.remaining_budget(root,30)
            candidate.write_json(root/"attempt_001/terminal.json",dict(status="running"))
            with self.assertRaises(RuntimeError):bounded.remaining_budget(root,100)
            (root/"attempt_001/terminal.json").unlink();candidate.write_json(root/"attempt_001/spec.json",dict(command=["unresolved launch"]))
            with self.assertRaises(RuntimeError):bounded.remaining_budget(root,100)


if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(FrozenBodyChecks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    candidate.write_json(Path(__file__).with_suffix(".json"),dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful()))
    raise SystemExit(0 if result.wasSuccessful() else 1)
