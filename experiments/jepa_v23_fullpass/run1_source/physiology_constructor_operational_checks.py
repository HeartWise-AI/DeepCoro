"""Fail-closed operational checks for explicit constructor recovery dispatch."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

from physiology_constructor_guard import discarded_initializer_guard
from physiology_strict_guarded_execution import load_operational_runtime,wrap_model_command


class OperationalChecks(unittest.TestCase):
    def test_same_uniform_rng_draws(self):
        from src.utils import tensors
        torch.manual_seed(101);tensors.trunc_normal_(torch.empty(8192),std=.02);reference=torch.get_rng_state()
        torch.manual_seed(101)
        with discarded_initializer_guard() as audit:tensors.trunc_normal_(torch.empty(8192),std=.02)
        self.assertTrue(torch.equal(reference,torch.get_rng_state()));self.assertEqual(audit["uniform_elements_drawn"],8192)

    def test_restore_after_failure(self):
        from src.utils import tensors
        original=tensors._no_grad_trunc_normal_
        with self.assertRaisesRegex(RuntimeError,"intentional"):
            with discarded_initializer_guard():raise RuntimeError("intentional")
        self.assertIs(tensors._no_grad_trunc_normal_,original)

    def test_only_cpu_temporary_tensors(self):
        from src.utils import tensors
        with self.assertRaisesRegex(RuntimeError,"temporary CPU"):
            with discarded_initializer_guard():tensors.trunc_normal_(torch.empty(2,device="meta"))

    def test_exact_explicit_argv(self):
        command=["/usr/bin/python","/frozen/physiology_strict_resumable.py","train","--seed","20261029","--resume-latest"]
        runtime=dict(model_entrypoint=command[1],guarded_entrypoint="/guard/physiology_guarded_entrypoint.py")
        actual=wrap_model_command(command,Path("/guard/runtime.json"),runtime)
        self.assertEqual(actual,[command[0],runtime["guarded_entrypoint"],"--entrypoint",command[1],"--runtime-manifest","/guard/runtime.json",*command[2:]])
        self.assertEqual(command,["/usr/bin/python","/frozen/physiology_strict_resumable.py","train","--seed","20261029","--resume-latest"])
        audit=[command[0],"/frozen/physiology_raw_result_audit.py","--wandb"]
        self.assertEqual(wrap_model_command(audit,Path("/guard/runtime.json"),runtime),audit)
        with self.assertRaises(ValueError):wrap_model_command([*command[:2],"smoke"],Path("/guard/runtime.json"),runtime)

    def test_proof_and_source_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);cpu=root/"cpu.json";gpu=root/"gpu.json";terminal=root/"terminal.json";manifest=root/"runtime.json"
            cpu.write_text(json.dumps(dict(passed=True)))
            gpu.write_text(json.dumps(dict(state="complete",all40_outputs_bitwise_equal=True,actual_encoder_calls_max=2)))
            receipt=dict(status="complete",exit_code=0,timed_out=False,signal=None);terminal.write_text(json.dumps(receipt))
            runtime=dict(scope="discarded_checkpoint_constructor_math_only",cpu_checks=str(cpu),gpu_parity=str(gpu),gpu_parity_terminal=str(terminal))
            def bind():
                runtime["file_guards"]={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (cpu,gpu,terminal)}
                manifest.write_text(json.dumps(runtime))
            bind();self.assertEqual(load_operational_runtime(manifest)[0],manifest)
            cpu.write_text(json.dumps(dict(passed=False)))
            with self.assertRaises(ValueError):load_operational_runtime(manifest)
            bind()
            with self.assertRaises(ValueError):load_operational_runtime(manifest)
            cpu.write_text(json.dumps(dict(passed=True)));receipt["timed_out"]=True;terminal.write_text(json.dumps(receipt));bind()
            with self.assertRaises(ValueError):load_operational_runtime(manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--echojepa",required=True);args,remaining=parser.parse_known_args()
    sys.path.insert(0,str(Path(args.echojepa).resolve()));unittest.main(argv=[sys.argv[0],*remaining])
