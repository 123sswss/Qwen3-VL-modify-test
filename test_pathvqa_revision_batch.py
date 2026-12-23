"""CPU-only argument and runner tests. Replace shutdown before executing a temporary copy."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from pathvqa.train_visual_selection_prefix import parse_training_args


class RevisionBatchTest(unittest.TestCase):
    def test_batch(self):
        src = Path(__file__).with_name("run_stage1_wg_pathvqa.sh").read_text(encoding="utf-8")
        src = src.replace("/usr/bin/shutdown", "./fake_shutdown").replace("/root/autodl-tmp", ".")
        self.assertNotIn("/usr/bin/shutdown", src)
        bash = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else "bash"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"run.sh").write_bytes(src.encode())
            (root/"fake_shutdown").write_bytes(b"#!/bin/bash\necho simulated\n")
            prolog = """chmod +x fake_shutdown
flock(){ return 0; }
sync(){ return 0; }
git(){ echo mock; }
source run.sh --revision-batch1 --shutdown"""
            subprocess.run([bash,"-c",prolog],cwd=root,check=True,
                           env=dict(os.environ,V1_PYTHON="echo"),stdout=subprocess.DEVNULL)
            order, = root.rglob("order.txt")
            suite = order.parent
            jobs = order.read_text(encoding="utf-8").splitlines()
            self.assertEqual(jobs,["v1_90_seed45","w3_90_seed45","v1_90_seed46","w3_90_seed46","w3_native_seed44"])
            self.assertIn("stage=completed",(suite/"exit_status.txt").read_text(encoding="utf-8"))
            self.assertIn("simulated",(suite/"shutdown.log").read_text(encoding="utf-8"))
            for i,job in enumerate(jobs):
                def cmd(step):
                    return shlex.split((suite/job/(step+".log")).read_text(encoding="utf-8"))
                args,_,loss,epochs = parse_training_args(cmd("train")[2:])
                self.assertEqual(args.model_seed,[45,45,46,46,44][i])
                self.assertEqual(args.wg_variant,[None,"w3",None,"w3","w3"][i])
                self.assertEqual(args.answer_90_10,i<4)
                self.assertEqual(loss=="native_token_mean",i==4)
                self.assertTrue(args.correct_loss_accumulation)
                self.assertEqual((epochs,args.epochs,args.batch_size,args.gradient_accumulation),((3,4,5),5,2,16))
                for mode in ("eval_validation","eval_validation_no_instruction"):
                    argv = cmd(mode)
                    self.assertEqual(argv[argv.index("--split")+1],"validation")
                    self.assertEqual("--no-instruction" in argv,mode.endswith("_no_instruction"))
                    self.assertEqual(Path(argv[argv.index("--checkpoint")+1]),args.output_dir/"checkpoints/epoch_5")
