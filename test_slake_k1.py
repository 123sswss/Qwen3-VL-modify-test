"""CPU-only checks for a native W3 control and its exact insertion point."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from diagnostics import run_slake_k1 as k
from diagnostics.eval_barrier import lock_path, wait_before_eval


class K1Test(unittest.TestCase):
    def test_native_and_eval(self):
        with TemporaryDirectory() as tmp, patch.object(k.q, "run_step") as step, \
                patch.object(k.q, "check_source"), patch.object(k.q, "correct", side_effect=[850,860,860]):
            root = Path(tmp)
            def create_report(suite, output, stage, *args):
                if stage == "train":
                    (output / "train_report.json").write_text(json.dumps(
                        dict(loss_policy="native_token_mean",optimizer=dict(effective_batch_size=32))),encoding="utf-8")
            step.side_effect = create_report
            k.run(root,root)
            self.assertEqual([x.args[2] for x in step.call_args_list],
                             ["train","eval_epoch_3","eval_epoch_4","eval_epoch_5"])
            train = " ".join(map(str,step.call_args_list[0].args[3:]))
            for expected in ("--model-seed 44","--wg-variant w3","--slake-english","--w3-h1-lr 5e-4",
                             "--w3-native-supervision","--epochs 5 --save-epochs 3 4 5",
                             "--batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation"):
                self.assertIn(expected,train)
            self.assertNotIn("--answer-90-10",train)
            for call in step.call_args_list[1:]:
                args = " ".join(map(str,call.args[3:]))
                for expected in ("slake.slake_official_eval","--expected-split validation","--language en",
                                 "--no-instruction","--temperature 0","--max-new-tokens 32","--answer-mode raw"):
                    self.assertIn(expected,args)
            result = json.loads((root/k.EXPERIMENT/"selection.json").read_text(encoding="utf-8"))
            self.assertEqual(result["selected_epoch"],4)

    def test_unaffected_paths(self):
        with TemporaryDirectory() as tmp:
            target = k.q.folder_for(Path(tmp) / k.BEFORE, 3)
            wait_before_eval(target)
            self.assertFalse(target.parent.parent.exists())
            self.assertNotEqual(lock_path(target),lock_path(k.q.folder_for(Path(tmp)/k.AFTER, 3)))
            self.assertNotEqual(lock_path(target),lock_path(k.q.folder_for(Path(tmp)/k.BEFORE, 4)))

    @unittest.skipUnless(sys.platform.startswith("linux"), "AutoDL file locks")
    def test_handoff(self):
        for failure in (False,True):
            with self.subTest(failure=failure), TemporaryDirectory() as tmp:
                parent = Path(tmp)
                suite = parent / "control"
                suite.mkdir()
                (parent/"current").write_text(k.AFTER+"/train",encoding="utf-8")
                target = k.q.folder_for(parent/k.BEFORE,3)
                children = []
                def wait(_):
                    if children:
                        real_sleep(0.01)
                        return
                    (parent/"current").write_text(k.BEFORE+"/eval_epoch_3",encoding="utf-8")
                    (parent/"selection.json").write_text(json.dumps({k.AFTER:dict(
                        correct={3:1,4:2,5:3},selected_epoch=5)}),encoding="utf-8")
                    code = "import sys; from diagnostics.eval_barrier import wait_before_eval; wait_before_eval(sys.argv[1])"
                    children.append(subprocess.Popen([sys.executable,"-B","-c",code,str(target)]))
                    for _ in range(300):
                        if lock_path(target).with_suffix(".ready").exists():
                            break
                        real_sleep(.01)
                    else:
                        self.fail("no barrier signal")
                def check_blocked(*args):
                    self.assertIsNone(children[0].poll())
                    if failure:
                        raise RuntimeError("simulated training error")
                real_sleep = time.sleep
                with patch.object(k,"run",side_effect=check_blocked) as run, patch.object(k.time,"sleep",side_effect=wait):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError,"simulated training error"):
                            k.insert(parent,suite,os.getpid())
                    else:
                        k.insert(parent,suite,os.getpid())
                    run.assert_called_once()
                self.assertEqual(children[0].wait(timeout=5),0)
                wait_before_eval(target)
