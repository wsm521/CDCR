"""Exercise the launchers in temporary checkouts with no GPU or real tmux server."""
import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import call, patch

from cdcr_hyst import batch


LAUNCHERS = {"run": "logs", "run_supplement": "cdcr_supplement", "run_hyst": "cdcr_hyst"}


class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "test user's checkout"
        self.root.mkdir()
        for script in LAUNCHERS:
            shutil.copy(Path(__file__).resolve().parents[1] / script, self.root)
        self.executable("flock", "exit 0")
        self.executable(
            "python-stub",
            """
            echo "mask=${CUDA_VISIBLE_DEVICES-unset}"
            echo 'GPU 1 finished job exit=0 verified=True'
            exit 37
            """,
        )
        # Start with an old server's environment. A detached launch succeeds
        # independently of the worker's exit status.
        self.executable(
            "tmux",
            """
            [[ $1 == new-session ]] || exit 1
            shift
            export CUDA_VISIBLE_DEVICES=stale
            while (( $# > 1 )); do
                case "$1" in
                    -d) shift ;;
                    -e) export "$2"; shift 2 ;;
                    -s|-c) shift 2 ;;
                    *) exit 2 ;;
                esac
            done
            bash -c "$1"
            exit 0
            """,
        )

    def executable(self, name, body):
        path = self.root / name
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)

    def launch(self, script, action, mask=None):
        env = dict(
            PATH=f"{self.root}:{os.environ['PATH']}", CRACK_PYTHON=str(self.root / "python-stub")
        )
        if mask is not None:
            env["CUDA_VISIBLE_DEVICES"] = mask
        return subprocess.run(
            [f"./{script}", action],
            env=env,
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=10,
        )

    def test_worker_status_and_gpu_mask(self):
        for script in LAUNCHERS:
            for mask in (None, "", "2,0", "literal '$HOME'"):
                with self.subTest(script=script, mask=mask):
                    result = self.launch(script, "full", mask)
                    self.assertEqual(result.returncode, 37, result)
                    expected = "unset" if mask is None else mask
                    self.assertIn(f"mask={expected}", result.stdout.splitlines())

    def test_follow_requires_final_batch_status(self):
        for script, folder in LAUNCHERS.items():
            log = self.root / "runs" / folder / "current"
            log.parent.mkdir(parents=True)
            for final, code in (
                ("GPU 1 finished job exit=0 verified=True", 1),
                ("full exit=256 invalid", 1),
                ("full exit=9 failed", 9),
                ("full exit=0 done", 0),
            ):
                with self.subTest(script=script, final=final):
                    log.write_text(f"full exit=0 earlier\n{final}\n")
                    result = self.launch(script, "follow")
                    self.assertEqual(result.returncode, code, result)


class SmokeTests(unittest.TestCase):
    def test_requires_parent_before_selecting_gpu(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(batch.parent, "OUT", Path(folder)),
            patch.object(batch, "choose") as choose,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            with self.assertRaisesRegex(RuntimeError, "run_supplement"):
                batch.main("smoke", "cpu")
            with self.assertRaisesRegex(RuntimeError, "run_supplement"):
                batch.smoke("auto")
            choose.assert_not_called()
            self.assertNotIn("SMOKE OK", out.getvalue())

    def test_calibrates_available_parent_jobs(self):
        jobs = [("crack500", 29), ("deepcrack", 43), ("crack500", 43)]
        rows = list(range(5))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(batch.parent, "OUT", Path(folder)),
            patch.object(
                batch, "inventory", return_value=(None, None, Path(folder), None, rows, None)
            ) as inventory,
            patch.object(batch, "seed_all"),
            patch.object(batch, "load_head", return_value="head"),
            patch.object(
                batch,
                "calibrate",
                return_value=dict(keys=rows[:4], dice_search=dict(calibrated=True)),
            ) as calibrate,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            for job in jobs:
                source = Path(folder) / batch.parent.name(*job)
                source.mkdir()
                (source / "done.json").touch()
            batch.smoke("cpu")
            self.assertEqual(inventory.call_args_list, [call(*job) for job in jobs])
            expected = call(rows[:4], Path(folder) / "maps", "head", "cpu")
            self.assertEqual(calibrate.call_args_list, [expected] * len(jobs))
            self.assertIn("SMOKE OK", out.getvalue())


if __name__ == "__main__":
    unittest.main()
