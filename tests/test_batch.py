"""End-to-end orchestration on artificial images. Never reads real test labels."""
import tempfile, unittest, contextlib, io
from pathlib import Path
from unittest.mock import patch
import json, numpy as np, torch
from crack import job, engine, evaluate, data
from crack.batch import summarize
from crack.report import paired


class DryBatch(unittest.TestCase):
    def test_evaluation_routes(self):
        store = {}

        def rows(ds, role, smoke=False):
            key = ds + "/" + role + "/stub"
            if key not in store:
                y = np.zeros((144, 260), np.uint8)
                y[12:18, 5:98] = 1
                store[key] = np.repeat((y * 255)[:, :, None], 3, axis=-1), y
            return [dict(ds=ds, split=role, h=144, w=260, key=key)]

        def read(r, labels_only=False):
            return store[r["key"]][1] if labels_only else store[r["key"]]

        class Net(torch.nn.Module):
            def forward(self, x):
                return 10 * x[:, :1] - 5

        def build(*args):
            return Net()

        def fake_train(*args, **kw):
            engine.save({}, args[3] / "fit.json")
            engine.save({}, args[3] / "best.pt")

        def head(*a):
            module = engine.Refiner(a[5]).eval()
            engine.save({}, a[2] / (a[5] + ".pt"))
            return module

        def cache(model, rs, base, device, stride=512):
            engine.cache_logits(model, rs, base, "cpu", stride)

        def consume(mode, head, base, rs, device, dst, lock, topo=False):
            return evaluate.evaluate(mode, head, base, rs, "cpu", dst, lock, topo)

        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            root = Path(folder)
            for mod, key, fn in [
                (job, "subset", rows),
                (job, "build", build),
                (job, "train", fake_train),
                (job, "fit_head", head),
                (job, "cache_logits", cache),
                (job, "evaluate", consume),
                (evaluate, "read", read),
                (engine, "read", read),
                (torch.cuda, "get_device_name", lambda: "cpu"),
                (torch.cuda, "max_memory_allocated", lambda: 0),
            ]:
                stack.enter_context(patch.object(mod, key, fn))
            with contextlib.redirect_stdout(io.StringIO()):
                for stage in ["fit", "test", "test"]:
                    job.launch(root, stage, "crack500", "mixer", 17)
            out = root / "crack500_mixer_17"
            self.assertTrue((out / "fit_done.json").exists() and (out / "test.json").exists())
            self.assertEqual(summarize(root), 40)
            self.assertGreater(paired(root), 0)
            locked = json.loads((out / "validation/full.json").read_text())["calibration"]
            for m in ["blocked", "inside", "full"]:
                self.assertEqual(
                    locked,
                    json.loads((out / ("crack500/" + m + ".json")).read_text())["calibration"],
                )
            self.assertEqual(
                {p.parent.name for p in out.glob("*/full.json")}, {"validation", "crack500"}
            )

            # A marker alone must not hide missing output, changed weights or a
            # replacement score file after a successful end-to-end run.
            with patch.object(job, "subset", rows):
                for artifact in [
                    "full.pt",
                    "validation/base.json",
                    "crack500/full.json",
                    "maps/crack500/test/stub.npy",
                    "test.json",
                ]:
                    path = out / artifact
                    raw = path.read_bytes()
                    path.unlink()
                    if artifact != "test.json":
                        with self.assertRaises(RuntimeError, msg=artifact):
                            job.launch(root, "test", "crack500", "mixer", 17)
                    path.write_bytes(b"not-json" if artifact == "test.json" else raw + b" ")
                    with self.assertRaises(RuntimeError, msg=artifact):
                        job.launch(root, "test", "crack500", "mixer", 17)
                    path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
