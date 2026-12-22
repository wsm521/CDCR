import unittest
import numpy as np
import torch
from crack.structure import Refiner, features, refine_loss, shift
from crack.data import predict, grid, subset, TrainImages
from crack.engine import refined, seed_all
from crack.evaluate import area_score, hysteresis, seam


class TestPipeline(unittest.TestCase):
    def setUp(self):
        seed_all(11)

    def test_tiling(self):
        class Pass(torch.nn.Module):
            def forward(self, x):
                return x[:, :1]

        for h, w in [(33, 43), (120, 1000), (539, 780), (512, 512), (1, 12)]:
            x = np.random.default_rng(1).integers(0, 256, (h, w, 3), dtype=np.uint8)
            for stride in (256, 512):
                y = predict(Pass(), x, "cpu", stride)
                np.testing.assert_allclose(y, x[:, :, 0] / 255.0, atol=1e-6)

    def test_shift_no_wrap(self):
        x = torch.arange(36).reshape(1, 1, 6, 6)
        self.assertEqual(int(shift(x, 2, -1)[0, 0, 1, 1]), 18)
        self.assertEqual(int(shift(x, 2, -1)[0, 0, 3, 0]), 0)

    def test_evidence(self):
        z = torch.full((1, 1, 128, 128), -10.0)
        z[..., 61, 5:121] = 10
        f = features(z, "full")
        self.assertGreater(f[0, 4, 61, 64].item(), 0.98)
        self.assertLess(f[0, 4, 25, 25].item(), 0.05)

    def test_residual(self):
        x = torch.randn(2, 1, 256, 256)
        y = torch.zeros_like(x)
        for mode in ["local", "direction", "full"]:
            m = Refiner(mode)
            out = m(x)
            self.assertTrue(torch.equal(x, out))
            l = refine_loss(out, y, mode)
            l.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_halo(self):
        z = np.random.default_rng(7).normal(size=(151, 683)).astype("float32")
        m = Refiner("full")
        torch.nn.init.normal_(m.net[-1].weight, std=0.4)
        with torch.inference_mode():
            a = m(torch.from_numpy(z)[None, None])[0, 0].numpy()
            b = refined(z, m, "cpu")
            c = refined(z, m, "cpu", True)
            d = refined(z, m, "cpu", blocked=True)
        np.testing.assert_allclose(a, b, atol=2e-5)
        self.assertGreater(abs(b - c).max(), 1e-4)
        H, W, y, x = grid(*z.shape)
        np.testing.assert_allclose(b[:, : 512 - x - 56], c[:, : 512 - x - 56], atol=2e-5)
        np.testing.assert_allclose(b[:, : 512 - x - 56], d[:, : 512 - x - 56], atol=2e-5)
        self.assertGreater(abs(b - d).max(), 1e-5)

    def test_control(self):
        p = np.zeros((256, 256), np.float32)
        p[100, 120:145] = 0.9
        self.assertGreater(area_score(p)[100, 125], area_score(p, True)[100, 125])
        self.assertTrue(np.array_equal(hysteresis(p), p))
        self.assertEqual(seam(p, p, 0.5)["seam_tp"], 0)

    def test_protocol(self):
        if not __import__("pathlib").Path("data/index.csv").exists():
            self.skipTest("not prepared")
        for ds in ["crack500", "deepcrack"]:
            a, b, c = [{r["rgb"] for r in subset(ds, s)} for s in ("train", "val", "test")]
            self.assertFalse((a & b) | (b & c) | (a & c))
            with self.assertRaises(AssertionError):
                TrainImages(subset(ds, "test"), 17, 0, 1)
            with self.assertRaises(AssertionError):
                subset(ds, "test", True)


if __name__ == "__main__":
    unittest.main()
