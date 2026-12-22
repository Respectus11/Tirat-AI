"""Unit tests for Tirat AI training/evaluation pipelines (leakage, labels, parity)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_TRAINING_DIR = Path(__file__).resolve().parents[1]
REDCHILI_DIR = MODEL_TRAINING_DIR / "redchili"
for p in (str(MODEL_TRAINING_DIR), str(REDCHILI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import data_prep  # noqa: E402
import data_prep_redchili  # noqa: E402
import test_helpers  # noqa: E402
import train  # noqa: E402


def _write_dummy_image(path: Path, size: tuple[int, int] = (320, 240), ext: str = "JPEG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(path.name)) % (2**32))
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format=ext)


class TestTeffPipeline(unittest.TestCase):
    def test_zero_leakage_and_no_fabricated_pct_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(10):
                _write_dummy_image(root / "pure" / f"pure_{i:02d}.jpg")
                _write_dummy_image(root / "adulterated_wood" / f"wood_25_{i:02d}.jpg")
                _write_dummy_image(root / "adulterated_gypsum" / f"gypsum_untagged_{i:02d}.png", ext="PNG")

            splits, stats = data_prep.build_file_lists(root)
            train_p = set(splits["train"][0])
            val_p = set(splits["val"][0])
            test_p = set(splits["test"][0])

            self.assertEqual(len(train_p & val_p), 0)
            self.assertEqual(len(train_p & test_p), 0)
            self.assertEqual(len(val_p & test_p), 0)
            self.assertEqual(len(train_p) + len(val_p) + len(test_p), 30)
            self.assertNotIn("fallback_bins_by_class", stats)

            # Pure and untagged samples must keep -1, tagged wood_25 -> index 3
            all_cls = splits["train"][1] + splits["val"][1] + splits["test"][1]
            all_pct = splits["train"][2] + splits["val"][2] + splits["test"][2]
            for c, b in zip(all_cls, all_pct):
                if c == 0:
                    self.assertEqual(b, -1)
                elif c == 1:
                    self.assertEqual(b, data_prep.PCT_BINS.index(25))
                elif c == 2:
                    self.assertEqual(b, -1)

    def test_decode_jpg_and_png_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jpg = Path(tmp) / "sample.jpg"
            png = Path(tmp) / "sample.png"
            _write_dummy_image(jpg, size=(400, 200), ext="JPEG")
            _write_dummy_image(png, size=(200, 400), ext="PNG")

            import tensorflow as tf
            for p in (jpg, png):
                tensor = data_prep._load_and_preprocess(tf.constant(str(p)))
                self.assertEqual(tensor.shape, (224, 224, 3))
                self.assertEqual(tensor.dtype, tf.float32)

    def test_masked_pct_loss_and_plot_curves(self) -> None:
        import tensorflow as tf

        y_true = tf.constant([-1, 0, -1, 2], dtype=tf.int32)
        y_pred = tf.constant(
            [
                [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.9, 0.1, 0.0, 0.0, 0.0],
            ],
            dtype=tf.float32,
        )
        loss = train.masked_pct_loss(y_true, y_pred)
        acc = train.masked_pct_accuracy(y_true, y_pred)
        self.assertFalse(np.isnan(float(loss.numpy())))
        self.assertAlmostEqual(float(acc.numpy()), 1.0, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "curves.png"
            history = {
                "verdict_accuracy": [0.5, 0.8],
                "val_verdict_accuracy": [0.4, 0.75],
                "loss": [1.2, 0.6],
                "val_loss": [1.3, 0.7],
            }
            train.plot_curves(history, out_png)
            self.assertTrue(out_png.exists())


class TestRedChiliPipeline(unittest.TestCase):
    def test_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(10):
                _write_dummy_image(root / "C1_PWH" / f"p_{i:02d}.jpg")
                _write_dummy_image(root / "WHBM_10" / f"a_{i:02d}.jpg")

            splits, _ = data_prep_redchili.build_file_lists(root, balance_1to1=False)
            train_p = set(splits["train"][0])
            val_p = set(splits["val"][0])
            test_p = set(splits["test"][0])

            self.assertEqual(len(train_p & val_p), 0)
            self.assertEqual(len(train_p & test_p), 0)
            self.assertEqual(len(val_p & test_p), 0)
            self.assertEqual(len(train_p) + len(val_p) + len(test_p), 20)

    def test_preprocessing_and_gates_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rect.jpg"
            _write_dummy_image(p, size=(448, 224), ext="JPEG")
            cropped = test_helpers.load_and_center_crop(p)
            self.assertEqual(cropped.size, (224, 224))

        # Flat red image: passes redRatio, fails textureVariance and sharpnessScore
        flat_red = np.full((224, 224, 3), [210.0, 20.0, 20.0], dtype=np.float32)
        rr, tv, sharp, passed = test_helpers.compute_app_gates(flat_red)
        self.assertGreaterEqual(rr, test_helpers.RED_RATIO_MIN)
        self.assertLess(tv, test_helpers.TEXTURE_VARIANCE_MIN)
        self.assertLess(sharp, test_helpers.SHARPNESS_MIN)
        self.assertFalse(passed)

        # High-contrast red checkerboard: passes all 3 gates
        checker = np.zeros((224, 224, 3), dtype=np.float32)
        checker[:, :, 0] = 200.0
        checker[::2, ::2, 0] = 120.0
        checker[1::2, 1::2, 0] = 120.0
        checker[:, :, 1] = 20.0
        checker[:, :, 2] = 20.0
        rr2, tv2, sharp2, passed2 = test_helpers.compute_app_gates(checker)
        self.assertGreaterEqual(rr2, test_helpers.RED_RATIO_MIN)
        self.assertGreaterEqual(tv2, test_helpers.TEXTURE_VARIANCE_MIN)
        self.assertGreaterEqual(sharp2, test_helpers.SHARPNESS_MIN)
        self.assertTrue(passed2)


if __name__ == "__main__":
    unittest.main()
