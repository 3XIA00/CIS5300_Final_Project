"""Tests for deepmoji.features (numpy only; no torch or torchMoji needed).

Run from the project root: python -m unittest discover code/tests
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

try:
    import numpy as np
    from deepmoji import features
except ImportError:  # numpy missing: score.py's tests still run
    np = None


def rec(split, dialogue, utterance):
    return {"id": f"{split}:{dialogue}:{utterance}"}


@unittest.skipIf(np is None, "numpy not installed")
class HyphenTest(unittest.TestCase):
    def test_splits_hyphens_between_letters(self):
        self.assertEqual(features.split_hyphens("I-I don't know, no-no-no!"), "I I don't know, no no no!")
        self.assertEqual(features.split_hyphens("Uh-oh"), "Uh oh")

    def test_keeps_other_hyphens(self):
        for text in ("wait - what", "it's -5 out", "so--", "3-4 people", "a- b"):
            self.assertEqual(features.split_hyphens(text), text)

    def test_text_modes(self):
        self.assertEqual(features.deepmoji_text("i-i", features.TEXT_RAW), "i-i")
        self.assertEqual(features.deepmoji_text("i-i"), "i i")
        with self.assertRaises(ValueError):
            features.deepmoji_text("x", "lowercase")


@unittest.skipIf(np is None, "numpy not installed")
class StandardizerTest(unittest.TestCase):
    def test_z_scores_use_train_statistics_and_are_clipped(self):
        train = np.array([[0.0, 1.0], [2.0, 1.0], [4.0, 1.0]])  # dim 1 is constant
        s = features.Standardizer.fit(train, z_clip=5.0)
        self.assertEqual(s.floored_dims, 1)
        z = s.transform(np.array([[2.0, 1.0], [2.0 + 100 * np.std([0, 2, 4]), 1.5]]))
        self.assertEqual(z.dtype, np.float32)
        np.testing.assert_allclose(z[0], [0.0, 0.0])
        np.testing.assert_allclose(z[1], [5.0, 5.0])  # both clipped, no inf from the constant dim
        self.assertAlmostEqual(s.clipped_share(np.array([[2.0, 1.0], [400.0, 1.0]])), 0.25)

    def test_no_clip(self):
        s = features.Standardizer.fit(np.array([[0.0], [2.0]]), z_clip=None)
        np.testing.assert_allclose(s.transform(np.array([[102.0]])), [[101.0]])

    def test_small_std_is_not_floored(self):
        train = np.array([[0.0], [6.4e-4]])  # std 3.2e-4, the smallest pretrained std in deepmoji.md
        self.assertEqual(features.Standardizer.fit(train).floored_dims, 0)


@unittest.skipIf(np is None, "numpy not installed")
class StandardizedFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.rng = np.random.default_rng(0)
        for split, n in (("train", 6), ("dev", 3), ("test", 3)):
            np.save(self.dir / f"{split}.npy", self.rng.normal(size=(n, 4)).astype(np.float32))
            ids = [f"{split}:{k}:0" for k in range(n)]
            (self.dir / f"{split}_ids.json").write_text(json.dumps(ids), encoding="utf-8")

    def write_meta(self, text):
        (self.dir / "meta.json").write_text(json.dumps({"encoder": "pretrained", "text": text}), encoding="utf-8")

    def test_rows_follow_record_order_and_train_statistics(self):
        self.write_meta(features.TEXT_HYPHEN_SPLIT)
        records = {"train": [rec("train", 5, 0), rec("train", 0, 0)], "dev": [rec("dev", 2, 0)]}
        out, info = features.standardized_features(self.dir, records)
        train = np.load(self.dir / "train.npy").astype(np.float64)
        mean, std = train.mean(0), train.std(0)
        np.testing.assert_allclose(out["train"][0], np.clip((train[5] - mean) / std, -5, 5), rtol=1e-5)
        dev = np.load(self.dir / "dev.npy").astype(np.float64)
        np.testing.assert_allclose(out["dev"][0], np.clip((dev[2] - mean) / std, -5, 5), rtol=1e-5)
        self.assertEqual(info["z_clip"], 5.0)

    def test_train_clean_uses_train_features(self):
        self.write_meta(features.TEXT_HYPHEN_SPLIT)
        out, _ = features.standardized_features(self.dir, {"train_clean": [rec("train", 1, 0)]})
        self.assertEqual(out["train_clean"].shape, (1, 4))

    def test_missing_ids_are_refused(self):
        self.write_meta(features.TEXT_HYPHEN_SPLIT)
        with self.assertRaises(SystemExit):
            features.standardized_features(self.dir, {"dev": [rec("dev", 99, 0)]})

    def test_old_or_raw_features_are_refused(self):
        with self.assertRaises(SystemExit):  # no meta.json: the PR #8 features
            features.standardized_features(self.dir, {"dev": [rec("dev", 0, 0)]})
        self.write_meta(features.TEXT_RAW)
        with self.assertRaises(SystemExit):
            features.standardized_features(self.dir, {"dev": [rec("dev", 0, 0)]})


if __name__ == "__main__":
    unittest.main()
