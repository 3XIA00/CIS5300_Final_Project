"""Load cached DeepMoji features for training and apply the Milestone 3 preprocessing rules.

numpy and the standard library only, so it can be tested without torch or torchMoji.

The rules below were settled for Milestone 3 (deepmoji.md, "Decisions for Milestone 3"). They are the
same for the pretrained branch (D / CD) and the random-weight control (R / CR):

1. Standardise each dimension with mean and standard deviation from the full official train split,
   then clip z-scores to [-Z_CLIP, Z_CLIP]. The standard deviation only gets a tiny floor (STD_FLOOR)
   against division by zero; a larger floor would change hundreds of dimensions, and many more in
   the random control than in the pretrained branch.
3. DeepMoji's input text has hyphens between letters replaced by spaces ("i-i" -> "i i").
   This changes DeepMoji's input only; RoBERTa always gets the original text.
"""

import json
import re
from pathlib import Path

import numpy as np

Z_CLIP = 5.0
STD_FLOOR = 1e-6
TEXT_HYPHEN_SPLIT = "hyphens-between-letters-split"
TEXT_RAW = "raw"
_HYPHEN = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")


def split_hyphens(text):
    """Replace a hyphen between two letters with a space: stuttered words ("i-i", "no-no") and
    hyphenated words become words DeepMoji knows. Other hyphens (" - ", "-5", "--") are kept."""
    return _HYPHEN.sub(" ", text)


def deepmoji_text(text, mode=TEXT_HYPHEN_SPLIT):
    if mode == TEXT_HYPHEN_SPLIT:
        return split_hyphens(text)
    if mode == TEXT_RAW:
        return text
    raise ValueError(f"unknown DeepMoji text mode {mode!r}")


class Standardizer:
    """Per-dimension z-scores with train statistics, then clipping (rule 1 above)."""

    def __init__(self, mean, std, z_clip=Z_CLIP, std_floor=STD_FLOOR):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.raw_std = np.asarray(std, dtype=np.float64)
        self.std = np.maximum(self.raw_std, std_floor)
        self.z_clip = z_clip
        self.floored_dims = int((self.raw_std < std_floor).sum())

    @classmethod
    def fit(cls, train_features, **kwargs):
        x = np.asarray(train_features, dtype=np.float64)
        return cls(x.mean(0), x.std(0), **kwargs)

    def transform(self, features):
        z = (np.asarray(features, dtype=np.float64) - self.mean) / self.std
        if self.z_clip is not None:
            z = np.clip(z, -self.z_clip, self.z_clip)
        return z.astype(np.float32)

    def clipped_share(self, features):
        """Share of values that clipping changes (for run.json)."""
        if self.z_clip is None:
            return 0.0
        z = np.abs((np.asarray(features, dtype=np.float64) - self.mean) / self.std)
        return float((z > self.z_clip).mean())


def read_meta(feature_dir):
    path = Path(feature_dir) / "meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_meta(feature_dir, expected_text=TEXT_HYPHEN_SPLIT):
    """Refuse features extracted under other rules (e.g. the raw-text features from PR #8)."""
    meta = read_meta(feature_dir)
    if meta is None:
        raise SystemExit(f"{feature_dir}/meta.json is missing: these features predate the Milestone 3 rules. "
                         "Re-extract with  python -m deepmoji.extract_features")
    if meta.get("text") != expected_text:
        raise SystemExit(f"{feature_dir} was extracted with DeepMoji text {meta.get('text')!r}, "
                         f"expected {expected_text!r}. Re-extract with  python -m deepmoji.extract_features")
    return meta


def load_split_features(feature_dir, split):
    """Return ({id: row index}, matrix) for one cached split."""
    feature_dir = Path(feature_dir)
    matrix = np.load(feature_dir / f"{split}.npy")
    ids = json.loads((feature_dir / f"{split}_ids.json").read_text(encoding="utf-8"))
    if len(ids) != len(matrix) or len(set(ids)) != len(ids):
        raise SystemExit(f"{feature_dir}/{split}: ids and feature rows do not match")
    return {i: k for k, i in enumerate(ids)}, matrix


def rows_for(records, index, matrix, where):
    """Feature rows in the order of `records` (looked up by id, never by position)."""
    missing = [r["id"] for r in records if r["id"] not in index]
    if missing:
        raise SystemExit(f"{where}: no DeepMoji features for {len(missing)} records, e.g. {missing[:3]}")
    return matrix[[index[r["id"]] for r in records]]


def standardized_features(feature_dir, records_by_split, z_clip=Z_CLIP, expected_text=TEXT_HYPHEN_SPLIT):
    """Standardised, clipped features for each split's records, plus a summary for run.json.

    records_by_split maps a split name to its records. train_clean records are looked up in the train
    features. Statistics always come from the full official train split, also under --limit.
    """
    meta = check_meta(feature_dir, expected_text)
    train_index, train_matrix = load_split_features(feature_dir, "train")
    standardizer = Standardizer.fit(train_matrix, z_clip=z_clip)
    out, clipped = {}, {}
    for split, records in records_by_split.items():
        source = "train" if split in ("train", "train_clean") else split
        index, matrix = (train_index, train_matrix) if source == "train" else load_split_features(feature_dir, source)
        raw = rows_for(records, index, matrix, f"{feature_dir}/{source}")
        out[split] = standardizer.transform(raw)
        clipped[split] = round(100 * standardizer.clipped_share(raw), 4)
    info = {"feature_dir": str(feature_dir), "meta": meta, "z_clip": z_clip, "std_floor": STD_FLOOR,
            "floored_dims": standardizer.floored_dims, "clipped_pct": clipped}
    return out, info
