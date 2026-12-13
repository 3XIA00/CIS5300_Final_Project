"""Tests for strong_baseline.data (standard library only; no torch needed).

Run from the project root: python -m unittest discover code/tests
"""

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from strong_baseline import data  # noqa: E402


def rec(dialogue, utterance, speaker="A", text="hi", label="neutral"):
    return {"id": f"test:{dialogue}:{utterance}", "dialogue_id": dialogue, "utterance_id": utterance,
            "speaker": speaker, "text": text, "label": label}


class BuildInputTest(unittest.TestCase):
    def test_target_only_is_speaker_colon_text(self):
        self.assertEqual(data.build_input(rec(0, 0, "Ross", "We were on a break!")),
                         (None, "Ross: We were on a break!"))

    def test_history_is_oldest_first_and_separate_from_target(self):
        history = [rec(0, 0, "A", "one"), rec(0, 1, "B", "two")]
        context, target = data.build_input(rec(0, 2, "C", "three"), history)
        self.assertEqual(context, "A: one </s> B: two")
        self.assertEqual(target, "C: three")


def word_count(history_text, target):
    """Stand-in tokenizer: one token per word plus 4 special tokens, like a RoBERTa pair."""
    return len(history_text.split()) + len(target.split()) + 4


class FitHistoryTest(unittest.TestCase):
    history = [rec(0, 0, "A", "one one one"), rec(0, 1, "B", "two"), rec(0, 2, "C", "three")]
    target = rec(0, 3, "D", "four")

    def test_keeps_everything_when_it_fits(self):
        context, target, kept = data.fit_history(self.target, self.history, word_count, 100)
        self.assertEqual((context, target, kept), ("A: one one one </s> B: two </s> C: three", "D: four", 3))

    def test_drops_whole_oldest_turns_first(self):
        # all three turns: 16 tokens; without the oldest: 11; only the newest: 8; target alone: 6
        context, _, kept = data.fit_history(self.target, self.history, word_count, 11)
        self.assertEqual((context, kept), ("B: two </s> C: three", 2))
        context, _, kept = data.fit_history(self.target, self.history, word_count, 8)
        self.assertEqual((context, kept), ("C: three", 1))

    def test_no_history_left_when_target_alone_is_too_long(self):
        context, target, kept = data.fit_history(self.target, self.history, word_count, 7)
        self.assertEqual((context, target, kept), (None, "D: four", 0))

    def test_empty_history(self):
        self.assertEqual(data.fit_history(self.target, [], word_count, 100), (None, "D: four", 0))


class PreviousTurnsTest(unittest.TestCase):
    def test_uses_observed_order_not_id_arithmetic(self):
        # utterance 1 is missing and records are shuffled
        records = [rec(5, 3), rec(5, 0), rec(5, 2), rec(7, 0)]
        history = data.previous_turns(records, 1)
        self.assertEqual([r["id"] for r in history["test:5:2"]], ["test:5:0"])
        self.assertEqual([r["id"] for r in history["test:5:3"]], ["test:5:2"])
        self.assertEqual(history["test:7:0"], [])

    def test_zero_history_is_empty_for_all(self):
        records = [rec(0, i) for i in range(4)]
        self.assertTrue(all(v == [] for v in data.previous_turns(records, 0).values()))


class RealDataTest(unittest.TestCase):
    def test_splits_and_labels_load(self):
        label_map = data.load_label_map()
        names = data.label_names(label_map)
        self.assertEqual(names[0], "neutral")
        self.assertEqual(len(names), 7)
        sizes = {split: len(data.load_split(split)) for split in ("train", "dev", "test")}
        self.assertEqual(sizes, {"train": 9989, "dev": 1109, "test": 2610})
        for record in data.load_split("dev"):
            self.assertIn(record["label"], label_map)


if __name__ == "__main__":
    unittest.main()
