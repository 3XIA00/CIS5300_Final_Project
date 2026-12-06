"""Tests for the dialogue-history encoding in strong_baseline.train.Encoded.

Needs torch, transformers and a cached roberta-base tokenizer; skipped otherwise.
Run from the repository root: python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from transformers import AutoTokenizer

    from strong_baseline import data
    from strong_baseline.train import Encoded

    TOKENIZER = AutoTokenizer.from_pretrained("roberta-base", local_files_only=True)
except Exception as error:  # torch/transformers missing or tokenizer not downloaded
    TOKENIZER, SKIP_REASON = None, f"roberta-base tokenizer unavailable: {error}"
else:
    SKIP_REASON = ""


@unittest.skipIf(TOKENIZER is None, SKIP_REASON)
class EncodedContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.label_map = data.load_label_map()
        cls.dev = data.load_split("dev")

    def test_zero_history_matches_milestone2_encoding(self):
        # Milestone 2 (condition B) tokenized "Speaker: text" alone with truncation at 128.
        targets = [f"{r['speaker']}: {r['text']}" for r in self.dev]
        expected = TOKENIZER(targets, truncation=True, max_length=128)["input_ids"]
        encoded = Encoded(self.dev, TOKENIZER, self.label_map, 128, 0)
        self.assertEqual(list(encoded.enc["input_ids"]), list(expected))
        self.assertEqual(set(encoded.length_stats), {"max", "p95", "truncated"})

    def test_history_inputs_fit_and_end_with_the_whole_target(self):
        max_length = 48  # small, so that some turns must be dropped
        encoded = Encoded(self.dev, TOKENIZER, self.label_map, max_length, 3)
        history = data.previous_turns(self.dev, 3)
        sep, cls_id = TOKENIZER.sep_token_id, TOKENIZER.cls_token_id
        for i, record in enumerate(self.dev):
            ids = encoded.enc["input_ids"][i]
            self.assertLessEqual(len(ids), max_length)
            self.assertEqual(ids[0], cls_id)
            target_ids = TOKENIZER(data.format_turn(record))["input_ids"][1:-1]
            if history[record["id"]] and [sep, sep] in [ids[j:j + 2] for j in range(len(ids) - 1)]:
                # <s> history </s></s> target </s>: the target is the last segment, uncut
                self.assertEqual(ids[-1 - len(target_ids):-1], target_ids)
        stats = encoded.length_stats
        self.assertGreater(stats["utterances_with_turns_dropped"], 0)
        self.assertLess(stats["turns_kept"], stats["turns_available"])
        self.assertEqual(stats["utterances_with_history"],
                         sum(bool(turns) for turns in history.values()))

    def test_first_turn_of_a_dialogue_has_no_history(self):
        encoded = Encoded(self.dev[:5], TOKENIZER, self.label_map, 256, 3)
        first = min(range(5), key=lambda i: (self.dev[i]["dialogue_id"], self.dev[i]["utterance_id"]))
        expected = TOKENIZER(data.format_turn(self.dev[first]))["input_ids"]
        if not data.previous_turns(self.dev[:5], 3)[self.dev[first]["id"]]:
            self.assertEqual(encoded.enc["input_ids"][first], expected)


if __name__ == "__main__":
    unittest.main()
