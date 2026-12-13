"""Tests for the dialogue-history encoding in strong_baseline.train.Encoded.

Needs torch, transformers and a cached roberta-base tokenizer; skipped otherwise.
Run from the project root: python -m unittest discover code/tests
"""

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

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
        with_history = 0
        for i, record in enumerate(self.dev):
            ids = encoded.enc["input_ids"][i]
            self.assertLessEqual(len(ids), max_length)
            self.assertEqual(ids[0], cls_id)
            target_only = TOKENIZER(data.format_turn(record))["input_ids"]
            if len(target_only) > max_length:  # target alone too long: truncated as in condition B
                self.assertEqual(ids, TOKENIZER(data.format_turn(record), truncation=True,
                                                max_length=max_length)["input_ids"])
                continue
            if ids == target_only:  # no history, or every turn had to be dropped
                continue
            # <s> history </s></s> target </s>: the target is the last segment, uncut
            self.assertTrue(history[record["id"]])
            self.assertIn([sep, sep], [ids[j:j + 2] for j in range(len(ids) - 1)])
            self.assertEqual(ids[-len(target_only) + 1:], target_only[1:])
            with_history += 1
        self.assertGreater(with_history, 0)
        stats = encoded.length_stats
        self.assertGreater(stats["utterances_with_turns_dropped"], 0)
        self.assertLess(stats["turns_kept"], stats["turns_available"])
        self.assertEqual(stats["utterances_with_history"],
                         sum(bool(turns) for turns in history.values()))

    def test_first_turns_have_no_history_and_later_turns_start_with_it(self):
        encoded = Encoded(self.dev, TOKENIZER, self.label_map, 256, 3)
        history = data.previous_turns(self.dev, 3)
        first_turns = [i for i, r in enumerate(self.dev) if not history[r["id"]]]
        self.assertEqual(len(first_turns), 1109 - 995)  # one per dev dialogue
        for i in first_turns:  # no history: exactly the condition-B input
            self.assertEqual(encoded.enc["input_ids"][i], TOKENIZER(data.format_turn(self.dev[i]))["input_ids"])
        # dev:0:1 has one previous turn (dev:0:0): <s> turn </s></s> target </s>
        i = [r["id"] for r in self.dev].index("dev:0:1")
        self.assertEqual([r["id"] for r in history["dev:0:1"]], ["dev:0:0"])
        expected = TOKENIZER(data.format_turn(self.dev[i - 1]), data.format_turn(self.dev[i]))["input_ids"]
        self.assertEqual(encoded.enc["input_ids"][i], expected)

if __name__ == "__main__":
    unittest.main()
