"""Load MELD records and build model inputs.

This module uses only the standard library, so it can be tested without torch.

Input construction is isolated here on purpose: the Milestone 2 baseline
(condition B) uses only the current utterance, and Milestone 3 adds dialogue
history (conditions C, CR, CD) by changing only how inputs are built
(previous_turns, build_input, fit_history).
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # project root: the folder that holds data/, code/ and output/
DATA_DIR = ROOT / "data" / "processed"
LABEL_MAP = ROOT / "data" / "label_map.json"
SPLITS = ("train", "train_clean", "dev", "test")


def load_label_map(path=LABEL_MAP):
    """Return {label name: label id} from data/label_map.json."""
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def label_names(label_map):
    """Label names ordered by id, so index k of the classifier output is label k."""
    return [name for name, _ in sorted(label_map.items(), key=lambda item: item[1])]


def load_split(split, data_dir=DATA_DIR):
    """Read data/processed/<split>.jsonl as a list of dicts, in file order."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    path = Path(data_dir) / f"{split}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def group_dialogues(records):
    """Group records by dialogue and sort each dialogue by utterance_id.

    Utterance ids can have gaps (docs/data.md), so order comes from sorting the
    observed turns, never from arithmetic on ids.
    """
    dialogues = defaultdict(list)
    for record in records:
        dialogues[record["dialogue_id"]].append(record)
    for turns in dialogues.values():
        turns.sort(key=lambda record: record["utterance_id"])
    return dict(dialogues)


def previous_turns(records, n_history):
    """Return {id: [up to n_history previous records of the same dialogue, oldest first]}.

    With n_history=0 (the Milestone 2 baseline) every list is empty.
    """
    if n_history < 0:
        raise ValueError("n_history must be >= 0")
    history = {}
    for turns in group_dialogues(records).values():
        for position, record in enumerate(turns):
            start = max(0, position - n_history)
            history[record["id"]] = turns[start:position] if n_history else []
    return history


def format_turn(record):
    """'Speaker: text', the speaker-marked format used by EmoBERTa."""
    return f"{record['speaker']}: {record['text']}"


HISTORY_SEPARATOR = " </s> "


def history_text(turns):
    """Previous turns as one segment, oldest first, each 'Speaker: text', separated by </s>."""
    return HISTORY_SEPARATOR.join(format_turn(turn) for turn in turns)


def build_input(record, history=()):
    """Return (history_text_or_None, target_text) for one utterance.

    The target is always the current utterance; condition B passes no history and gets
    (None, 'Speaker: text'). With history the caller tokenizes the pair as two segments,
    <s> history </s></s> target </s>, so the history comes first in reading order and is
    clearly separated from the target. Use fit_history to respect a token limit.
    """
    target = format_turn(record)
    history = list(history)
    return (history_text(history) if history else None), target


def fit_history(record, history, count_tokens, max_length):
    """Drop whole turns, oldest first, until the input fits in max_length tokens.

    count_tokens(history_text, target_text) must return the length of the tokenized pair,
    special tokens included. Returns (history_text_or_None, target_text, turns_kept).
    The target is never shortened here; if even the target alone is too long, the caller
    truncates it the same way as in condition B.
    """
    turns = list(history)
    target = format_turn(record)
    while turns:
        text = history_text(turns)
        if count_tokens(text, target) <= max_length:
            return text, target, len(turns)
        turns = turns[1:]
    return None, target, 0
