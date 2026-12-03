"""Time-based split of each block (global temporal split, Gusak et al., RecSys 2025): windows, training
instances, test targets. No torch here."""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Window:
    """Time boundaries of one block, in unix seconds.

    training data = [load_start, load_end): model input, and every position in it can be a training target
    test window   = [load_end, eval_end)
    target_start  = start of the block's own period; [load_start, target_start) is the previous block's test window.
    The previous block's test window is part of this block's training data, except the events that were test
    targets (eval_target_events), which never become training targets."""
    block_id: int
    load_start: int
    target_start: int
    load_end: int
    eval_end: int | None

    @property
    def has_eval(self) -> bool:
        return self.eval_end is not None


def load_windows(path):
    payload = json.loads(Path(path).read_text())
    return [Window(**w) for w in payload['windows']]


MIN_SEQ_LENGTH = 3


def left_pad(seq, size):
    """Zero-pad on the left to length size (a longer seq is returned as it is)."""
    if len(seq) >= size:
        return list(seq)
    return [0] * (size - len(seq)) + list(seq)


def lti_position(is_in_target):
    """Position of the validation target: the last position that can be a training target, or None."""
    for j in range(len(is_in_target) - 1, -1, -1):
        if is_in_target[j]:
            return j
    return None


def build_train_instances(items, is_target, window_size):
    """Training window of one user, as in the SASRec paper: the most recent window_size + 1 items give one window
    with a target at every position. Positions whose target is masked (is_target False) get target 0.

    Returns [(train_seq, pos_seq)] with both lists of length window_size, or [] when the sequence is
    too short or no target is left."""
    n = len(items)
    if n < MIN_SEQ_LENGTH:
        return []
    if n < window_size + 1:
        seq_idx, pos_idx = list(range(0, n - 1)), list(range(1, n))
    else:
        seq_idx, pos_idx = list(range(n - window_size - 1, n - 1)), list(range(n - window_size, n))

    pos_seq = [items[j] if is_target[j] else 0 for j in pos_idx]
    if not any(pos_seq):
        return []
    return [(left_pad([items[j] for j in seq_idx], window_size), left_pad(pos_seq, window_size))]


def eval_target_events(eval_block):
    """Test targets of a block as events {(user_id, timestamp)}: each user's last event in the test window.
    These events must never become training targets in a later block; the other events of the test window may.
    They are identified as events, not as items, so a later interaction with the same item is still trained."""
    last = {}
    for r in eval_block.itertuples():
        if r.user_id not in last or r.timestamp > last[r.user_id]:
            last[r.user_id] = r.timestamp
    return set(last.items())


def build_eval_instances(items, target_indices, window_size):
    """[(input_seq, target_item)]: the input is the window_size items right before the target."""
    out = []
    for j in target_indices:
        lo = max(0, j - window_size)
        out.append((left_pad(items[lo:j], window_size), items[j]))
    return out
