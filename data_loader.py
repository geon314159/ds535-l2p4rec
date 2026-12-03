"""Dataset of one block: training windows, validation targets, test targets, and negative sampling."""
import hashlib
from collections import defaultdict

import torch
from torch.utils.data import DataLoader, Dataset

from gts_split import build_eval_instances, build_train_instances, lti_position
from utils import set_random_seed


class _InstanceDataset(Dataset):
    """Training instances as tensors, for the negative sampler."""

    def __init__(self, data_instances):
        self.data_instances = data_instances

    def __len__(self):
        return len(self.data_instances)

    def __getitem__(self, idx):
        user_id, train_seq, pos_seq = self.data_instances[idx]
        return torch.tensor(user_id), torch.tensor(train_seq), torch.tensor(pos_seq)


def sample_negatives(data_instances, candidate_items, user_excluded_items, num_train_neg, device, batch_size=256):
    """num_train_neg negatives for every position of every training instance.

    Candidates are candidate_items minus the row's own items (input and targets) and minus the user's excluded
    items. Returns a list parallel to data_instances, each entry [num_train_neg][window_size]."""
    dataloader = DataLoader(_InstanceDataset(data_instances), batch_size=batch_size,
                            shuffle=False, num_workers=1, pin_memory=True)
    all_items = torch.tensor(sorted(candidate_items), device=device)     # sorted: same seed, same negatives

    neg_train_seqs = []
    for batch_user_ids, batch_train_seqs, batch_pos_seqs in dataloader:
        batch_train_seqs = batch_train_seqs.to(all_items.device)
        batch_pos_seqs = batch_pos_seqs.to(all_items.device)
        own_items = torch.cat([batch_train_seqs, batch_pos_seqs], dim=1)
        row_own_mask = (own_items.unsqueeze(-1) == all_items.view(1, 1, -1)).any(dim=1)

        B, L = batch_train_seqs.shape
        neg_seqs = torch.zeros((B, num_train_neg, L), dtype=torch.long, device=all_items.device)
        for i in range(B):
            row_mask = ~row_own_mask[i]
            excluded = user_excluded_items.get(int(batch_user_ids[i]))
            if excluded:
                row_mask = row_mask & ~torch.isin(all_items, torch.tensor(list(excluded), device=all_items.device))
            cand = all_items[row_mask]
            if cand.numel() > 0:
                neg_seqs[i] = cand[torch.randint(0, cand.numel(), (num_train_neg, L), device=all_items.device)]
        neg_train_seqs.extend(neg_seqs.cpu().tolist())

    assert len(neg_train_seqs) == len(data_instances)
    return neg_train_seqs


class BlockDataset(Dataset):
    """One block of the stream.

    Train (mode 'Train'): one window per user, the most recent window_size + 1 items of the block's training data,
          with a target at every position (gts_split.build_train_instances).
    Valid: for up to valid_users users, the last training target is held out as the validation target.
    Test : each user's last event in the block's test window, with the window_size items before it as input.

    block: training data of the block (columns user_id, item_id, timestamp); eval_block: its test window.
    excluded_target_events: test targets of the earlier blocks {(user_id, timestamp)}; they are in this block's
    training data but are never used as training targets."""

    def __init__(self, block, eval_block, window, window_size, num_train_neg, random_seed, device,
                 excluded_target_events=None, valid_users=2000, drop_test_targets_from_context=False):
        super().__init__()
        self.window = window
        self.window_size = window_size
        self.num_train_neg = num_train_neg
        self.random_seed = random_seed
        self.device = device                    # the negative sampler runs on this device
        self.valid_users = valid_users
        self.excluded_target_events = excluded_target_events or set()
        self.drop_test_targets_from_context = drop_test_targets_from_context
        self.mode = 'Train'

        self.User = defaultdict(list)           # user_id -> items of the block's training data, in time order
        self.data_instances = []                # (user_id, train_seq, pos_seq)
        self.valid_instances = []               # (user_id, seq, target_item)
        self.eval_instances = []                # (user_id, seq, target_item)
        self.user_context = {}                  # user_id -> items without the validation target (CSTRec's memory)
        self.train_seq_items = set()            # candidates of the negative sampler; main.py sets them per block
        self.user_prev_items = {}               # user_id -> items of the earlier blocks; set by main.py
        self.user_valid_items = {}              # user_id -> {validation target}
        self.user_block_items = {}              # user_id -> all items of this block's training data
        self.neg_train_seqs = []

        if block is not None:                   # None: an empty shell filled by a subclass
            set_random_seed(random_seed)
            self._preprocess(block, eval_block)

    def _select_valid_users(self, user_ids):
        """Users whose last training target becomes a validation target: all of them if there are at most
        valid_users, else a subset chosen by a hash of (block id, user id). The hash does not depend on the seed,
        so every seed trains on the same data, and it depends on the block, so the same users are not chosen in
        every block."""
        cutoff = int(self.valid_users / len(user_ids) * (1 << 32))
        block_id = self.window.block_id
        return {u for u in user_ids
                if int(hashlib.md5(f'{block_id}:{u}'.encode()).hexdigest()[:8], 16) < cutoff}

    def _preprocess(self, block, eval_block):
        w, W = self.window, self.window_size
        user_ts = defaultdict(list)
        for row in block.itertuples():
            self.User[row.user_id].append(row.item_id)
            user_ts[row.user_id].append(row.timestamp)

        holdout, holdout_ts = defaultdict(list), defaultdict(list)
        if eval_block is not None:
            for row in eval_block.itertuples():
                holdout[row.user_id].append(row.item_id)
                holdout_ts[row.user_id].append(row.timestamp)

        valid_user_ids = self._select_valid_users(set(self.User))

        for user_id, items in self.User.items():
            ts = user_ts[user_id]
            order = sorted(range(len(items)), key=lambda j: ts[j])
            items = [items[j] for j in order]
            ts = [ts[j] for j in order]
            self.User[user_id] = items
            self.user_block_items[user_id] = set(items)

            # every position of the training data can be a target, except the test targets of earlier blocks
            is_target = [w.load_start <= t < w.load_end for t in ts]
            for idx, t in enumerate(ts):
                if (user_id, t) in self.excluded_target_events:
                    is_target[idx] = False

            lti = lti_position(is_target) if (w.has_eval and user_id in valid_user_ids) else None
            if lti is not None:
                is_target[lti] = False
                self.user_valid_items[user_id] = {items[lti]}

            ctx_hi = lti if lti is not None else len(items)
            ctx = [j for j in range(ctx_hi)
                   if not (self.drop_test_targets_from_context and (user_id, ts[j]) in self.excluded_target_events)]
            if ctx:
                self.user_context[user_id] = [items[j] for j in ctx]

            for train_seq, pos_seq in build_train_instances(items, is_target, W):
                self.data_instances.append((user_id, train_seq, pos_seq))
                self.train_seq_items.update(x for x in train_seq if x != 0)

            if lti is not None:
                self.valid_instances += [(user_id, seq, target) for seq, target in build_eval_instances(items, [lti], W)]

            h_items = holdout.get(user_id, [])
            if h_items:
                h_ts = holdout_ts[user_id]
                h_order = sorted(range(len(h_items)), key=lambda j: h_ts[j])
                full_items = items + [h_items[j] for j in h_order]
                self.eval_instances += [(user_id, seq, target)
                                        for seq, target in build_eval_instances(full_items, [len(full_items) - 1], W)]

    def _active_instances(self):
        return {'Train': self.data_instances, 'Valid': self.valid_instances, 'Test': self.eval_instances}[self.mode]

    def __len__(self):
        return len(self._active_instances())

    def iter_user_train_context(self):
        yield from self.user_context.items()

    def neg_sampling_train(self):
        """Draw new negatives for all training instances. A user's negatives never include the user's items of
        the earlier blocks, the user's items of this block, or the user's validation target."""
        excluded = {u: set(v) for u, v in self.user_prev_items.items()}
        for per_user in (self.user_valid_items, self.user_block_items):
            for user_id, items in per_user.items():
                excluded.setdefault(user_id, set()).update(items)
        self.neg_train_seqs = sample_negatives(self.data_instances, self.train_seq_items, excluded,
                                               self.num_train_neg, self.device)

    def __getitem__(self, idx):
        if self.mode == "Train":
            assert self.neg_train_seqs != [], "neg_sampling_train() has not been called"
            user_id, train_seq, pos_seq = self.data_instances[idx]
            return {'user_id': user_id,
                    'train_seq': torch.tensor(train_seq),
                    'pos_seq': torch.tensor(pos_seq),
                    'neg_seq': torch.tensor(self.neg_train_seqs[idx])}
        user_id, seq, target_item = self._active_instances()[idx]
        return {'user_id': user_id, 'seq': torch.tensor(seq), 'target_item': target_item}


class MixedDataset(BlockDataset):
    """Training data of the current block followed by stored instances of earlier blocks (Replay, ADER, RAIE).
    Training mode only. The items of the stored instances join the candidates of the negative sampler."""

    def __init__(self, cur_dataset: BlockDataset, stored_instances):
        super().__init__(None, None, cur_dataset.window, cur_dataset.window_size, cur_dataset.num_train_neg,
                         cur_dataset.random_seed, cur_dataset.device)
        self.User = defaultdict(list, cur_dataset.User)
        self.train_seq_items = set(cur_dataset.train_seq_items)
        self.user_prev_items = dict(cur_dataset.user_prev_items)
        self.user_valid_items = dict(cur_dataset.user_valid_items)
        self.user_block_items = dict(cur_dataset.user_block_items)
        self.n_current = len(cur_dataset.data_instances)
        self.data_instances = cur_dataset.data_instances + list(stored_instances)
        for _, train_seq, pos_seq in stored_instances:
            self.train_seq_items.update(x for x in train_seq if x != 0)
            self.train_seq_items.update(x for x in pos_seq if x != 0)

    def _active_instances(self):
        return self.data_instances
