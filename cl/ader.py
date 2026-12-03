"""ADER (Mi et al., RecSys 2020): exemplars chosen by herding, replayed with a distillation loss.
The exemplar selection follows the official code (doublemul/ADER, util.py ExemplarGenerator)."""
from collections import defaultdict

import numpy as np
import torch

from data_loader import BlockDataset, MixedDataset


class ExemplarBuffer:
    """Exemplar set of a fixed total size, rebuilt after every block from the block's training instances and
    the previous exemplars. The budget is split over the target items by a multinomial draw with probabilities
    proportional to how often each item is the target; within an item, exemplars are chosen by herding.
    Each entry: (training instance, logits over all items when stored, mask of the items seen when stored)."""

    def __init__(self, total_budget: int):
        self.N = total_budget
        self._data = []

    @staticmethod
    def _target_item_of(instance):
        """The item an instance is counted under: its last target."""
        for item in reversed(instance[2]):
            if item != 0:
                return item

    def __len__(self):
        return len(self._data)

    def get(self):
        """(instances, logits, masks) as three lists."""
        instances, soft_logits_list, seen_masks = zip(*self._data)
        return list(instances), list(soft_logits_list), list(seen_masks)

    def rebuild(self, dataset: BlockDataset, model, device, seen_item_ids: set):
        candidates = list(dataset.data_instances) + [d[0] for d in self._data]
        n = len(candidates)

        by_item = defaultdict(list)
        for idx, inst in enumerate(candidates):
            by_item[self._target_item_of(inst)].append(idx)

        items = list(by_item.keys())
        counts = np.array([len(by_item[it]) for it in items], dtype=np.float64)
        budget = min(self.N, n)
        m_alloc = np.random.multinomial(budget, counts / counts.sum())

        model.eval()
        selected = []
        for item, m in zip(items, m_alloc):
            if m == 0:
                continue
            idxs = by_item[item]
            local = self._herding([candidates[i][1] for i in idxs], model, device, int(min(m, len(idxs))))
            selected.extend(idxs[i] for i in local)

        soft_logits = self._batched(model.get_all_logits, [candidates[i][1] for i in selected], device).numpy()
        seen_mask = np.zeros(soft_logits.shape[1], dtype=bool)
        seen_mask[np.fromiter((i for i in seen_item_ids if i != 0), dtype=np.int64) - 1] = True

        self._data = [(candidates[idx], soft_logits[k], seen_mask) for k, idx in enumerate(selected)]
        print(f"\t[ExemplarBuffer] rebuilt from {n} candidates ({len(items)} distinct items) "
              f"-> budget={budget}, selected={len(self._data)}")

    @staticmethod
    @torch.no_grad()
    def _batched(fn, seqs, device, batch_size=256):
        out = [fn(torch.tensor(seqs[s:s + batch_size], dtype=torch.long, device=device)).cpu()
               for s in range(0, len(seqs), batch_size)]
        return torch.cat(out, dim=0)

    def _herding(self, seqs, model, device, m):
        """Official ADER herding over the sequences of one item. Returns positions within seqs."""
        reprs = self._batched(model.get_seq_repr, seqs, device).numpy()      # [n_i, D]
        Dt = reprs.T
        D = Dt / np.clip(np.linalg.norm(Dt, axis=0), 1e-12, None)
        mu = D.mean(axis=1)
        w_t = mu.copy()

        selected = []
        step_t = 0
        max_steps = 1.1 * m
        while len(selected) < m and step_t < max_steps:
            ind_max = int(np.argmax(w_t @ D))
            w_t = w_t + mu - D[:, ind_max]
            step_t += 1
            if ind_max not in selected:
                selected.append(ind_max)
        return selected


class AderDataset(MixedDataset):
    """Current block followed by the exemplars. Training items carry, besides the usual keys, 'is_exemplar'
    (0 or 1), 'soft_logits' [num_item] and 'seen_mask' [num_item] (both zero for current instances)."""

    def __init__(self, cur_dataset: BlockDataset, exemplar_buffer: ExemplarBuffer, max_item: int):
        ex_instances, ex_soft_logits, ex_seen_masks = exemplar_buffer.get()
        super().__init__(cur_dataset, [])
        # exemplar items are not added to the candidates of the negative sampler
        self.data_instances = cur_dataset.data_instances + ex_instances
        n_cur, n_ex = self.n_current, len(ex_instances)
        self._soft_logits = [np.zeros(max_item, dtype=np.float32)] * n_cur + [sl.astype(np.float32) for sl in ex_soft_logits]
        self._seen_masks = [np.zeros(max_item, dtype=bool)] * n_cur + ex_seen_masks
        print(f"\t[AderDataset] cur={n_cur} + exemplar={n_ex} = total={n_cur + n_ex}")

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item['is_exemplar'] = int(idx >= self.n_current)
        item['soft_logits'] = torch.tensor(self._soft_logits[idx], dtype=torch.float)
        item['seen_mask'] = torch.tensor(self._seen_masks[idx], dtype=torch.bool)
        return item
