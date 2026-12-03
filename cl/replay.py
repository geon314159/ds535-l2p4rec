"""Replay buffer with a fixed total size."""
import numpy as np


class ReplayBuffer:
    """Keeps at most size_total training instances of the blocks seen so far. Every block gets a share
    proportional to its number of training instances; when a block is added, each block's kept instances are
    cut down to its new share at random. All kept instances are replayed with the next block."""

    def __init__(self, size_total: int):
        self.size_total = size_total
        self._blocks = []       # [number of training instances of the block, kept instances]
        self._data = []

    def add(self, dataset):
        pool = dataset.data_instances
        self._blocks.append([len(pool), list(pool)])
        sizes = np.array([b[0] for b in self._blocks], dtype=float)
        total = min(self.size_total, int(sizes.sum()))
        exact = total * sizes / sizes.sum()
        quota = np.floor(exact).astype(int)
        for j in np.argsort(-(exact - quota), kind='stable')[:total - quota.sum()]:     # largest remainders first
            quota[j] += 1
        for b, q in zip(self._blocks, quota):
            if len(b[1]) > q:
                keep = np.sort(np.random.choice(len(b[1]), q, replace=False))
                b[1] = [b[1][i] for i in keep]
        self._data = [x for b in self._blocks for x in b[1]]
        print(f"\t[ReplayBuffer] total={self.size_total}: per block {[len(b[1]) for b in self._blocks]} "
              f"(block sizes {[b[0] for b in self._blocks]})")

    def is_complete(self):
        """True if no instance of any added block has been dropped."""
        return all(len(kept) == n for n, kept in self._blocks)

    def get(self):
        return list(self._data)

    def __len__(self):
        return len(self._data)
