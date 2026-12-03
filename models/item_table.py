"""Input item vectors after block 0, kept apart by the block in which an item first appeared in training.

  owner == 0   the item is in the training data of block 0: its row of E_init, fixed
  owner == t   first in the training data of block t >= 1: a row of tables[str(t)]
  owner == -1  not in any training data yet: its row of E_init

E_init is the full item table at the end of block 0. With the language-model item representation every row of it
is W_0 z_j, so an item that arrives later starts from its text. A block's table is created from E_init; main.py
decides whether it is trained (ID item vectors) or frozen (language-model item representation).
Rows are given only by first appearance in training data, never by test targets. E_init is a buffer, not a
parameter, so the fixed rows cannot move through an optimizer."""
import torch
import torch.nn as nn
from torch import Tensor


class ItemTable(nn.Module):
    def __init__(self, init_weight: Tensor, d0_ids):
        super().__init__()
        n = init_weight.size(0)
        self.register_buffer('E_init', init_weight.detach().clone())
        self.register_buffer('owner', torch.full((n,), -1, dtype=torch.long))
        self.register_buffer('row', torch.zeros(n, dtype=torch.long))
        d0 = torch.as_tensor(sorted({int(i) for i in d0_ids}), dtype=torch.long)
        d0 = d0[(d0 > 0) & (d0 < n)]
        self.owner[d0] = 0
        self.tables = nn.ModuleDict()

    @property
    def dim(self) -> int:
        return self.E_init.size(1)

    def add_block(self, t: int, new_ids):
        """Create the table of the items that first appear in the training data of block t."""
        dev = self.E_init.device
        n = self.owner.numel()
        ids = torch.as_tensor(sorted({int(i) for i in new_ids}), dtype=torch.long, device=dev)
        if ids.numel():
            ids = ids[(ids > 0) & (ids < n)]
            ids = ids[self.owner[ids] == -1]
        tbl = nn.Embedding(int(ids.numel()), self.dim).to(dev)
        with torch.no_grad():
            tbl.weight.copy_(self.E_init[ids])
        self.tables[str(t)] = tbl
        self.owner[ids] = t
        self.row[ids] = torch.arange(ids.numel(), device=dev)
        return tbl

    def lookup(self, ids: Tensor) -> Tensor:
        shape = ids.shape
        flat = ids.reshape(-1)
        out = self.E_init[flat]
        own = self.owner[flat]
        for t_str, tbl in self.tables.items():
            sel = (own == int(t_str)).nonzero(as_tuple=True)[0]
            if sel.numel():
                out = out.index_copy(0, sel, tbl(self.row[flat[sel]]))     # out of place: gradient reaches tbl.weight
        return out.reshape(*shape, self.dim)

    @torch.no_grad()
    def full_matrix(self) -> Tensor:
        E = self.E_init.clone()
        for t_str, tbl in self.tables.items():
            ids = (self.owner == int(t_str)).nonzero(as_tuple=True)[0]
            E[ids] = tbl.weight[self.row[ids]]
        return E
