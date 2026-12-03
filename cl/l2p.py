"""Prompt pool of L2P (Wang et al., CVPR 2022), after models/prompt.py of the official google-research/l2p code.

One pool: prompts P [M, L_p, D] and keys K [M, D]. A query selects the top-N keys by cosine similarity, in
training and at test time. The matching loss is the official reduce_sim with the sign flipped: the similarity
between the query and its selected keys, summed over the N keys and averaged over the batch. The query comes
without gradient, so this loss moves the keys only."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class PromptPool(nn.Module):
    def __init__(self, pool_size: int, top_k: int, prompt_len: int, dim: int, init_scale: float = 0.01):
        super().__init__()
        assert top_k <= pool_size
        self.top_k = top_k
        self.P = nn.Parameter(torch.empty(pool_size, prompt_len, dim).uniform_(0.0, init_scale))   # official init: U(0, 0.01)
        self.K = nn.Parameter(torch.empty(pool_size, dim).uniform_(0.0, init_scale))
        self.random_select = False    # ablation: ignore the query and pick prompts at random, in training and at test time

    @property
    def pool_size(self) -> int:
        return self.K.size(0)

    def select(self, q: Tensor) -> Tensor:
        """Indices of the selected prompts [B, N] for queries q [B, D]."""
        if self.random_select:
            return torch.stack([torch.randperm(self.pool_size, device=q.device)[:self.top_k]
                                for _ in range(q.size(0))])
        sim = F.normalize(q, dim=-1) @ F.normalize(self.K, dim=-1).T      # [B, M]
        return sim.topk(self.top_k, dim=-1).indices

    def prompts(self, idx: Tensor) -> Tensor:
        """Prompt tokens [B, N * L_p, D] of the selected indices."""
        B, N = idx.shape
        return self.P[idx].reshape(B, N * self.P.size(1), self.P.size(2))

    def matching_loss(self, q: Tensor, idx: Tensor) -> Tensor:
        qn = F.normalize(q, dim=-1).unsqueeze(1)          # [B, 1, D]
        kn = F.normalize(self.K[idx], dim=-1)             # [B, N, D]
        return -(kn * qn).sum(-1).sum(-1).mean()
