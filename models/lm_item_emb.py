"""Language-model item representation: the fixed text vectors Z mapped by a trained linear layer W (no bias).
It takes the place of SASRec's item_emb, which is used only as item_emb(ids) and item_emb.weight.
Row 0 of Z is zero, so padding maps to zero."""
import torch
from torch import nn


class LMItemEmb(nn.Module):
    def __init__(self, Z, hidden_dims):
        super().__init__()
        # not persistent: the large Z is not copied into every stored state_dict
        self.register_buffer('Z', torch.as_tensor(Z, dtype=torch.float32), persistent=False)
        self.W = nn.Linear(self.Z.shape[1], hidden_dims, bias=False)

    def forward(self, ids):
        return self.W(self.Z[ids])

    @property
    def embedding_dim(self):    # CSTRec (models/CSR.py) reads it as from nn.Embedding
        return self.W.out_features

    @property
    def weight(self):
        return self.W(self.Z)
