import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.PointWiseFeedForward import PointWiseFeedForward


class SASRec(nn.Module):
    """SASRec backbone shared by fine-tuning, Replay, ADER, RAIE and L2P4Rec.

    main.py attaches the parts a method adds after block 0:
      item_table   frozen input item vectors (models.item_table.ItemTable)
      out_emb      output item vectors trained apart from the input vectors
      prompt_pool  prompts and keys (cl.l2p.PromptPool)
      raie         region adapters (cl.raie.RAIE)
    With none of them the model is plain SASRec with tied input and output item vectors.
    """

    def __init__(self, num_item: int, hidden_dims: int, num_layer: int, num_head: int, drop_rate: float,
                 window_size: int, device):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.device = device
        self.item_table = None
        self.out_emb = None
        self.prompt_pool = None
        self.raie = None
        self.l2p_lambda = 0.5     # weight of the key-matching loss
        self.lambda_kd = 0.0      # weight of ADER's distillation loss, set by main.py for each block

        self.item_emb = nn.Embedding(num_item + 1, hidden_dims, padding_idx=0)
        self.positional_emb = nn.Embedding(window_size, hidden_dims)
        self.emb_dropout = nn.Dropout(drop_rate)
        self.attention_layernorms = nn.ModuleList(
            [nn.LayerNorm(hidden_dims, eps=1e-8) for _ in range(num_layer)])
        self.attention_layers = nn.ModuleList(
            [nn.MultiheadAttention(hidden_dims, num_head, drop_rate, batch_first=True) for _ in range(num_layer)])
        self.forward_layernorms = nn.ModuleList(
            [nn.LayerNorm(hidden_dims, eps=1e-8) for _ in range(num_layer)])
        self.forward_layers = nn.ModuleList(
            [PointWiseFeedForward(hidden_dims, drop_rate) for _ in range(num_layer)])
        self.last_layernorm = nn.LayerNorm(hidden_dims, eps=1e-8)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(std=1.0 / module.in_features)
            module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(std=1.0 / module.embedding_dim)
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()

    # ── encoder ───────────────────────────────────────────────────────────────

    @staticmethod
    def _causal_mask(L: int, device) -> Tensor:
        mask = torch.zeros(L, L, device=device)
        mask.masked_fill_(~torch.tril(torch.ones(L, L, dtype=torch.bool, device=device)), float('-inf'))
        return mask

    def _embed(self, ids: Tensor) -> Tensor:
        """Input item vectors."""
        return self.item_table.lookup(ids) if self.item_table is not None else self.item_emb(ids)

    def _embed_out(self, ids: Tensor) -> Tensor:
        """Item vectors that score the candidates: the output table if there is one, else the input vectors."""
        return self.out_emb(ids) if self.out_emb is not None else self._embed(ids)

    def out_matrix(self) -> Tensor:
        """Output vectors of all items [num_item + 1, D]."""
        if self.out_emb is not None:
            return self.out_emb.weight
        return self.item_table.full_matrix() if self.item_table is not None else self.item_emb.weight

    def _item_tokens(self, seqs: Tensor):
        """Scaled item vectors plus positional vectors, dropout, and the mask of non-padding positions."""
        emb = self._embed(seqs) * (self.hidden_dims ** 0.5)
        emb += self.positional_emb(torch.arange(seqs.size(1), device=seqs.device))
        timeline_mask = (seqs != 0).unsqueeze(-1)
        return self.emb_dropout(emb) * timeline_mask, timeline_mask

    def _encode_embedded(self, feats: Tensor, timeline_mask: Tensor, attn_mask: Tensor) -> Tensor:
        for i in range(len(self.attention_layers)):
            q = self.attention_layernorms[i](feats)
            attn_out, _ = self.attention_layers[i](q, q, q, attn_mask=attn_mask)
            feats = feats + attn_out
            feats = self.forward_layernorms[i](feats)
            feats = self.forward_layers[i](feats)
            feats *= timeline_mask
        return self.last_layernorm(feats)

    def log2feats(self, seqs: Tensor) -> Tensor:
        """States of all positions [B, W, D], without prompts."""
        emb, timeline_mask = self._item_tokens(seqs)
        return self._encode_embedded(emb, timeline_mask, self._causal_mask(seqs.size(1), seqs.device))

    # ── prompts ───────────────────────────────────────────────────────────────

    @torch.no_grad()
    def query(self, seqs: Tensor) -> Tensor:
        """Query of a sequence: the last state without prompts. No gradient and no dropout, so the same input
        gives the same query in training and at test time."""
        return self.query_all(seqs)[:, -1]

    @torch.no_grad()
    def query_all(self, seqs: Tensor) -> Tensor:
        """States of all positions without prompts [B, W, D]; position i sees the items up to i only."""
        was_training = self.training
        self.eval()
        try:
            return self.log2feats(seqs)
        finally:
            self.train(was_training)

    def forward_prompted(self, seqs: Tensor, prompt_tokens, read_pos=None) -> Tensor:
        """State of one position per sequence [B, D] with the prompt tokens [B, P, D] placed in front of the items
        (no positional vector is added to them). read_pos [B]: item position to read; default is the last."""
        emb, tm = self._item_tokens(seqs)
        P = 0
        if prompt_tokens is not None:
            B, P, _ = prompt_tokens.shape
            emb = torch.cat([prompt_tokens, emb], dim=1)
            tm = torch.cat([torch.ones(B, P, 1, dtype=tm.dtype, device=tm.device), tm], dim=1)
        feats = self._encode_embedded(emb, tm, self._causal_mask(emb.size(1), emb.device))
        if read_pos is not None:
            return feats[torch.arange(len(seqs), device=seqs.device), P + read_pos]
        return feats[:, -1, :]

    def loss_prompted(self, criterion, **batch):
        """L2P4Rec training loss: BCE at every position that has a target, plus the key-matching loss.
        Each window is repeated once per position; the prompt of position i is selected with the query of
        position i (the state without prompts), so later targets do not enter the selection."""
        b, i = (batch['pos_seq'] != 0).nonzero(as_tuple=True)
        seqs, pos, neg = batch['train_seq'][b], batch['pos_seq'][b, i], batch['neg_seq'][b, :, i]

        q = self.query_all(seqs)[torch.arange(len(seqs), device=seqs.device), i]
        idx = self.prompt_pool.select(q)
        match = self.prompt_pool.matching_loss(q, idx)
        h = self.forward_prompted(seqs, self.prompt_pool.prompts(idx), i)      # [B', D]

        pos_logit = (h * self._embed_out(pos)).sum(-1)                         # [B']
        neg_logit = (h.unsqueeze(1) * self._embed_out(neg)).sum(-1)            # [B', num_neg]
        neg_idx = neg != 0
        pos_loss = criterion(pos_logit, torch.ones_like(pos_logit))
        neg_loss = criterion(neg_logit[neg_idx], torch.zeros_like(neg_logit[neg_idx]))
        total = pos_loss + neg_loss + self.l2p_lambda * match
        return {'total_loss': total, 'pos_loss': pos_loss, 'neg_loss': neg_loss, 'matching_loss': match}

    # ── ADER helpers ──────────────────────────────────────────────────────────

    @torch.no_grad()
    def get_seq_repr(self, train_seqs: Tensor) -> Tensor:
        """Last state [B, D], used by herding."""
        return self.log2feats(train_seqs)[:, -1, :]

    @torch.no_grad()
    def get_all_logits(self, train_seqs: Tensor) -> Tensor:
        """Logits over items 1..num_item, stored with the exemplars as the distillation target."""
        return torch.mm(self.log2feats(train_seqs)[:, -1, :], self.item_emb.weight[1:].T)

    # ── loss ──────────────────────────────────────────────────────────────────

    def loss(self, criterion, **batch):
        if self.prompt_pool is not None:
            return self.loss_prompted(criterion, **batch)
        is_exemplar = batch.get('is_exemplar', None)

        # ADER: BCE on the current block's sequences, distillation on the exemplars
        if is_exemplar is not None and self.lambda_kd > 0.0 and is_exemplar.sum() > 0:
            cur_mask = (is_exemplar == 0)
            ex_mask = (is_exemplar == 1)
            if cur_mask.sum() > 0:
                cr = self._standard_loss(criterion, batch['train_seq'][cur_mask], batch['pos_seq'][cur_mask],
                                         batch['neg_seq'][cur_mask])
                pos_loss, neg_loss, ce_loss = cr['pos_loss'], cr['neg_loss'], cr['total_loss']
            else:       # a batch of exemplars only
                pos_loss = neg_loss = ce_loss = torch.tensor(0., device=self.device)
            kd_loss = self._compute_kd_loss(batch['train_seq'][ex_mask], batch['soft_logits'][ex_mask],
                                            batch['seen_mask'][ex_mask])
            return {'total_loss': ce_loss + self.lambda_kd * kd_loss, 'pos_loss': pos_loss,
                    'neg_loss': neg_loss, 'kd_loss': kd_loss}

        result = self._standard_loss(criterion, batch['train_seq'], batch['pos_seq'], batch['neg_seq'])
        result['kd_loss'] = torch.tensor(0., device=self.device)
        return result

    def _standard_loss(self, criterion, train_seq, pos_seq, neg_seq):
        """BCE with sampled negatives at every position that has a target."""
        feats = self.log2feats(train_seq)
        pos_logits = (feats * self._embed_out(pos_seq)).sum(-1)
        neg_logits = (feats.unsqueeze(1) * self._embed_out(neg_seq)).sum(-1)

        pos_idx = pos_seq != 0
        # a negative is 0 (padding) where the sampler ran out of candidates for the row
        neg_idx = (neg_seq != 0) & pos_idx.unsqueeze(1)
        pos_loss = criterion(pos_logits[pos_idx], torch.ones_like(pos_logits[pos_idx]))
        neg_loss = criterion(neg_logits[neg_idx], torch.zeros_like(neg_logits[neg_idx]))
        return {'total_loss': pos_loss + neg_loss, 'pos_loss': pos_loss, 'neg_loss': neg_loss,
                'matching_loss': torch.tensor(0., device=train_seq.device)}

    def _compute_kd_loss(self, ex_seqs, soft_logits_pad, seen_mask):
        """Cross-entropy between the stored logits and the current ones, over the items that had appeared when
        the exemplar was stored (seen_mask, one row per exemplar)."""
        NEG = -1e9
        model_logits = torch.mm(self.log2feats(ex_seqs)[:, -1, :], self.item_emb.weight[1:].T)   # with gradient
        log_probs = F.log_softmax(model_logits.masked_fill(~seen_mask, NEG), dim=-1)
        soft_labels = F.softmax(soft_logits_pad.masked_fill(~seen_mask, NEG), dim=-1)
        return -(soft_labels * log_probs).sum(-1).mean()

    # ── predict ───────────────────────────────────────────────────────────────

    def predict(self, **batch):
        """Scores of all items [B, num_item + 1] for the last position of batch['seq']."""
        if self.raie is not None:
            return self.raie.predict(self, **batch)
        seqs = batch['seq']
        prompts = None
        if self.prompt_pool is not None:
            idx = self.prompt_pool.select(self.query(seqs))
            prompts = self.prompt_pool.prompts(idx)
        final = self.forward_prompted(seqs, prompts)
        return torch.sigmoid(torch.mm(final, self.out_matrix().T))
