"""Small checks that run on CPU in a few seconds:  python tests/test_basic.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cl.l2p import PromptPool
from cl.replay import ReplayBuffer
from gts_split import build_train_instances
from models.SASRec import SASRec
from models.lm_item_emb import LMItemEmb


def test_replay_buffer_keeps_shares_proportional_to_block_size():
    buf = ReplayBuffer(size_total=30)
    for n in (100, 50):
        buf.add(SimpleNamespace(data_instances=[(0, [1], [2])] * n))
    assert [len(b[1]) for b in buf._blocks] == [20, 10] and len(buf) == 30 and not buf.is_complete()


def test_prompt_pool_selects_nearest_key():
    pool = PromptPool(pool_size=4, top_k=1, prompt_len=2, dim=8)
    idx = pool.select(pool.K.detach()[[2, 0]])
    assert idx.squeeze(1).tolist() == [2, 0] and pool.prompts(idx).shape == (2, 2, 8)
    assert pool.matching_loss(pool.K.detach()[[2, 0]], idx).item() < 1e-5


def test_excluded_positions_are_not_training_targets():
    items, is_target = [1, 2, 3, 4], [True, True, False, True]      # item 3 is an earlier block's test target
    (train_seq, pos_seq), = build_train_instances(items, is_target, window_size=5)
    assert 3 not in pos_seq and 4 in pos_seq and 3 in train_seq     # still an input, never a target


def test_prompted_loss_and_scores():
    torch.manual_seed(0)
    m = SASRec(num_item=20, hidden_dims=8, num_layer=1, num_head=1, drop_rate=0.0, window_size=5, device='cpu')
    m.prompt_pool = PromptPool(4, 1, 2, 8)
    batch = {'train_seq': torch.tensor([[0, 0, 1, 2, 3]]), 'pos_seq': torch.tensor([[0, 0, 2, 3, 4]]),
             'neg_seq': torch.tensor([[[0, 0, 7, 8, 9]]])}
    out = m.loss(torch.nn.BCEWithLogitsLoss(), **batch)
    assert torch.isfinite(out['total_loss']) and 'matching_loss' in out
    m.eval()
    assert m.predict(seq=torch.tensor([[0, 0, 1, 2, 3]])).shape == (1, 21)



def test_language_item_vectors_read_like_an_embedding_table():
    emb = LMItemEmb(torch.randn(21, 16), hidden_dims=8)            # CSTRec reads item_emb.embedding_dim
    assert emb.embedding_dim == 8 and emb(torch.tensor([[1, 2]])).shape == (1, 2, 8) and emb.weight.shape == (21, 8)



def test_ader_loss_on_a_batch_of_exemplars_only():
    torch.manual_seed(0)
    m = SASRec(num_item=20, hidden_dims=8, num_layer=1, num_head=1, drop_rate=0.0, window_size=5, device='cpu')
    m.lambda_kd = 0.5
    batch = {'train_seq': torch.tensor([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]]), 'pos_seq': torch.zeros(2, 5, dtype=torch.long),
             'neg_seq': torch.zeros(2, 1, 5, dtype=torch.long), 'is_exemplar': torch.ones(2, dtype=torch.long),
             'soft_logits': torch.randn(2, 20), 'seen_mask': torch.ones(2, 20, dtype=torch.bool)}
    out = m.loss(torch.nn.BCEWithLogitsLoss(), **batch)       # no sequence of the current block in the batch
    assert out['pos_loss'].item() == 0 and torch.allclose(out['total_loss'], 0.5 * out['kd_loss'])


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
