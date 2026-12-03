"""Item text vectors z_j from SFR-Embedding-Mistral.

    python data_prep/embed_items.py texts_vg.tsv parts_vg 0 1              # one part per GPU: <k> <n>
    python data_prep/embed_items.py texts_vg.tsv parts_vg merge 1 Z_vg.npy

Output: float32 array of shape (number of items + 1, 4096). Row j is the vector of item id j; row 0 (padding) and the
rows of items without text are zero; the other rows are L2-normalized.
Settings: bfloat16, at most 512 tokens, batch 8, no instruction prefix (documents), last-token pooling.
"""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

REPO, REVISION = 'Salesforce/SFR-Embedding-Mistral', '33a60fe7b5e00b9414981280c571e8a4f9f42f1b'
MAX_LEN, BATCH = 512, 8


def last_token_pool(h, mask):
    """Pooling of the model card: the hidden state of the last real token."""
    if mask[:, -1].sum() == mask.shape[0]:
        return h[:, -1]
    return h[torch.arange(h.shape[0], device=h.device), mask.sum(1) - 1]


def load():
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    return tok, AutoModel.from_pretrained(REPO, revision=REVISION, torch_dtype=torch.bfloat16).cuda().eval()


@torch.no_grad()
def embed(tok, model, texts):
    out = []
    for i in range(0, len(texts), BATCH):
        b = tok(texts[i:i + BATCH], max_length=MAX_LEN, padding=True, truncation=True, return_tensors='pt').to('cuda')
        out.append(F.normalize(last_token_pool(model(**b).last_hidden_state, b['attention_mask']).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


if __name__ == '__main__':
    path, out = sys.argv[1:3]
    t = pd.read_csv(path, sep='\t', keep_default_na=False)
    assert t.item_id.tolist() == list(range(1, len(t) + 1)), 'item_id must be 1..N in order'
    rows = [r for r in range(len(t)) if t.text[r] != '']
    rows.sort(key=lambda r: len(t.text[r]))   # sorted by length and dealt round-robin: even parts, little padding
    if sys.argv[3] != 'merge':
        k, n = int(sys.argv[3]), int(sys.argv[4])
        part = rows[k::n]
        np.savez(f'{out}/part{k}of{n}.npz', rows=np.array(part), Z=embed(*load(), [t.text[r] for r in part]))
        print(f'part {k} of {n}: {len(part)} items', flush=True)
        sys.exit()
    n, z_out = int(sys.argv[4]), sys.argv[5]
    Z, got = np.zeros((len(t) + 1, 4096), np.float32), []
    for k in range(n):
        p = np.load(f'{out}/part{k}of{n}.npz')
        Z[1 + p['rows']] = p['Z']
        got += p['rows'].tolist()
    assert sorted(got) == sorted(rows), 'the parts must cover every item with text exactly once'
    norms = np.linalg.norm(Z[1 + np.array(rows)], axis=1)
    assert np.allclose(norms, 1, atol=1e-3) and not Z[0].any() and not np.isnan(Z).any()
    np.save(z_out, Z)
    print(f'saved {z_out} {Z.shape}; items without text: {len(t) - len(rows)}')
