"""Amazon Reviews 2023 Movies & TV -> block files of the Movies & TV stream.

    python data_prep/build_movies_tv.py Movies_and_TV.csv.gz datasets/amazon_movies_gts

Input: the rating-only file of the official release (columns user_id, parent_asin, rating, timestamp in ms).
Rule: repeats of a (user, item) pair within 30 minutes are merged. Block 0 covers 2013-03 to 2014-08, followed by five
six-month blocks from 2014-09 to 2017-02. The last 30 days of a block are its test window. The training data of block t
are [start_t - 30 days, end_t - 30 days) (block 0: from its start), 5-core filtered within that window; the test window
keeps the rows of the users that survive the block's filter.
Output: block_<t>.pickle (training data), block_<t>_eval.pickle (test window), meta.json.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DAY, K, DEDUP, T = 86400, 5, 1800, 30
BOUNDS = ['2013-03-01', '2014-09-01', '2015-03-01', '2015-09-01', '2016-03-01', '2016-09-01', '2017-03-01']
SOURCE = 'Amazon Reviews 2023 Movies_and_TV (rating-only csv)'
RULE = ("30-min (user, item) dedup over the whole log; D0 one 5-core over its load window; later blocks a 5-core per load window "
        f"[start - T, end - T); test window = last T = {T} days, rows kept for users surviving the block's 5-core (gts_blocks.py)")


def dedup_sort(u, i, t):
    """Drop a row when the previous row of the same (user, item) is less than 30 minutes earlier; return time-sorted rows."""
    o = np.lexsort((t, i, u)); u, i, t = u[o], i[o], t[o]
    keep = np.r_[True, (u[1:] != u[:-1]) | (i[1:] != i[:-1]) | (t[1:] - t[:-1] >= DEDUP)]
    u, i, t = u[keep], i[keep], t[keep]
    o = np.argsort(t, kind='stable')
    return u[o], i[o], t[o]


def kcore(u, i):
    """Mask of the rows kept by an iterated K-core."""
    u = np.unique(u, return_inverse=True)[1]; i = np.unique(i, return_inverse=True)[1]
    m = np.ones(len(u), bool)
    while True:
        new = m & (np.bincount(u[m], minlength=u.max() + 1)[u] >= K) & (np.bincount(i[m], minlength=i.max() + 1)[i] >= K)
        if new.sum() == m.sum():
            return m
        m = new


def load(path):
    df = pd.read_csv(path, usecols=['user_id', 'parent_asin', 'timestamp'], dtype={'user_id': 'category', 'parent_asin': 'category'})
    us, its = np.asarray(df.user_id.cat.categories, str), np.asarray(df.parent_asin.cat.categories, str)
    u, i = df.user_id.cat.codes.to_numpy(np.int64), df.parent_asin.cat.codes.to_numpy(np.int64)
    U, I, Tm = dedup_sort(u, i, df.timestamp.to_numpy(np.int64) // 1000)
    return U, I, Tm, us, its


def build(U, I, Tm, bounds):
    """Per block: the window and the row indices of its training data and of its test window."""
    seg = lambda a, b: np.arange(*np.searchsorted(Tm, [a, b]))  # noqa: E731
    windows, rows, prev_end = [], [], None
    for b, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        w = dict(block_id=b, load_start=s if prev_end is None else prev_end, target_start=s, load_end=e - T * DAY, eval_end=e)
        prev_end = w['load_end']
        ld = seg(w['load_start'], w['load_end'])
        ld = ld[kcore(U[ld], I[ld])]
        te = seg(w['load_end'], w['eval_end'])
        te = te[np.isin(U[te], np.unique(U[ld]))]
        windows.append(w), rows.append((ld, te))
    return windows, rows


def write(out, U, I, Tm, us, its, windows, rows):
    """Users and items are sorted as strings and numbered from 1; event_id is the row's position in the merged, time-sorted log."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    allr = np.concatenate([np.concatenate(p) for p in rows])
    users, items = np.unique(us[np.unique(U[allr])]), np.unique(its[np.unique(I[allr])])
    u2i, i2i = {x: k + 1 for k, x in enumerate(users)}, {x: k + 1 for k, x in enumerate(items)}

    def frame(r):
        f = pd.DataFrame({'user_id': pd.Series(us[U[r]]).map(u2i).astype('int64'), 'item_id': pd.Series(its[I[r]]).map(i2i).astype('int64'),
                          'timestamp': Tm[r].astype('int64'), 'event_id': r.astype('int64')})
        return f.sort_values(['user_id', 'timestamp', 'event_id'], kind='stable').reset_index(drop=True)

    blocks = []
    for w, (ld, te) in zip(windows, rows):
        a, b = frame(ld), frame(te)
        pickle.dump(a, open(out / f"block_{w['block_id']}.pickle", 'wb'))
        pickle.dump(b, open(out / f"block_{w['block_id']}_eval.pickle", 'wb'))
        blocks.append(dict(block_id=w['block_id'], load_interactions=len(a), load_users=int(a.user_id.nunique()), load_items=int(a.item_id.nunique()),
                           eval_interactions=len(b), eval_users=int(b.user_id.nunique())))
    meta = dict(windows=windows, source=SOURCE, rule=RULE, holdout_days=T, dedup_rows=int(len(U)),
                item_index=items.tolist(), max_user=len(users), max_item=len(items), blocks=blocks)
    (out / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return blocks


if __name__ == '__main__':
    raw, out = sys.argv[1:3]
    bounds = [int(pd.Timestamp(x, tz='UTC').timestamp()) for x in BOUNDS]
    U, I, Tm, us, its = load(raw)
    windows, rows = build(U, I, Tm, bounds)
    print(json.dumps(write(out, U, I, Tm, us, its, windows, rows)))
