"""Amazon Reviews 2023 Video Games -> block files of the Video Games stream.

    python data_prep/build_video_games.py Video_Games.csv.gz datasets/amazon_vg_gts

Input: the rating-only file of the official release (columns user_id, parent_asin, rating, timestamp in ms).
Rule: keep the first record of each (user, item) pair, apply one 10-core filter to the whole log, order the records
in time and cut them into a first block of 60% and four blocks of 10%. The last 30 days of a block are its test
window; the next block's training data start at that test window. Blocks 0-3 are written (the paper uses T = 3).
Output: block_<t>.pickle (training data), block_<t>_eval.pickle (test window), meta.json.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86400
FRACTIONS = (.6, .1, .1, .1, .1)
N_BLOCKS = 4          # blocks written
HOLDOUT_DAYS = 30
COLS = ['user_id', 'item_id', 'timestamp', 'event_id']


def k_core(df, k):
    """Users and items with at least k rows, repeated until nothing changes."""
    while True:
        uc, ic = df['user'].value_counts(), df['item'].value_counts()
        out = df[df['user'].isin(uc[uc >= k].index) & df['item'].isin(ic[ic >= k].index)]
        if len(out) == len(df):
            return out
        df = out


def row_bounds(ts):
    """Blocks by row counts of the time-sorted rows: block j = [ts[cut_j], ts[cut_j+1]), the last one ends at max + 1."""
    ts = np.sort(np.asarray(ts))
    cuts = [0] + [int(round(c * len(ts))) for c in np.cumsum(FRACTIONS)]
    ends = [int(ts[c]) for c in cuts[1:-1]] + [int(ts[-1]) + 1]
    return list(zip([int(ts[0])] + ends[:-1], ends))


def windows_of(bounds):
    """Per block: training data in [load_start, load_end), test window in [load_end, eval_end)."""
    out, prev = [], None
    for b, (start, end) in enumerate(bounds):
        load_end = end - HOLDOUT_DAYS * DAY
        out.append(dict(block_id=b, load_start=start if prev is None else prev, target_start=start, load_end=load_end, eval_end=end))
        prev = load_end
    return out


def main(csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv, usecols=['user_id', 'parent_asin', 'timestamp'])
    df = pd.DataFrame({'user': df.user_id, 'item': df.parent_asin, 'ts': df.timestamp // 1000})
    df = df.sort_values('ts', kind='stable').drop_duplicates(['user', 'item'], keep='first')
    df = k_core(df, 10)
    windows = windows_of(row_bounds(df['ts'].to_numpy()))
    df = df.sort_values(['user', 'item', 'ts'], kind='stable').sort_values(['ts', 'user', 'item'], kind='stable').reset_index(drop=True)
    df['event_id'] = range(len(df))
    seg = lambda a, b: df[(df['ts'] >= a) & (df['ts'] < b)]  # noqa: E731
    loads = [seg(w['load_start'], w['load_end']) for w in windows]
    evals = [seg(w['load_end'], w['eval_end']) for w in windows]
    evals = [e[e['user'].isin(set(l['user']))] for e, l in zip(evals, loads)]   # test rows only of the block's training users
    frames = loads + evals
    users = sorted(pd.concat([f['user'] for f in frames]).astype(str).unique())
    items = sorted(pd.concat([f['item'] for f in frames]).astype(str).unique())
    u2i, i2i = {u: i + 1 for i, u in enumerate(users)}, {it: i + 1 for i, it in enumerate(items)}

    def frame(part):
        f = pd.DataFrame({'user_id': part['user'].astype(str).map(u2i), 'item_id': part['item'].astype(str).map(i2i),
                          'timestamp': part['ts'].astype('int64'), 'event_id': part['event_id'].astype('int64')})
        return f[COLS].sort_values(['user_id', 'timestamp', 'event_id'], kind='stable').reset_index(drop=True)

    stats = []
    for w, l, e in zip(windows, loads, evals):
        ld, ev = frame(l), frame(e)
        stats.append(dict(block_id=w['block_id'], load_interactions=len(ld), load_users=int(ld.user_id.nunique()),
                          load_items=int(ld.item_id.nunique()), eval_interactions=len(ev), eval_users=int(ev.user_id.nunique())))
        if w['block_id'] < N_BLOCKS:
            pickle.dump(ld, open(out / f"block_{w['block_id']}.pickle", 'wb'))
            pickle.dump(ev, open(out / f"block_{w['block_id']}_eval.pickle", 'wb'))
    meta = dict(windows=windows[:N_BLOCKS], source='amazon2023 Video_Games, whole-data 10-core, row blocks', item_index=items,
                max_user=len(users), max_item=len(items), blocks=stats, holdout_days=HOLDOUT_DAYS)
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(stats[:N_BLOCKS]))


if __name__ == '__main__':
    main(*sys.argv[1:3])
