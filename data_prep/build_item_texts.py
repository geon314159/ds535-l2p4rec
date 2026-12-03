"""Item texts of a stream, one row per item id, from the Amazon Reviews 2023 item metadata.

    python data_prep/build_item_texts.py datasets/amazon_vg_gts     meta_Video_Games.jsonl.gz   texts_vg.tsv
    python data_prep/build_item_texts.py datasets/amazon_movies_gts meta_Movies_and_TV.jsonl.gz texts_movies.tsv

Text of an item: title, features, description and "Categories: a, b, ...", the non-empty parts joined by ". ".
An item for which all of these fields are empty (the Prime Video entries of Movies & TV) gets its text from `details`
instead: cast, directors, producers, studio, content advisory, audio languages and subtitles.
Output columns: item_id, item (parent_asin), text, title, source (which rule gave the text).
"""
import gzip
import json
import sys

import pandas as pd

DETAILS = ['Starring', 'Directors', 'Producers', 'Studio', 'Content advisory', 'Audio languages', 'Subtitles']


def main_text(m):
    title = (m.get('title') or '').strip()
    parts = [title, ' '.join(m.get('features') or []), ' '.join(m.get('description') or [])]
    if m.get('categories'):
        parts.append('Categories: ' + ', '.join(m['categories']))
    return '. '.join(p for p in parts if p), title


def details_text(m):
    d = m.get('details') or {}
    return '. '.join(f"{k}: {', '.join(d[k]) if isinstance(d[k], list) else d[k]}" for k in DETAILS if d.get(k))


if __name__ == '__main__':
    data, src, out = sys.argv[1:4]
    items = json.load(open(f'{data}/meta.json'))['item_index']   # item id = position + 1
    want, text, title, source = set(items), {}, {}, {}
    with gzip.open(src, 'rt') as f:
        for line in f:
            m = json.loads(line)
            k = m.get('parent_asin')
            if k in want:
                text[k], title[k] = main_text(m)
                source[k] = 'main_fields' if text[k] else 'details'
                text[k] = text[k] or details_text(m)
    t = pd.DataFrame({'item_id': range(1, len(items) + 1), 'item': items, 'text': [text.get(x, '') for x in items],
                      'title': [title.get(x, '') for x in items], 'source': [source.get(x, '') for x in items]})
    t.to_csv(out, sep='\t', index=False)
    print(json.dumps({'items': len(t), 'empty_text': int((t.text == '').sum()), 'source': t.source.value_counts().to_dict()}))
