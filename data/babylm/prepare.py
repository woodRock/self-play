"""
Prepare BabyLM for GPT-2 BPE language modelling.

Downloads BabyLM (10M or 100M words) from HuggingFace, tokenises with tiktoken's
GPT-2 encoder and writes data/babylm_<size>/{train,val}.bin as uint16, the
format train.py reads.  Each line of text is followed by the end-of-text token.

Validation set: the official validation split is much larger than we need and
is a concatenation of sub-corpora (child-directed speech, subtitles, ...).
Taking its first N tokens would cover only the first sub-corpus, so instead we
take --val_chunks contiguous chunks spaced evenly across the whole split, for
--val_tokens tokens in total.

Usage:
    python data/babylm/prepare.py --size 10M
    python data/babylm/prepare.py --size 100M
"""

import os
import argparse

import numpy as np
import tiktoken
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument('--size', choices=['10M', '100M'], default='10M')
p.add_argument('--val_tokens', type=int, default=1_440_000)
p.add_argument('--val_chunks', type=int, default=20)
args = p.parse_args()

enc = tiktoken.get_encoding('gpt2')
ds = load_dataset(f'nilq/babylm-{args.size}')
print(f"splits: { {k: len(v) for k, v in ds.items()} }")


def tokenise(split):
    ids = []
    for batch in split.iter(batch_size=10_000):
        texts = [t for t in batch['text'] if t]
        for line in enc.encode_ordinary_batch(texts):
            ids.extend(line)
            ids.append(enc.eot_token)
    return np.array(ids, dtype=np.uint16)


train_ids = tokenise(ds['train'])
val_full = tokenise(ds['validation'])

chunk = args.val_tokens // args.val_chunks
starts = np.linspace(0, len(val_full) - chunk, args.val_chunks).astype(np.int64)
val_ids = np.concatenate([val_full[s:s + chunk] for s in starts])

out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f'babylm_{args.size}')
os.makedirs(out_dir, exist_ok=True)
train_ids.tofile(os.path.join(out_dir, 'train.bin'))
val_ids.tofile(os.path.join(out_dir, 'val.bin'))
print(f"train tokens: {len(train_ids):,}")
print(f"val tokens  : {len(val_ids):,}  ({args.val_chunks} chunks of {chunk:,} from {len(val_full):,})")
print(f"wrote {out_dir}")
