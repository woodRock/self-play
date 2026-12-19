"""
Deterministic evaluation of one model on the whole validation set.

The validation tokens are cut into consecutive non-overlapping windows of
block_size, and every position of every window is scored exactly once, so two
models are always compared on identical positions and there is no sampling
noise from the choice of evaluation batches.

Reported overall and per frequency bucket (frequency measured on train.bin):
    loss (mean cross-entropy, nats), top-1 accuracy, number of positions
Buckets:
    common / rare   token ids covering the first 80% of training tokens / the rest
    q1 .. q5        five bands of token ids, each covering 20% of training tokens,
                    from the most frequent ids (q1) to the least frequent (q5)

Usage (train.py calls evaluate() itself; this is for saved checkpoints):
    python eval.py --ckpt outputs/run/ckpt.pt --json_out results/run.json
"""

import os
import json
import argparse
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F


def frequency_bands(train_path, vocab_size, n_bands=5):
    """band[token_id] in 0..n_bands-1 by cumulative training frequency (0 = most frequent ids)."""
    data = np.memmap(train_path, dtype=np.uint16, mode='r')
    counts = np.bincount(np.asarray(data), minlength=vocab_size).astype(np.float64)
    order = np.argsort(-counts, kind='stable')
    cum_before = np.concatenate([[0.0], np.cumsum(counts[order])[:-1]]) / counts.sum()
    band = np.zeros(vocab_size, dtype=np.int64)
    band[order] = np.minimum((cum_before * n_bands).astype(np.int64), n_bands - 1)
    return band


@torch.no_grad()
def evaluate(model, data_dir, device, ctx=None, batch_size=128, n_bands=5):
    ctx = ctx if ctx is not None else nullcontext()
    block_size = model.config.block_size
    vocab_size = model.config.vocab_size
    val = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    band = torch.from_numpy(frequency_bands(os.path.join(data_dir, 'train.bin'), vocab_size, n_bands)).to(device)

    n_windows = (len(val) - 1) // block_size
    loss_sum = torch.zeros(n_bands, dtype=torch.float64, device=device)
    correct = torch.zeros(n_bands, dtype=torch.float64, device=device)
    count = torch.zeros(n_bands, dtype=torch.float64, device=device)

    was_training = model.training
    model.eval()
    for start in range(0, n_windows, batch_size):
        idx = range(start, min(start + batch_size, n_windows))
        x = torch.stack([torch.from_numpy(val[i * block_size:(i + 1) * block_size].astype(np.int64)) for i in idx]).to(device)
        y = torch.stack([torch.from_numpy(val[i * block_size + 1:(i + 1) * block_size + 1].astype(np.int64)) for i in idx]).to(device)
        with ctx:
            logits, _ = model(x, y)
        logits = logits.float()
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction='none').double()
        hit = (logits.argmax(dim=-1) == y).view(-1).double()
        b = band[y.view(-1)]
        loss_sum.index_add_(0, b, loss)
        correct.index_add_(0, b, hit)
        count.index_add_(0, b, torch.ones_like(loss))
    model.train(was_training)

    loss_sum, correct, count = loss_sum.cpu().numpy(), correct.cpu().numpy(), count.cpu().numpy()
    n_common = round(n_bands * 0.8)   # bands covering the first 80% of training tokens
    groups = {'': slice(None), 'common_': slice(0, n_common), 'rare_': slice(n_common, None)}
    groups.update({f'q{i + 1}_': slice(i, i + 1) for i in range(n_bands)})
    out = {}
    for name, sl in groups.items():
        n = count[sl].sum()
        out[f'{name}loss'] = float(loss_sum[sl].sum() / max(n, 1))
        out[f'{name}accuracy'] = float(correct[sl].sum() / max(n, 1))
        out[f'{name}positions'] = int(n)
    out['perplexity'] = float(np.exp(out['loss']))
    return out


if __name__ == '__main__':
    from model import GPTConfig, GPT

    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--dataset', default=None, help='defaults to the dataset stored in the checkpoint')
    p.add_argument('--device', default='cuda')
    p.add_argument('--json_out', default=None)
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model = GPT(GPTConfig(**ckpt['model_args']))
    model.load_state_dict({k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()})
    model.to(args.device)
    dataset = args.dataset or ckpt['config']['dataset']
    ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if 'cuda' in args.device else nullcontext()
    res = evaluate(model, os.path.join('data', dataset), args.device, ctx=ctx)
    print(json.dumps(res, indent=2))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, 'w') as f:
            json.dump(res, f, indent=2)
