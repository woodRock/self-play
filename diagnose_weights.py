"""
Diagnostic: what actually drives the self-play weights?

Trains exactly like train_selfplay.py (same loss, K, lambda, optimiser, schedule,
bfloat16 autocast) and periodically decomposes the per-position gap that feeds
the sigmoid,  gap = l_cur - l_opp,  into three additive parts on the same batch:

    dropout   = l_cur(train mode, bf16) - l_cur(eval mode, bf16)   same weights, dropout on vs off
    precision = l_cur(eval mode, bf16)  - l_cur(eval mode, fp32)   same weights, numeric format only
    drift     = l_cur(eval mode, fp32)  - l_opp(eval mode, fp32)   real change in weights since the sync

Only `drift` is the "self-play" signal described in the paper.  Also logged:
  - spread of the effective per-position weight in the blended loss
  - gradient cosine between the standard loss and the self-play / blended loss
  - the same gap against two alternative opponents: an EMA of the weights, and
    a snapshot synced every `old_interval` iterations

Usage:
    python diagnose_weights.py --scale medium --out results/diag/medium.jsonl
"""

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import GPTConfig, GPT

SCALES = {  # n_layer, n_head, n_embd, batch_size, grad_accum (mirrors config/train_*_babylm.py)
    'small':  (4, 4, 256, 16, 2),
    'medium': (6, 6, 384, 16, 2),
    'large':  (8, 8, 512, 16, 2),
    'xl':     (12, 12, 768, 8, 4),
}

p = argparse.ArgumentParser()
p.add_argument('--scale', choices=list(SCALES), default='medium')
p.add_argument('--max_iters', type=int, default=20000)
p.add_argument('--seed', type=int, default=1)
p.add_argument('--out', default=None)
p.add_argument('--measure_every', type=int, default=7)   # co-prime with K so every phase of the sync cycle is sampled
p.add_argument('--grad_every', type=int, default=497)
p.add_argument('--ema_decay', type=float, default=0.999)
p.add_argument('--old_interval', type=int, default=1000)
p.add_argument('--device', default='cuda')
args = p.parse_args()

n_layer, n_head, n_embd, B, ACC = SCALES[args.scale]
T, K, LAM = 128, 50, 0.5
LR, MINLR, WARM, DECAY = 3e-4, 3e-5, 200, 20000
out_path = args.out or f'results/diag/{args.scale}.jsonl'
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

dev = args.device
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)

train = np.memmap('data/babylm/train.bin', dtype=np.uint16, mode='r')
counts = np.bincount(np.asarray(train).astype(np.int64), minlength=50304)
order = np.argsort(counts)[::-1]
ncommon = int(np.searchsorted(np.cumsum(counts[order]) / counts.sum(), 0.8)) + 1
common = torch.zeros(50304, dtype=torch.bool)
common[torch.from_numpy(order[:ncommon].copy())] = True
common = common.to(dev)


def get_batch():
    ix = torch.randint(len(train) - T, (B,))
    x = torch.stack([torch.from_numpy(train[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(train[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
    return x.to(dev), y.to(dev)


model = GPT(GPTConfig(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=T,
                      bias=False, vocab_size=50304, dropout=0.1)).to(dev)


def frozen_copy(m):
    c = copy.deepcopy(m).eval()
    for q in c.parameters():
        q.requires_grad = False
    return c


opp, ema, old = frozen_copy(model), frozen_copy(model), frozen_copy(model)
opt = model.configure_optimizers(0.1, LR, (0.9, 0.95), 'cuda')
params = [q for q in model.parameters() if q.requires_grad]


def get_lr(it):
    if it < WARM:
        return LR * (it + 1) / (WARM + 1)
    if it > DECAY:
        return MINLR
    r = (it - WARM) / (DECAY - WARM)
    return MINLR + 0.5 * (1 + math.cos(math.pi * r)) * (LR - MINLR)


def per_pos(logits, Y):
    return F.cross_entropy(logits.view(-1, logits.size(-1)), Y.view(-1), reduction='none').view(Y.shape)


def corr(a, b):
    a = a.flatten().float(); b = b.flatten().float()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def unit_mean_sigmoid(g):
    w = torch.sigmoid(g.float())
    return w / (w.mean() + 1e-8)


def flat_cos(g1, g2):
    num = sum((a.float() * b.float()).sum() for a, b in zip(g1, g2))
    n1 = torch.sqrt(sum((a.float() ** 2).sum() for a in g1))
    n2 = torch.sqrt(sum((b.float() ** 2).sum() for b in g2))
    return float(num / (n1 * n2 + 1e-12)), float(n2 / (n1 + 1e-12))


X, Y = get_batch()
last_sync = 0
t0 = time.time()
with open(out_path, 'w') as fout:
    for it in range(args.max_iters + 1):
        for g in opt.param_groups:
            g['lr'] = get_lr(it)
        for ms in range(ACC):
            # ---- identical to train_selfplay.py ----
            with ctx:
                logits, loss_std = model(X, Y)
            l_cur = per_pos(logits, Y)                 # bf16 logits, outside autocast (as in training)
            with torch.no_grad():
                lo, _ = opp(X, Y)                      # fp32, eval mode (as in training)
            l_opp = per_pos(lo, Y)
            gap = l_cur.detach() - l_opp
            w = torch.sigmoid(gap)
            w = w / (w.mean() + 1e-8)
            loss_sp = (w * l_cur).mean()
            loss = (1 - LAM) * loss_std + LAM * loss_sp
            # ----------------------------------------

            if ms == 0 and it >= 50 and it % args.measure_every == 0:
                with torch.no_grad():
                    model.eval()
                    with ctx:
                        le16, _ = model(X, Y)
                    le32, _ = model(X, Y)
                    model.train()
                    lema, _ = ema(X, Y)
                    lold, _ = old(X, Y)
                    l_e16, l_e32 = per_pos(le16, Y).float(), per_pos(le32, Y).float()
                    l_ema, l_old = per_pos(lema, Y).float(), per_pos(lold, Y).float()
                    gapf = gap.float()
                    dropout = l_cur.detach().float() - l_e16
                    precision = l_e16 - l_e32
                    drift = l_e32 - l_opp.float()
                    wf = w.float()
                    weff = 1 + LAM * (wf - 1)
                    is_c = common[Y]
                    gap_ema = l_e32 - l_ema    # > 0 where the EMA model is better than the current one
                    gap_old = l_e32 - l_old
                    rec = dict(
                        it=it, since=it - last_sync, lr=get_lr(it), loss=float(l_e32.mean()),
                        gap_mean=float(gapf.mean()), gap_std=float(gapf.std()),
                        dropout_mean=float(dropout.mean()), dropout_std=float(dropout.std()),
                        precision_mean=float(precision.mean()), precision_std=float(precision.std()),
                        drift_mean=float(drift.mean()), drift_std=float(drift.std()),
                        weff_std=float(weff.std()),
                        weff_p05=float(weff.flatten().quantile(0.05)), weff_p95=float(weff.flatten().quantile(0.95)),
                        weff_rare=float(weff[~is_c].mean()), weff_common=float(weff[is_c].mean()),
                        corr_w_dropout=corr(wf, dropout), corr_w_precision=corr(wf, precision),
                        corr_w_drift=corr(wf, drift), corr_w_loss=corr(wf, l_e32),
                        corr_w_wdrift=corr(wf, unit_mean_sigmoid(drift)),
                        ema_gap_mean=float(gap_ema.mean()), ema_gap_std=float(gap_ema.std()),
                        ema_loss=float(l_ema.mean()),
                        old_gap_mean=float(gap_old.mean()), old_gap_std=float(gap_old.std()),
                        corr_emagap_loss=corr(gap_ema, l_e32), corr_oldgap_loss=corr(gap_old, l_e32),
                    )
                if it % args.grad_every == 0:
                    g_std = torch.autograd.grad(loss_std, params, retain_graph=True)
                    g_sp = torch.autograd.grad(loss_sp, params, retain_graph=True)
                    g_bl = [(1 - LAM) * a + LAM * b for a, b in zip(g_std, g_sp)]
                    rec['cos_std_sp'], rec['norm_ratio_sp'] = flat_cos(g_std, g_sp)
                    rec['cos_std_blend'], rec['norm_ratio_blend'] = flat_cos(g_std, g_bl)
                    del g_std, g_sp, g_bl
                fout.write(json.dumps(rec) + '\n')
                fout.flush()

            X, Y = get_batch()
            (loss / ACC).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            for q_ema, q in zip(ema.parameters(), model.parameters()):
                q_ema.lerp_(q, 1 - args.ema_decay)
        if it > 0 and it % K == 0:
            opp.load_state_dict(model.state_dict())
            last_sync = it
        if it > 0 and it % args.old_interval == 0:
            old.load_state_dict(model.state_dict())
        if it % 500 == 0:
            print(f'iter {it}  loss {loss.item():.4f}  {time.time() - t0:.0f}s', flush=True)

print(f'wrote {out_path}')
