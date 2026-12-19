"""
Pretraining with optional per-position loss reweighting (nanoGPT-style, single GPU).

Every method runs through this one script, so the only difference between a
baseline run and a self-play run with the same seed is the weight each position
gets in the loss.  Same seed => same initial weights and same training batches.

    loss = mean_i  weff_i * CE_i ,     weff_i = (1 - lambda) + lambda * w_i ,   mean(w) = 1

method = 'baseline'   w_i = 1                                  (standard cross-entropy)
method = 'selfplay'   w_i = sigmoid(sign * g_i / tau)          g = CE_current - CE_opponent
method = 'focal'      w_i = (1 - p_i) ** focal_gamma           (no opponent; hard-token control)

Self-play options (defaults reproduce the paper: snapshot every 50 iters, lambda 0.5):
    opponent          'snapshot' (copy weights every opponent_update_interval iters) | 'ema'
    clean_gap         measure CE_current with dropout off (one extra forward pass), so the
                      gap is not contaminated by dropout noise
    gap_level         'position' | 'token' (running mean of the gap per vocabulary id)
    gap_standardize   z-score g within the batch before the sigmoid
    selfplay_sign     +1 upweights positions where the current model is worse than the
                      opponent; -1 upweights positions where it is improving
    shuffle_weights   permute w across the positions of the batch: same weight
                      distribution, no information (control)

At the end of training the model is evaluated on the whole validation set
(eval.py) and everything is written to <out_dir>/result.json and to result_json.

Usage:
    python train.py config/medium.py --method=selfplay --seed=3 --out_dir=outputs/tmp
"""

import os
import copy
import time
import math
import json
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from model import GPTConfig, GPT
from eval import evaluate

# -----------------------------------------------------------------------------
# default config values (a config file and --key=value flags override these)
out_dir = 'outputs/run'
result_json = ''            # if set, also write the final result manifest here
eval_interval = 1000        # log train/val loss estimates this often
eval_iters = 50
log_interval = 100
save_checkpoint = False     # save the final weights to out_dir/ckpt.pt
# data
dataset = 'babylm_10M'
gradient_accumulation_steps = 2
batch_size = 16
block_size = 128
# model
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.1
bias = False
# adamw
learning_rate = 3e-4
max_iters = 20000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
# lr schedule: linear warmup then cosine decay to min_lr at max_iters
warmup_iters = 200
min_lr = 3e-5
# system
device = 'cuda'
dtype = 'bfloat16'          # 'float32' or 'bfloat16' (autocast)
compile = True
seed = 1
# method
method = 'baseline'         # 'baseline' | 'selfplay' | 'focal'
selfplay_lambda = 0.5
opponent = 'snapshot'       # 'snapshot' | 'ema'
opponent_update_interval = 50
ema_decay = 0.999
selfplay_tau = 1.0
selfplay_sign = 1.0
clean_gap = False
gap_level = 'position'      # 'position' | 'token'
token_gap_decay = 0.99
gap_standardize = False
shuffle_weights = False
focal_gamma = 1.0
# -----------------------------------------------------------------------------
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read())
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

assert method in ('baseline', 'selfplay', 'focal'), method
assert opponent in ('snapshot', 'ema'), opponent
assert gap_level in ('position', 'token'), gap_level
assert gap_level == 'position' or gap_standardize, "gap_level='token' needs gap_standardize=True"
use_opponent = method == 'selfplay'

os.makedirs(out_dir, exist_ok=True)
device_type = 'cuda' if 'cuda' in device else ('mps' if 'mps' in device else 'cpu')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
use_amp = device_type == 'cuda' and dtype == 'bfloat16'
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if use_amp else nullcontext()

# Separate random streams, so that the method cannot change the data order:
#   global RNG -> weight init and dropout;  data_rng -> training batches;
#   shuffle_rng -> shuffled-weight control;  fixed seeds -> the loss estimates.
torch.manual_seed(seed)
data_rng = torch.Generator().manual_seed(seed)
shuffle_rng = torch.Generator().manual_seed(seed + 10_000)

data_dir = os.path.join('data', dataset)
train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')


def get_batch(data, rng):
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=rng)
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


vocab_size = 50304
model = GPT(GPTConfig(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                      bias=bias, vocab_size=vocab_size, dropout=dropout))
model.to(device)
raw_model = model
n_params = raw_model.get_num_params()

model_opponent = None
if use_opponent:
    model_opponent = copy.deepcopy(raw_model).eval()
    for p in model_opponent.parameters():
        p.requires_grad = False
    # running mean of the gap per vocabulary id (only used when gap_level == 'token')
    token_gap = torch.zeros(vocab_size, device=device)
    token_seen = torch.zeros(vocab_size, dtype=torch.bool, device=device)

optimizer = raw_model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if compile:
    model = torch.compile(raw_model)


def per_position_loss(logits, targets):
    """Cross-entropy per position, always computed in float32."""
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                           reduction='none').view(targets.shape)


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it >= max_iters:
        return min_lr
    ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (learning_rate - min_lr)


@torch.no_grad()
def estimate_loss():
    """Mean loss on fixed train and val batches (the same batches at every call and in every run)."""
    out = {}
    model.eval()
    for split, data, s in (('train', train_data, 1), ('val', val_data, 2)):
        rng = torch.Generator().manual_seed(s)
        total = 0.0
        for _ in range(eval_iters):
            x, y = get_batch(data, rng)
            with ctx:
                logits, _ = model(x, y)
            total += per_position_loss(logits, y).mean().item()
        out[split] = total / eval_iters
    model.train()
    return out


@torch.no_grad()
def position_weights(l_cur, X, Y):
    """Unit-mean weight per position for the current batch, plus stats for logging."""
    if method == 'focal':
        w = (1.0 - torch.exp(-l_cur)).clamp_min(1e-6) ** focal_gamma
        return w / w.mean(), {}

    with ctx:
        logits_opp, _ = model_opponent(X, Y)
    l_opp = per_position_loss(logits_opp, Y)

    l_ref = l_cur
    if clean_gap:  # the current model's loss with dropout off, like the opponent's
        model.eval()
        with ctx:
            logits_clean, _ = model(X, Y)
        model.train()
        l_ref = per_position_loss(logits_clean, Y)
    gap = l_ref - l_opp

    g = gap
    if gap_level == 'token':
        flat_y, flat_g = Y.view(-1), gap.view(-1)
        sums = torch.zeros(vocab_size, device=gap.device).index_add_(0, flat_y, flat_g)
        cnts = torch.zeros(vocab_size, device=gap.device).index_add_(0, flat_y, torch.ones_like(flat_g))
        present = cnts > 0
        batch_mean = sums[present] / cnts[present]
        old = torch.where(token_seen[present], token_gap[present], batch_mean)
        token_gap[present] = token_gap_decay * old + (1 - token_gap_decay) * batch_mean
        token_seen[present] = True
        g = token_gap[Y]
    if gap_standardize:
        g = (g - g.mean()) / (g.std() + 1e-8)

    w = torch.sigmoid(selfplay_sign * g / selfplay_tau)
    if shuffle_weights:
        perm = torch.randperm(w.numel(), generator=shuffle_rng).to(w.device)
        w = w.view(-1)[perm].view(w.shape)
    w = w / (w.mean() + 1e-8)
    return w, {'gap_mean': gap.mean().item(), 'gap_std': gap.std().item()}


def corr(a, b):
    a = a.flatten() - a.mean()
    b = b.flatten() - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


# -----------------------------------------------------------------------------
# training loop
log_path = os.path.join(out_dir, 'loss_log.jsonl')
open(log_path, 'w').close()


def log(rec):
    with open(log_path, 'a') as f:
        f.write(json.dumps(rec) + '\n')


print(f"method={method}  seed={seed}  dataset={dataset}  params={n_params/1e6:.2f}M")
X, Y = get_batch(train_data, data_rng)
t_start = time.time()
train_seconds = 0.0
aborted = False
stat_sums, stat_n = {}, 0   # running sums of the weighting statistics between log lines

for iter_num in range(max_iters + 1):
    if iter_num % eval_interval == 0 or iter_num == max_iters:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        log({'type': 'val', 'iter': iter_num, 'train_loss': losses['train'], 'val_loss': losses['val']})
    if iter_num == max_iters:
        break

    t0 = time.time()
    lr = get_lr(iter_num)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    for micro_step in range(gradient_accumulation_steps):
        with ctx:
            logits, _ = model(X, Y)
        l_cur = per_position_loss(logits, Y)
        stats = {}
        if method == 'baseline':
            loss = l_cur.mean()
        else:
            w, stats = position_weights(l_cur.detach(), X, Y)
            w_eff = (1.0 - selfplay_lambda) + selfplay_lambda * w
            loss = (w_eff * l_cur).mean()
            if micro_step == 0:  # averaged over the logging interval, so every phase of the sync cycle counts
                stats.update(w_eff_std=w_eff.std().item(), corr_w_loss=corr(w_eff, l_cur.detach()))
                for k, v in stats.items():
                    stat_sums[k] = stat_sums.get(k, 0.0) + v
                stat_n += 1
        mean_ce = l_cur.detach().mean().item()
        X, Y = get_batch(train_data, data_rng)
        (loss / gradient_accumulation_steps).backward()

    if grad_clip != 0.0:
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if use_opponent:
        with torch.no_grad():
            if opponent == 'ema':
                for p_opp, p in zip(model_opponent.parameters(), raw_model.parameters()):
                    p_opp.lerp_(p, 1.0 - ema_decay)
            elif (iter_num + 1) % opponent_update_interval == 0:
                model_opponent.load_state_dict(raw_model.state_dict())

    if device_type == 'cuda':
        torch.cuda.synchronize()
    train_seconds += time.time() - t0

    if iter_num % log_interval == 0:
        if not math.isfinite(mean_ce):
            print(f"iter {iter_num}: loss is {mean_ce}, aborting")
            aborted = True
            break
        print(f"iter {iter_num}: loss {mean_ce:.4f}, {train_seconds / (iter_num + 1) * 1000:.1f} ms/iter")
        log({'type': 'train', 'iter': iter_num, 'loss': mean_ce,
             **{k: v / stat_n for k, v in stat_sums.items()}})
        stat_sums, stat_n = {}, 0

# -----------------------------------------------------------------------------
# final evaluation on the whole validation set
result = {
    'config': config,
    'n_params': n_params,
    'completed_iters': iter_num,
    'aborted': aborted,
    'train_seconds': train_seconds,
    'total_seconds': time.time() - t_start,
    'gpu': torch.cuda.get_device_name(0) if device_type == 'cuda' else device_type,
    'torch': torch.__version__,
}
if not aborted:
    result['final_estimate'] = losses
    result['eval'] = evaluate(raw_model, data_dir, device, ctx=ctx)
    print(f"final: val loss {result['eval']['loss']:.4f}  acc {result['eval']['accuracy']:.4%}  "
          f"rare loss {result['eval']['rare_loss']:.4f}  rare acc {result['eval']['rare_accuracy']:.4%}")
    if save_checkpoint:
        torch.save({'model': raw_model.state_dict(), 'model_args': dict(
            n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
            bias=bias, vocab_size=vocab_size, dropout=dropout), 'config': config},
            os.path.join(out_dir, 'ckpt.pt'))

for path in [os.path.join(out_dir, 'result.json')] + ([result_json] if result_json else []):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"wrote {path}")
