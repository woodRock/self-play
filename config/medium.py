# medium model: n_layer=6, n_head=6, n_embd=384 (head dimension 64 at every scale)
# Everything not listed here uses the defaults at the top of train.py, which are
# identical across scales.  Effective batch is 32 sequences of 128 tokens.
n_layer = 6
n_head = 6
n_embd = 384
batch_size = 16
gradient_accumulation_steps = 2
